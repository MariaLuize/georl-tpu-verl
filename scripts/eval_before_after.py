"""Pass@1 Before/After Evaluation Harness for GeoRL-TPU.

Compares a base open-weight model against a GRPO-tuned checkpoint on
``data/val.parquet`` using the deterministic four-tier reward engine in
``src/reward_geo.py``.

Supported inference backends:
  - ``vllm``   : Local / Cloud TPU vLLM inference engine
  - ``hf``     : HuggingFace Transformers local checkpoint
  - ``openai`` : OpenAI-compatible vLLM/TGI HTTP endpoint
  - ``mock``   : Offline smoke-test backend (simulates common base-model geospatial
                 bugs vs. reference solutions to validate metrics & reporting)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reward_geo import compute_score_detailed  # noqa: E402


# ---------------------------------------------------------------------------
# Inference Backends
# ---------------------------------------------------------------------------

def _make_vllm_generator(model_path: str, max_tokens: int, temperature: float) -> Callable[[list[dict[str, str]]], str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)

    def generate(messages: list[dict[str, str]]) -> str:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        outputs = llm.generate([prompt_text], params, use_tqdm=False)
        return outputs[0].outputs[0].text

    return generate


def _make_hf_generator(model_path: str, max_tokens: int, temperature: float) -> Callable[[list[dict[str, str]]], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = None
    try:
        import torch_tpu  # noqa: F401

        device = torch.device("tpu")
        _ = torch.zeros(1, device=device)
    except Exception:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype = torch.bfloat16 if device.type in ("tpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device)
    model.eval()
    do_sample = temperature > 0.0

    def generate(messages: list[dict[str, str]]) -> str:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ends_with_think = prompt_text.rstrip().endswith("<think>")
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "temperature": temperature if do_sample else None,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        with torch.no_grad():
            if device.type in ("tpu", "cuda"):
                try:
                    out = model.generate(**inputs, cache_implementation="static", **gen_kwargs)
                except Exception:
                    out = model.generate(**inputs, **gen_kwargs)
            else:
                out = model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        if ends_with_think and not text.lstrip().startswith("<think>"):
            text = "<think>\n" + text
        return text

    return generate


def _make_openai_generator(
    model_name: str, base_url: str, api_key: str, max_tokens: int, temperature: float
) -> Callable[[list[dict[str, str]]], str]:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    def generate(messages: list[dict[str, str]]) -> str:
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content or ""

    return generate


def _mock_base_completion(row: pd.Series) -> str:
    """Simulated base-model errors (degree-unit area, hallucinated API, missing nodata mask)."""
    cat = row["extra_info"]["category"]
    task_id = row["extra_info"]["task_id"]
    if cat == "crs_metric":
        # Classic LLM bug: computes area directly in EPSG:4326 degrees without reprojection
        return (
            "<think>\nCompute polygon area directly and divide by 10000.\n</think>\n\n"
            "```python\ndef solve(data):\n    return float(data.geometry.area.sum() / 10000.0)\n```"
        )
    if cat == "vector_ops":
        # Hallucinated method
        return (
            "<think>\nRepair or process geometries.\n</think>\n\n"
            "```python\ndef solve(data):\n    return data.fix_geometries()\n```"
        )
    if cat == "raster_spectral":
        # Naive NDVI without nodata/zero-denom masking
        return (
            "<think>\nCompute spectral index.\n</think>\n\n"
            "```python\ndef solve(data):\n    return (data['nir'] - data['red']) / (data['nir'] + data['red'])\n```"
        )
    # PostGIS: occasional valid solution, occasional hallucinated ST_Reproject
    if hash(task_id) % 2 == 0:
        return row["extra_info"]["reference_solution"]
    return (
        "<think>\nWrite PostGIS query.\n</think>\n\n"
        "```python\ndef solve(data):\n    return 'SELECT ST_Area(ST_Reproject(geom, 31982)) FROM alerts;'\n```"
    )


# ---------------------------------------------------------------------------
# Evaluation Loop & Aggregation
# ---------------------------------------------------------------------------

def evaluate_predictions(df: pd.DataFrame, completions: list[str], label: str) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    t0 = time.perf_counter()
    for idx, (_, row) in enumerate(df.iterrows()):
        sol = completions[idx]
        gt = row["reward_model"]["ground_truth"]
        extra = row["extra_info"]
        details = compute_score_detailed(
            data_source=row["data_source"],
            solution_str=sol,
            ground_truth=gt,
            extra_info=extra,
        )
        rec = {
            "task_id": extra["task_id"],
            "category": extra["category"],
            "total_score": details["total_score"],
            "format_score": details["format_score"],
            "syntax_api_score": details["syntax_api_score"],
            "execution_score": details["execution_score"],
            "correctness_score": details["correctness_score"],
            "passed": details["total_score"] == 1.0,
            "errors": details["errors"],
            "completion": sol,
        }
        records.append(rec)
        by_cat[extra["category"]].append(rec)

    def _summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(items))
        return {
            "count": len(items),
            "pass_at_1": round(sum(1 for r in items if r["passed"]) / n, 4),
            "mean_reward": round(sum(r["total_score"] for r in items) / n, 4),
            "format_rate": round(sum(1 for r in items if r["format_score"] > 0) / n, 4),
            "syntax_api_rate": round(sum(1 for r in items if r["syntax_api_score"] > 0) / n, 4),
            "execution_rate": round(sum(1 for r in items if r["execution_score"] > 0) / n, 4),
            "correctness_rate": round(sum(1 for r in items if r["correctness_score"] > 0) / n, 4),
        }

    return {
        "label": label,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "overall": _summarize(records),
        "by_category": {cat: _summarize(items) for cat, items in sorted(by_cat.items())},
        "records": records,
    }


def render_markdown_report(base_res: dict[str, Any], tuned_res: Optional[dict[str, Any]]) -> str:
    lines = ["# GeoRL-TPU Before vs. After Evaluation Report", ""]
    b = base_res["overall"]
    if tuned_res is None:
        lines.extend(
            [
                f"Model: `{base_res['label']}` ({b['count']} validation tasks)",
                "",
                "| Metric | Score |",
                "| :--- | :---: |",
                f"| **Pass@1 (Reward == 1.0)** | {b['pass_at_1'] * 100:.1f}% |",
                f"| **Mean Reward** | {b['mean_reward']:.3f} |",
                f"| Tier 1: Format (`+0.1`) | {b['format_rate'] * 100:.1f}% |",
                f"| Tier 2: Syntax & API (`+0.2`) | {b['syntax_api_rate'] * 100:.1f}% |",
                f"| Tier 3: Execution (`+0.3`) | {b['execution_rate'] * 100:.1f}% |",
                f"| Tier 4: Correctness (`+0.4`) | {b['correctness_rate'] * 100:.1f}% |",
            ]
        )
        return "\n".join(lines) + "\n"

    t = tuned_res["overall"]

    def _delta(v_after: float, v_before: float, pct: bool = True) -> str:
        d = v_after - v_before
        sign = "+" if d >= 0 else ""
        return f"{sign}{d * 100:.1f} pp" if pct else f"{sign}{d:.3f}"

    lines.extend(
        [
            f"- **Base Model:** `{base_res['label']}`",
            f"- **GRPO Checkpoint:** `{tuned_res['label']}`",
            f"- **Validation Tasks:** {b['count']}",
            "",
            "## Overall Comparison",
            "",
            "| Metric | Base Model | GRPO-Tuned | Delta |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Pass@1 (Reward == 1.0)** | {b['pass_at_1'] * 100:.1f}% | {t['pass_at_1'] * 100:.1f}% | **{_delta(t['pass_at_1'], b['pass_at_1'])}** |",
            f"| **Mean Reward** | {b['mean_reward']:.3f} | {t['mean_reward']:.3f} | **{_delta(t['mean_reward'], b['mean_reward'], pct=False)}** |",
            f"| Tier 1: Format (`+0.1`) | {b['format_rate'] * 100:.1f}% | {t['format_rate'] * 100:.1f}% | {_delta(t['format_rate'], b['format_rate'])} |",
            f"| Tier 2: Syntax & API (`+0.2`) | {b['syntax_api_rate'] * 100:.1f}% | {t['syntax_api_rate'] * 100:.1f}% | {_delta(t['syntax_api_rate'], b['syntax_api_rate'])} |",
            f"| Tier 3: Execution (`+0.3`) | {b['execution_rate'] * 100:.1f}% | {t['execution_rate'] * 100:.1f}% | {_delta(t['execution_rate'], b['execution_rate'])} |",
            f"| Tier 4: Correctness (`+0.4`) | {b['correctness_rate'] * 100:.1f}% | {t['correctness_rate'] * 100:.1f}% | {_delta(t['correctness_rate'], b['correctness_rate'])} |",
            "",
            "## Breakdown by Geospatial Category",
            "",
            "| Category | Tasks | Base Pass@1 | GRPO Pass@1 | Base Mean Reward | GRPO Mean Reward |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for cat in sorted(base_res["by_category"]):
        bc = base_res["by_category"][cat]
        tc = tuned_res["by_category"][cat]
        lines.append(
            f"| `{cat}` | {bc['count']} | {bc['pass_at_1'] * 100:.1f}% | {tc['pass_at_1'] * 100:.1f}% | "
            f"{bc['mean_reward']:.3f} | {tc['mean_reward']:.3f} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base vs GRPO-tuned model Pass@1 on val.parquet.")
    parser.add_argument("--val-file", type=Path, default=REPO_ROOT / "data" / "val.parquet")
    parser.add_argument("--backend", choices=["vllm", "hf", "openai", "mock"], default="vllm")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--tuned-model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--tuned-url", type=str, default="http://localhost:8001/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()

    df = pd.read_parquet(args.val_file)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "mock":
        base_completions = [_mock_base_completion(row) for _, row in df.iterrows()]
        tuned_completions = [row["extra_info"]["reference_solution"] for _, row in df.iterrows()]
        base_label = f"{args.base_model} (mock-base)"
        tuned_label = f"{args.tuned_model or 'grpo-checkpoint'} (mock-reference)"
    else:
        def _build_gen(model_id: str, url: str) -> Callable[[list[dict[str, str]]], str]:
            if args.backend == "vllm":
                return _make_vllm_generator(model_id, args.max_tokens, args.temperature)
            if args.backend == "hf":
                return _make_hf_generator(model_id, args.max_tokens, args.temperature)
            return _make_openai_generator(model_id, url, args.api_key, args.max_tokens, args.temperature)

        base_gen = _build_gen(args.base_model, args.base_url)
        base_completions = [base_gen(list(row["prompt"])) for _, row in df.iterrows()]
        base_label = args.base_model
        del base_gen
        import gc
        gc.collect()

        tuned_completions = None
        tuned_label = args.tuned_model
        if args.tuned_model:
            tuned_gen = _build_gen(args.tuned_model, args.tuned_url)
            tuned_completions = [tuned_gen(list(row["prompt"])) for _, row in df.iterrows()]
            del tuned_gen
            gc.collect()

    base_res = evaluate_predictions(df, base_completions, label=base_label)
    tuned_res = (
        evaluate_predictions(df, tuned_completions, label=str(tuned_label))
        if tuned_completions is not None
        else None
    )

    report_md = render_markdown_report(base_res, tuned_res)
    print(report_md)

    json_path = args.out_dir / "eval_before_after.json"
    md_path = args.out_dir / "eval_before_after.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"base": base_res, "tuned": tuned_res}, f, indent=2)
    md_path.write_text(report_md, encoding="utf-8")
    print(f"Saved evaluation artifacts to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
