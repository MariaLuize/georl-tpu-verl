# GeoRL-TPU: Post-Training Geospatial Coding Models with VeRL GRPO on Cloud TPUs

Post-training open-weight LLMs (1.5B–4B) for reliable geospatial Python programming (`geopandas`, `shapely`, `rasterio`, and PostGIS SQL) using **VeRL GRPO** backed by **TorchTitan** (trainer) and **vLLM-TorchTPU** (rollout sampler) on Google Cloud TPUs.

## Architecture Overview

1. **Rollout Generation (`vLLM-TorchTPU`):** Generates `G` (`rollout.n=8`) candidate reasoning + Python code completions per prompt on Cloud TPU.
2. **Verifiable Reward Engine (`src/reward_geo.py` + `src/sandbox.py`):** Extracts `<think>...</think>` and the fenced ` ```python``` ` block and scores each completion across four deterministic tiers (max `1.0`):
   - **Tier 1 — Format (`+0.1`):** Valid non-empty `<think>...</think>` followed by a single ` ```python ... ``` ` code block.
   - **Tier 2 — Syntax & Static API Check (`+0.2`):** Valid Python AST defining `solve(data)`, blocks unsafe imports/builtins, and penalizes hallucinated geospatial APIs (e.g., `.reproject()`, `.area_hectares`, `geopandas.raster`, `shapely.ops.make_valid`).
   - **Tier 3 — Sandboxed Execution (`+0.3`):** Executes `solve(data)` in an isolated subprocess with a strict `2.0s` timeout, CPU/memory caps, single-threaded BLAS, offline PROJ, and in-memory synthetic `GeoDataFrame` / `rasterio.io.MemoryFile` fixtures.
   - **Tier 4 — Correctness (`+0.4`):** Verifies task-specific numeric tolerances, exact CRS reprojection telemetry (`to_crs` / output CRS), valid geometry checks, `nodata`/zero-division raster invariants, or PostGIS SQL rules.
3. **Policy Optimization (`TorchTitan + GRPO`):** Computes critic-free group-relative advantages and updates actor weights on TPU via `verl.trainer.main_ppo` (`algorithm.adv_estimator=grpo`).

## Repository Structure

```text
georl-tpu-verl/
├── README.md
├── requirements.txt
├── configs/
│   └── grpo_geospatial_tpu.yaml    # VeRL GRPO config (TorchTitan + vLLM-TorchTPU)
├── data/
│   ├── generate_dataset.py         # Builds 80 train / 20 val verifiable Parquet tasks
│   ├── train.parquet
│   └── val.parquet
├── src/
│   ├── __init__.py
│   ├── reward_geo.py               # VeRL custom reward (`compute_score`)
│   └── sandbox.py                  # Isolated subprocess runner & in-memory fixtures
├── scripts/
│   ├── run_grpo_tpu.sh             # Launch script wrapping VeRL TPU GRPO
│   └── eval_before_after.py        # Pass@1 comparison: base model vs. GRPO checkpoint
├── tests/
│   └── test_reward.py              # Unit tests for all 4 tiers & Parquet datasets
└── results/                        # Reward curves, checkpoints, and eval reports
```

## Quickstart (Local Verification)

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Generate 80 train / 20 val Parquet datasets and verify all 100 reference solutions score 1.0
.venv/bin/python data/generate_dataset.py --verify

# 3. Run unit tests (syntax errors, hallucinated APIs, timeouts, wrong CRS, raster masking, PostGIS)
.venv/bin/pytest -v tests/test_reward.py

# 4. Smoke-test the before/after evaluation harness offline
.venv/bin/python scripts/eval_before_after.py --backend mock
```

## Cloud TPU GRPO Training (VeRL + TorchTitan + vLLM-TorchTPU)

On a Cloud TPU VM / GKE TPU slice with `verl`, `torchtitan`, and `vllm-torchtpu` installed:

```bash
# Preview the exact VeRL Hydra command locally first
DRY_RUN=1 ./scripts/run_grpo_tpu.sh

# Launch GRPO post-training (defaults to Qwen/Qwen2.5-Coder-3B-Instruct, G=8, 4 TPU chips)
MODEL_PATH=Qwen/Qwen2.5-Coder-3B-Instruct \
TPU_CHIPS=4 \
GROUP_SIZE=8 \
TOTAL_EPOCHS=15 \
./scripts/run_grpo_tpu.sh
```

## Before / After Pass@1 Evaluation

After GRPO training finishes, evaluate Pass@1 and per-tier reward lift on `data/val.parquet`:

```bash
.venv/bin/python scripts/eval_before_after.py \
  --backend vllm \
  --base-model Qwen/Qwen2.5-Coder-3B-Instruct \
  --tuned-model results/checkpoints/qwen25_coder_3b_grpo_geospatial/global_step_final
```

Outputs are saved to `results/eval_before_after.md` and `results/eval_before_after.json`.

## Task Categories (100 Verifiable Tasks: 80 Train / 20 Val)

| Category | Train | Val | Examples |
| :--- | :---: | :---: | :--- |
| `crs_metric` | 24 | 6 | Reproject `EPSG:4326` → `EPSG:31982`/`31983`/`5880`/`32722` for area (ha, km²), metric buffers, line lengths |
| `vector_ops` | 24 | 6 | Deforestation alerts minus historical mask (`difference`), `intersection`, `make_valid`, `dissolve`, `sjoin` |
| `raster_spectral` | 24 | 6 | NDVI/NDWI/NBR with `nodata` & zero-denominator masking, `rasterio` windowed reads, pixel area via `src.res` |
| `postgis_sql` | 8 | 2 | `ST_Transform`, `ST_Area`, `ST_Difference`, `ST_Intersects`, `ST_MakeValid`, `ST_DWithin`, `ST_Union` |

## Development Roadmap

- [x] Implement `src/sandbox.py` (safe subprocess execution with 2s timeout and in-memory geospatial fixtures).
- [x] Implement `src/reward_geo.py` matching VeRL's custom reward signature (`compute_score(data_source, solution_str, ground_truth, extra_info)`).
- [x] Implement `data/generate_dataset.py` producing 80 train / 20 val verifiable geospatial tasks in Parquet format.
- [x] Write unit tests (`tests/test_reward.py`) verifying broken code, hallucinated APIs, timeouts, wrong CRS, and exact solutions.
- [x] Wire `configs/grpo_geospatial_tpu.yaml`, `scripts/run_grpo_tpu.sh`, and `scripts/eval_before_after.py` to VeRL's TPU GRPO stack.
- [ ] Run a short GRPO training run on Cloud TPU, log reward progression, and run `scripts/eval_before_after.py` to capture before/after Pass@1 metrics.
