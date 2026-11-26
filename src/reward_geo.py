"""Verifiable four-tier geospatial reward engine for VeRL GRPO.

Implements VeRL's standard custom reward signature:
    ``compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float``

Reward breakdown (max 1.0):
  - Tier 1 (+0.1): Format reward (`<think>...</think>` + fenced ```python``` block)
  - Tier 2 (+0.2): Syntax & Static API check (valid AST, `solve(data)` defined,
                   no banned/dangerous imports, no hallucinated geospatial APIs)
  - Tier 3 (+0.3): Execution reward (runs cleanly in isolated subprocess within 2s)
  - Tier 4 (+0.4): Correctness reward (passes task-specific CRS, geometric, numeric,
                   raster, or PostGIS SQL assertions)
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any, Optional

from src.sandbox import normalize_crs, run_in_sandbox

# ---------------------------------------------------------------------------
# Reward Weights
# ---------------------------------------------------------------------------

FORMAT_REWARD = 0.1
SYNTAX_API_REWARD = 0.2
EXECUTION_REWARD = 0.3
CORRECTNESS_REWARD = 0.4

# ---------------------------------------------------------------------------
# Static AST / Hallucinated API Rules
# ---------------------------------------------------------------------------

ALLOWED_TOP_LEVEL_MODULES = frozenset(
    {
        # Standard library (safe subset)
        "collections",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "fractions",
        "functools",
        "io",
        "itertools",
        "json",
        "math",
        "numbers",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
        "warnings",
        # Scientific & Geospatial stack
        "affine",
        "geopandas",
        "numpy",
        "pandas",
        "pyproj",
        "rasterio",
        "scipy",
        "shapely",
    }
)

DANGEROUS_MODULES = frozenset(
    {
        "builtins",
        "ctypes",
        "fcntl",
        "glob",
        "http",
        "importlib",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "pty",
        "requests",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
    }
)

DANGEROUS_BUILTINS = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "globals",
        "input",
        "locals",
        "open",
    }
)

# Common hallucinated geospatial APIs frequently produced by general-purpose LLMs
HALLUCINATED_METHODS = frozenset(
    {
        "area_ha",
        "area_hectares",
        "buffer_meters",
        "calc_area",
        "calculate_area",
        "calculate_ndvi",
        "calculate_ndwi",
        "clean_geometries",
        "compute_area",
        "compute_ndvi",
        "compute_ndwi",
        "convert_crs",
        "fix_geometries",
        "fix_geometry",
        "get_area_hectares",
        "get_ndvi",
        "make_valid_geometries",
        "ndvi",
        "ndwi",
        "project_to",
        "repair_geometries",
        "repair_geometry",
        "reproject",
        "reproject_to",
        "set_projection",
        "spatial_difference",
        "spatial_intersection",
        "to_projected",
        "to_utm",
        "transform_crs",
    }
)

HALLUCINATED_IMPORT_PATHS = frozenset(
    {
        "geopandas.raster",
        "geopandas.crs",
        "geopandas.spatial",
        "rasterio.ndvi",
        "rasterio.indices",
        "rasterio.spectral",
        "shapely.crs",
        "shapely.ops.make_valid",
        "shapely.projection",
    }
)

HALLUCINATED_POSTGIS_FUNCTIONS = frozenset(
    {
        "ST_CALCAREA",
        "ST_CLIPBY",
        "ST_COMPUTEAREA",
        "ST_FIXGEOMETRY",
        "ST_REPROJECT",
        "ST_REPROJECTTO",
        "ST_REPAIRGEOMETRY",
        "ST_SPATIALJOIN",
        "ST_TOUTM",
    }
)

# Regex patterns for format validation
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_PYTHON_BLOCK_RE = re.compile(r"```python[ \t]*\r?\n(.*?)```", re.DOTALL)


# ---------------------------------------------------------------------------
# Tier 1: Format Extraction & Validation
# ---------------------------------------------------------------------------

def extract_code_and_format(solution_str: str) -> dict[str, Any]:
    """Check ``<think>...</think>`` + ````python ... ```` formatting and extract code."""
    if not isinstance(solution_str, str) or not solution_str.strip():
        return {
            "format_ok": False,
            "has_think": False,
            "has_python_block": False,
            "code": None,
            "errors": ["Empty or non-string solution."],
        }

    errors: list[str] = []
    think_match = _THINK_RE.search(solution_str)
    has_think = bool(think_match and think_match.group(1).strip())
    if not has_think:
        errors.append("Missing or empty <think>...</think> reasoning block.")

    py_matches = list(_PYTHON_BLOCK_RE.finditer(solution_str))
    has_python_block = len(py_matches) >= 1
    if not has_python_block:
        errors.append("Missing fenced ```python ... ``` code block.")
        return {
            "format_ok": False,
            "has_think": has_think,
            "has_python_block": False,
            "code": None,
            "errors": errors,
        }

    # Prefer the final python block after </think> if multiple appear
    chosen_match = py_matches[-1]
    code = chosen_match.group(1).strip()

    order_ok = True
    if think_match and chosen_match.start() < think_match.end():
        order_ok = False
        errors.append("Python code block must appear after </think>.")

    single_block_ok = len(py_matches) == 1
    if not single_block_ok:
        errors.append(f"Expected a single ```python``` block, found {len(py_matches)}.")

    format_ok = has_think and has_python_block and order_ok and single_block_ok and bool(code)
    return {
        "format_ok": format_ok,
        "has_think": has_think,
        "has_python_block": has_python_block,
        "code": code if code else None,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Tier 2: Syntax & Static API Check
# ---------------------------------------------------------------------------

def check_syntax_and_static_api(code: str) -> dict[str, Any]:
    """Validate Python AST, ``solve(data)`` entrypoint, safety, and geospatial APIs."""
    errors: list[str] = []
    security_violation = False
    hallucinated_api = False

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "ok": False,
            "syntax_ok": False,
            "security_violation": False,
            "hallucinated_api": False,
            "errors": [f"SyntaxError at line {exc.lineno}: {exc.msg}"],
        }

    # 1. Require a top-level `def solve(...)` function
    solve_defs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "solve"
    ]
    if not solve_defs:
        errors.append("Missing top-level `def solve(data):` function definition.")
    else:
        args = solve_defs[-1].args
        total_pos = len(args.posonlyargs) + len(args.args)
        if total_pos < 1 and args.vararg is None:
            errors.append("`solve` must accept at least one positional argument (`data`).")

    # 2. Walk AST for imports, dangerous calls, and hallucinated APIs
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                full_name = alias.name
                top_mod = full_name.split(".")[0]
                if top_mod in DANGEROUS_MODULES:
                    security_violation = True
                    errors.append(f"Disallowed module import: `{full_name}`.")
                elif full_name in HALLUCINATED_IMPORT_PATHS or top_mod not in ALLOWED_TOP_LEVEL_MODULES:
                    hallucinated_api = True
                    errors.append(f"Hallucinated or unsupported module import: `{full_name}`.")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top_mod = mod.split(".")[0] if mod else ""
            if top_mod in DANGEROUS_MODULES:
                security_violation = True
                errors.append(f"Disallowed module import: `from {mod} import ...`.")
            elif mod in HALLUCINATED_IMPORT_PATHS or (top_mod and top_mod not in ALLOWED_TOP_LEVEL_MODULES):
                hallucinated_api = True
                errors.append(f"Hallucinated or unsupported module import: `from {mod} import ...`.")
            else:
                for alias in node.names:
                    combined = f"{mod}.{alias.name}" if mod else alias.name
                    if combined in HALLUCINATED_IMPORT_PATHS:
                        hallucinated_api = True
                        errors.append(f"Hallucinated geospatial import: `{combined}`.")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in DANGEROUS_BUILTINS:
                security_violation = True
                errors.append(f"Disallowed builtin call: `{node.func.id}()`.")

        elif isinstance(node, ast.Attribute):
            if node.attr in HALLUCINATED_METHODS:
                hallucinated_api = True
                errors.append(f"Hallucinated geospatial method/attribute: `.{node.attr}`.")

    return {
        "ok": len(errors) == 0,
        "syntax_ok": True,
        "security_violation": security_violation,
        "hallucinated_api": hallucinated_api,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Tier 4: Task-Specific Correctness Verification
# ---------------------------------------------------------------------------

def _to_python_native(obj: Any) -> Any:
    """Recursively convert numpy arrays/scalars from PyArrow/Parquet structs to native Python types."""
    if isinstance(obj, dict):
        return {k: _to_python_native(v) for k, v in obj.items() if v is not None}
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        return _to_python_native(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_to_python_native(x) for x in obj]
    return obj


def _parse_ground_truth(ground_truth: Any) -> dict[str, Any]:
    """Accept dict or JSON-encoded string (both used in VeRL Parquet files)."""
    if isinstance(ground_truth, dict):
        cleaned = _to_python_native(ground_truth)
        # If nested JSON payload is present (e.g. fixture_params_json / expected_dict_json), decode it
        for json_key, target_key in (
            ("fixture_params_json", "fixture_params"),
            ("expected_dict_json", "expected_dict"),
            ("expected_column_sums_json", "expected_column_sums"),
        ):
            if json_key in cleaned and target_key not in cleaned:
                raw = cleaned[json_key]
                cleaned[target_key] = json.loads(raw) if isinstance(raw, str) else raw
        return cleaned

    if isinstance(ground_truth, str):
        parsed = json.loads(ground_truth)
        if isinstance(parsed, dict):
            return _parse_ground_truth(parsed)
    raise ValueError(f"Unsupported ground_truth format: {type(ground_truth).__name__}")


def _approx_equal(actual: Optional[float], expected: float, atol: float, rtol: float = 0.0) -> bool:
    if actual is None or not math.isfinite(actual):
        return False
    return abs(actual - expected) <= (atol + rtol * abs(expected))


def _check_required_crs_used(
    required_crs: Optional[str],
    recorded_crs_calls: list[str],
    fixture_crs: Optional[str] = None,
    result_crs: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    if not required_crs:
        return True, None
    norm_req = normalize_crs(required_crs)
    if result_crs is not None:
        if normalize_crs(result_crs) == norm_req:
            return True, None
        return False, f"Expected output CRS {norm_req}, got {result_crs}."

    if norm_req in [normalize_crs(c) for c in recorded_crs_calls]:
        return True, None
    if fixture_crs and normalize_crs(fixture_crs) == norm_req:
        return True, None
    return False, f"Required CRS {norm_req} was not applied via reprojection (observed: {recorded_crs_calls})."


def _verify_postgis_sql(sql: str, gt: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    stripped = sql.strip()
    upper = stripped.upper()

    if not stripped:
        return False, ["Returned empty SQL string."]

    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        errors.append("PostGIS SQL must start with SELECT or WITH.")
    if not re.search(r"\bFROM\b", upper):
        errors.append("PostGIS SQL must include a FROM clause.")

    # Balanced parentheses check
    depth = 0
    for ch in stripped:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                errors.append("Unbalanced parentheses in SQL query.")
                break
    if depth != 0:
        errors.append("Unbalanced parentheses in SQL query.")

    # Check hallucinated PostGIS function calls
    st_calls = set(re.findall(r"\b(ST_[A-Z0-9_]+)\s*\(", upper))
    bad_st = st_calls & HALLUCINATED_POSTGIS_FUNCTIONS
    if bad_st:
        errors.append(f"Hallucinated PostGIS function(s): {sorted(bad_st)}.")

    # Required PostGIS functions
    for fn in gt.get("required_functions") or []:
        fn_upper = str(fn).upper()
        if not re.search(rf"\b{re.escape(fn_upper)}\s*\(", upper):
            errors.append(f"Missing required PostGIS function `{fn}`.")

    # Required tokens (e.g., SRID, table names, keywords)
    for tok in gt.get("required_tokens") or []:
        if str(tok).upper() not in upper:
            errors.append(f"Missing required SQL token `{tok}`.")

    # Forbidden tokens (e.g., wrong SRID)
    for tok in gt.get("forbidden_tokens") or []:
        if str(tok).upper() in upper:
            errors.append(f"Found forbidden SQL token `{tok}`.")

    return len(errors) == 0, errors


def verify_correctness(sandbox_res: dict[str, Any], gt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Run task-specific geometric, CRS, numeric, raster, or PostGIS assertions."""
    errors: list[str] = []
    if not sandbox_res.get("ok"):
        return False, ["Execution failed; cannot verify correctness."]

    res_type = sandbox_res.get("result_type")
    payload = sandbox_res.get("result_payload")
    recorded_crs = sandbox_res.get("recorded_crs_calls") or []
    fixture_params = gt.get("fixture_params") or {}
    fixture_crs = fixture_params.get("crs")

    atol = float(gt.get("atol", 1e-2))
    rtol = float(gt.get("rtol", 0.0))

    # Infer task_type when omitted so minimal ground_truth dicts work directly
    task_type = gt.get("task_type")
    if not task_type:
        if "required_functions" in gt:
            task_type = "postgis_sql"
        elif "expected_shape" in gt or "expected_mean" in gt:
            task_type = "raster_array"
        elif "expected_dict" in gt:
            task_type = "dict_values"
        elif "expected_geom_type" in gt:
            task_type = "geometry_check"
        elif "expected_len" in gt or "expected_columns" in gt or "expected_area" in gt:
            task_type = "gdf_check"
        else:
            task_type = "float_value"

    if task_type == "float_value":
        if res_type != "number":
            return False, [f"Expected numeric return value, got {res_type}."]
        if not payload.get("is_finite"):
            return False, ["Numeric output is NaN or Inf."]
        expected_val = float(gt["expected_value"])
        actual_val = payload["value"]
        if not _approx_equal(actual_val, expected_val, atol=atol, rtol=rtol):
            errors.append(
                f"Expected value {expected_val:.6f} (±{atol}), got {actual_val:.6f}."
            )
        crs_ok, crs_err = _check_required_crs_used(
            gt.get("required_crs"), recorded_crs, fixture_crs=fixture_crs
        )
        if not crs_ok and crs_err:
            errors.append(crs_err)
        return len(errors) == 0, errors

    if task_type == "gdf_check":
        if res_type != "geodataframe":
            return False, [f"Expected GeoDataFrame output, got {res_type}."]
        crs_ok, crs_err = _check_required_crs_used(
            gt.get("required_crs"),
            recorded_crs,
            fixture_crs=fixture_crs,
            result_crs=payload.get("crs"),
        )
        if not crs_ok and crs_err:
            errors.append(crs_err)
        if gt.get("require_valid_geometry", True) and not payload.get("all_valid"):
            errors.append(f"Output GeoDataFrame contains {payload.get('invalid_count')} invalid geometries.")
        if gt.get("disallow_empty", True) and payload.get("has_empty"):
            errors.append(f"Output GeoDataFrame contains {payload.get('empty_count')} empty geometries.")
        if gt.get("disallow_nan", True) and int(payload.get("nan_count", 0)) > 0:
            errors.append(f"Output GeoDataFrame contains {payload.get('nan_count')} NaN values.")
        if "expected_len" in gt and int(payload.get("length", -1)) != int(gt["expected_len"]):
            errors.append(f"Expected {gt['expected_len']} rows, got {payload.get('length')}.")
        if "expected_area" in gt:
            exp_area = float(gt["expected_area"])
            if not _approx_equal(payload.get("total_area"), exp_area, atol=atol, rtol=rtol):
                errors.append(
                    f"Expected total area {exp_area:.4f} (±{atol}), got {payload.get('total_area')}."
                )
        if "expected_length" in gt:
            exp_len = float(gt["expected_length"])
            if not _approx_equal(payload.get("total_length"), exp_len, atol=atol, rtol=rtol):
                errors.append(
                    f"Expected total length {exp_len:.4f} (±{atol}), got {payload.get('total_length')}."
                )
        for col in gt.get("expected_columns") or []:
            if col not in (payload.get("columns") or []):
                errors.append(f"Missing expected column `{col}`.")
        for col, exp_sum in (gt.get("expected_column_sums") or {}).items():
            actual_sum = (payload.get("column_sums") or {}).get(col)
            if not _approx_equal(actual_sum, float(exp_sum), atol=atol, rtol=rtol):
                errors.append(
                    f"Column `{col}` sum expected {exp_sum} (±{atol}), got {actual_sum}."
                )
        return len(errors) == 0, errors

    if task_type == "geometry_check":
        if res_type != "geometry":
            return False, [f"Expected shapely geometry output, got {res_type}."]
        if gt.get("require_valid_geometry", True) and not payload.get("is_valid"):
            errors.append("Returned geometry is invalid.")
        if gt.get("disallow_empty", True) and payload.get("is_empty"):
            errors.append("Returned geometry is empty.")
        if "expected_geom_type" in gt:
            allowed_types = gt["expected_geom_type"]
            if isinstance(allowed_types, str):
                allowed_types = [allowed_types]
            if payload.get("geom_type") not in allowed_types:
                errors.append(
                    f"Expected geometry type in {allowed_types}, got {payload.get('geom_type')}."
                )
        if "expected_area" in gt:
            exp_area = float(gt["expected_area"])
            if not _approx_equal(payload.get("area"), exp_area, atol=atol, rtol=rtol):
                errors.append(f"Expected geometry area {exp_area:.4f} (±{atol}), got {payload.get('area')}.")
        if "expected_length" in gt:
            exp_len = float(gt["expected_length"])
            if not _approx_equal(payload.get("length"), exp_len, atol=atol, rtol=rtol):
                errors.append(
                    f"Expected geometry length {exp_len:.4f} (±{atol}), got {payload.get('length')}."
                )
        crs_ok, crs_err = _check_required_crs_used(
            gt.get("required_crs"), recorded_crs, fixture_crs=fixture_crs
        )
        if not crs_ok and crs_err:
            errors.append(crs_err)
        return len(errors) == 0, errors

    if task_type == "raster_array":
        if res_type != "ndarray":
            return False, [f"Expected numpy ndarray output, got {res_type}."]
        if int(payload.get("inf_count", 0)) > 0:
            errors.append(f"Raster output contains {payload.get('inf_count')} Inf values.")
        if "expected_shape" in gt and list(payload.get("shape") or []) != list(gt["expected_shape"]):
            errors.append(f"Expected shape {gt['expected_shape']}, got {payload.get('shape')}.")
        if "expected_nan_count" in gt and int(payload.get("nan_count", -1)) != int(gt["expected_nan_count"]):
            errors.append(
                f"Expected nan_count={gt['expected_nan_count']}, got {payload.get('nan_count')}."
            )
        if "expected_valid_count" in gt and int(payload.get("valid_count", -1)) != int(gt["expected_valid_count"]):
            errors.append(
                f"Expected valid_count={gt['expected_valid_count']}, got {payload.get('valid_count')}."
            )
        for stat_key, payload_key in (
            ("expected_mean", "valid_mean"),
            ("expected_min", "valid_min"),
            ("expected_max", "valid_max"),
            ("expected_sum", "valid_sum"),
        ):
            if stat_key in gt:
                if not _approx_equal(payload.get(payload_key), float(gt[stat_key]), atol=atol, rtol=rtol):
                    errors.append(
                        f"Expected {payload_key}={gt[stat_key]:.6f} (±{atol}), got {payload.get(payload_key)}."
                    )
        return len(errors) == 0, errors

    if task_type == "dict_values":
        if res_type != "dict":
            return False, [f"Expected dict output, got {res_type}."]
        expected_dict = gt.get("expected_dict") or {}
        for k, exp_v in expected_dict.items():
            if k not in payload:
                errors.append(f"Missing expected key `{k}` in output dict.")
                continue
            act_v = payload[k]
            if isinstance(exp_v, (int, float)):
                if not isinstance(act_v, (int, float)) or not _approx_equal(
                    float(act_v), float(exp_v), atol=atol, rtol=rtol
                ):
                    errors.append(f"Key `{k}` expected {exp_v} (±{atol}), got {act_v}.")
            elif act_v != exp_v:
                errors.append(f"Key `{k}` expected {exp_v!r}, got {act_v!r}.")
        crs_ok, crs_err = _check_required_crs_used(
            gt.get("required_crs"), recorded_crs, fixture_crs=fixture_crs
        )
        if not crs_ok and crs_err:
            errors.append(crs_err)
        return len(errors) == 0, errors

    if task_type == "postgis_sql":
        if res_type != "str":
            return False, [f"Expected SQL string output, got {res_type}."]
        return _verify_postgis_sql(str(payload), gt)

    return False, [f"Unknown task_type: {task_type!r}."]


# ---------------------------------------------------------------------------
# Public VeRL Reward API
# ---------------------------------------------------------------------------

def compute_score_detailed(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[dict[str, Any]] = None,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Compute the four-tier geospatial reward along with diagnostic breakdown."""
    gt = _parse_ground_truth(ground_truth)
    all_errors: list[str] = []

    # Tier 1: Format (+0.1)
    fmt = extract_code_and_format(solution_str)
    format_score = FORMAT_REWARD if fmt["format_ok"] else 0.0
    all_errors.extend(fmt["errors"])

    code = fmt["code"]
    if not code:
        return {
            "total_score": round(format_score, 4),
            "format_score": format_score,
            "syntax_api_score": 0.0,
            "execution_score": 0.0,
            "correctness_score": 0.0,
            "extracted_code": None,
            "sandbox_result": None,
            "errors": all_errors,
        }

    # Tier 2: Syntax & Static API Check (+0.2)
    static = check_syntax_and_static_api(code)
    syntax_api_score = SYNTAX_API_REWARD if static["ok"] else 0.0
    all_errors.extend(static["errors"])

    # Do not execute broken syntax or unsafe code
    if not static["syntax_ok"] or static["security_violation"]:
        total = format_score + syntax_api_score
        return {
            "total_score": round(total, 4),
            "format_score": format_score,
            "syntax_api_score": syntax_api_score,
            "execution_score": 0.0,
            "correctness_score": 0.0,
            "extracted_code": code,
            "sandbox_result": None,
            "errors": all_errors,
        }

    # Tier 3: Sandboxed Execution (+0.3)
    fixture_name = gt.get("fixture")
    if not fixture_name:
        all_errors.append("Ground truth missing required `fixture` field.")
        total = format_score + syntax_api_score
        return {
            "total_score": round(total, 4),
            "format_score": format_score,
            "syntax_api_score": syntax_api_score,
            "execution_score": 0.0,
            "correctness_score": 0.0,
            "extracted_code": code,
            "sandbox_result": None,
            "errors": all_errors,
        }

    sandbox_res = run_in_sandbox(
        code=code,
        fixture=str(fixture_name),
        fixture_params=gt.get("fixture_params"),
        timeout=timeout,
    )
    execution_score = EXECUTION_REWARD if sandbox_res.get("ok") else 0.0
    if not sandbox_res.get("ok"):
        all_errors.append(
            f"Execution failed ({sandbox_res.get('error_type')}): {sandbox_res.get('error_message')}"
        )

    # Tier 4: Correctness (+0.4)
    correctness_score = 0.0
    if sandbox_res.get("ok"):
        corr_ok, corr_errors = verify_correctness(sandbox_res, gt)
        if corr_ok:
            correctness_score = CORRECTNESS_REWARD
        else:
            all_errors.extend(corr_errors)

    total_score = round(format_score + syntax_api_score + execution_score + correctness_score, 4)
    return {
        "total_score": total_score,
        "format_score": format_score,
        "syntax_api_score": syntax_api_score,
        "execution_score": execution_score,
        "correctness_score": correctness_score,
        "extracted_code": code,
        "sandbox_result": sandbox_res,
        "errors": all_errors,
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[dict[str, Any]] = None,
) -> float:
    """VeRL-compatible custom reward function returning a float in ``[0.0, 1.0]``."""
    try:
        details = compute_score_detailed(
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
        )
        return float(details["total_score"])
    except Exception:
        return 0.0
