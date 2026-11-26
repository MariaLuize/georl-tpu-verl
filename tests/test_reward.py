"""Unit tests for the GeoRL-TPU four-tier geospatial reward engine and sandbox."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.reward_geo import (
    CORRECTNESS_REWARD,
    EXECUTION_REWARD,
    FORMAT_REWARD,
    SYNTAX_API_REWARD,
    compute_score,
    compute_score_detailed,
)
from src.sandbox import build_fixture, run_in_sandbox

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _area_ground_truth(seed: int = 42, epsg: str = "EPSG:31982") -> dict:
    params = {"seed": seed, "n_polygons": 5, "lon0": -49.0, "lat0": -25.0, "size_deg": 0.008, "crs": "EPSG:4326"}
    gdf = build_fixture("polygon_gdf_4326", params)
    expected_ha = float(gdf.to_crs(epsg).geometry.area.sum() / 10_000.0)
    return {
        "fixture": "polygon_gdf_4326",
        "fixture_params": params,
        "task_type": "float_value",
        "expected_value": round(expected_ha, 6),
        "atol": 0.1,
        "required_crs": epsg,
    }


def _wrap(code: str, think: str = "Step-by-step geospatial plan.") -> str:
    return f"<think>\n{think}\n</think>\n\n```python\n{code.strip()}\n```"


# ---------------------------------------------------------------------------
# Tier 1: Format Tests
# ---------------------------------------------------------------------------

def test_exact_solution_scores_one():
    gt = _area_ground_truth()
    sol = _wrap(
        """
def solve(data):
    projected = data.to_crs("EPSG:31982")
    return float(projected.geometry.area.sum() / 10000.0)
"""
    )
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["format_score"] == FORMAT_REWARD
    assert details["syntax_api_score"] == SYNTAX_API_REWARD
    assert details["execution_score"] == EXECUTION_REWARD
    assert details["correctness_score"] == CORRECTNESS_REWARD
    assert details["total_score"] == 1.0
    assert compute_score("geospatial_python", sol, gt) == 1.0


def test_missing_think_loses_format_reward_only():
    gt = _area_ground_truth()
    sol = """```python
def solve(data):
    return float(data.to_crs("EPSG:31982").geometry.area.sum() / 10000.0)
```"""
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["format_score"] == 0.0
    assert details["syntax_api_score"] == SYNTAX_API_REWARD
    assert details["execution_score"] == EXECUTION_REWARD
    assert details["correctness_score"] == CORRECTNESS_REWARD
    assert details["total_score"] == pytest.approx(0.9)


def test_missing_code_block_scores_zero():
    gt = _area_ground_truth()
    sol = "<think>I should reproject to EPSG:31982.</think>\nJust use to_crs!"
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["total_score"] == 0.0


# ---------------------------------------------------------------------------
# Tier 2: Broken Syntax, Hallucinated APIs, and Security Tests
# ---------------------------------------------------------------------------

def test_broken_syntax_gets_format_only():
    gt = _area_ground_truth()
    sol = _wrap("def solve(data)\n    return 1.0")
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["format_score"] == FORMAT_REWARD
    assert details["syntax_api_score"] == 0.0
    assert details["execution_score"] == 0.0
    assert details["correctness_score"] == 0.0
    assert details["total_score"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "bad_code",
    [
        "def solve(data):\n    return float(data.reproject('EPSG:31982').area_hectares.sum())",
        "import geopandas.raster as gr\ndef solve(data):\n    return gr.compute(data)",
        "from shapely.ops import make_valid\ndef solve(data):\n    return make_valid(data)",
        "import pygis\ndef solve(data):\n    return pygis.area(data)",
    ],
)
def test_hallucinated_geospatial_apis_penalized(bad_code: str):
    gt = _area_ground_truth()
    sol = _wrap(bad_code)
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["format_score"] == FORMAT_REWARD
    assert details["syntax_api_score"] == 0.0
    assert details["execution_score"] == 0.0
    assert details["correctness_score"] == 0.0
    assert details["total_score"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "unsafe_code",
    [
        "import os\ndef solve(data):\n    os.system('echo hacked')\n    return 0.0",
        "import subprocess\ndef solve(data):\n    return 0.0",
        "def solve(data):\n    return eval('1 + 1')",
    ],
)
def test_dangerous_imports_and_builtins_blocked(unsafe_code: str):
    gt = _area_ground_truth()
    sol = _wrap(unsafe_code)
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["syntax_api_score"] == 0.0
    assert details["execution_score"] == 0.0
    assert details["sandbox_result"] is None


# ---------------------------------------------------------------------------
# Tier 3: Execution Failure & Timeout Tests
# ---------------------------------------------------------------------------

def test_runtime_exception_gets_format_and_syntax_only():
    gt = _area_ground_truth()
    sol = _wrap("def solve(data):\n    return 1 / 0")
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["format_score"] == FORMAT_REWARD
    assert details["syntax_api_score"] == SYNTAX_API_REWARD
    assert details["execution_score"] == 0.0
    assert details["correctness_score"] == 0.0
    assert details["total_score"] == pytest.approx(0.3)


def test_infinite_loop_hits_sandbox_timeout():
    res = run_in_sandbox(
        code="def solve(data):\n    while True:\n        pass",
        fixture="polygon_gdf_4326",
        timeout=0.75,
    )
    assert res["ok"] is False
    assert res["timed_out"] is True
    assert res["error_type"] == "TimeoutError"


# ---------------------------------------------------------------------------
# Tier 4: CRS Errors, Vector Ops, Raster Math, PostGIS SQL
# ---------------------------------------------------------------------------

def test_wrong_crs_degree_area_fails_correctness():
    """Computing area directly on EPSG:4326 (degrees) executes cleanly but fails correctness."""
    gt = _area_ground_truth(epsg="EPSG:31982")
    sol = _wrap("def solve(data):\n    return float(data.geometry.area.sum() / 10000.0)")
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["format_score"] == FORMAT_REWARD
    assert details["syntax_api_score"] == SYNTAX_API_REWARD
    assert details["execution_score"] == EXECUTION_REWARD
    assert details["correctness_score"] == 0.0
    assert details["total_score"] == pytest.approx(0.6)


def test_wrong_projected_crs_web_mercator_fails_correctness():
    """Using EPSG:3857 instead of EPSG:31982 distorts area and violates required_crs."""
    gt = _area_ground_truth(epsg="EPSG:31982")
    sol = _wrap("def solve(data):\n    return float(data.to_crs('EPSG:3857').geometry.area.sum() / 10000.0)")
    details = compute_score_detailed("geospatial_python", sol, gt)
    assert details["execution_score"] == EXECUTION_REWARD
    assert details["correctness_score"] == 0.0
    assert details["total_score"] == pytest.approx(0.6)


def test_invalid_geometry_repair_vs_unrepaired():
    params = {"seed": 77, "n_invalid": 3, "n_valid": 2, "crs": "EPSG:31982", "size": 200.0}
    gdf = build_fixture("invalid_polygons_gdf", params)
    expected_area = float(gdf.geometry.make_valid().area.sum())
    gt = {
        "fixture": "invalid_polygons_gdf",
        "fixture_params": params,
        "task_type": "gdf_check",
        "required_crs": "EPSG:31982",
        "expected_len": 5,
        "expected_area": round(expected_area, 4),
        "atol": 10.0,
        "require_valid_geometry": True,
    }

    # Unrepaired returns invalid bow-ties -> fails Tier 4
    bad_sol = _wrap("def solve(data):\n    return data.copy()")
    assert compute_score("geospatial_python", bad_sol, gt) == pytest.approx(0.6)

    # Repaired with make_valid() -> full 1.0
    good_sol = _wrap(
        "def solve(data):\n    out = data.copy()\n    out['geometry'] = out.geometry.make_valid()\n    return out"
    )
    assert compute_score("geospatial_python", good_sol, gt) == 1.0


def test_raster_ndvi_nodata_and_zero_div_handling():
    import numpy as np

    params = {"seed": 99, "height": 24, "width": 24, "nodata": -9999.0, "nodata_count": 30, "zero_denom_count": 10}
    b = build_fixture("sentinel_bands_dict", params)
    nir = b["nir"].astype(np.float64)
    red = b["red"].astype(np.float64)
    nd = b["nodata"]
    denom = nir + red
    valid = (nir != nd) & (red != nd) & (denom != 0)
    ndvi = np.full(nir.shape, np.nan, dtype=np.float64)
    ndvi[valid] = (nir[valid] - red[valid]) / denom[valid]

    gt = {
        "fixture": "sentinel_bands_dict",
        "fixture_params": params,
        "task_type": "raster_array",
        "expected_shape": [24, 24],
        "expected_nan_count": int(np.isnan(ndvi).sum()),
        "expected_valid_count": int(np.isfinite(ndvi).sum()),
        "expected_mean": round(float(np.nanmean(ndvi)), 6),
        "atol": 1e-4,
    }

    # Naive formula forgets nodata & zero-denom masking -> fails Tier 4
    naive_sol = _wrap(
        "def solve(data):\n    return (data['nir'] - data['red']) / (data['nir'] + data['red'])"
    )
    assert compute_score("geospatial_python", naive_sol, gt) == pytest.approx(0.6)

    # Proper masking -> full 1.0
    clean_sol = _wrap(
        """
import numpy as np

def solve(data):
    nir = data['nir'].astype(np.float64)
    red = data['red'].astype(np.float64)
    nd = data['nodata']
    denom = nir + red
    valid = (nir != nd) & (red != nd) & (denom != 0)
    out = np.full(nir.shape, np.nan, dtype=np.float64)
    out[valid] = (nir[valid] - red[valid]) / denom[valid]
    return out
"""
    )
    assert compute_score("geospatial_python", clean_sol, gt) == 1.0


def test_postgis_sql_valid_vs_hallucinated_function():
    gt = {
        "fixture": "postgis_schema",
        "fixture_params": {"table": "alerts", "geom_col": "geom", "target_srid": 31982},
        "task_type": "postgis_sql",
        "required_functions": ["ST_Transform", "ST_Area"],
        "required_tokens": ["alerts", "31982"],
    }

    bad_sql = _wrap(
        "def solve(data):\n    return f\"SELECT SUM(ST_Area(ST_Reproject({data['geom_col']}, {data['target_srid']}))) FROM {data['table']};\""
    )
    assert compute_score("geospatial_python", bad_sql, gt) == pytest.approx(0.6)

    good_sql = _wrap(
        "def solve(data):\n    return f\"SELECT SUM(ST_Area(ST_Transform({data['geom_col']}, {data['target_srid']}))) / 10000.0 FROM {data['table']};\""
    )
    assert compute_score("geospatial_python", good_sql, gt) == 1.0


def test_ground_truth_json_string_compatibility():
    gt = _area_ground_truth()
    sol = _wrap("def solve(data):\n    return float(data.to_crs('EPSG:31982').geometry.area.sum() / 10000.0)")
    assert compute_score("geospatial_python", sol, json.dumps(gt)) == 1.0


def test_generated_parquet_datasets_integrity():
    train_path = REPO_ROOT / "data" / "train.parquet"
    val_path = REPO_ROOT / "data" / "val.parquet"
    assert train_path.exists(), "Run `python data/generate_dataset.py` first."
    assert val_path.exists(), "Run `python data/generate_dataset.py` first."

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    assert len(train_df) == 80
    assert len(val_df) == 20

    # Verify required VeRL columns and every val task reference solution
    for df in (train_df, val_df):
        for col in ("data_source", "prompt", "reward_model", "extra_info"):
            assert col in df.columns

    for _, row in val_df.iterrows():
        score = compute_score(
            data_source=row["data_source"],
            solution_str=row["extra_info"]["reference_solution"],
            ground_truth=row["reward_model"]["ground_truth"],
            extra_info=row["extra_info"],
        )
        assert score == 1.0, f"Val task {row['extra_info']['task_id']} scored {score}"
