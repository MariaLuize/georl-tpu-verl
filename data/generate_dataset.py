"""Deterministic verifiable geospatial dataset generator for VeRL GRPO.

Produces 100 verifiable geospatial tasks (80 train / 20 val) across four
categories:
  1. CRS & Metric Computations (reprojection, area, length, metric buffers)
  2. Vector Spatial Ops (difference, intersection, dissolve, make_valid, sjoin)
  3. Raster & Spectral Math (NDVI, NDWI, NBR, SAVI, nodata/zero-div masking, windows)
  4. PostGIS / Spatial SQL Generation (verified via SQL/PostGIS rules)

Every task computes its exact ground truth by executing its deterministic
reference solution against the in-memory fixture in ``src.sandbox``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow running directly as `python data/generate_dataset.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reward_geo import compute_score_detailed  # noqa: E402
from src.sandbox import build_fixture  # noqa: E402

SYSTEM_PROMPT = (
    "You are a geospatial Python engineer. Think step-by-step inside "
    "<think>...</think> tags, then provide a single ```python``` code block "
    "defining `solve(data)`."
)

# Uniform schema keys so PyArrow writes `reward_model.ground_truth` as a clean struct
GROUND_TRUTH_DEFAULTS: dict[str, Any] = {
    "fixture": None,
    "fixture_params_json": None,
    "task_type": None,
    "expected_value": None,
    "atol": 0.1,
    "required_crs": None,
    "expected_len": None,
    "expected_area": None,
    "expected_length": None,
    "expected_columns": None,
    "expected_column_sums_json": None,
    "expected_geom_type": None,
    "expected_shape": None,
    "expected_nan_count": None,
    "expected_valid_count": None,
    "expected_mean": None,
    "expected_min": None,
    "expected_max": None,
    "expected_sum": None,
    "expected_dict_json": None,
    "required_functions": None,
    "required_tokens": None,
    "forbidden_tokens": None,
    "require_valid_geometry": None,
    "disallow_empty": None,
    "disallow_nan": None,
}


def _pack_ground_truth(spec: dict[str, Any]) -> dict[str, Any]:
    packed = dict(GROUND_TRUTH_DEFAULTS)
    for k, v in spec.items():
        if k == "fixture_params":
            packed["fixture_params_json"] = json.dumps(v, sort_keys=True)
        elif k == "expected_dict":
            packed["expected_dict_json"] = json.dumps(v, sort_keys=True)
        elif k == "expected_column_sums":
            packed["expected_column_sums_json"] = json.dumps(v, sort_keys=True)
        elif k in packed:
            packed[k] = v
        else:
            raise KeyError(f"Unknown ground_truth field: {k!r}")
    return packed


def _wrap_reference_solution(reasoning: str, code: str) -> str:
    return f"<think>\n{reasoning.strip()}\n</think>\n\n```python\n{code.strip()}\n```"


def _make_row(
    task_id: str,
    category: str,
    user_prompt: str,
    ground_truth_spec: dict[str, Any],
    reference_solution: str,
) -> dict[str, Any]:
    return {
        "data_source": "geospatial_python",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "ability": "geospatial_coding",
        "reward_model": {
            "style": "rule",
            "ground_truth": _pack_ground_truth(ground_truth_spec),
        },
        "extra_info": {
            "task_id": task_id,
            "category": category,
            "reference_solution": reference_solution,
        },
    }


# ---------------------------------------------------------------------------
# Category 1: CRS & Metric Computations (30 tasks)
# ---------------------------------------------------------------------------

def _generate_crs_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1A. Polygon total area in hectares across different Brazilian / UTM regions (10 tasks)
    area_regions = [
        ("EPSG:31982", "SIRGAS 2000 / UTM zone 22S", -49.0, -25.0, 101, 5),
        ("EPSG:31983", "SIRGAS 2000 / UTM zone 23S", -45.0, -22.5, 102, 6),
        ("EPSG:31981", "SIRGAS 2000 / UTM zone 21S", -56.0, -15.5, 103, 4),
        ("EPSG:32722", "WGS 84 / UTM zone 22S", -50.2, -26.0, 104, 7),
        ("EPSG:32723", "WGS 84 / UTM zone 23S", -44.2, -20.0, 105, 5),
        ("EPSG:5880", "SIRGAS 2000 / Brazil Polyconic", -52.0, -12.0, 106, 6),
        ("EPSG:32618", "WGS 84 / UTM zone 18N", -75.0, 4.5, 107, 5),
        ("EPSG:32610", "WGS 84 / UTM zone 10N", -122.2, 37.8, 108, 4),
        ("EPSG:31984", "SIRGAS 2000 / UTM zone 24S", -39.0, -12.8, 109, 6),
        ("EPSG:31980", "SIRGAS 2000 / UTM zone 20S", -62.0, -10.2, 110, 5),
    ]
    for idx, (epsg, crs_name, lon0, lat0, seed, n_poly) in enumerate(area_regions, start=1):
        params = {"seed": seed, "n_polygons": n_poly, "lon0": lon0, "lat0": lat0, "size_deg": 0.008, "crs": "EPSG:4326"}
        gdf = build_fixture("polygon_gdf_4326", params)
        expected_ha = float(gdf.to_crs(epsg).geometry.area.sum() / 10_000.0)
        prompt = (
            f"Given a GeoDataFrame `data` in EPSG:4326 with polygon geometries, "
            f"reproject it to {epsg} ({crs_name}) and return the total area in hectares as a float."
        )
        code = (
            f"def solve(data):\n"
            f"    projected = data.to_crs('{epsg}')\n"
            f"    return float(projected.geometry.area.sum() / 10000.0)"
        )
        ref = _wrap_reference_solution(
            f"Reproject from EPSG:4326 to metric CRS {epsg}, sum polygon areas in square meters, and divide by 10,000 for hectares.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"crs_area_ha_{idx:02d}",
                category="crs_metric",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "polygon_gdf_4326",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(expected_ha, 6),
                    "atol": max(0.05, abs(expected_ha) * 1e-4),
                    "required_crs": epsg,
                },
                reference_solution=ref,
            )
        )

    # 1B. Filter by land_use + reproject + area in km^2 (5 tasks)
    filter_specs = [
        ("EPSG:31982", -49.0, -25.0, 121, 8, "forest"),
        ("EPSG:31983", -45.0, -22.5, 122, 9, "pasture"),
        ("EPSG:32722", -50.0, -25.5, 123, 8, "cropland"),
        ("EPSG:5880", -53.0, -14.0, 124, 10, "forest"),
        ("EPSG:31981", -56.0, -16.0, 125, 9, "wetland"),
    ]
    for idx, (epsg, lon0, lat0, seed, n_poly, land_use) in enumerate(filter_specs, start=1):
        params = {"seed": seed, "n_polygons": n_poly, "lon0": lon0, "lat0": lat0, "size_deg": 0.01, "crs": "EPSG:4326"}
        gdf = build_fixture("polygon_gdf_4326", params)
        # Ensure at least one row matches land_use by selecting an existing class if needed
        if (gdf["land_use"] == land_use).sum() == 0:
            land_use = str(gdf["land_use"].iloc[0])
        expected_km2 = float(gdf[gdf["land_use"] == land_use].to_crs(epsg).geometry.area.sum() / 1_000_000.0)
        prompt = (
            f"Given a GeoDataFrame `data` in EPSG:4326 with a `land_use` column and polygon geometries, "
            f"filter rows where `land_use == '{land_use}'`, reproject to {epsg}, and return the total area "
            f"in square kilometers (km²) as a float."
        )
        code = (
            f"def solve(data):\n"
            f"    subset = data[data['land_use'] == '{land_use}'].to_crs('{epsg}')\n"
            f"    return float(subset.geometry.area.sum() / 1e6)"
        )
        ref = _wrap_reference_solution(
            f"Filter polygons for land_use='{land_use}', project to {epsg}, and divide square-meter area by 1e6.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"crs_filter_km2_{idx:02d}",
                category="crs_metric",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "polygon_gdf_4326",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(expected_km2, 6),
                    "atol": max(0.01, abs(expected_km2) * 1e-4),
                    "required_crs": epsg,
                },
                reference_solution=ref,
            )
        )

    # 1C. Point metric buffer -> dissolved union area in hectares (6 tasks)
    buffer_specs = [
        ("EPSG:31982", -49.0, -25.0, 131, 8, 500),
        ("EPSG:31983", -45.0, -23.0, 132, 10, 750),
        ("EPSG:32722", -51.0, -27.0, 133, 6, 1000),
        ("EPSG:31981", -55.5, -15.5, 134, 9, 400),
        ("EPSG:32618", -74.8, 4.6, 135, 7, 600),
        ("EPSG:32610", -122.1, 37.7, 136, 8, 300),
    ]
    for idx, (epsg, lon0, lat0, seed, n_pts, radius_m) in enumerate(buffer_specs, start=1):
        params = {"seed": seed, "n_points": n_pts, "lon0": lon0, "lat0": lat0, "spread_deg": 0.03, "crs": "EPSG:4326"}
        gdf = build_fixture("points_gdf_4326", params)
        proj = gdf.to_crs(epsg)
        buffered = proj.geometry.buffer(radius_m)
        union_geom = buffered.union_all() if hasattr(buffered, "union_all") else buffered.unary_union
        expected_ha = float(union_geom.area / 10_000.0)
        prompt = (
            f"Given a GeoDataFrame `data` of point geometries in EPSG:4326, reproject it to {epsg}, "
            f"create a {radius_m}-meter buffer around each point, dissolve/union all buffers so overlapping "
            f"areas are not double-counted, and return the total buffered area in hectares as a float."
        )
        code = (
            f"def solve(data):\n"
            f"    proj = data.to_crs('{epsg}')\n"
            f"    buf = proj.geometry.buffer({radius_m})\n"
            f"    merged = buf.union_all() if hasattr(buf, 'union_all') else buf.unary_union\n"
            f"    return float(merged.area / 10000.0)"
        )
        ref = _wrap_reference_solution(
            f"Reproject points to {epsg}, buffer by {radius_m} meters, union overlapping buffers, and convert m² to hectares.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"crs_point_buffer_ha_{idx:02d}",
                category="crs_metric",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "points_gdf_4326",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(expected_ha, 6),
                    "atol": max(0.5, abs(expected_ha) * 0.01),
                    "required_crs": epsg,
                },
                reference_solution=ref,
            )
        )

    # 1D. LineString total length in kilometers after reprojection (5 tasks)
    line_specs = [
        ("EPSG:31982", -49.0, -25.0, 141, 4),
        ("EPSG:31983", -45.0, -22.5, 142, 5),
        ("EPSG:32722", -50.5, -26.5, 143, 6),
        ("EPSG:32618", -75.0, 5.0, 144, 4),
        ("EPSG:5880", -51.5, -13.5, 145, 5),
    ]
    for idx, (epsg, lon0, lat0, seed, n_lines) in enumerate(line_specs, start=1):
        params = {"seed": seed, "n_lines": n_lines, "lon0": lon0, "lat0": lat0, "length_deg": 0.025, "crs": "EPSG:4326"}
        gdf = build_fixture("lines_gdf_4326", params)
        expected_km = float(gdf.to_crs(epsg).geometry.length.sum() / 1000.0)
        prompt = (
            f"Given a GeoDataFrame `data` of LineString geometries in EPSG:4326, reproject it to {epsg} "
            f"and return the total line length in kilometers as a float."
        )
        code = (
            f"def solve(data):\n"
            f"    proj = data.to_crs('{epsg}')\n"
            f"    return float(proj.geometry.length.sum() / 1000.0)"
        )
        ref = _wrap_reference_solution(
            f"Reproject LineStrings from EPSG:4326 to metric CRS {epsg}, sum lengths in meters, and divide by 1000.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"crs_line_length_km_{idx:02d}",
                category="crs_metric",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "lines_gdf_4326",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(expected_km, 6),
                    "atol": max(0.01, abs(expected_km) * 1e-4),
                    "required_crs": epsg,
                },
                reference_solution=ref,
            )
        )

    # 1E. Reproject polygons and add `area_m2` column, returning GeoDataFrame (4 tasks)
    gdf_reproj_specs = [
        ("EPSG:31982", -49.0, -25.0, 151, 5),
        ("EPSG:31983", -45.2, -23.1, 152, 6),
        ("EPSG:32722", -50.1, -25.8, 153, 4),
        ("EPSG:32618", -74.5, 4.8, 154, 5),
    ]
    for idx, (epsg, lon0, lat0, seed, n_poly) in enumerate(gdf_reproj_specs, start=1):
        params = {"seed": seed, "n_polygons": n_poly, "lon0": lon0, "lat0": lat0, "size_deg": 0.008, "crs": "EPSG:4326"}
        gdf = build_fixture("polygon_gdf_4326", params)
        proj = gdf.to_crs(epsg).copy()
        proj["area_m2"] = proj.geometry.area
        expected_area = float(proj.geometry.area.sum())
        prompt = (
            f"Given a GeoDataFrame `data` in EPSG:4326, reproject it to {epsg}, add a numeric column "
            f"`area_m2` containing each polygon's area in square meters, and return the resulting GeoDataFrame."
        )
        code = (
            f"def solve(data):\n"
            f"    out = data.to_crs('{epsg}').copy()\n"
            f"    out['area_m2'] = out.geometry.area\n"
            f"    return out"
        )
        ref = _wrap_reference_solution(
            f"Project to {epsg}, compute per-row geometry area in m² into `area_m2`, and return the GeoDataFrame.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"crs_gdf_area_col_{idx:02d}",
                category="crs_metric",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "polygon_gdf_4326",
                    "fixture_params": params,
                    "task_type": "gdf_check",
                    "required_crs": epsg,
                    "expected_len": n_poly,
                    "expected_area": round(expected_area, 4),
                    "expected_columns": ["id", "land_use", "area_m2", "geometry"],
                    "expected_column_sums": {"area_m2": round(expected_area, 4)},
                    "atol": max(50.0, abs(expected_area) * 1e-4),
                    "require_valid_geometry": True,
                    "disallow_empty": True,
                    "disallow_nan": True,
                },
                reference_solution=ref,
            )
        )

    return tasks


# ---------------------------------------------------------------------------
# Category 2: Vector Spatial Operations (30 tasks)
# ---------------------------------------------------------------------------

def _generate_vector_ops_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 2A. Deforestation alerts minus historical mask -> net new area in hectares (6 tasks)
    for idx in range(1, 7):
        params = {
            "seed": 200 + idx,
            "n_alerts": 4 + (idx % 3),
            "crs": "EPSG:31982",
            "cell_size": 350.0 + idx * 40.0,
        }
        d = build_fixture("alerts_and_mask_gdf", params)
        alerts, mask = d["alerts"], d["mask"]
        mask_union = mask.geometry.union_all() if hasattr(mask.geometry, "union_all") else mask.geometry.unary_union
        alerts_union = alerts.geometry.union_all() if hasattr(alerts.geometry, "union_all") else alerts.geometry.unary_union
        net_geom = alerts_union.difference(mask_union)
        expected_ha = float(net_geom.area / 10_000.0)
        prompt = (
            "Given a dict `data` with keys `'alerts'` and `'mask'` (both GeoDataFrames in EPSG:31982), "
            "compute the spatial difference removing the historical mask from the union of all alerts, "
            "and return the remaining net new alert area in hectares as a float."
        )
        code = (
            "def solve(data):\n"
            "    alerts = data['alerts']\n"
            "    mask = data['mask']\n"
            "    a_u = alerts.geometry.union_all() if hasattr(alerts.geometry, 'union_all') else alerts.geometry.unary_union\n"
            "    m_u = mask.geometry.union_all() if hasattr(mask.geometry, 'union_all') else mask.geometry.unary_union\n"
            "    return float(a_u.difference(m_u).area / 10000.0)"
        )
        ref = _wrap_reference_solution(
            "Union alerts and historical mask separately to avoid overlap double-counting, take difference, convert m² to hectares.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"vec_diff_alerts_ha_{idx:02d}",
                category="vector_ops",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "alerts_and_mask_gdf",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(expected_ha, 6),
                    "atol": max(0.05, abs(expected_ha) * 1e-4),
                },
                reference_solution=ref,
            )
        )

    # 2B. Spatial intersection area between alerts and mask in hectares (5 tasks)
    for idx in range(1, 6):
        params = {
            "seed": 210 + idx,
            "n_alerts": 5,
            "crs": "EPSG:31982",
            "cell_size": 300.0 + idx * 50.0,
        }
        d = build_fixture("alerts_and_mask_gdf", params)
        alerts, mask = d["alerts"], d["mask"]
        a_u = alerts.geometry.union_all() if hasattr(alerts.geometry, "union_all") else alerts.geometry.unary_union
        m_u = mask.geometry.union_all() if hasattr(mask.geometry, "union_all") else mask.geometry.unary_union
        expected_ha = float(a_u.intersection(m_u).area / 10_000.0)
        prompt = (
            "Given a dict `data` with keys `'alerts'` and `'mask'` (both GeoDataFrames in EPSG:31982), "
            "compute the spatial intersection between the union of alerts and the union of mask polygons, "
            "and return the overlapping area in hectares as a float."
        )
        code = (
            "def solve(data):\n"
            "    alerts = data['alerts']\n"
            "    mask = data['mask']\n"
            "    a_u = alerts.geometry.union_all() if hasattr(alerts.geometry, 'union_all') else alerts.geometry.unary_union\n"
            "    m_u = mask.geometry.union_all() if hasattr(mask.geometry, 'union_all') else mask.geometry.unary_union\n"
            "    return float(a_u.intersection(m_u).area / 10000.0)"
        )
        ref = _wrap_reference_solution(
            "Union both layers, compute geometric intersection, and divide area in m² by 10,000.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"vec_intersect_ha_{idx:02d}",
                category="vector_ops",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "alerts_and_mask_gdf",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(expected_ha, 6),
                    "atol": max(0.05, abs(expected_ha) * 1e-4),
                },
                reference_solution=ref,
            )
        )

    # 2C. Fix invalid bow-tie geometries and return repaired GeoDataFrame (6 tasks)
    for idx in range(1, 7):
        params = {
            "seed": 220 + idx,
            "n_invalid": 2 + (idx % 3),
            "n_valid": 2 + (idx % 2),
            "crs": "EPSG:31982",
            "size": 200.0 + idx * 30.0,
        }
        gdf = build_fixture("invalid_polygons_gdf", params)
        repaired = gdf.copy()
        repaired["geometry"] = repaired.geometry.make_valid()
        expected_area = float(repaired.geometry.area.sum())
        prompt = (
            "Given a GeoDataFrame `data` in EPSG:31982 containing some self-intersecting (invalid) "
            "polygon geometries, repair all invalid geometries using `make_valid()` or `buffer(0)` "
            "while preserving the CRS and row count, and return the repaired GeoDataFrame."
        )
        code = (
            "def solve(data):\n"
            "    out = data.copy()\n"
            "    out['geometry'] = out.geometry.make_valid()\n"
            "    return out"
        )
        ref = _wrap_reference_solution(
            "Copy the GeoDataFrame and apply `.geometry.make_valid()` so all bow-tie geometries become valid.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"vec_fix_invalid_gdf_{idx:02d}",
                category="vector_ops",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "invalid_polygons_gdf",
                    "fixture_params": params,
                    "task_type": "gdf_check",
                    "required_crs": "EPSG:31982",
                    "expected_len": len(repaired),
                    "expected_area": round(expected_area, 4),
                    "atol": max(10.0, abs(expected_area) * 1e-4),
                    "require_valid_geometry": True,
                    "disallow_empty": True,
                    "disallow_nan": True,
                },
                reference_solution=ref,
            )
        )

    # 2D. Fix invalid geometries and return repaired total area in hectares (3 tasks)
    for idx in range(1, 4):
        params = {
            "seed": 230 + idx,
            "n_invalid": 3,
            "n_valid": 2,
            "crs": "EPSG:31982",
            "size": 240.0 + idx * 40.0,
        }
        gdf = build_fixture("invalid_polygons_gdf", params)
        repaired = gdf.geometry.make_valid()
        expected_ha = float(repaired.area.sum() / 10_000.0)
        prompt = (
            "Given a GeoDataFrame `data` in EPSG:31982 with invalid self-intersecting polygons, "
            "fix all invalid geometries and return the total valid area in hectares as a float."
        )
        code = (
            "def solve(data):\n"
            "    fixed = data.geometry.make_valid()\n"
            "    return float(fixed.area.sum() / 10000.0)"
        )
        ref = _wrap_reference_solution(
            "Repair self-intersecting polygons with `make_valid()`, sum areas in m², and divide by 10,000.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"vec_fix_invalid_area_ha_{idx:02d}",
                category="vector_ops",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "invalid_polygons_gdf",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(expected_ha, 6),
                    "atol": max(0.05, abs(expected_ha) * 1e-4),
                },
                reference_solution=ref,
            )
        )

    # 2E. Dissolve overlapping parcels by `region` summing `value` (5 tasks)
    for idx in range(1, 6):
        params = {
            "seed": 240 + idx,
            "n_parcels": 6 + (idx % 3) * 2,
            "crs": "EPSG:31982",
            "size": 280.0 + idx * 25.0,
        }
        gdf = build_fixture("overlapping_parcels_gdf", params)
        dissolved = gdf.dissolve(by="region", aggfunc={"value": "sum"}).reset_index()
        expected_area = float(dissolved.geometry.area.sum())
        expected_val_sum = float(dissolved["value"].sum())
        prompt = (
            "Given a GeoDataFrame `data` in EPSG:31982 with overlapping parcels, a `region` column, "
            "and a numeric `value` column, dissolve the polygons by `region` summing `value`, reset the index, "
            "and return the dissolved GeoDataFrame."
        )
        code = (
            "def solve(data):\n"
            "    return data.dissolve(by='region', aggfunc={'value': 'sum'}).reset_index()"
        )
        ref = _wrap_reference_solution(
            "Use `GeoDataFrame.dissolve(by='region', aggfunc={'value': 'sum'}).reset_index()` to merge overlapping parcels per region.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"vec_dissolve_region_{idx:02d}",
                category="vector_ops",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "overlapping_parcels_gdf",
                    "fixture_params": params,
                    "task_type": "gdf_check",
                    "required_crs": "EPSG:31982",
                    "expected_len": len(dissolved),
                    "expected_area": round(expected_area, 4),
                    "expected_columns": ["region", "value", "geometry"],
                    "expected_column_sums": {"value": round(expected_val_sum, 4)},
                    "atol": max(10.0, abs(expected_area) * 1e-4),
                    "require_valid_geometry": True,
                    "disallow_empty": True,
                    "disallow_nan": True,
                },
                reference_solution=ref,
            )
        )

    # 2F. Spatial join (`sjoin`) points within polygons -> count & weighted sum (5 tasks)
    for idx in range(1, 6):
        params = {
            "seed": 250 + idx,
            "n_points": 16 + idx * 3,
            "crs": "EPSG:31982",
            "size": 500.0,
        }
        d = build_fixture("points_and_polygons_gdf", params)
        joined = d["points"].sjoin(d["polygons"], how="inner", predicate="within")
        expected_count = int(len(joined))
        expected_weight = float(joined["weight"].sum())
        prompt = (
            "Given a dict `data` with keys `'points'` (having a `weight` column) and `'polygons'` "
            "(both GeoDataFrames in EPSG:31982), perform an inner spatial join to find all points strictly "
            "within polygons (`predicate='within'`) and return a dict with keys `'count'` (int) and "
            "`'total_weight'` (float)."
        )
        code = (
            "import geopandas as gpd\n\n"
            "def solve(data):\n"
            "    joined = gpd.sjoin(data['points'], data['polygons'], how='inner', predicate='within')\n"
            "    return {'count': int(len(joined)), 'total_weight': float(joined['weight'].sum())}"
        )
        ref = _wrap_reference_solution(
            "Run `gpd.sjoin(points, polygons, how='inner', predicate='within')` and return count and sum of `weight`.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"vec_sjoin_points_{idx:02d}",
                category="vector_ops",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "points_and_polygons_gdf",
                    "fixture_params": params,
                    "task_type": "dict_values",
                    "expected_dict": {
                        "count": expected_count,
                        "total_weight": round(expected_weight, 4),
                    },
                    "atol": 1e-2,
                },
                reference_solution=ref,
            )
        )

    return tasks


# ---------------------------------------------------------------------------
# Category 3: Raster & Spectral Math (30 tasks)
# ---------------------------------------------------------------------------

def _generate_raster_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 3A. NDVI array with nodata & zero-denom masking from sentinel_bands_dict (8 tasks)
    for idx in range(1, 9):
        params = {
            "seed": 300 + idx,
            "height": 24 + (idx % 3) * 8,
            "width": 24 + (idx % 2) * 8,
            "nodata": -9999.0,
            "nodata_count": 30 + idx * 5,
            "zero_denom_count": 8 + idx,
        }
        b = build_fixture("sentinel_bands_dict", params)
        nir = b["nir"].astype(np.float64)
        red = b["red"].astype(np.float64)
        nd = b["nodata"]
        denom = nir + red
        valid = (nir != nd) & (red != nd) & (denom != 0)
        ndvi = np.full(nir.shape, np.nan, dtype=np.float64)
        ndvi[valid] = (nir[valid] - red[valid]) / denom[valid]

        prompt = (
            "Given a dict `data` with 2D numpy arrays `'nir'`, `'red'`, and float scalar `'nodata'`, "
            "compute the NDVI array `(nir - red) / (nir + red)` as a float64 2D numpy array. "
            "Mask any pixel where `nir == nodata`, `red == nodata`, or `(nir + red) == 0` to `np.nan` "
            "(no Inf values). Return the 2D NDVI numpy array."
        )
        code = (
            "import numpy as np\n\n"
            "def solve(data):\n"
            "    nir = data['nir'].astype(np.float64)\n"
            "    red = data['red'].astype(np.float64)\n"
            "    nodata = data['nodata']\n"
            "    denom = nir + red\n"
            "    valid = (nir != nodata) & (red != nodata) & (denom != 0)\n"
            "    out = np.full(nir.shape, np.nan, dtype=np.float64)\n"
            "    out[valid] = (nir[valid] - red[valid]) / denom[valid]\n"
            "    return out"
        )
        ref = _wrap_reference_solution(
            "Build a boolean mask excluding nodata and zero-denominator pixels, initialize output with np.nan, and compute NDVI only on valid pixels.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"ras_ndvi_array_{idx:02d}",
                category="raster_spectral",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "sentinel_bands_dict",
                    "fixture_params": params,
                    "task_type": "raster_array",
                    "expected_shape": list(ndvi.shape),
                    "expected_nan_count": int(np.isnan(ndvi).sum()),
                    "expected_valid_count": int(np.isfinite(ndvi).sum()),
                    "expected_mean": round(float(np.nanmean(ndvi)), 6),
                    "expected_min": round(float(np.nanmin(ndvi)), 6),
                    "expected_max": round(float(np.nanmax(ndvi)), 6),
                    "atol": 1e-4,
                },
                reference_solution=ref,
            )
        )

    # 3B. NDWI mean scalar with nodata & zero-denom masking (6 tasks)
    for idx in range(1, 7):
        params = {
            "seed": 310 + idx,
            "height": 32,
            "width": 32,
            "nodata": -9999.0,
            "nodata_count": 40 + idx * 4,
            "zero_denom_count": 10 + idx,
        }
        b = build_fixture("sentinel_bands_dict", params)
        green = b["green"].astype(np.float64)
        nir = b["nir"].astype(np.float64)
        nd = b["nodata"]
        denom = green + nir
        valid = (green != nd) & (nir != nd) & (denom != 0)
        ndwi_mean = float(((green[valid] - nir[valid]) / denom[valid]).mean())

        prompt = (
            "Given a dict `data` with 2D numpy arrays `'green'`, `'nir'`, and float scalar `'nodata'`, "
            "compute NDWI = `(green - nir) / (green + nir)` over valid pixels only (excluding `nodata` "
            "pixels and pixels where `green + nir == 0`) and return the mean valid NDWI as a float."
        )
        code = (
            "import numpy as np\n\n"
            "def solve(data):\n"
            "    green = data['green'].astype(np.float64)\n"
            "    nir = data['nir'].astype(np.float64)\n"
            "    nodata = data['nodata']\n"
            "    denom = green + nir\n"
            "    valid = (green != nodata) & (nir != nodata) & (denom != 0)\n"
            "    ndwi = (green[valid] - nir[valid]) / denom[valid]\n"
            "    return float(np.mean(ndwi))"
        )
        ref = _wrap_reference_solution(
            "Filter out nodata and zero-denominator pixels, compute McFeeters NDWI `(green - nir) / (green + nir)`, and return the mean.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=f"ras_ndwi_mean_{idx:02d}",
                category="raster_spectral",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "sentinel_bands_dict",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(ndwi_mean, 6),
                    "atol": 1e-4,
                },
                reference_solution=ref,
            )
        )

    # 3C. NBR (Normalized Burn Ratio) + thresholded vegetation fraction (6 tasks)
    for idx in range(1, 7):
        params = {
            "seed": 320 + idx,
            "height": 32,
            "width": 32,
            "nodata": -9999.0,
            "nodata_count": 35,
            "zero_denom_count": 12,
        }
        b = build_fixture("sentinel_bands_dict", params)
        if idx <= 3:
            # NBR mean
            nir = b["nir"].astype(np.float64)
            swir = b["swir"].astype(np.float64)
            nd = b["nodata"]
            denom = nir + swir
            valid = (nir != nd) & (swir != nd) & (denom != 0)
            expected_val = float(((nir[valid] - swir[valid]) / denom[valid]).mean())
            prompt = (
                "Given a dict `data` with 2D numpy arrays `'nir'`, `'swir'`, and float scalar `'nodata'`, "
                "compute the Normalized Burn Ratio `NBR = (nir - swir) / (nir + swir)` over valid pixels "
                "(excluding `nodata` and zero denominator) and return the mean valid NBR as a float."
            )
            code = (
                "import numpy as np\n\n"
                "def solve(data):\n"
                "    nir = data['nir'].astype(np.float64)\n"
                "    swir = data['swir'].astype(np.float64)\n"
                "    nodata = data['nodata']\n"
                "    denom = nir + swir\n"
                "    valid = (nir != nodata) & (swir != nodata) & (denom != 0)\n"
                "    return float(np.mean((nir[valid] - swir[valid]) / denom[valid]))"
            )
            ref = _wrap_reference_solution(
                "Mask nodata and zero-denominator pixels, compute `(nir - swir) / (nir + swir)`, and return the mean.",
                code,
            )
            tid = f"ras_nbr_mean_{idx:02d}"
        else:
            # Vegetation fraction where NDVI > threshold
            thresh = round(0.2 + 0.1 * (idx - 3), 2)
            nir = b["nir"].astype(np.float64)
            red = b["red"].astype(np.float64)
            nd = b["nodata"]
            denom = nir + red
            valid = (nir != nd) & (red != nd) & (denom != 0)
            ndvi_valid = (nir[valid] - red[valid]) / denom[valid]
            expected_val = float((ndvi_valid > thresh).mean())
            prompt = (
                f"Given a dict `data` with 2D numpy arrays `'nir'`, `'red'`, and float scalar `'nodata'`, "
                f"compute NDVI = `(nir - red) / (nir + red)` over valid pixels only (excluding `nodata` "
                f"and `nir + red == 0`) and return the fraction of valid pixels with `NDVI > {thresh}` as a float."
            )
            code = (
                "import numpy as np\n\n"
                "def solve(data):\n"
                "    nir = data['nir'].astype(np.float64)\n"
                "    red = data['red'].astype(np.float64)\n"
                "    nodata = data['nodata']\n"
                "    denom = nir + red\n"
                "    valid = (nir != nodata) & (red != nodata) & (denom != 0)\n"
                "    ndvi = (nir[valid] - red[valid]) / denom[valid]\n"
                f"    return float(np.mean(ndvi > {thresh}))"
            )
            ref = _wrap_reference_solution(
                f"Compute NDVI on valid non-nodata, non-zero-denominator pixels and compute the fraction exceeding {thresh}.",
                code,
            )
            tid = f"ras_ndvi_veg_frac_{idx - 3:02d}"

        tasks.append(
            _make_row(
                task_id=tid,
                category="raster_spectral",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "sentinel_bands_dict",
                    "fixture_params": params,
                    "task_type": "float_value",
                    "expected_value": round(expected_val, 6),
                    "atol": 1e-4,
                },
                reference_solution=ref,
            )
        )

    # 3D. Live rasterio DatasetReader: windowed read + NDVI / valid area (10 tasks)
    for idx in range(1, 11):
        params = {
            "seed": 330 + idx,
            "height": 32,
            "width": 32,
            "crs": "EPSG:31982",
            "pixel_size": 10.0 if idx % 2 == 1 else 20.0,
            "nodata": -9999.0,
            "nodata_count": 40,
            "zero_denom_count": 10,
        }
        memfile = build_fixture("rasterio_dataset", params)
        if idx <= 5:
            # Windowed NDVI array from rasterio DatasetReader (bands 3=Red, 4=NIR)
            col_off = 4 * (idx % 3)
            row_off = 4 * (idx % 2)
            win_w, win_h = 16, 16
            from rasterio.windows import Window

            with memfile as mf:
                with mf.open() as src:
                    w = Window(col_off, row_off, win_w, win_h)
                    red = src.read(3, window=w).astype(np.float64)
                    nir = src.read(4, window=w).astype(np.float64)
                    nd = src.nodata
            denom = nir + red
            valid = (nir != nd) & (red != nd) & (denom != 0)
            ndvi = np.full(red.shape, np.nan, dtype=np.float64)
            ndvi[valid] = (nir[valid] - red[valid]) / denom[valid]

            prompt = (
                f"Given an open `rasterio` 4-band dataset `data` (1=Blue, 2=Green, 3=Red, 4=NIR) with "
                f"`data.nodata`, read only the window `Window(col_off={col_off}, row_off={row_off}, "
                f"width={win_w}, height={win_h})` for bands 3 (Red) and 4 (NIR), compute NDVI "
                f"`(nir - red) / (nir + red)` masking nodata and zero-denominator pixels to `np.nan`, "
                f"and return the resulting 2D float64 numpy array."
            )
            code = (
                "import numpy as np\n"
                "from rasterio.windows import Window\n\n"
                "def solve(data):\n"
                f"    w = Window({col_off}, {row_off}, {win_w}, {win_h})\n"
                "    red = data.read(3, window=w).astype(np.float64)\n"
                "    nir = data.read(4, window=w).astype(np.float64)\n"
                "    nd = data.nodata\n"
                "    denom = nir + red\n"
                "    valid = (nir != nd) & (red != nd) & (denom != 0)\n"
                "    out = np.full(red.shape, np.nan, dtype=np.float64)\n"
                "    out[valid] = (nir[valid] - red[valid]) / denom[valid]\n"
                "    return out"
            )
            ref = _wrap_reference_solution(
                f"Use `rasterio.windows.Window({col_off}, {row_off}, {win_w}, {win_h})` to read bands 3 and 4, mask nodata and zero sums, and return the 16x16 NDVI array.",
                code,
            )
            tasks.append(
                _make_row(
                    task_id=f"ras_rio_window_ndvi_{idx:02d}",
                    category="raster_spectral",
                    user_prompt=prompt,
                    ground_truth_spec={
                        "fixture": "rasterio_dataset",
                        "fixture_params": params,
                        "task_type": "raster_array",
                        "expected_shape": [win_h, win_w],
                        "expected_nan_count": int(np.isnan(ndvi).sum()),
                        "expected_valid_count": int(np.isfinite(ndvi).sum()),
                        "expected_mean": round(float(np.nanmean(ndvi)), 6),
                        "expected_min": round(float(np.nanmin(ndvi)), 6),
                        "expected_max": round(float(np.nanmax(ndvi)), 6),
                        "atol": 1e-4,
                    },
                    reference_solution=ref,
                )
            )
        else:
            # Total valid area in hectares using rasterio `src.res` and `src.nodata`
            with memfile as mf:
                with mf.open() as src:
                    b4 = src.read(4)
                    valid_pixels = int(np.sum(b4 != src.nodata))
                    rx, ry = src.res
                    expected_ha = float(valid_pixels * abs(rx * ry) / 10_000.0)

            prompt = (
                "Given an open `rasterio` 4-band dataset `data` in a projected metric CRS (meters), "
                "read band 4 (NIR), count pixels not equal to `data.nodata`, multiply by pixel area "
                "derived from `data.res`, and return the total valid area in hectares as a float."
            )
            code = (
                "import numpy as np\n\n"
                "def solve(data):\n"
                "    band = data.read(4)\n"
                "    valid_count = int(np.sum(band != data.nodata))\n"
                "    rx, ry = data.res\n"
                "    return float(valid_count * abs(rx * ry) / 10000.0)"
            )
            ref = _wrap_reference_solution(
                "Read band 4 from the rasterio dataset, count pixels != data.nodata, multiply by pixel area (rx * ry), and divide by 10,000 for hectares.",
                code,
            )
            tasks.append(
                _make_row(
                    task_id=f"ras_rio_valid_area_ha_{idx - 5:02d}",
                    category="raster_spectral",
                    user_prompt=prompt,
                    ground_truth_spec={
                        "fixture": "rasterio_dataset",
                        "fixture_params": params,
                        "task_type": "float_value",
                        "expected_value": round(expected_ha, 6),
                        "atol": 1e-4,
                    },
                    reference_solution=ref,
                )
            )

    return tasks


# ---------------------------------------------------------------------------
# Category 4: PostGIS / Spatial SQL Generation (10 tasks)
# ---------------------------------------------------------------------------

def _generate_postgis_tasks() -> list[dict[str, Any]]:
    specs = [
        (
            "sql_area_ha_31982",
            {"table": "deforestation_alerts", "geom_col": "geom", "target_srid": 31982},
            "Given a dict `data` with keys `'table'`, `'geom_col'`, and `'target_srid'`, return a PostGIS SQL query string that reprojects each polygon to `target_srid` using `ST_Transform` and computes total area in hectares (`ST_Area(...) / 10000.0`).",
            ["ST_Transform", "ST_Area"],
            ["deforestation_alerts", "31982", "10000"],
            "def solve(data):\n    return f\"SELECT SUM(ST_Area(ST_Transform({data['geom_col']}, {data['target_srid']}))) / 10000.0 AS total_ha FROM {data['table']};\"",
        ),
        (
            "sql_spatial_difference",
            {"alerts_table": "new_alerts", "mask_table": "historical_mask", "geom_col": "geom"},
            "Given a dict `data` with keys `'alerts_table'`, `'mask_table'`, and `'geom_col'`, return a PostGIS SQL query string that computes the spatial difference (`ST_Difference`) of alerts minus the unioned historical mask (`ST_Union`) for intersecting features (`ST_Intersects`).",
            ["ST_Difference", "ST_Union", "ST_Intersects"],
            ["new_alerts", "historical_mask"],
            "def solve(data):\n    g = data['geom_col']\n    return f\"SELECT a.id, ST_Difference(a.{g}, (SELECT ST_Union(m.{g}) FROM {data['mask_table']} m WHERE ST_Intersects(a.{g}, m.{g}))) AS net_geom FROM {data['alerts_table']} a;\"",
        ),
        (
            "sql_buffer_transform",
            {"table": "monitoring_stations", "geom_col": "geom", "target_srid": 31983, "radius_m": 500},
            "Given a dict `data` with keys `'table'`, `'geom_col'`, `'target_srid'`, and `'radius_m'`, return a PostGIS SQL query string that transforms station points to `target_srid` with `ST_Transform` and creates a `radius_m`-meter buffer with `ST_Buffer`.",
            ["ST_Transform", "ST_Buffer"],
            ["monitoring_stations", "31983", "500"],
            "def solve(data):\n    return f\"SELECT id, ST_Buffer(ST_Transform({data['geom_col']}, {data['target_srid']}), {data['radius_m']}) AS buf_geom FROM {data['table']};\"",
        ),
        (
            "sql_make_valid_filter",
            {"table": "raw_parcels", "geom_col": "geom"},
            "Given a dict `data` with keys `'table'` and `'geom_col'`, return a PostGIS SQL query string that repairs invalid geometries using `ST_MakeValid` where `NOT ST_IsValid(...)`.",
            ["ST_MakeValid", "ST_IsValid"],
            ["raw_parcels", "WHERE"],
            "def solve(data):\n    g = data['geom_col']\n    return f\"SELECT id, ST_MakeValid({g}) AS fixed_geom FROM {data['table']} WHERE NOT ST_IsValid({g});\"",
        ),
        (
            "sql_dwithin_join",
            {"points_table": "fires", "roads_table": "highways", "geom_col": "geom", "dist_m": 1000},
            "Given a dict `data` with keys `'points_table'`, `'roads_table'`, `'geom_col'`, and `'dist_m'`, return a PostGIS SQL query string that joins fires within `dist_m` meters of highways using `ST_DWithin`.",
            ["ST_DWithin"],
            ["fires", "highways", "1000", "JOIN"],
            "def solve(data):\n    g = data['geom_col']\n    return f\"SELECT f.id, r.id AS road_id FROM {data['points_table']} f JOIN {data['roads_table']} r ON ST_DWithin(f.{g}, r.{g}, {data['dist_m']});\"",
        ),
        (
            "sql_dissolve_by_biome",
            {"table": "parcels", "group_col": "biome", "geom_col": "geom"},
            "Given a dict `data` with keys `'table'`, `'group_col'`, and `'geom_col'`, return a PostGIS SQL query string that dissolves polygons by `group_col` using `ST_Union` and `GROUP BY`.",
            ["ST_Union"],
            ["parcels", "biome", "GROUP BY"],
            "def solve(data):\n    return f\"SELECT {data['group_col']}, ST_Union({data['geom_col']}) AS geom FROM {data['table']} GROUP BY {data['group_col']};\"",
        ),
        (
            "sql_intersection_area",
            {"table_a": "alerts", "table_b": "protected_areas", "geom_col": "geom", "target_srid": 31982},
            "Given a dict `data` with keys `'table_a'`, `'table_b'`, `'geom_col'`, and `'target_srid'`, return a PostGIS SQL query string joining intersecting features (`ST_Intersects`) and computing `ST_Area(ST_Transform(ST_Intersection(...), target_srid))`.",
            ["ST_Intersects", "ST_Intersection", "ST_Transform", "ST_Area"],
            ["alerts", "protected_areas", "31982"],
            "def solve(data):\n    g = data['geom_col']\n    return f\"SELECT a.id, ST_Area(ST_Transform(ST_Intersection(a.{g}, b.{g}), {data['target_srid']})) AS overlap_m2 FROM {data['table_a']} a JOIN {data['table_b']} b ON ST_Intersects(a.{g}, b.{g});\"",
        ),
        (
            "sql_line_length_km",
            {"table": "rivers", "geom_col": "geom", "target_srid": 31982},
            "Given a dict `data` with keys `'table'`, `'geom_col'`, and `'target_srid'`, return a PostGIS SQL query string that transforms rivers to `target_srid` (`ST_Transform`) and computes total length in kilometers (`ST_Length(...) / 1000.0`).",
            ["ST_Transform", "ST_Length"],
            ["rivers", "31982", "1000"],
            "def solve(data):\n    return f\"SELECT SUM(ST_Length(ST_Transform({data['geom_col']}, {data['target_srid']}))) / 1000.0 AS total_km FROM {data['table']};\"",
        ),
        (
            "sql_point_in_polygon_count",
            {"points_table": "sensors", "zones_table": "municipalities", "geom_col": "geom"},
            "Given a dict `data` with keys `'points_table'`, `'zones_table'`, and `'geom_col'`, return a PostGIS SQL query string that counts sensors inside each municipality using `ST_Within` and `GROUP BY`.",
            ["ST_Within"],
            ["sensors", "municipalities", "COUNT", "GROUP BY"],
            "def solve(data):\n    g = data['geom_col']\n    return f\"SELECT z.id, COUNT(p.id) AS sensor_count FROM {data['zones_table']} z JOIN {data['points_table']} p ON ST_Within(p.{g}, z.{g}) GROUP BY z.id;\"",
        ),
        (
            "sql_centroid_coords",
            {"table": "farms", "geom_col": "geom", "target_srid": 4326},
            "Given a dict `data` with keys `'table'`, `'geom_col'`, and `'target_srid'`, return a PostGIS SQL query string that computes each polygon's centroid (`ST_Centroid`) transformed to `target_srid` (`ST_Transform`) and extracts longitude/latitude with `ST_X` and `ST_Y`.",
            ["ST_Centroid", "ST_Transform", "ST_X", "ST_Y"],
            ["farms", "4326"],
            "def solve(data):\n    g = data['geom_col']\n    return f\"SELECT id, ST_X(ST_Transform(ST_Centroid({g}), {data['target_srid']})) AS lon, ST_Y(ST_Transform(ST_Centroid({g}), {data['target_srid']})) AS lat FROM {data['table']};\"",
        ),
    ]

    tasks: list[dict[str, Any]] = []
    for task_id, params, prompt, req_fns, req_toks, code in specs:
        ref = _wrap_reference_solution(
            f"Construct a valid PostGIS SELECT query using {', '.join(req_fns)} over the schema fields in `data`.",
            code,
        )
        tasks.append(
            _make_row(
                task_id=task_id,
                category="postgis_sql",
                user_prompt=prompt,
                ground_truth_spec={
                    "fixture": "postgis_schema",
                    "fixture_params": params,
                    "task_type": "postgis_sql",
                    "required_functions": req_fns,
                    "required_tokens": req_toks,
                },
                reference_solution=ref,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Stratified 80 / 20 Split & Parquet Writer
# ---------------------------------------------------------------------------

def build_all_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 100 tasks and perform a deterministic stratified 80 train / 20 val split."""
    by_category = {
        "crs_metric": _generate_crs_tasks(),          # 30 -> 24 train / 6 val
        "vector_ops": _generate_vector_ops_tasks(),   # 30 -> 24 train / 6 val
        "raster_spectral": _generate_raster_tasks(),  # 30 -> 24 train / 6 val
        "postgis_sql": _generate_postgis_tasks(),     # 10 ->  8 train / 2 val
    }

    rng = np.random.default_rng(2026)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for cat, rows in by_category.items():
        perm = rng.permutation(len(rows))
        n_val = max(1, round(len(rows) * 0.2))
        val_idx = set(int(i) for i in perm[:n_val])
        for i, row in enumerate(rows):
            if i in val_idx:
                row["extra_info"]["split"] = "val"
                val_rows.append(row)
            else:
                row["extra_info"]["split"] = "train"
                train_rows.append(row)

    # Shuffle train and val reproducibly so categories are interleaved
    train_order = rng.permutation(len(train_rows))
    val_order = rng.permutation(len(val_rows))
    train_rows = [train_rows[int(i)] for i in train_order]
    val_rows = [val_rows[int(i)] for i in val_order]
    return train_rows, val_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verifiable GeoRL-TPU Parquet datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify every generated task's reference solution achieves reward == 1.0 in sandbox.",
    )
    args = parser.parse_args()

    train_rows, val_rows = build_all_tasks()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_path = args.out_dir / "train.parquet"
    val_path = args.out_dir / "val.parquet"

    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)

    print(f"Wrote {len(train_rows)} train tasks -> {train_path}")
    print(f"Wrote {len(val_rows)} val tasks   -> {val_path}")

    # Category summary
    for label, rows in (("train", train_rows), ("val", val_rows)):
        counts: dict[str, int] = {}
        for r in rows:
            cat = r["extra_info"]["category"]
            counts[cat] = counts.get(cat, 0) + 1
        print(f"  {label} breakdown: {counts}")

    if args.verify:
        print("\nVerifying all reference solutions through src.reward_geo...")
        failures = []
        for split_name, path in (("train", train_path), ("val", val_path)):
            df = pd.read_parquet(path)
            for _, row in df.iterrows():
                task_id = row["extra_info"]["task_id"]
                ref_sol = row["extra_info"]["reference_solution"]
                gt = row["reward_model"]["ground_truth"]
                details = compute_score_detailed(
                    data_source=row["data_source"],
                    solution_str=ref_sol,
                    ground_truth=gt,
                    extra_info=row["extra_info"],
                )
                if details["total_score"] != 1.0:
                    failures.append((split_name, task_id, details["total_score"], details["errors"]))
        if failures:
            print(f"FAILED {len(failures)} task(s):")
            for f in failures:
                print(" ", f)
            sys.exit(1)
        print(f"ALL {len(train_rows) + len(val_rows)} tasks scored 1.0/1.0!")


if __name__ == "__main__":
    main()
