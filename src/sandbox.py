"""Lightweight subprocess sandbox and deterministic in-memory geospatial fixtures.

Executes candidate ``solve(data)`` functions in an isolated child Python process
with strict wall-clock timeout, CPU limits, optional memory limits, and CRS call
telemetry.
"""

from __future__ import annotations

import json
import math
import os
import resource
import signal
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from typing import Any, Callable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# CRS Normalization & PROJ Environment Hygiene
# ---------------------------------------------------------------------------

def _sanitize_proj_env() -> None:
    """Clear stale PROJ_LIB / PROJ_DATA pointing to nonexistent paths."""
    for key in ("PROJ_LIB", "PROJ_DATA"):
        val = os.environ.get(key)
        if val and not os.path.isdir(val):
            os.environ.pop(key, None)


_sanitize_proj_env()


def normalize_crs(crs_input: Any) -> Optional[str]:
    """Normalize a CRS representation to canonical ``EPSG:<code>`` when possible."""
    if crs_input is None:
        return None
    try:
        from pyproj import CRS

        crs_obj = CRS.from_user_input(crs_input)
        epsg = crs_obj.to_epsg()
        if epsg is not None:
            return f"EPSG:{epsg}"
        return crs_obj.to_string()
    except Exception:
        return str(crs_input).strip().upper()


# ---------------------------------------------------------------------------
# Deterministic In-Memory Geospatial Fixtures
# ---------------------------------------------------------------------------

def _build_polygon_gdf_4326(params: dict[str, Any]) -> Any:
    import geopandas as gpd
    from shapely.geometry import box

    seed = int(params.get("seed", 42))
    n_polygons = int(params.get("n_polygons", 5))
    lon0 = float(params.get("lon0", -49.0))
    lat0 = float(params.get("lat0", -25.0))
    size_deg = float(params.get("size_deg", 0.008))
    crs = str(params.get("crs", "EPSG:4326"))

    rng = np.random.default_rng(seed)
    land_uses = ["forest", "pasture", "cropland", "urban", "wetland"]
    geoms = []
    ids = []
    uses = []
    years = []

    for i in range(n_polygons):
        dx = float(rng.uniform(0.0, 0.05))
        dy = float(rng.uniform(0.0, 0.05))
        w = size_deg * float(rng.uniform(0.6, 1.5))
        h = size_deg * float(rng.uniform(0.6, 1.5))
        minx = lon0 + dx + i * size_deg * 1.6
        miny = lat0 + dy
        geoms.append(box(minx, miny, minx + w, miny + h))
        ids.append(i + 1)
        uses.append(land_uses[int(rng.integers(0, len(land_uses)))])
        years.append(int(rng.choice([2021, 2022, 2023, 2024])))

    return gpd.GeoDataFrame(
        {"id": ids, "land_use": uses, "year": years, "geometry": geoms},
        crs=crs,
    )


def _build_points_gdf_4326(params: dict[str, Any]) -> Any:
    import geopandas as gpd
    from shapely.geometry import Point

    seed = int(params.get("seed", 42))
    n_points = int(params.get("n_points", 10))
    lon0 = float(params.get("lon0", -49.0))
    lat0 = float(params.get("lat0", -25.0))
    spread_deg = float(params.get("spread_deg", 0.06))
    crs = str(params.get("crs", "EPSG:4326"))

    rng = np.random.default_rng(seed)
    categories = ["station", "alert", "farm"]
    lons = lon0 + rng.uniform(0.0, spread_deg, size=n_points)
    lats = lat0 + rng.uniform(0.0, spread_deg, size=n_points)
    geoms = [Point(float(x), float(y)) for x, y in zip(lons, lats)]
    cats = [categories[int(i % len(categories))] for i in range(n_points)]
    scores = np.round(rng.uniform(10.0, 100.0, size=n_points), 2).tolist()

    return gpd.GeoDataFrame(
        {
            "id": list(range(1, n_points + 1)),
            "category": cats,
            "score": scores,
            "geometry": geoms,
        },
        crs=crs,
    )


def _build_lines_gdf_4326(params: dict[str, Any]) -> Any:
    import geopandas as gpd
    from shapely.geometry import LineString

    seed = int(params.get("seed", 42))
    n_lines = int(params.get("n_lines", 4))
    lon0 = float(params.get("lon0", -49.0))
    lat0 = float(params.get("lat0", -25.0))
    length_deg = float(params.get("length_deg", 0.02))
    crs = str(params.get("crs", "EPSG:4326"))

    rng = np.random.default_rng(seed)
    road_types = ["highway", "secondary", "unpaved"]
    geoms = []
    rtypes = []
    for i in range(n_lines):
        x0 = lon0 + float(rng.uniform(0.0, 0.03))
        y0 = lat0 + i * 0.015
        xm = x0 + length_deg * float(rng.uniform(0.4, 0.6))
        ym = y0 + length_deg * float(rng.uniform(-0.2, 0.3))
        x1 = x0 + length_deg * float(rng.uniform(0.9, 1.3))
        y1 = y0 + length_deg * float(rng.uniform(-0.1, 0.4))
        geoms.append(LineString([(x0, y0), (xm, ym), (x1, y1)]))
        rtypes.append(road_types[i % len(road_types)])

    return gpd.GeoDataFrame(
        {
            "id": list(range(1, n_lines + 1)),
            "road_type": rtypes,
            "geometry": geoms,
        },
        crs=crs,
    )


def _build_alerts_and_mask_gdf(params: dict[str, Any]) -> dict[str, Any]:
    import geopandas as gpd
    from shapely.geometry import box

    seed = int(params.get("seed", 42))
    n_alerts = int(params.get("n_alerts", 5))
    crs = str(params.get("crs", "EPSG:31982"))
    origin_x = float(params.get("origin_x", 600000.0))
    origin_y = float(params.get("origin_y", 7200000.0))
    cell = float(params.get("cell_size", 400.0))

    rng = np.random.default_rng(seed)
    alert_geoms = []
    confidences = []
    for i in range(n_alerts):
        x = origin_x + i * cell * 0.75
        y = origin_y + float(rng.uniform(0.0, cell * 0.4))
        w = cell * float(rng.uniform(0.7, 1.1))
        h = cell * float(rng.uniform(0.7, 1.1))
        alert_geoms.append(box(x, y, x + w, y + h))
        confidences.append(round(float(rng.uniform(0.55, 0.99)), 2))

    # Historical mask covers part of the first two alerts and leaves later ones exposed
    mask_geoms = [
        box(origin_x - 50.0, origin_y - 50.0, origin_x + cell * 1.15, origin_y + cell * 1.5),
        box(origin_x + cell * 1.4, origin_y + cell * 0.2, origin_x + cell * 2.1, origin_y + cell * 0.9),
    ]

    alerts_gdf = gpd.GeoDataFrame(
        {
            "alert_id": list(range(1, n_alerts + 1)),
            "confidence": confidences,
            "geometry": alert_geoms,
        },
        crs=crs,
    )
    mask_gdf = gpd.GeoDataFrame(
        {
            "mask_id": [1, 2],
            "source": ["prodes_2022", "prodes_2023"],
            "geometry": mask_geoms,
        },
        crs=crs,
    )
    return {"alerts": alerts_gdf, "mask": mask_gdf}


def _build_invalid_polygons_gdf(params: dict[str, Any]) -> Any:
    import geopandas as gpd
    from shapely.geometry import Polygon, box

    seed = int(params.get("seed", 42))
    n_invalid = int(params.get("n_invalid", 3))
    n_valid = int(params.get("n_valid", 2))
    crs = str(params.get("crs", "EPSG:31982"))
    origin_x = float(params.get("origin_x", 600000.0))
    origin_y = float(params.get("origin_y", 7200000.0))
    size = float(params.get("size", 250.0))

    rng = np.random.default_rng(seed)
    geoms = []
    parcel_names = []

    # Bow-tie (self-intersecting) invalid polygons
    for i in range(n_invalid):
        x0 = origin_x + i * size * 1.5
        y0 = origin_y
        s = size * float(rng.uniform(0.8, 1.3))
        bowtie = Polygon(
            [(x0, y0), (x0 + s, y0 + s), (x0 + s, y0), (x0, y0 + s), (x0, y0)]
        )
        geoms.append(bowtie)
        parcel_names.append(f"bowtie_{i + 1}")

    # Valid rectangles
    for j in range(n_valid):
        x0 = origin_x + j * size * 1.5
        y0 = origin_y + size * 2.0
        w = size * float(rng.uniform(0.7, 1.2))
        h = size * float(rng.uniform(0.7, 1.2))
        geoms.append(box(x0, y0, x0 + w, y0 + h))
        parcel_names.append(f"valid_{j + 1}")

    return gpd.GeoDataFrame(
        {
            "id": list(range(1, len(geoms) + 1)),
            "parcel": parcel_names,
            "geometry": geoms,
        },
        crs=crs,
    )


def _build_overlapping_parcels_gdf(params: dict[str, Any]) -> Any:
    import geopandas as gpd
    from shapely.geometry import box

    seed = int(params.get("seed", 42))
    n_parcels = int(params.get("n_parcels", 6))
    crs = str(params.get("crs", "EPSG:31982"))
    origin_x = float(params.get("origin_x", 600000.0))
    origin_y = float(params.get("origin_y", 7200000.0))
    size = float(params.get("size", 300.0))

    rng = np.random.default_rng(seed)
    regions = ["north", "south"]
    geoms = []
    reg_list = []
    values = []

    for i in range(n_parcels):
        reg = regions[i % len(regions)]
        row_offset = 0.0 if reg == "north" else size * 2.2
        col_idx = i // len(regions)
        # Deliberate overlap along x within each region
        x0 = origin_x + col_idx * size * 0.65
        y0 = origin_y + row_offset + float(rng.uniform(0.0, size * 0.15))
        w = size * float(rng.uniform(0.95, 1.15))
        h = size * float(rng.uniform(0.85, 1.1))
        geoms.append(box(x0, y0, x0 + w, y0 + h))
        reg_list.append(reg)
        values.append(round(float(rng.uniform(10.0, 50.0)), 2))

    return gpd.GeoDataFrame(
        {
            "id": list(range(1, n_parcels + 1)),
            "region": reg_list,
            "value": values,
            "geometry": geoms,
        },
        crs=crs,
    )


def _build_points_and_polygons_gdf(params: dict[str, Any]) -> dict[str, Any]:
    import geopandas as gpd
    from shapely.geometry import Point, box

    seed = int(params.get("seed", 42))
    n_points = int(params.get("n_points", 16))
    crs = str(params.get("crs", "EPSG:31982"))
    origin_x = float(params.get("origin_x", 600000.0))
    origin_y = float(params.get("origin_y", 7200000.0))
    size = float(params.get("size", 500.0))

    rng = np.random.default_rng(seed)
    poly_geoms = [
        box(origin_x, origin_y, origin_x + size, origin_y + size),
        box(origin_x + size, origin_y, origin_x + 2 * size, origin_y + size),
        box(origin_x, origin_y + size, origin_x + size, origin_y + 2 * size),
    ]
    polygons_gdf = gpd.GeoDataFrame(
        {
            "zone_id": ["Z1", "Z2", "Z3"],
            "biome": ["cerrado", "mata_atlantica", "amazonia"],
            "geometry": poly_geoms,
        },
        crs=crs,
    )

    # Spread points across [0, 2.3*size] so some fall inside Z1-Z3 and some outside
    xs = origin_x + rng.uniform(0.05 * size, 2.25 * size, size=n_points)
    ys = origin_y + rng.uniform(0.05 * size, 2.25 * size, size=n_points)
    pt_geoms = [Point(float(x), float(y)) for x, y in zip(xs, ys)]
    weights = np.round(rng.uniform(1.0, 20.0, size=n_points), 2).tolist()
    points_gdf = gpd.GeoDataFrame(
        {
            "point_id": list(range(1, n_points + 1)),
            "weight": weights,
            "geometry": pt_geoms,
        },
        crs=crs,
    )
    return {"points": points_gdf, "polygons": polygons_gdf}


def _build_sentinel_bands_dict(params: dict[str, Any]) -> dict[str, Any]:
    seed = int(params.get("seed", 42))
    height = int(params.get("height", 32))
    width = int(params.get("width", 32))
    nodata = float(params.get("nodata", -9999.0))
    nodata_count = int(params.get("nodata_count", 40))
    zero_denom_count = int(params.get("zero_denom_count", 12))

    rng = np.random.default_rng(seed)
    blue = rng.uniform(0.02, 0.25, size=(height, width)).astype(np.float32)
    green = rng.uniform(0.04, 0.35, size=(height, width)).astype(np.float32)
    red = rng.uniform(0.03, 0.40, size=(height, width)).astype(np.float32)
    nir = rng.uniform(0.10, 0.85, size=(height, width)).astype(np.float32)
    swir = rng.uniform(0.05, 0.50, size=(height, width)).astype(np.float32)

    total_pixels = height * width
    all_idx = rng.choice(total_pixels, size=min(total_pixels, nodata_count + zero_denom_count), replace=False)
    nd_idx = all_idx[:nodata_count]
    zd_idx = all_idx[nodata_count : nodata_count + zero_denom_count]

    nd_r, nd_c = np.unravel_index(nd_idx, (height, width))
    zd_r, zd_c = np.unravel_index(zd_idx, (height, width))

    for arr in (blue, green, red, nir, swir):
        arr[nd_r, nd_c] = nodata
        arr[zd_r, zd_c] = 0.0

    return {
        "blue": blue,
        "green": green,
        "red": red,
        "nir": nir,
        "swir": swir,
        "nodata": nodata,
    }


def _build_rasterio_memfile(params: dict[str, Any]) -> Any:
    """Return a rasterio MemoryFile containing a 4-band GeoTIFF (B, G, R, NIR)."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    _sanitize_proj_env()
    rio_proj_dir = os.path.join(os.path.dirname(rasterio.__file__), "proj_data")
    rio_env_kwargs: dict[str, Any] = {}
    if os.path.isdir(rio_proj_dir):
        rio_env_kwargs["PROJ_DATA"] = rio_proj_dir
        rio_env_kwargs["PROJ_LIB"] = rio_proj_dir

    bands = _build_sentinel_bands_dict(params)
    height, width = bands["red"].shape
    crs = str(params.get("crs", "EPSG:31982"))
    pixel_size = float(params.get("pixel_size", 10.0))
    origin_x = float(params.get("origin_x", 600000.0))
    origin_y = float(params.get("origin_y", 7200000.0))
    nodata = float(bands["nodata"])

    transform = from_origin(origin_x, origin_y, pixel_size, pixel_size)
    stack = np.stack([bands["blue"], bands["green"], bands["red"], bands["nir"]], axis=0)

    memfile = MemoryFile()
    with rasterio.Env(**rio_env_kwargs):
        with memfile.open(
            driver="GTiff",
            height=height,
            width=width,
            count=4,
            dtype="float32",
            crs=crs,
            transform=transform,
            nodata=nodata,
        ) as dst:
            dst.write(stack)

    return memfile


def _build_postgis_schema(params: dict[str, Any]) -> dict[str, Any]:
    return dict(params)


FIXTURE_REGISTRY: dict[str, Callable[[dict[str, Any]], Any]] = {
    "polygon_gdf_4326": _build_polygon_gdf_4326,
    "points_gdf_4326": _build_points_gdf_4326,
    "lines_gdf_4326": _build_lines_gdf_4326,
    "alerts_and_mask_gdf": _build_alerts_and_mask_gdf,
    "invalid_polygons_gdf": _build_invalid_polygons_gdf,
    "overlapping_parcels_gdf": _build_overlapping_parcels_gdf,
    "points_and_polygons_gdf": _build_points_and_polygons_gdf,
    "sentinel_bands_dict": _build_sentinel_bands_dict,
    "rasterio_dataset": _build_rasterio_memfile,
    "postgis_schema": _build_postgis_schema,
}


def build_fixture(fixture_name: str, fixture_params: Optional[dict[str, Any]] = None) -> Any:
    """Build a deterministic in-memory geospatial fixture by name."""
    if fixture_name not in FIXTURE_REGISTRY:
        raise ValueError(f"Unknown fixture: {fixture_name!r}. Available: {sorted(FIXTURE_REGISTRY)}")
    return FIXTURE_REGISTRY[fixture_name](dict(fixture_params or {}))


# ---------------------------------------------------------------------------
# Result Serialization (Worker -> Parent Process)
# ---------------------------------------------------------------------------

def _serialize_result(result: Any) -> tuple[str, Any]:
    """Convert any geospatial/numeric return value into a JSON-safe summary."""
    if result is None:
        return "none", None

    if isinstance(result, (bool, np.bool_)):
        return "bool", bool(result)

    if isinstance(result, (int, float, np.integer, np.floating)):
        val = float(result)
        return "number", {
            "value": None if not math.isfinite(val) else val,
            "is_finite": bool(math.isfinite(val)),
            "is_nan": bool(math.isnan(val)),
            "is_inf": bool(math.isinf(val)),
        }

    if isinstance(result, str):
        return "str", result

    # Check GeoDataFrame / GeoSeries
    try:
        import geopandas as gpd

        if isinstance(result, gpd.GeoDataFrame):
            geom_col = result.geometry
            is_valid_series = geom_col.is_valid
            is_empty_series = geom_col.is_empty
            num_cols = result.select_dtypes(include=[np.number]).columns.tolist()
            nan_count = int(result[num_cols].isna().sum().sum()) if num_cols else 0
            col_sums: dict[str, Optional[float]] = {}
            for col in num_cols:
                s = float(result[col].sum())
                col_sums[col] = s if math.isfinite(s) else None

            total_area = float(geom_col.area.sum()) if len(result) > 0 else 0.0
            total_length = float(geom_col.length.sum()) if len(result) > 0 else 0.0
            bounds = [float(b) for b in result.total_bounds] if len(result) > 0 else []

            return "geodataframe", {
                "crs": normalize_crs(result.crs),
                "length": int(len(result)),
                "columns": [str(c) for c in result.columns],
                "all_valid": bool(is_valid_series.all()) if len(result) > 0 else True,
                "invalid_count": int((~is_valid_series).sum()),
                "has_empty": bool(is_empty_series.any()) if len(result) > 0 else False,
                "empty_count": int(is_empty_series.sum()),
                "total_area": total_area if math.isfinite(total_area) else None,
                "total_length": total_length if math.isfinite(total_length) else None,
                "total_bounds": bounds,
                "nan_count": nan_count,
                "column_sums": col_sums,
            }

        if isinstance(result, gpd.GeoSeries):
            is_valid_series = result.is_valid
            is_empty_series = result.is_empty
            total_area = float(result.area.sum()) if len(result) > 0 else 0.0
            total_length = float(result.length.sum()) if len(result) > 0 else 0.0
            return "geoseries", {
                "crs": normalize_crs(result.crs),
                "length": int(len(result)),
                "all_valid": bool(is_valid_series.all()) if len(result) > 0 else True,
                "has_empty": bool(is_empty_series.any()) if len(result) > 0 else False,
                "total_area": total_area if math.isfinite(total_area) else None,
                "total_length": total_length if math.isfinite(total_length) else None,
            }
    except ImportError:
        pass

    # Check Shapely geometry
    try:
        from shapely.geometry.base import BaseGeometry

        if isinstance(result, BaseGeometry):
            area = float(result.area)
            length = float(result.length)
            return "geometry", {
                "geom_type": str(result.geom_type),
                "is_valid": bool(result.is_valid),
                "is_empty": bool(result.is_empty),
                "area": area if math.isfinite(area) else None,
                "length": length if math.isfinite(length) else None,
                "bounds": [float(b) for b in result.bounds] if not result.is_empty else [],
            }
    except ImportError:
        pass

    # Check numpy ndarray / masked array
    if isinstance(result, np.ndarray):
        if np.ma.isMaskedArray(result):
            arr = np.ma.filled(result.astype(np.float64), np.nan)
        else:
            arr = np.asarray(result, dtype=np.float64)

        nan_mask = np.isnan(arr)
        inf_mask = np.isinf(arr)
        finite_mask = np.isfinite(arr)
        finite_vals = arr[finite_mask]

        return "ndarray", {
            "shape": list(arr.shape),
            "dtype": str(result.dtype),
            "nan_count": int(nan_mask.sum()),
            "inf_count": int(inf_mask.sum()),
            "valid_count": int(finite_mask.sum()),
            "valid_mean": float(finite_vals.mean()) if finite_vals.size > 0 else None,
            "valid_min": float(finite_vals.min()) if finite_vals.size > 0 else None,
            "valid_max": float(finite_vals.max()) if finite_vals.size > 0 else None,
            "valid_sum": float(finite_vals.sum()) if finite_vals.size > 0 else None,
        }

    if isinstance(result, dict):
        out: dict[str, Any] = {}
        for k, v in result.items():
            if isinstance(v, (bool, np.bool_)):
                out[str(k)] = bool(v)
            elif isinstance(v, (int, float, np.integer, np.floating)):
                fv = float(v)
                out[str(k)] = fv if math.isfinite(fv) else None
            elif isinstance(v, str) or v is None:
                out[str(k)] = v
            else:
                out[str(k)] = str(v)
        return "dict", out

    if isinstance(result, (list, tuple)):
        items = []
        for v in result:
            if isinstance(v, (int, float, np.integer, np.floating)):
                fv = float(v)
                items.append(fv if math.isfinite(fv) else None)
            elif isinstance(v, (str, bool)) or v is None:
                items.append(v)
            else:
                items.append(str(v))
        return "list", items

    return "other", repr(result)[:500]


# ---------------------------------------------------------------------------
# Worker Subprocess Entrypoint
# ---------------------------------------------------------------------------

def _install_crs_hooks(recorded_crs: list[str]) -> None:
    """Record CRS targets passed to geopandas ``to_crs`` and pyproj ``Transformer``."""
    try:
        import geopandas as gpd

        orig_gdf_to_crs = gpd.GeoDataFrame.to_crs
        orig_gs_to_crs = gpd.GeoSeries.to_crs

        def _record(crs_arg: Any, epsg_arg: Any) -> None:
            target = crs_arg if crs_arg is not None else (f"EPSG:{epsg_arg}" if epsg_arg is not None else None)
            norm = normalize_crs(target)
            if norm:
                recorded_crs.append(norm)

        def wrapped_gdf_to_crs(self: Any, crs: Any = None, epsg: Any = None, inplace: bool = False) -> Any:
            _record(crs, epsg)
            return orig_gdf_to_crs(self, crs=crs, epsg=epsg, inplace=inplace)

        def wrapped_gs_to_crs(self: Any, crs: Any = None, epsg: Any = None) -> Any:
            _record(crs, epsg)
            return orig_gs_to_crs(self, crs=crs, epsg=epsg)

        gpd.GeoDataFrame.to_crs = wrapped_gdf_to_crs  # type: ignore[assignment]
        gpd.GeoSeries.to_crs = wrapped_gs_to_crs  # type: ignore[assignment]
    except Exception:
        pass

    try:
        import pyproj

        orig_from_crs = pyproj.Transformer.from_crs

        def wrapped_from_crs(crs_from: Any, crs_to: Any, *args: Any, **kwargs: Any) -> Any:
            norm = normalize_crs(crs_to)
            if norm:
                recorded_crs.append(norm)
            return orig_from_crs(crs_from, crs_to, *args, **kwargs)

        pyproj.Transformer.from_crs = staticmethod(wrapped_from_crs)  # type: ignore[assignment]
    except Exception:
        pass


def _apply_worker_limits(timeout: float, max_memory_mb: Optional[int]) -> None:
    """Apply CPU and memory rlimits inside the worker process."""
    cpu_seconds = max(2, int(math.ceil(timeout)) + 1)
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        new_hard = cpu_seconds if hard == resource.RLIM_INFINITY else min(hard, cpu_seconds)
        resource.setrlimit(resource.RLIMIT_CPU, (min(cpu_seconds, new_hard), new_hard))
    except Exception:
        pass

    if max_memory_mb is not None and max_memory_mb > 0:
        limit_bytes = int(max_memory_mb) * 1024 * 1024
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard == resource.RLIM_INFINITY or limit_bytes <= hard:
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, hard))
        except Exception:
            pass


def _worker_main() -> None:
    """Subprocess entrypoint reading a JSON payload from stdin and writing JSON to stdout."""
    t0 = time.perf_counter()
    raw_in = sys.stdin.read()
    payload = json.loads(raw_in)

    code: str = payload["code"]
    fixture_name: str = payload["fixture"]
    fixture_params: dict[str, Any] = payload.get("fixture_params") or {}
    timeout: float = float(payload.get("timeout", 2.0))
    max_memory_mb: Optional[int] = payload.get("max_memory_mb")

    _apply_worker_limits(timeout=timeout, max_memory_mb=max_memory_mb)

    recorded_crs: list[str] = []
    _install_crs_hooks(recorded_crs)

    response: dict[str, Any] = {
        "ok": False,
        "timed_out": False,
        "error_type": None,
        "error_message": None,
        "elapsed_ms": 0.0,
        "result_type": "none",
        "result_payload": None,
        "recorded_crs_calls": recorded_crs,
    }

    try:
        # Redirect user print() calls away from stdout so our JSON protocol stays clean
        real_stdout = sys.stdout
        sys.stdout = sys.stderr

        namespace: dict[str, Any] = {"__name__": "__georl_sandbox__"}
        exec(compile(code, "<candidate>", "exec"), namespace)

        solve_fn = namespace.get("solve")
        if not callable(solve_fn):
            raise ValueError("Candidate code did not define a callable `solve(data)` function.")

        with ExitStack() as stack:
            fixture_obj = build_fixture(fixture_name, fixture_params)
            if fixture_name == "rasterio_dataset":
                memfile = stack.enter_context(fixture_obj)
                data_arg = stack.enter_context(memfile.open())
            else:
                data_arg = fixture_obj

            result = solve_fn(data_arg)
            res_type, res_payload = _serialize_result(result)

        response["ok"] = True
        response["result_type"] = res_type
        response["result_payload"] = res_payload
        response["recorded_crs_calls"] = recorded_crs
        sys.stdout = real_stdout
    except Exception as exc:
        sys.stdout = sys.__stdout__
        response["ok"] = False
        response["error_type"] = type(exc).__name__
        response["error_message"] = f"{exc}\n{traceback.format_exc(limit=4)}"
        response["recorded_crs_calls"] = recorded_crs

    response["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    sys.stdout.write(json.dumps(response))
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Public Subprocess Runner API
# ---------------------------------------------------------------------------

def run_in_sandbox(
    code: str,
    fixture: str,
    fixture_params: Optional[dict[str, Any]] = None,
    timeout: float = 2.0,
    max_memory_mb: Optional[int] = 3072,
) -> dict[str, Any]:
    """Execute candidate Python code in an isolated subprocess against a fixture.

    Args:
        code: Python source defining ``solve(data)``.
        fixture: Name of a registered fixture in ``FIXTURE_REGISTRY``.
        fixture_params: Optional deterministic parameter dict for the fixture.
        timeout: Strict wall-clock timeout in seconds (default 2.0s).
        max_memory_mb: Virtual address space cap in MB (default 3072 MB to leave
            headroom for GDAL/OpenBLAS mmap while stopping runaway allocations).

    Returns:
        Structured dict with ``ok``, ``timed_out``, ``error_type``,
        ``error_message``, ``elapsed_ms``, ``result_type``, ``result_payload``,
        and ``recorded_crs_calls``.
    """
    t0 = time.perf_counter()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    worker_payload = json.dumps(
        {
            "code": code,
            "fixture": fixture,
            "fixture_params": fixture_params or {},
            "timeout": timeout,
            "max_memory_mb": max_memory_mb,
        }
    )

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": repo_root,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "GDAL_CACHEMAX": "64",
        "PROJ_NETWORK": "OFF",
    }

    proc = subprocess.Popen(
        [sys.executable, "-m", "src.sandbox", "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=repo_root,
        env=env,
        start_new_session=True,
    )

    try:
        stdout, stderr = proc.communicate(input=worker_payload, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return {
            "ok": False,
            "timed_out": True,
            "error_type": "TimeoutError",
            "error_message": f"Execution exceeded {timeout:.2f}s timeout.",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "result_type": "none",
            "result_payload": None,
            "recorded_crs_calls": [],
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not stdout.strip():
        return {
            "ok": False,
            "timed_out": False,
            "error_type": "SubprocessCrash",
            "error_message": (stderr.strip() or f"Worker exited with code {proc.returncode}")[:1000],
            "elapsed_ms": elapsed_ms,
            "result_type": "none",
            "result_payload": None,
            "recorded_crs_calls": [],
        }

    try:
        data = json.loads(stdout)
        data["elapsed_ms"] = elapsed_ms
        return data
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "timed_out": False,
            "error_type": "ProtocolError",
            "error_message": f"Invalid JSON from worker: {exc}; stderr={stderr[:400]}",
            "elapsed_ms": elapsed_ms,
            "result_type": "none",
            "result_payload": None,
            "recorded_crs_calls": [],
        }


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
