from __future__ import annotations
from pathlib import Path
import numpy as np
import xarray as xr

from .common import (atomic_netcdf, canonical_grid, completed, provenance,
                     select_depth, subset_region)
from .inventory import read_manifest
from .physics import diagnose_ocean

SPECS = {
    "thetao": ("degree_Celsius", "sea_water_potential_temperature"),
    "so": ("1", "sea_water_practical_salinity"),
    "uo": ("m s-1", "eastward_sea_water_velocity"),
    "vo": ("m s-1", "northward_sea_water_velocity"),
    "zos": ("m", "sea_surface_height_above_geoid"),
    "mlotst": ("m", "ocean_mixed_layer_thickness_defined_by_sigma_theta")}


def load_ocean_day(row, cfg):
    with xr.open_dataset(row["path"]) as raw:
        ds = subset_region(canonical_grid(raw), cfg["region"])
        required = ("thetao", "so")
        if not all(x in ds for x in required) or ds.sizes["time"] != 1:
            raise ValueError(f"Expected single daily T/S field: {row['path']}")
        actual = np.datetime_as_string(ds.time.values[0], unit="D")
        if actual != row["date"]:
            raise ValueError(f"Filename/NetCDF date mismatch: {actual} != {row['date']}")
        ds = ds[[x for x in SPECS if x in ds]].isel(depth=select_depth(ds.depth.values, cfg)).load()
    for name in ("lat", "lon"):
        if ds.sizes[name] < 2 or not np.allclose(np.diff(ds[name]), 0.5, atol=1e-6):
            raise ValueError("Expected 0.5-degree regular regional grid")
    if not cfg["glorys_units_confirmed_from_product"]:
        raise ValueError("Source units are missing; confirm GLORYS metadata before processing")
    for name in ds:
        expected, standard = SPECS[name]
        existing = ds[name].attrs.get("units")
        allowed={"thetao":("degree_Celsius","degrees_C","degrees_Celsius","degree_celsius"),
                 "so":("1","psu","1e-3"),"uo":("m s-1","m/s"),"vo":("m s-1","m/s"),
                 "zos":("m",),"mlotst":("m",)}
        if existing and existing not in allowed[name]:
            raise ValueError(f"Unexpected units {existing} for {name}")
        ds[name].attrs.update(units=expected, standard_name=standard,
                              metadata_note="restored from GLORYS product definitions; input regridding removed variable attrs",
                              cell_methods="time: mean")
    t, s = ds.thetao.values, ds.so.values
    valid = np.isfinite(t) & np.isfinite(s)
    implausible = valid & ((t < -3) | (t > 40) | (s < 0) | (s > 45))
    if np.any(implausible):
        raise ValueError(f"Implausible wet-cell T/S; inspect {row['path']}")
    ds["valid_ts"] = (ds.thetao.dims, valid.astype(np.int8))
    # NaNs stay NaN. No land filling and no stabilization before reference diagnostics.
    ds.lat.attrs.update(units="degrees_north", standard_name="latitude")
    ds.lon.attrs.update(units="degrees_east", standard_name="longitude")
    ds.depth.attrs.update(units="m", positive="down", standard_name="depth")
    start = ds.time.values.astype("datetime64[ns]")
    ds["time_bounds"] = (("time", "bounds"), np.stack([start, start + np.timedelta64(1, "D")], axis=1))
    ds.time.attrs.update(bounds="time_bounds", temporal_role=cfg["glorys_daily_label"])
    ds.attrs.update(time_bounds_note="daily averaging bounds inferred from mean filename/product convention; source had no bounds",
                    source_timestamp_preserved=1, source_regrid_method=ds.attrs.get("regrid_method", "unknown"),
                    true_initial_availability="daily mean labelled D is only fully available at D+1 00 UTC",
                    source_mlotst_note="kept as auxiliary; not assumed equal to locally diagnosed MLD")
    return ds


def process_ocean(cfg, month, start=None, end=None):
    rows = read_manifest(cfg, month, "ocean")
    rows = [r for r in rows if (start is None or r["date"] >= start) and (end is None or r["date"] <= end)]
    if not rows:
        raise ValueError("No ocean files after date filtering")
    suffix = f"_{start}_{end}" if start or end else ""
    path = Path(cfg["output_root"]) / "ocean" / f"ocean_{month}{suffix}.nc"
    diag_path = Path(cfg["output_root"]) / "diagnostics" / f"teos10_{month}{suffix}.nc"
    if completed(path, cfg) and completed(diag_path, cfg):
        print(f"Already complete: {month}")
        return
    days, diags = [], []
    grid = None
    for row in rows:
        ds = load_ocean_day(row, cfg)
        current = tuple(ds[k].values for k in ("depth", "lat", "lon"))
        if grid is not None and not all(np.array_equal(a, b) for a, b in zip(grid, current)):
            raise ValueError("Ocean grid changed within month")
        grid = current
        diags.append(diagnose_ocean(ds, cfg))
        days.append(ds)
        print(f"Ocean + TEOS10: {row['date']}", flush=True)
    monthly = xr.concat(days, dim="time", join="exact", compat="equals", data_vars="all", coords="minimal")
    diagnostic = xr.concat(diags, dim="time", join="exact", compat="equals", data_vars="all", coords="minimal")
    sources = [{k:v for k,v in r.items() if k != "date"} for r in rows]
    if not completed(path, cfg):
        atomic_netcdf(monthly, path, cfg)
        provenance(path, sources, cfg, {"valid_ts_count": int(monthly.valid_ts.sum()),
                                        "days": len(rows), "region_cells": len(grid[1]) * len(grid[2]),
                                        "depth_levels": len(grid[0])})
    if not completed(diag_path, cfg):
        atomic_netcdf(diagnostic, diag_path, cfg)
        provenance(diag_path, sources, cfg, {"negative_N2_retained": int((diagnostic.N2 < 0).sum()),
                                              "finite_blt": int(np.isfinite(diagnostic.blt).sum())})
    print(f"Written {path} and {diag_path}", flush=True)
