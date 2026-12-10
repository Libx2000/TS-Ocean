from __future__ import annotations

import calendar
import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xarray as xr


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "extends" in cfg:
        base = load_config(path.parent / cfg.pop("extends"))
        base.update(cfg)
        cfg = base
    assert cfg["region"]["west"] < cfg["region"]["east"] <= 360
    assert cfg["region"]["south"] < cfg["region"]["north"]
    return cfg


def fingerprint(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def pipeline_code_hash():
    h=hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode());h.update(path.read_bytes())
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def month_days(month):
    year, mon = map(int, month.split("-"))
    return [datetime(year, mon, d) for d in range(1, calendar.monthrange(year, mon)[1] + 1)]


def month_key(index, cfg):
    first, last = cfg["years"]
    if index < 0 or index >= (last - first + 1) * 12:
        raise ValueError("Month task index out of range")
    return f"{first + index // 12:04d}-{index % 12 + 1:02d}"


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".part.{uuid.uuid4().hex}")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_netcdf(ds, path, cfg):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    temp = path.with_name(path.name + f".part.{uuid.uuid4().hex}")
    ds.attrs.update(pipeline_version="1.0.0", configuration_sha256=fingerprint(cfg),
                    pipeline_code_sha256=pipeline_code_hash(),
                    processing_complete=1)
    encoding = {}
    if "time" in ds and ds.time.dtype.kind == "M":
        date_encoding = {"units": "hours since 1970-01-01 00:00:00", "calendar": "proleptic_gregorian", "dtype": "float64"}
        encoding["time"] = date_encoding.copy()
        bounds_name = ds.time.attrs.get("bounds")
        if bounds_name in ds:
            encoding[bounds_name] = date_encoding.copy()
    for name, v in ds.data_vars.items():
        if v.dtype.kind == "f":
            enc = {"dtype": "float32", "zlib": True, "complevel": cfg["compression"],
                   "shuffle": True, "_FillValue": np.nan}
            if v.ndim and all(n > 0 for n in v.shape):
                enc["chunksizes"] = tuple(1 if dim == "time" else min(n, 64)
                                         for dim, n in zip(v.dims, v.shape))
            encoding[name] = enc
    ds.to_netcdf(temp, engine="netcdf4", encoding=encoding)
    with xr.open_dataset(temp) as check:
        if not check.attrs.get("processing_complete"):
            raise RuntimeError("Incomplete temporary output")
    os.replace(temp, path)


def completed(path, cfg):
    path = Path(path)
    if not path.exists():
        return False
    with xr.open_dataset(path) as ds:
        if ds.attrs.get("configuration_sha256") != fingerprint(cfg):
            raise RuntimeError(f"Config differs from existing output: {path}. Use a new output_root.")
        if ds.attrs.get("pipeline_code_sha256") != pipeline_code_hash():
            raise RuntimeError(f"Pipeline code differs from existing output: {path}. Use a new output_root.")
        if ds.attrs.get("processing_complete") != 1:
            raise RuntimeError(f"Incomplete output: {path}. Preserve and inspect; do not silently replace.")
    return True


def source_record(path, hash_content=False):
    path = Path(path)
    s = path.stat()
    record = {"path": str(path.resolve()), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}
    if hash_content:
        record["sha256"] = sha256(path)
    return record


def canonical_grid(ds):
    rename = {k: v for k, v in (("latitude", "lat"), ("longitude", "lon"),
                               ("valid_time", "time")) if k in ds.dims and v not in ds.dims}
    ds = ds.rename(rename)
    ds = ds.assign_coords(lon=(ds.lon.astype("float64") % 360)).sortby("lon").sortby("lat")
    for name in ("lat", "lon"):
        vals = ds[name].values
        if vals.ndim != 1 or np.any(np.diff(vals) <= 0):
            raise ValueError(f"Grid coordinate must be unique and increasing: {name}")
    return ds


def subset_region(ds, region):
    return ds.sel(lat=slice(region["south"], region["north"]),
                  lon=slice(region["west"], region["east"]))


def select_depth(depth, cfg):
    z = np.asarray(depth, dtype=float)
    if np.any(~np.isfinite(z)) or np.any(np.diff(z) <= 0) or z[0] < 0:
        raise ValueError("Depth must be positive-down, finite, unique and increasing")
    idx = np.flatnonzero(z <= cfg["max_depth_m"])
    if cfg["include_next_depth"] and len(idx) < len(z):
        idx = np.append(idx, len(idx))
    return idx


def provenance(path, sources, cfg, qc=None):
    atomic_json(str(path) + ".provenance.json", {
        "configuration_sha256": fingerprint(cfg), "sources": sources, "qc": qc or {},
        "pipeline_code_sha256":pipeline_code_hash(),
        "output_sha256": sha256(path), "utc_created": datetime.now(timezone.utc).isoformat()})


def regular_utc_hours(day):
    return [day + timedelta(hours=h) for h in range(24)]
