from __future__ import annotations
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import json
import re
import struct
from urllib.parse import unquote

import xarray as xr

from .common import atomic_json, fingerprint, month_days, month_key, source_record


def cra5_timestamp(path):
    stem = unquote(Path(path).stem).replace("_", ":")
    stamp = datetime.fromisoformat(stem)
    if stamp.tzinfo is not None:
        raise ValueError("Expected filename timestamps in UTC without timezone offsets")
    if stamp.minute or stamp.second:
        raise ValueError(f"Not an exact hourly file: {path}")
    return stamp


def inspect_netcdf(path):
    with xr.open_dataset(path) as ds:
        return {"source": source_record(path), "dimensions": dict(ds.sizes),
                "attributes": dict(ds.attrs),
                "variables": {k: {"dtype": str(v.dtype), "dims": list(v.dims),
                                    "attributes": dict(v.attrs)} for k, v in ds.variables.items()},
                "coordinates": {k: ds[k].values.tolist() for k in ds.coords if ds[k].ndim == 1}}


def build_inventory(cfg):
    output = Path(cfg["output_root"]) / "inventory"
    output.mkdir(parents=True, exist_ok=True)
    ocean, atmosphere, en4 = defaultdict(list), defaultdict(list), defaultdict(list)
    for year in range(cfg["years"][0], cfg["years"][1] + 1):
        for path in sorted((Path(cfg["glorys_root"]) / str(year)).rglob("*.nc")):
            match = re.search(r"mean_(\d{8})", path.name)
            if match:
                stamp = datetime.strptime(match[1], "%Y%m%d")
                ocean[stamp.strftime("%Y-%m")].append({"date": stamp.strftime("%Y-%m-%d"), **source_record(path)})
        for path in sorted((Path(cfg["cra5_root"]) / str(year)).rglob("*.bin")):
            stamp = cra5_timestamp(path)
            if path.stat().st_size < 24:
                raise ValueError(f"Invalid short binary: {path}")
            atmosphere[stamp.strftime("%Y-%m")].append({"time": stamp.isoformat(), **source_record(path)})
        for path in sorted((Path(cfg["en4_root"]) / str(year)).rglob("EN.*.profiles.*.nc")):
            match = re.search(r"\.(\d{6})\.nc$", path.name)
            if match:
                en4[match[1][:4] + "-" + match[1][4:]].append(source_record(path))
    summary = []
    for i in range((cfg["years"][1] - cfg["years"][0] + 1) * 12):
        month = month_key(i, cfg)
        expected_dates = [d.strftime("%Y-%m-%d") for d in month_days(month)]
        expected_hours = [d + f"T{h:02d}:00:00" for d in expected_dates for h in range(24)]
        o = ocean[month]
        a = atmosphere[month]
        odates, atimes = [x["date"] for x in o], [x["time"] for x in a]
        row = {"task_index": i, "month": month, "ocean": o, "cra5": a, "en4": en4[month],
               "ocean_missing": sorted(set(expected_dates) - set(odates)),
               "cra5_missing": sorted(set(expected_hours) - set(atimes)),
               "ocean_duplicates": sorted(x for x in set(odates) if odates.count(x) > 1),
               "cra5_duplicates": sorted(x for x in set(atimes) if atimes.count(x) > 1),
               "configuration_sha256": fingerprint(cfg)}
        atomic_json(output / f"{month}.json", row)
        summary.append({k: row[k] for k in ("task_index", "month", "ocean_missing", "cra5_missing",
                                           "ocean_duplicates", "cra5_duplicates")})
    sample = {}
    if ocean:
        sample["glorys"] = inspect_netcdf(next(iter(ocean.values()))[0]["path"])
    if en4:
        sample["en4"] = inspect_netcdf(next(iter(en4.values()))[0]["path"])
    if atmosphere:
        p = Path(next(iter(atmosphere.values()))[0]["path"])
        with p.open("rb") as f:
            sample["cra5_binary"] = {"source": source_record(p), "latent_header_big_endian": struct.unpack(">III", f.read(12))}
    atomic_json(output / "sample_headers.json", sample)
    atomic_json(output / "summary.json", {"configuration_sha256": fingerprint(cfg), "months": summary,
                                            "all_ocean_complete": all(not (x["ocean_missing"] or x["ocean_duplicates"]) for x in summary),
                                            "all_cra5_complete": all(not (x["cra5_missing"] or x["cra5_duplicates"]) for x in summary)})
    print(f"Inventory written: {output}; {len(summary)} month tasks", flush=True)


def read_manifest(cfg, month, product):
    path = Path(cfg["output_root"]) / "inventory" / f"{month}.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["configuration_sha256"] != fingerprint(cfg):
        raise RuntimeError("Inventory config differs; build a new inventory")
    if product in ("ocean", "cra5"):
        if manifest[f"{product}_duplicates"]:
            raise ValueError(f"Duplicate inputs for {month}: {manifest[f'{product}_duplicates']}")
        if manifest[f"{product}_missing"] and not cfg["allow_incomplete_month"]:
            raise ValueError(f"Incomplete {product} month {month}; see inventory")
    if not manifest[product]:
        raise FileNotFoundError(f"No {product} inputs for {month}")
    for row in manifest[product]:
        current = Path(row["path"]).stat()
        if current.st_size != row["bytes"] or current.st_mtime_ns != row["mtime_ns"]:
            raise RuntimeError(f"Source changed since inventory: {row['path']}")
    return manifest[product]
