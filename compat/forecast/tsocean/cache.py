"""Read prepared products, write resumable memory-mapped experiment inputs."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import uuid

import numpy as np
import xarray as xr

from .common import atomic_json, digest, gate, samples, sha256, writer_lock


def cache_spec(cfg):
    keys = ("prepared_root", "years", "splits", "history_days", "lead_days", "max_depth_m",
            "include_next_depth", "ocean_variables", "use_atmosphere", "atmosphere_variables", "allow_partial_prepared")
    return {k: cfg[k] for k in keys}


def save_npz(path, **fields):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
    with temp.open("wb") as stream:
        np.savez(stream, **fields)
    os.replace(temp, path)


def _record(path):
    p = Path(path); stat = p.stat()
    return {"path": str(p), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _month(task):
    cfg, month, indices, grid = task
    prepared, root = Path(cfg["prepared_root"]), Path(cfg["cache_root"])
    opath = prepared / "ocean" / f"ocean_{month}.nc"
    apath = prepared / "atmosphere_daily" / f"atmosphere_{month}.nc"
    receipt = root / (month + ".complete.json")
    source = [_record(opath)] + ([_record(apath)] if cfg["use_atmosphere"] else [])
    signature = digest(cache_spec(cfg))
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        if old["signature"] != signature or old["sources"] != source:
            raise RuntimeError(f"Cache source/recipe changed: {month}; use a new cache_root")
        for name, record in old["outputs"].items():
            if sha256(root / name) != record:
                raise RuntimeError(f"Corrupted cached array: {name}")
        return old
    outputs = {}
    with xr.open_dataset(opath) as ds:
        if ds.attrs.get("processing_complete") != 1:
            raise RuntimeError(f"Incomplete source {opath}")
        if not np.array_equal(ds.lat, grid["lat"]) or not np.array_equal(ds.lon, grid["lon"]):
            raise ValueError("Prepared horizontal grid varies across months")
        if not np.array_equal(ds.depth.values[indices], grid["depth"]):
            raise ValueError("Prepared vertical grid varies across months")
        days = [str(d) for d in ds.time.values.astype("datetime64[D]")]
        if len(set(days)) != len(days) or days != sorted(days):
            raise ValueError("Duplicate/nonmonotonic prepared day labels")
        first = np.datetime64(month + "-01", "D")
        following = (first.astype("datetime64[M]") + np.timedelta64(1, "M")).astype("datetime64[D]")
        expected_days = [str(d) for d in np.arange(first, following)]
        if not cfg["allow_partial_prepared"] and days != expected_days:
            raise ValueError(f"Prepared month does not contain all unique daily labels: {month}")
        arrays = {"ocean": np.stack([ds[v].isel(depth=indices).transpose("time", "depth", "lat", "lon").values
                                      for v in cfg["ocean_variables"]], axis=1).astype("float32")}
        if cfg["use_atmosphere"]:
            with xr.open_dataset(apath) as atm:
                atm = atm.sel(time=ds.time)
                if not np.array_equal(atm.lat, ds.lat) or not np.array_equal(atm.lon, ds.lon):
                    raise ValueError("Atmosphere/ocean grids differ")
                if not bool((atm.hour_count == 24).all()):
                    raise ValueError("Atmospheric day does not have 24 valid hours")
                arrays["atmosphere"] = np.stack([atm[v].transpose("time", "lat", "lon").values
                                                 for v in cfg["atmosphere_variables"]], axis=1).astype("float32")
        config_hash = ds.attrs["configuration_sha256"]
    for name, values in arrays.items():
        final = root / f"{name}_{month}.npy"
        if final.exists():
            # A prior interrupted commit is reused only after exact array equality.
            previous = np.load(final, mmap_mode="r", allow_pickle=False)
            if not np.array_equal(previous, values, equal_nan=True):
                raise RuntimeError(f"Unreceipted cache differs: {final}; preserve and inspect")
        else:
            temp = final.with_name(final.name + ".part." + uuid.uuid4().hex)
            with temp.open("wb") as stream:
                np.save(stream, values, allow_pickle=False)
            os.rename(temp, final)
        outputs[final.name] = sha256(final)
    output_records = {name: {k: v for k, v in _record(root / name).items() if k != "path"} for name in outputs}
    result = {"month": month, "days": days, "signature": signature, "sources": source, "output_records": output_records,
              "prepared_configuration_sha256": config_hash, "outputs": outputs}
    atomic_json(receipt, result)
    print(f"CACHE {month}: {len(days)} days", flush=True)
    return result


def build(cfg, workers=1, pilot=False):
    report = gate(cfg, pilot)
    prepared, root = Path(cfg["prepared_root"]), Path(cfg["cache_root"])
    with writer_lock(root, "cache"):
        signature = digest(cache_spec(cfg))
        norm_sources = [_record(prepared / "artifacts/training_ocean_statistics.nc")]
        if cfg["use_atmosphere"]:
            norm_sources.append(_record(prepared / "artifacts/training_atmosphere_statistics.nc"))
        meta_path = root / "cache_manifest.json"
        if meta_path.exists():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old["signature"] != signature:
                raise RuntimeError("Cache configuration differs; use a new cache_root")
            if old["normalization_sources"] != norm_sources:
                raise RuntimeError("Prepared normalization source changed; preserve this cache and use a new cache_root")
        paths = sorted((prepared / "ocean").glob("ocean_????-??.nc"))
        months = [p.stem[-7:] for p in paths if cfg["years"][0] <= int(p.stem[-7:-3]) <= cfg["years"][1]]
        expected = [f"{y}-{m:02d}" for y in range(cfg["years"][0], cfg["years"][1] + 1) for m in range(1, 13)]
        if not months or (not pilot and months != expected):
            raise RuntimeError("Missing prepared ocean months for requested years")
        with xr.open_dataset(prepared / "ocean" / f"ocean_{months[0]}.nc") as ds:
            z = ds.depth.values
            indices = np.flatnonzero(z <= cfg["max_depth_m"])
            if cfg["include_next_depth"] and len(indices) < len(z):
                indices = np.r_[indices, len(indices)]
            grid = {"depth": z[indices], "lat": ds.lat.values, "lon": ds.lon.values}
            prepared_hash = ds.attrs["configuration_sha256"]
        with xr.open_dataset(prepared / "artifacts/training_ocean_statistics.nc") as stats:
            if stats.attrs["configuration_sha256"] != prepared_hash:
                raise RuntimeError("Ocean normalization and prepared fields have different configurations")
            if json.loads(stats.attrs["training_years"]) != cfg["splits"]["train"]:
                raise RuntimeError("Prepared normalization does not match requested training years")
            fields = {}
            for suffix in ("mean", "std"):
                fields["ocean_" + suffix] = np.stack([stats[v + "_" + suffix].isel(depth=indices).values
                                                      for v in cfg["ocean_variables"]]).astype("float32")
            grid["wet_mask"] = stats.wet_mask_training_only.isel(depth=indices).values.astype(bool)
        if cfg["use_atmosphere"]:
            with xr.open_dataset(prepared / "artifacts/training_atmosphere_statistics.nc") as stats:
                if stats.attrs["configuration_sha256"] != prepared_hash or json.loads(stats.attrs["training_years"]) != cfg["splits"]["train"]:
                    raise RuntimeError("Atmosphere normalization configuration/training years differ")
                for suffix in ("mean", "std"):
                    fields["atmosphere_" + suffix] = np.array([stats[v + "_" + suffix].item()
                                                              for v in cfg["atmosphere_variables"]], "float32")
        for name, values in fields.items():
            if not np.isfinite(values).all():
                raise RuntimeError(f"Nonfinite training normalization: {name}")
            if name.endswith("std"):
                fields[name] = np.maximum(values, 1e-5)
        save_npz(root / "grid.npz", **grid)
        save_npz(root / "normalization.npz", **fields)
        tasks = [(cfg, month, indices, grid) for month in months]
        if workers == 1:
            records = [_month(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                records = list(pool.map(_month, tasks))
        if any(r["prepared_configuration_sha256"] != prepared_hash for r in records):
            raise RuntimeError("Mixed prepared configurations across months")
        days = [day for r in records for day in r["days"]]
        rows = samples(days, cfg)
        atomic_json(root / "sample_index.json", rows)
        atomic_json(meta_path, {"signature": signature, "spec": cache_spec(cfg), "months": months,
            "days": len(days), "samples": len(rows), "pilot_only": bool(pilot),
            "prepared_configuration_sha256": prepared_hash,
            "normalization_sources": norm_sources,
            "month_receipt_sha256": {m: sha256(root / (m + ".complete.json")) for m in months},
            "prepared_main_sources_accepted": report.get("prepared_all_main_sources_complete", False),
            "grid_sha256": sha256(root / "grid.npz"), "normalization_sha256": sha256(root / "normalization.npz")})
    return {"days": len(days), "samples": len(rows), "pilot_only": bool(pilot)}


class Store:
    def __init__(self, cfg, verify_hashes=True):
        self.cfg, self.root = cfg, Path(cfg["cache_root"])
        self.meta = json.loads((self.root / "cache_manifest.json").read_text(encoding="utf-8"))
        if self.meta["signature"] != digest(cache_spec(cfg)):
            raise RuntimeError("Cache signature mismatch")
        for name, key in (("grid", "grid_sha256"), ("normalization", "normalization_sha256")):
            if sha256(self.root / (name + ".npz")) != self.meta[key]:
                raise RuntimeError(f"Cache {name} changed after commit")
        with np.load(self.root / "grid.npz", allow_pickle=False) as a:
            self.grid = {k: a[k] for k in a.files}
        with np.load(self.root / "normalization.npz", allow_pickle=False) as a:
            self.norm = {k: a[k] for k in a.files}
        self.rows = json.loads((self.root / "sample_index.json").read_text(encoding="utf-8"))
        self.days = {}
        for month in self.meta["months"]:
            receipt = self.root / (month + ".complete.json")
            if sha256(receipt) != self.meta["month_receipt_sha256"][month]:
                raise RuntimeError(f"Cache month receipt changed: {month}")
            m = json.loads(receipt.read_text(encoding="utf-8"))
            for name, expected in m["output_records"].items():
                current = {k: v for k, v in _record(self.root / name).items() if k != "path"}
                if current != expected:
                    raise RuntimeError(f"Cached input changed after commit: {name}; rerun cache verification")
                if verify_hashes and sha256(self.root / name) != m["outputs"][name]:
                    raise RuntimeError(f"Cached input changed after commit: {name}; content hash differs")
            for i, day in enumerate(m["days"]):
                if day in self.days:
                    raise ValueError("Duplicate cached day")
                self.days[day] = (month, i)
        self._arrays = {}

    def read(self, day, product="ocean"):
        month, i = self.days[day]; key = (product, month)
        if key not in self._arrays:
            if len(self._arrays) >= 6:
                self._arrays.pop(next(iter(self._arrays)))
            self._arrays[key] = np.load(self.root / f"{product}_{month}.npy", mmap_mode="r", allow_pickle=False)
        return np.asarray(self._arrays[key][i])

    def __getstate__(self):
        return {**self.__dict__, "_arrays": {}}
