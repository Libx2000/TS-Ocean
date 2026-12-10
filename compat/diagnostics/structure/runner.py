"""One resumable task per initialization, CPU process workers, no scheduler fanout."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import date
import multiprocessing as mp
import os
from pathlib import Path
import time
import uuid

import numpy as np
import pandas as pd
import xarray as xr

from .common import (atomic_json, baseline, digest, freeze_path, read_json, recipe, require_frozen,
                     sha256, writer_lock)
from .controls import apply_controls
from .metrics import grid_scores
from .observations import OBS_COLUMNS, profile_scores

_worker = {}


def runtime_versions():
    import gsw
    import netCDF4
    return {"numpy": np.__version__, "pandas": pd.__version__, "xarray": xr.__version__,
            "gsw": gsw.__version__, "netCDF4": netCDF4.__version__}


def selected_rows(store, bcfg, cfg, split, pilot=False):
    rows = [r for r in store.rows if r["split"] == split]
    if not rows:
        raise ValueError(f"No samples in {split}")
    origin = date.fromisoformat(rows[0]["day"]).toordinal()
    stride = bcfg["evaluation"]["initialization_stride_days"]
    rows = [r for r in rows if (date.fromisoformat(r["day"]).toordinal() - origin) % stride == 0]
    if pilot:
        ids = np.linspace(0, len(rows) - 1, min(len(rows), cfg["pilot"]["initializations"]), dtype=int)
        rows = [rows[i] for i in ids]
    return rows


def source_records(bcfg, row, leads):
    root = Path(bcfg["run_root"])
    paths = [root / "forecasts" / row["split"] / (row["day"] + ".nc")]
    cache = Path(bcfg["cache_root"])
    months = {row["day"][:7]}
    for lead in leads:
        target = row["targets"][bcfg["lead_days"].index(lead)]
        paths.append(Path(bcfg["prepared_root"]) / "en4" / f"en4_{target[:7]}.nc")
        months.add(target[:7])
    for month in months:
        paths.extend([cache / f"ocean_{month}.npy", cache / f"{month}.complete.json"])
    paths.append(cache / "cache_manifest.json")
    result = []
    for path in sorted(set(paths)):
        info = path.stat()
        result.append({"path": str(path), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns})
    return result


def _init_worker(cfg, bcfg, binding, output, pilot):
    baseline(cfg)
    from tsocean.cache import Store
    if binding["runtime"] != runtime_versions():
        raise RuntimeError("Worker scientific-library versions differ from the parent")
    _worker.update(cfg=cfg, bcfg=bcfg, binding=binding, output=Path(output), pilot=pilot,
                   store=Store(bcfg, verify_hashes=False))


def _csv(path, records, columns=None):
    temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
    pd.DataFrame(records, columns=columns).to_csv(temp, index=False, compression="gzip")
    os.replace(temp, path)


def _save_npz(path, values):
    temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(temp, path)


def _run_day(row):
    started = time.monotonic()
    cfg, bcfg, binding, store = [_worker[k] for k in ("cfg", "bcfg", "binding", "store")]
    date.fromisoformat(row["day"])  # reject malformed/path-like date labels
    output = _worker["output"] / "daily" / row["day"]
    output.mkdir(parents=True, exist_ok=True)
    leads = cfg["pilot"]["lead_days"] if _worker["pilot"] else cfg["lead_days"]
    sources = source_records(bcfg, row, leads)
    receipt = output / "complete.json"
    if receipt.exists():
        old = read_json(receipt)
        if old["binding"] != binding or old["sources"] != sources or old["leads"] != leads:
            raise RuntimeError(f"Existing day has a different source/recipe: {output}")
        for name, expected in old["files"].items():
            if sha256(output / name) != expected:
                raise RuntimeError(f"Corrupted day output: {output / name}")
        return {"day": row["day"], "reused": True, "seconds": 0.}
    z, y, x = [store.grid[k] for k in ("depth", "lat", "lon")]
    ids = [bcfg["ocean_variables"].index(k) for k in ("thetao", "so")]
    base = store.read(row["day"])[ids].transpose(0, 2, 3, 1).astype(float)
    grid_rows, diagnostic_rows, density_rows, obs_rows, correction_rows = [], [], [], [], []
    map_values = {}
    forecast_path = Path(bcfg["run_root"]) / "forecasts" / row["split"] / (row["day"] + ".nc")
    forecast_hash = sha256(forecast_path)
    with xr.open_dataset(forecast_path) as forecast:
        if (forecast.attrs.get("configuration_sha256") != cfg["expected_baseline_config_sha256"]
                or forecast.attrs.get("code_sha256") != cfg["expected_baseline_code_sha256"]
                or forecast.attrs.get("checkpoint_sha256") != binding["checkpoint_sha256"]
                or int(forecast.attrs.get("pilot_only", 1)) != int(cfg["explicit_synthetic_test"])):
            raise ValueError("Forecast recipe/checkpoint/pilot status does not match frozen baseline")
        for key, wanted in (("depth", z), ("lat", y), ("lon", x)):
            if not np.array_equal(forecast[key].values, wanted):
                raise ValueError(f"Forecast {key} differs from the committed cache")
        if (forecast.thetao.attrs.get("temperature_type") != "potential_temperature_surface_reference"
                or forecast.so.attrs.get("salinity_type") != "practical_salinity"):
            raise ValueError("Forecast T/S conventions are not explicitly supported")
        for lead in leads:
            target = row["targets"][bcfg["lead_days"].index(lead)]
            if str(forecast.target_day.sel(lead=lead).values.astype("datetime64[D]")) != target:
                raise ValueError("Forecast target date differs from cache sample index")
            raw = np.stack([forecast[v].sel(lead=lead).transpose("lat", "lon", "depth").values
                            for v in ("thetao", "so")]).astype(float)
            truth = store.read(target)[ids].transpose(0, 2, 3, 1).astype(float)
            controlled = apply_controls(*raw, z, y[:, None], x[None, :], cfg)
            fields = {m: (t, s) for m, (t, s, _) in controlled.items()}
            gr, dr, rr, maps = grid_scores(fields, truth, base, z, y, x, cfg, bcfg)
            pr = profile_scores(fields, truth, base, z, target, cfg, bcfg)
            metadata = {"initial_day": row["day"], "target_day": target, "lead": lead, "split": row["split"]}
            for destination, records in ((grid_rows, gr), (diagnostic_rows, dr), (density_rows, rr), (obs_rows, pr)):
                destination.extend([{**record, **metadata} for record in records])
            correction_rows.extend([{**metadata, "method": m, **record[2]} for m, record in controlled.items()])
            for key, value in maps.items():
                map_values.setdefault(key, []).append(value)
    if source_records(bcfg, row, leads) != sources:
        raise RuntimeError("Input files changed during the day; no completion receipt written")
    outputs = {}
    for name, records, columns in (("grid.csv.gz", grid_rows, None),
            ("diagnostics.csv.gz", diagnostic_rows, None), ("density_interventions.csv.gz", density_rows,
             None if density_rows else ["initial_day", "lead"]),
            ("profiles.csv.gz", obs_rows, [*OBS_COLUMNS, "split"]),
            ("correction_metadata.csv.gz", correction_rows, None)):
        path = output / name; _csv(path, records, columns); outputs[name] = sha256(path)
    if map_values:
        values = {key: np.stack(value) for key, value in map_values.items()}
        values.update(lead=np.array(leads, "int16"), lat=y, lon=x)
        path = output / "maps.npz"; _save_npz(path, values); outputs[path.name] = sha256(path)
    atomic_json(receipt, {"binding": binding, "sources": sources, "forecast_sha256": forecast_hash,
        "leads": leads, "files": outputs, "explicit_synthetic_test": cfg["explicit_synthetic_test"],
        "elapsed_seconds": time.monotonic() - started, "rows": {"grid": len(grid_rows), "profiles": len(obs_rows)}})
    return {"day": row["day"], "reused": False, "seconds": time.monotonic() - started}


def run(cfg, split="validation", pilot=False, workers=4, hours=22.):
    bcfg = baseline(cfg)
    if split == "validation" and not pilot and freeze_path(cfg).exists():
        raise ValueError("Validation design is already locked; preserve it and use a new output_root for a new recipe")
    from tsocean.cache import Store
    if split != "validation" and not pilot:
        require_frozen(cfg)
    store = Store(bcfg, verify_hashes=False)
    if store.meta["pilot_only"] and not cfg["explicit_synthetic_test"]:
        raise ValueError("A pilot cache cannot be relabeled as a formal structure experiment")
    manifest = read_json(Path(bcfg["run_root"]) / "run_manifest.json")
    cache_hash = sha256(Path(bcfg["cache_root"]) / "cache_manifest.json")
    if manifest["cache_manifest_sha256"] != cache_hash:
        raise ValueError("Baseline run is bound to a different cache")
    rows = selected_rows(store, bcfg, cfg, split, pilot)
    leads = cfg["pilot"]["lead_days"] if pilot else cfg["lead_days"]
    for row in rows:
        source_records(bcfg, row, leads)
    output = Path(cfg["output_root"]) / ("pilot" if pilot else split)
    binding = {**recipe(cfg, pilot), "baseline_manifest_sha256": sha256(Path(bcfg["run_root"]) / "run_manifest.json"),
        "cache_manifest_sha256": cache_hash, "checkpoint_sha256": sha256(Path(bcfg["run_root"]) / "checkpoints/best.pt"),
        "runtime": runtime_versions()}
    with writer_lock(cfg["output_root"]):
        experiment_manifest = {"configuration": cfg, "baseline_configuration": bcfg,
            **{k: v for k, v in binding.items() if k != "pilot_only"}}
        root_manifest = Path(cfg["output_root"]) / "experiment_manifest.json"
        if root_manifest.exists() and read_json(root_manifest) != experiment_manifest:
            raise ValueError("Existing experiment manifest differs; do not mix libraries/code/sources in one output_root")
        atomic_json(root_manifest, experiment_manifest)
        manifest_path = output / "recipe.json"
        if manifest_path.exists() and read_json(manifest_path) != binding:
            raise ValueError("Existing v2 output recipe differs; preserve it and use a new output_root")
        atomic_json(manifest_path, binding)
        started = time.monotonic(); done = []
        if workers == 1:
            _init_worker(cfg, bcfg, binding, output, pilot)
            for row in rows:
                if time.monotonic() - started >= hours * 3600:
                    break
                result = _run_day(row); done.append(result)
                print(f"STRUCTURE {split} {result}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                    initializer=_init_worker, initargs=(cfg, bcfg, binding, str(output), pilot)) as pool:
                iterator = iter(rows); pending = {}
                def submit_next():
                    if time.monotonic() - started >= hours * 3600:
                        return
                    row = next(iterator, None)
                    if row is not None:
                        pending[pool.submit(_run_day, row)] = row["day"]
                for _ in range(workers):
                    submit_next()
                while pending:
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        pending.pop(future); result = future.result(); done.append(result)
                        print(f"STRUCTURE {split} {result}", flush=True); submit_next()
        finished = len(done) == len(rows)
        status = {**recipe(cfg, pilot), "status": "finished" if finished else "checkpointed_budget",
            "split": split, "initializations_completed_this_run": len(done), "initializations_expected": len(rows),
            "explicit_synthetic_test": cfg["explicit_synthetic_test"],
            "elapsed_seconds": time.monotonic() - started, "scientific_acceptance": "manual_review_required",
            "source_integrity_scope": "cache manifest/receipts hashes and cached array size/mtime; forecast content hash; EN4 size/mtime"}
        # Summary before finished status: a terminal record never precedes its outputs.
        if finished:
            from .summarize import summarize
            summarize(cfg, output, rows)
            status["summary_files"] = {p.name: sha256(p) for p in output.iterdir()
                if p.is_file() and p.name != "status.json" and ".part." not in p.name}
            status["day_receipt_sha256"] = {r["day"]: sha256(output / "daily" / r["day"] / "complete.json") for r in rows}
        atomic_json(output / "status.json", status)
    return 0 if finished else 75
