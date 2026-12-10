from __future__ import annotations
from contextlib import contextmanager
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
import uuid


def _config_error(path, details):
    return ValueError(
        f"Invalid experiment config: {path}\n{details}\n"
        "Use experiments_v1/configs/hpc.json (NOT preprocessing_v1/configs/hpc.json). "
        "Select it with --config or TS_EXP_CONFIG; the legacy TS_CONFIG belongs to preprocessing. "
        "Do not invent missing train/validation/test splits."
    )


def load_config(path, _stack=()):
    path = Path(path).resolve()
    if path in _stack:
        raise _config_error(path, "Circular extends configuration detected")
    try:
        c = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise _config_error(path, f"Invalid JSON at line {exc.lineno}: {exc.msg}") from exc
    if not isinstance(c, dict):
        raise _config_error(path, "Top-level JSON value must be an object")
    if "extends" in c:
        parent = c.pop("extends")
        if not isinstance(parent, str) or not parent:
            raise _config_error(path, "extends must be a nonempty configuration path")
        base = load_config(path.parent / parent, (*_stack, path))
        for k, v in c.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k].update(v)
            else:
                base[k] = v
        c = base
    required = {
        "schema_version", "prepared_root", "cache_root", "run_root", "years", "splits",
        "history_days", "lead_days", "max_depth_m", "include_next_depth", "core_region",
        "ocean_variables", "use_atmosphere", "atmosphere_variables", "physics",
        "legacy_depths_m", "audit", "training", "evaluation", "allow_partial_prepared",
    }
    missing = sorted(required - c.keys())
    if missing:
        hint = " This looks like a preprocessing configuration." if any(
            k in c for k in ("glorys_root", "cra5_root", "output_root", "train_years")) else ""
        raise _config_error(path, f"Missing required keys: {', '.join(missing)}.{hint}")
    for key in ("splits", "core_region", "physics", "audit", "training", "evaluation"):
        if not isinstance(c[key], dict):
            raise _config_error(path, f"{key} must be a JSON object")
    missing_splits = {"train", "validation", "test_seen", "later_seen"} - c["splits"].keys()
    if missing_splits:
        raise _config_error(path, "Missing split groups: " + ", ".join(sorted(missing_splits)))
    occupied = []
    for name, interval in c["splits"].items():
        if not isinstance(interval, list) or len(interval) != 2 or any(type(x) is not int for x in interval):
            raise _config_error(path, f"splits.{name} must contain exactly two integer years")
        low, high = interval
        if low > high or set(range(low, high + 1)) & set(occupied):
            raise _config_error(path, "Splits must be disjoint year ranges")
        occupied.extend(range(low, high + 1))
    leads = c["lead_days"]
    if (not isinstance(leads, list) or not leads or any(type(x) is not int or x <= 0 for x in leads)
            or len(set(leads)) != len(leads)):
        raise _config_error(path, "Lead days must be positive and unique integers")
    for key in ("prepared_root", "cache_root", "run_root"):
        if not isinstance(c[key], str) or not c[key].strip():
            raise _config_error(path, f"{key} must be a nonempty path")
        if not Path(c[key]).is_absolute():
            c[key] = str((path.parent / c[key]).resolve())
    p, cache, run = [Path(c[k]).resolve() for k in ("prepared_root", "cache_root", "run_root")]
    if p == cache or p in cache.parents or p == run or p in run.parents:
        raise ValueError("Experiment outputs must not be written inside prepared source data")
    return c


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    files = list(Path(__file__).parent.glob("*.py")) + list((root / "vendor/ts_ocean_data").glob("*.py"))
    for p in sorted(files):
        h.update(str(p.relative_to(root)).replace("\\", "/").encode()); h.update(p.read_bytes())
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def finite_json(obj):
    import numpy as np
    if isinstance(obj, dict):
        return {str(k): finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [finite_json(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def split_for(day, cfg):
    year = int(str(day)[:4])
    return next((k for k, (a, b) in cfg["splits"].items() if a <= year <= b), None)


def samples(days, cfg):
    """Keep all history/targets within the same split, including year boundaries."""
    have = set(days); result = []
    for day in sorted(days):
        d = date.fromisoformat(day); group = split_for(day, cfg)
        history = [(d - timedelta(days=i)).isoformat() for i in reversed(range(cfg["history_days"]))]
        targets = [(d + timedelta(days=k)).isoformat() for k in cfg["lead_days"]]
        if group and all(x in have and split_for(x, cfg) == group for x in history + targets):
            result.append({"day": day, "initialization_time": (d + timedelta(days=1)).isoformat() + "T00:00:00",
                           "split": group, "history": history, "targets": targets})
    return result


@contextmanager
def writer_lock(directory, name):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("." + name + ".lock")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump({"pid": os.getpid(), "job_id": os.environ.get("SLURM_JOB_ID", "local")}, stream)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def gate(cfg, pilot=False):
    """Do not equate a user-reported finished job with an accepted data audit."""
    root = Path(cfg["prepared_root"])
    report = json.loads((root / "qc/final_audit.json").read_text(encoding="utf-8"))
    if cfg["allow_partial_prepared"]:
        if not pilot:
            raise RuntimeError("Partial/local data only permitted with explicit --pilot")
    elif not report.get("prepared_all_main_sources_complete") or report.get("problems"):
        raise RuntimeError("Prepared-data final audit is incomplete; inspect qc/final_audit.json")
    for path in (root / "artifacts/training_ocean_statistics.nc",):
        if not path.exists():
            raise FileNotFoundError(path)
    if cfg["use_atmosphere"] and not (root / "artifacts/training_atmosphere_statistics.nc").exists():
        raise FileNotFoundError("Missing training-only atmosphere normalization")
    return report


def bind(directory, cfg, name, extra=None):
    """Immutable configuration/code binding; continuation never mixes recipes."""
    path = Path(directory) / (name + ".json")
    meta = {"configuration_sha256": digest(cfg), "code_sha256": code_hash(), "config": cfg, **(extra or {})}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        for key in ("configuration_sha256", "code_sha256", *(extra or {}).keys()):
            if old[key] != meta[key]:
                raise RuntimeError(f"Existing {name} has a different {key}; use a new output directory")
    else:
        atomic_json(path, meta)
    return meta
