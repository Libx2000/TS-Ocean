"""Standard-library configuration/provenance checks, including before yhbatch."""
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import uuid

METHODS = ("raw", "joint", "joint_half", "CT_only", "SA_only", "mixing", "matched_smooth")


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    def bad(value):
        raise ValueError(f"Nonfinite JSON literal: {value}")
    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Nonfinite JSON number")
        return result
    path = Path(path)
    if path.stat().st_size > 16 * 1024 ** 2:
        raise ValueError(f"JSON exceeds metadata size limit: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique, parse_constant=bad, parse_float=finite_float)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash():
    root = Path(__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        h.update(path.name.encode()); h.update(path.read_bytes())
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def load_config(path):
    path = Path(path).resolve(); cfg = read_json(path)
    required = ("schema_version", "baseline_package", "baseline_config", "output_root",
                "expected_baseline_code_sha256", "expected_baseline_config_sha256", "lead_days",
                "temperature_thresholds_c", "primary_temperature_threshold_c", "negative_N2_thresholds_s2",
                "depth_bands_m", "subregions", "methods", "repair", "smoothing", "bootstrap", "pilot",
                "save_maps", "diagnostic_oracles", "explicit_synthetic_test")
    if not isinstance(cfg, dict) or any(k not in cfg for k in required):
        raise ValueError("Use experiments_v2/configs/hpc.json, not a preprocessing or v1 training config")
    if cfg["schema_version"] != 2 or tuple(cfg["methods"]) != METHODS:
        raise ValueError("This release fixes the seven control methods; create a separate recipe to change the design")
    sections = {"repair": ("ct_scale_c", "sa_scale_gkg", "negative_tolerance_s2", "max_iterations", "step_limit_scale", "max_ct_change_c", "max_sa_change_gkg"),
                "smoothing": ("bracket_iterations", "bisection_iterations", "relative_tolerance"),
                "bootstrap": ("replicates", "primary_replicates", "block_days", "seed"),
                "pilot": ("initializations", "lead_days"), "subregions": ()}
    for section, keys in sections.items():
        if not isinstance(cfg[section], dict) or any(k not in cfg[section] for k in keys):
            raise ValueError(f"Missing or malformed {section} settings; do not invent the scientific recipe")
    for key in ("baseline_package", "baseline_config", "output_root"):
        p = Path(cfg[key]); cfg[key] = str(p if p.is_absolute() else (path.parent / p).resolve())
    leads = cfg["lead_days"]
    if not leads or any(type(x) is not int or x <= 0 for x in leads) or len(set(leads)) != len(leads):
        raise ValueError("Lead days must be unique positive integers")
    if cfg["primary_temperature_threshold_c"] not in cfg["temperature_thresholds_c"]:
        raise ValueError("Primary layer threshold must be included in sensitivity thresholds")
    if (not cfg["temperature_thresholds_c"] or any(type(x) not in (int, float) or x <= 0 for x in cfg["temperature_thresholds_c"])
            or len(set(cfg["temperature_thresholds_c"])) != len(cfg["temperature_thresholds_c"])):
        raise ValueError("Layer thresholds must be distinct positive numbers")
    if any(x < 0 for x in cfg["negative_N2_thresholds_s2"]):
        raise ValueError("N2 thresholds are nonnegative magnitudes; tests use N2 < -threshold")
    if any(len(x) != 2 or x[0] < 0 or x[1] <= x[0] for x in cfg["depth_bands_m"]):
        raise ValueError("Depth bands need increasing nonnegative endpoints")
    if cfg["repair"]["ct_scale_c"] <= 0 or cfg["repair"]["sa_scale_gkg"] <= 0:
        raise ValueError("Repair scales must be positive")
    for key in ("max_iterations",):
        if type(cfg["repair"][key]) is not int or cfg["repair"][key] <= 0:
            raise ValueError("Iteration budget must be a positive integer")
    if cfg["bootstrap"]["replicates"] < 10 or cfg["bootstrap"]["block_days"] <= 0:
        raise ValueError("Invalid block bootstrap settings")
    if cfg["bootstrap"]["primary_replicates"] < cfg["bootstrap"]["replicates"]:
        raise ValueError("Primary bootstrap budget cannot be smaller than exploratory budget")
    if (not set(cfg["pilot"]["lead_days"]).issubset(leads) or not cfg["pilot"]["lead_days"]
            or type(cfg["pilot"]["initializations"]) is not int or cfg["pilot"]["initializations"] <= 0):
        raise ValueError("Pilot must use a positive initialization count and a nonempty subset of declared leads")
    for key in ("save_maps", "diagnostic_oracles", "explicit_synthetic_test"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be an explicit boolean")
    for key in ("negative_tolerance_s2", "step_limit_scale", "max_ct_change_c", "max_sa_change_gkg"):
        if type(cfg["repair"][key]) not in (int, float) or cfg["repair"][key] <= 0:
            raise ValueError(f"repair.{key} must be positive")
    for key in ("bracket_iterations", "bisection_iterations"):
        if type(cfg["smoothing"][key]) is not int or cfg["smoothing"][key] < 1:
            raise ValueError(f"smoothing.{key} must be a positive integer")
    if not 0 < cfg["smoothing"]["relative_tolerance"] < 1:
        raise ValueError("Smoothing amplitude tolerance must lie between 0 and 1")
    return cfg


def baseline(cfg):
    package = Path(cfg["baseline_package"]).resolve()
    if not (package / "tsocean/common.py").is_file():
        raise FileNotFoundError(f"Frozen v1 package missing: {package}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(package / "vendor")); sys.path.insert(0, str(package))
    module = importlib.import_module("tsocean.common")
    if Path(module.__file__).resolve().parent.parent != package:
        raise RuntimeError("A different tsocean package is already imported; use a fresh process")
    b = module.load_config(cfg["baseline_config"])
    if module.code_hash() != cfg["expected_baseline_code_sha256"]:
        raise RuntimeError("Frozen v1 core differs; do not edit old code or relabel old outputs")
    if module.digest(b) != cfg["expected_baseline_config_sha256"]:
        raise RuntimeError("Frozen baseline config differs from the selected experiment")
    output = Path(cfg["output_root"]).resolve()
    for protected in (package, Path(b["run_root"]).resolve(), Path(b["cache_root"]).resolve(), Path(b["prepared_root"]).resolve()):
        if output == protected or protected in output.parents or output in protected.parents:
            raise ValueError("v2 output must be separate from v1 code, prepared data, cache and run outputs")
    if not set(cfg["lead_days"]).issubset(b["lead_days"]):
        raise ValueError("Requested leads not in frozen baseline forecasts")
    bounds = sorted(cfg["subregions"].values())
    if (any(len(v) != 2 or v[0] >= v[1] or v[0] < b["core_region"]["west"] or v[1] > b["core_region"]["east"] for v in bounds)
            or any(bounds[i][1] > bounds[i + 1][0] for i in range(len(bounds) - 1))):
        raise ValueError("Geographic subregions must not overlap or exceed the frozen core")
    if not cfg["explicit_synthetic_test"]:
        if b["allow_partial_prepared"]:
            raise ValueError("Formal structure experiments require complete prepared data")
        status = read_json(Path(b["run_root"]) / "training_status.json")
        manifest = read_json(Path(b["run_root"]) / "run_manifest.json")
        if status.get("status") != "finished" or status.get("pilot_only") is not False:
            raise ValueError("Finish the formal baseline training before this experiment")
        if (manifest.get("configuration_sha256") != module.digest(b)
                or manifest.get("code_sha256") != module.code_hash() or manifest.get("pilot_only") is not False):
            raise ValueError("Baseline run manifest/config/core do not match")
    return b


@contextmanager
def writer_lock(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    path = root / ".structure.lock"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump({"pid": os.getpid(), "job": os.environ.get("SLURM_JOB_ID", "local")}, stream)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def recipe(cfg, pilot=False):
    return {"configuration_sha256": digest(cfg), "code_sha256": code_hash(), "pilot_only": bool(pilot)}


def freeze_path(cfg):
    return Path(cfg["output_root"]) / "design_lock.json"


def require_frozen(cfg):
    lock = read_json(freeze_path(cfg))
    if any(lock.get(k) != v for k, v in recipe(cfg).items()):
        raise ValueError("Design lock differs from this formal config/code; preserve old outputs")
    status = Path(cfg["output_root"]) / "validation/status.json"
    if sha256(status) != lock["validation_status_sha256"]:
        raise ValueError("Validation status changed after design lock")
    info = read_json(status)
    for name, expected in info.get("summary_files", {}).items():
        if sha256(status.parent / name) != expected:
            raise ValueError("Validation summary changed after design lock")
    for day, expected in info.get("day_receipt_sha256", {}).items():
        if sha256(status.parent / "daily" / day / "complete.json") != expected:
            raise ValueError("Validation daily receipt changed after design lock")
    return lock
