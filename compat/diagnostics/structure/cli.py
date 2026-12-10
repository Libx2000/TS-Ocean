"""Human-controlled stage entry points; no automatic scientific approval."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import zipfile

from .common import (atomic_json, baseline, code_hash, freeze_path, load_config,
                     read_json, recipe, require_frozen, sha256, writer_lock)


def verify_status(cfg, split):
    directory = Path(cfg["output_root"]) / split
    info = read_json(directory / "status.json")
    if info.get("status") != "finished" or any(info.get(k) != v for k, v in recipe(cfg).items()):
        raise ValueError(f"Complete formal {split} with this exact config/code first")
    for name, expected in info["summary_files"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Summary changed after completion: {directory / name}")
    for day, expected in info["day_receipt_sha256"].items():
        if sha256(directory / "daily" / day / "complete.json") != expected:
            raise ValueError("Daily receipt changed after phase completion")
    return info


def freeze(cfg, acknowledged=False):
    if not acknowledged:
        raise ValueError("Read validation comparisons/censoring/control failures; explicitly pass --acknowledge-validation")
    if cfg["explicit_synthetic_test"]:
        raise ValueError("Synthetic tests cannot authorize formal replication")
    with writer_lock(cfg["output_root"]):
        verify_status(cfg, "validation")
        path = freeze_path(cfg)
        lock = {**recipe(cfg), "validation_status_sha256": sha256(path.parent / "validation/status.json"),
                "meaning": "author reviewed design and agrees to report all controls/failures; NOT scientific success",
                "selection_period": "2018 only", "seen_replication_periods": ["2019-2020", "2021-2023"]}
        if path.exists() and read_json(path) != lock:
            raise ValueError("A different design lock exists; do not overwrite")
        atomic_json(path, lock)
    return lock


def report(cfg):
    import pandas as pd
    frames = []
    with writer_lock(cfg["output_root"]):
        for split in ("validation", "test_seen", "later_seen"):
            if not (Path(cfg["output_root"]) / split / "status.json").exists():
                continue
            verify_status(cfg, split)
            if split != "validation":
                require_frozen(cfg)
            frame = pd.read_csv(Path(cfg["output_root"]) / split / "paired_comparisons.csv")
            frame.insert(0, "split", split); frames.append(frame)
        if not frames:
            raise ValueError("No completed formal phase to report; pilot is not a paper result")
        output = Path(cfg["output_root"]) / "cross_period_comparisons.csv"
        pd.concat(frames, ignore_index=True).to_csv(output, index=False)
        return {"status": "report_written", "phases": len(frames), "path": str(output), "scientific_acceptance": "manual"}


def _export_light(cfg):
    root = Path(cfg["output_root"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = root / f"light_results_{stamp}.zip"
    if archive.exists():
        raise FileExistsError("Export already exists; preserve it and retry in a later second")
    files = []
    for name in ("experiment_manifest.json", "design_lock.json", "cross_period_comparisons.csv"):
        if (root / name).is_file():
            files.append(root / name)
    for split in ("pilot", "validation", "test_seen", "later_seen"):
        folder = root / split
        if not folder.exists():
            continue
        files.extend(p for p in folder.iterdir() if p.is_file() and p.suffix in (".json", ".csv"))
    if not files:
        raise ValueError("No compact results found")
    if any(path.stat().st_size > 64 * 1024 ** 2 for path in files):
        raise ValueError("Unexpectedly large summary; do not accidentally export fields")
    temp = archive.with_suffix(".zip.part")
    with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(files):
            stream.write(path, path.relative_to(root).as_posix())
    os.replace(temp, archive)
    return {"path": str(archive), "bytes": archive.stat().st_size, "files": len(files),
            "excludes": ["daily fields/tables", "maps", "models", "prepared data", "credentials"]}


def export_light(cfg):
    with writer_lock(cfg["output_root"]):
        return _export_light(cfg)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "pilot", "validation", "freeze", "test", "later", "report", "verify-cache", "export"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hours", type=float, default=22.)
    parser.add_argument("--acknowledge-validation", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.workers < 1 or not math.isfinite(args.hours) or args.hours <= 0:
            raise ValueError("Workers and runtime budget must be positive")
        cfg = load_config(args.config); bcfg = baseline(cfg)
        if args.stage == "check":
            print(json.dumps({"status": "metadata_ready", "config": str(Path(args.config).resolve()),
                "baseline_run": bcfg["run_root"], "output_root": cfg["output_root"], "code_sha256": code_hash(),
                "scope": "Small metadata only; forecast inventory, content and numerical controls checked inside job"}))
            return 0
        if args.stage in ("pilot", "validation", "test", "later"):
            from .runner import run
            split = {"pilot": "validation", "validation": "validation", "test": "test_seen", "later": "later_seen"}[args.stage]
            return run(cfg, split, args.stage == "pilot", args.workers, args.hours)
        if args.stage == "freeze":
            result = freeze(cfg, args.acknowledge_validation)
        elif args.stage == "report":
            result = report(cfg)
        elif args.stage == "verify-cache":
            from tsocean.cache import Store
            Store(bcfg, verify_hashes=True)
            result = {"status": "cache_content_verified", "cache_root": bcfg["cache_root"]}
        else:
            result = export_light(cfg)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False)); return 0
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"TS-Ocean structure stage stopped: {exc}\nNo automatic approval or cleanup performed.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
