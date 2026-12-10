"""One job, internal CPU multiprocessing and one persistent decoder per GPU.

Launch with: python -u -m ts_ocean_batch.cli --config ... --cpus 16 --gpus 1
No submission command is executed from Python. CUDA workers always use spawn.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import sys
import time
import traceback

from .resources import allocation, estimate


def wrapper_hash():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode()); h.update(path.read_bytes())
    return h.hexdigest()


def cpu_month(cfg, month):
    from ts_ocean_data.ocean import process_ocean
    from ts_ocean_data.en4 import process_en4
    start = time.monotonic()
    process_ocean(cfg, month)
    process_en4(cfg, month)
    if cfg.get("flux_root"):
        from ts_ocean_data.fluxes import process_fluxes
        process_fluxes(cfg, month)
    return {"month": month, "cpu_seconds": time.monotonic() - start}


def install_caches(forcing):
    """Per-process caches only; original formulas, tensors and precision unchanged."""
    init, digest, overlap, manifest = (forcing.init_offline_decoder, forcing.sha256,
                                      forcing.overlap_weights, forcing.read_manifest)
    models, hashes, weights, manifests = {}, {}, {}, {}

    def cached_init(cfg, device):
        from ts_ocean_data.common import fingerprint
        watched = [cfg[k] for k in ("cra5_checkpoint",) if cfg.get(k)]
        if cfg.get("cra5_code_root"):
            watched.append(Path(cfg["cra5_code_root"]) / "cra5/api/cra5_api.py")
        identity = tuple((str(p), Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in watched)
        key = (fingerprint(cfg), device, identity)
        if models and key not in models:
            raise RuntimeError("Decoder config/checkpoint/API changed while model was resident; refusing mixed output")
        if key not in models:
            models[key] = init(cfg, device)
        return models[key]

    def cached_hash(path):
        p = Path(path); stat = p.stat()
        key = (str(p.resolve()), stat.st_size, stat.st_mtime_ns)
        if key not in hashes:
            hashes[key] = digest(p)
        return hashes[key]

    def cached_overlap(source, target, latitude=False):
        key = (tuple(source), tuple(target), latitude)
        if key not in weights:
            weights[key] = overlap(source, target, latitude)
            weights[key].setflags(write=False)
        return weights[key]

    def cached_manifest(cfg, month, product):
        from ts_ocean_data.common import fingerprint
        key = (fingerprint(cfg), month, product)
        if key not in manifests:
            manifests.clear()  # Retain only one month; source stats checked once/month.
            manifests[key] = manifest(cfg, month, product)
        return manifests[key]

    forcing.init_offline_decoder = cached_init
    forcing.sha256 = cached_hash
    forcing.overlap_weights = cached_overlap
    forcing.read_manifest = cached_manifest


class ProgressOutput:
    """Throttle core per-hour output while keeping all errors/model messages."""
    def __init__(self, stream, gpu):
        self.stream, self.gpu, self.pending = stream, gpu, ""

    def write(self, value):
        self.pending += value
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            match = re.match(r"CRA5 .* (\d+\.\d+)s \[(\d+)/(\d+)\]$", line)
            if not match or int(match[2]) in (1, 24):
                self.stream.write(f"[GPU {self.gpu}] {line}\n")
        return len(value)

    def flush(self):
        self.stream.flush()


def gpu_worker(rank, cfg, work, events, threads, stop_at, code_hash):
    try:
        import torch
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        if rank >= torch.cuda.device_count():
            raise RuntimeError(f"Requested GPU {rank} not visible inside this allocation")
        torch.cuda.set_device(rank)
        from ts_ocean_data import forcing
        from .merge import ensure_day, paths, merge_month
        install_caches(forcing)
        # Load + warm CUDA only when the first missing day actually needs decoding.
        while True:
            month = work.get()
            if month is None:
                break
            rows = sorted(forcing.read_manifest(cfg, month, "cra5"), key=lambda r: r["time"])
            days = sorted({r["time"][:10] for r in rows})
            times = []
            for day in days:
                sources = [{k: v for k, v in r.items() if k != "time"}
                           for r in rows if r["time"].startswith(day)]
                for source in sources:
                    if "bytes" in source and "mtime_ns" in source:
                        stat = Path(source["path"]).stat()
                        if stat.st_size != source["bytes"] or stat.st_mtime_ns != source["mtime_ns"]:
                            raise RuntimeError(f"CRA5 source changed during run: {source['path']}")
                if ensure_day(cfg, month, day, sources):
                    events.put({"kind": "day", "gpu": rank, "day": day, "seconds": None})
                    continue
                guard = max(300, 1.25 * max(times, default=0))
                if time.monotonic() + guard >= stop_at:
                    events.put({"kind": "budget_stop", "gpu": rank, "day": day})
                    return
                start = time.monotonic()
                with redirect_stdout(ProgressOutput(sys.stdout, rank)):
                    forcing.process_cra5(cfg, month, device="cuda", start=day, end=day)
                elapsed = time.monotonic() - start
                times.append(elapsed)
                # process_cra5 already writes hashes/provenance before returning.
                events.put({"kind": "day", "gpu": rank, "day": day, "seconds": elapsed})
            if time.monotonic() + 120 >= stop_at:
                events.put({"kind": "budget_stop", "gpu": rank, "month": month})
                return
            merge_start = time.monotonic()
            merge_month(cfg, month, days, rows, code_hash)
            events.put({"kind": "month", "gpu": rank, "month": month,
                        "merge_seconds": time.monotonic() - merge_start})
        events.put({"kind": "worker_done", "gpu": rank})
    except BaseException:
        events.put({"kind": "error", "gpu": rank, "traceback": traceback.format_exc()})
        raise


def inventory_and_months(cfg):
    from ts_ocean_data.inventory import build_inventory
    from ts_ocean_data.common import fingerprint
    root = Path(cfg["output_root"])
    summary = root / "inventory" / "summary.json"
    if not summary.exists():
        build_inventory(cfg)
    info = json.loads(summary.read_text(encoding="utf-8"))
    if info["configuration_sha256"] != fingerprint(cfg):
        raise RuntimeError("Existing inventory has different config; use its original config or a new output_root")
    months = [f"{y}-{m:02d}" for y in range(cfg["years"][0], cfg["years"][1] + 1) for m in range(1, 13)]
    # Check all manifests BEFORE any expensive processing. Source stat freshness
    # is additionally checked by each core processor when consuming that month.
    for month in months:
        data = json.loads((root / "inventory" / f"{month}.json").read_text(encoding="utf-8"))
        if data["configuration_sha256"] != fingerprint(cfg):
            raise RuntimeError(f"Inventory configuration mismatch: {month}")
        if any(data[k] for k in ("ocean_missing", "cra5_missing", "ocean_duplicates", "cra5_duplicates")):
            raise RuntimeError(f"Incomplete/duplicate raw data in {month}; see inventory/{month}.json")
        if len(data["en4"]) != 1:
            raise RuntimeError(f"Need exactly one selected EN4 version for {month}")
    return months


def execute(args):
    from ts_ocean_data.common import atomic_json, completed, load_config, fingerprint, pipeline_code_hash
    from ts_ocean_data.finalize import finalize
    from .merge import paths
    cfg = load_config(args.config)
    if cfg.get("allow_incomplete_month"):
        raise ValueError("Single-job full processing refuses allow_incomplete_month=true")
    if not os.environ.get("SLURM_JOB_ID") and not args.allow_local:
        raise RuntimeError("Run inside the yhbatch allocation, not on a shared login node")
    resources = allocation(args.cpus, args.gpus, args.cpu_workers)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < resources["gpu_workers"]:
        raise RuntimeError("Allocated/visible CUDA device count is below TS_GPUS; stop before CPU preparation")
    root = Path(cfg["output_root"]); root.mkdir(parents=True, exist_ok=True)
    # One active writer per output root, shared with old array scripts by policy.
    # A scheduler kill may leave this marker. Never remove it automatically.
    lock = root / ".single_job.lock"
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"job_id": os.environ.get("SLURM_JOB_ID", "local"), "pid": os.getpid(),
                   "utc": datetime.now(timezone.utc).isoformat()}, f)
    state = {"status": "running", "resources": resources, "configuration_sha256": fingerprint(cfg),
             "pipeline_code_sha256": pipeline_code_hash(), "wrapper_sha256": wrapper_hash(),
             "utc_started": datetime.now(timezone.utc).isoformat(), "cpu_months_finished": 0,
             "cra5_days_finished_this_run": 0, "gpu_timings_seconds_per_day": [],
             "cra5_months_finished_this_run": 0, "merge_seconds": [],
             "free_disk_gib_at_start": round(shutil.disk_usage(root).free / 1024 ** 3, 2),
             "deadline_guaranteed": False, "real_gpu_validation": "pending_on_this_allocation"}
    progress = root / "qc" / "single_job_progress.json"
    started = time.monotonic(); deadline = started + args.hours * 3600
    stop_at = deadline - args.final_reserve_hours * 3600
    children = []
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Scheduler signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        atomic_json(progress, state)
        print(json.dumps(resources, ensure_ascii=False), flush=True)
        months = inventory_and_months(cfg)
        ctx = mp.get_context("spawn")
        # Bounded CPU futures: no unbounded month submissions or nested jobs.
        state["phase"] = "ocean_en4_parallel"
        with ProcessPoolExecutor(max_workers=resources["cpu_workers"], mp_context=ctx) as pool:
            iterator = iter(months); pending = {}
            def fill():
                while len(pending) < resources["cpu_workers"] and time.monotonic() < stop_at - 300:
                    month = next(iterator, None)
                    if month is None:
                        break
                    pending[pool.submit(cpu_month, cfg, month)] = month
            fill()
            while pending:
                done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for future in done:
                    result = future.result(); del pending[future]
                    state["cpu_months_finished"] += 1
                    print("CPU_MONTH " + json.dumps(result), flush=True)
                state["elapsed_hours"] = (time.monotonic() - started) / 3600
                atomic_json(progress, state); fill()
        if state["cpu_months_finished"] != len(months):
            state["status"] = "incomplete_budget"; return 75
        state["phase"] = "cra5_persistent_gpu"
        work, events = ctx.Queue(), ctx.Queue()
        remaining_days, remaining_months = 0, 0
        for month in months:
            if all(completed(p, cfg) and Path(str(p) + ".provenance.json").exists() for p in paths(cfg, month)):
                continue
            work.put(month)
            remaining_months += 1
            # Upper estimate includes already completed daily shards; it becomes
            # more accurate as checkpoint skips are reported by workers.
            from ts_ocean_data.common import month_days
            remaining_days += len(month_days(month))
        for _ in range(resources["gpu_workers"]):
            work.put(None)
        for rank in range(resources["gpu_workers"]):
            worker = ctx.Process(target=gpu_worker, args=(rank, cfg, work, events,
                resources["gpu_cpu_threads"], stop_at, state["wrapper_sha256"]))
            worker.start(); children.append(worker)
        failed = False
        while True:
            try:
                event = events.get(timeout=15)
            except queue.Empty:
                if not any(p.is_alive() for p in children):
                    break
                atomic_json(progress, state); continue
            if event["kind"] == "error":
                raise RuntimeError(event["traceback"])
            if event["kind"] == "budget_stop":
                failed = True
            if event["kind"] == "day":
                remaining_days -= 1
                state["cra5_days_finished_this_run"] += 1
                if event["seconds"] is not None:
                    state["gpu_timings_seconds_per_day"].append(event["seconds"])
                    state["real_gpu_validation"] = "real_full_day_decode_completed"
                state["eta"] = estimate(remaining_days, state["gpu_timings_seconds_per_day"],
                    resources["gpu_workers"], deadline - time.monotonic(), args.final_reserve_hours * 3600,
                    remaining_months, state["merge_seconds"])
                print("CRA5_DAY " + json.dumps(event) + " ETA " + json.dumps(state["eta"]), flush=True)
            if event["kind"] == "month":
                remaining_months -= 1
                state["cra5_months_finished_this_run"] += 1
                state["merge_seconds"].append(event["merge_seconds"])
            state["elapsed_hours"] = (time.monotonic() - started) / 3600
            atomic_json(progress, state)
        for worker in children:
            worker.join()
            failed |= worker.exitcode != 0
        if failed or remaining_days or remaining_months:
            state["status"] = "incomplete_budget" if not failed else "incomplete_workers_or_budget"
            return 75
        state["phase"] = "daily_statistics_index_audit"
        atomic_json(progress, state)
        # Reserve is a planning budget, NOT a measured guarantee. Scheduler wall
        # time remains the hard stop if finalisation itself exceeds the reserve.
        audit = finalize(cfg, verify_hashes=args.verify_hashes)
        state["status"] = "complete" if audit["prepared_all_main_sources_complete"] else "audit_failed"
        state["full_heat_freshwater_E5_ready"] = audit["full_heat_freshwater_E5_ready"]
        return 0 if state["status"] == "complete" else 1
    except BaseException:
        state["status"] = "failed_or_interrupted"
        state["error"] = traceback.format_exc()
        raise
    finally:
        for worker in children:
            if worker.is_alive():
                worker.terminate()
        for worker in children:
            worker.join(timeout=10)
        state["elapsed_hours"] = (time.monotonic() - started) / 3600
        atomic_json(progress, state)
        lock.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--cpus", type=int, required=True)
    p.add_argument("--gpus", type=int, required=True)
    p.add_argument("--cpu-workers", type=int, default=0)
    p.add_argument("--hours", type=float, default=23.75,
                   help="Inside Python; leave 15 minutes of the scheduler 24h for startup/shutdown")
    p.add_argument("--final-reserve-hours", type=float, default=2)
    p.add_argument("--verify-hashes", action="store_true", help="Extra full monthly reread during final audit")
    p.add_argument("--allow-local", action="store_true", help="Developer diagnostics only; GPU still required")
    args = p.parse_args()
    if not 0 < args.final_reserve_hours < args.hours <= 23.75:
        p.error("Require 0 < final reserve < processing budget <= 23.75 hours")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
