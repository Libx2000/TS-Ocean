"""Bounded allocation checks, not a host-inventory/stress benchmark."""
from __future__ import annotations
import math
import os
from pathlib import Path

GIB = 1024 ** 3


def _positive(value):
    try:
        result = float(value)
        return result if result > 0 and math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def _text(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, PermissionError):
        return ""


def allocation(requested_cpus, requested_gpus, cpu_workers=0):
    """Use affinity + scheduler + cgroup limits; never multiply by host core count.

    Unified cgroup paths are resolved from this process, with the root as a
    fallback. Unknown memory is an error: configure TS_MEM instead of guessing.
    """
    if requested_cpus < 1 or requested_gpus < 1 or cpu_workers < 0:
        raise ValueError("CPUs/GPUs must be positive and CPU workers nonnegative")
    caps = {"requested": requested_cpus}
    if hasattr(os, "sched_getaffinity"):
        caps["affinity"] = len(os.sched_getaffinity(0))
    scheduled = _positive(os.environ.get("SLURM_CPUS_PER_TASK"))
    if scheduled:
        caps["scheduler"] = int(scheduled)
    groups = [Path("/sys/fs/cgroup")]
    for line in _text("/proc/self/cgroup").splitlines():
        if line.startswith("0::"):
            groups.insert(0, Path("/sys/fs/cgroup") / line[3:].lstrip("/"))
    memory = []
    for group in groups:
        quota = _text(group / "cpu.max").split()
        if len(quota) == 2 and _positive(quota[0]) and _positive(quota[1]):
            caps[f"quota:{group}"] = max(1, math.floor(float(quota[0]) / float(quota[1])))
        limit, used = _positive(_text(group / "memory.max")), _positive(_text(group / "memory.current"))
        if limit and limit < 2 ** 60:
            memory.append(max(0, limit - (used or 0)))
    cores = int(min(caps.values()))
    mem_node = _positive(os.environ.get("SLURM_MEM_PER_NODE"))
    mem_cpu = _positive(os.environ.get("SLURM_MEM_PER_CPU"))
    if mem_node:
        memory.append(mem_node * 1024 ** 2)
    if mem_cpu:
        memory.append(mem_cpu * 1024 ** 2 * cores)
    # MemAvailable is a live safety cap, not a substitute for a job allocation.
    available = None
    for line in _text("/proc/meminfo").splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
    if not memory:
        raise RuntimeError("Memory allocation unknown; scheduler must export SLURM_MEM_PER_NODE/PER_CPU")
    if available:
        memory.append(available)
    gib = min(memory) / GIB
    if requested_gpus > cores or gib < max(12, requested_gpus * 8 + 4):
        raise RuntimeError("Insufficient CPU/host RAM for requested persistent GPU decoders")
    # Ocean and GPU stages run sequentially. 4 GiB/month worker is an initial
    # conservative estimate, NOT an empirically proven peak memory bound.
    workers = min(cores, max(0, int((gib - 4) // 4)), cpu_workers or cores)
    if workers < 1:
        raise RuntimeError("Insufficient memory for one ocean/EN4 worker")
    return {"cpu_caps": caps, "effective_cpus": cores, "memory_budget_gib": round(gib, 2),
            "cpu_workers": workers, "gpu_workers": requested_gpus,
            "gpu_cpu_threads": max(1, min(8, cores // requested_gpus)),
            "memory_estimate_status": "heuristic; inspect actual scheduler MaxRSS after run"}


def estimate(remaining_days, seconds_per_day, gpu_workers, remaining_seconds, reserve_seconds,
             remaining_months=0, merge_seconds=()):
    """Conservative projection from completed days, including checkpoint IO."""
    if not seconds_per_day:
        return {"status": "awaiting_real_completed_day_timing"}
    # Upper bound for list-scheduled jobs of unequal duration: average load plus
    # one maximum task, with 15% IO/throughput headroom. Not a deadline guarantee.
    day = max(seconds_per_day)
    work = 1.15 * day * (remaining_days / gpu_workers + (1 if remaining_days else 0))
    merge = 1.15 * max(merge_seconds, default=0) * (remaining_months / gpu_workers + (1 if remaining_months else 0))
    work += merge
    required = work + reserve_seconds
    usable = max(1, remaining_seconds - reserve_seconds)
    suggested = max(1, math.ceil(1.15 * remaining_days * day / usable))
    return {"status": "projection_not_guarantee", "remaining_work_hours": work / 3600,
            "reserve_hours": reserve_seconds / 3600, "fits_remaining_budget": required < remaining_seconds,
            "suggested_min_gpu_workers_if_scaling_holds": suggested,
            "seconds_per_day_upper_observed": day,
            "monthly_assembly_timing": "measured_projection" if merge_seconds else "not_yet_measured_ETA_may_be_low",
            "remaining_assembly_hours": merge / 3600}
