"""Lossless streaming assembly of validated daily CRA5 checkpoints."""
from __future__ import annotations
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import uuid

import numpy as np
from netCDF4 import Dataset, num2date

from ts_ocean_data.common import completed, fingerprint, pipeline_code_hash, provenance, sha256
from ts_ocean_data.forcing import create_hourly_file


def paths(cfg, month, day=None):
    root = Path(cfg["output_root"])
    suffix = f"_{day}_{day}" if day else ""
    result = [root / "atmosphere_hourly" / f"cra5_{month}{suffix}.nc"]
    if cfg["cra5_keep_native_hourly"]:
        result.append(root / "atmosphere_native_hourly" / f"cra5_native_{month}{suffix}.nc")
    return result


def valid(path, cfg, stamps, check_receipt=True, deep=False):
    """Validate exact UTC hours, finite fields, metadata and optional receipt."""
    if not completed(path, cfg):
        return False
    with Dataset(path) as ds:
        time = ds["time"]
        actual = [x.isoformat() for x in num2date(time[:], time.units, time.calendar,
                                                only_use_cftime_datetimes=False)]
        if actual != [x.isoformat() for x in stamps]:
            raise RuntimeError(f"Wrong/duplicate/missing UTC hours: {path}")
        names = cfg["cra5_variables"] + ["tau_x_proxy", "tau_y_proxy"]
        if set(ds.variables) != set(names + ["time", "lat", "lon"]):
            raise RuntimeError(f"Wrong checkpoint variables: {path}")
        # Stream one hour at a time: bounded memory even for a full month.
        if deep:
            for name in names:
                for i in range(len(stamps)):
                    value = np.ma.filled(ds[name][i], np.nan)
                    if not np.isfinite(value).all():
                        raise RuntimeError(f"Nonfinite checkpoint field: {path}:{name}:{i}")
    receipt = Path(str(path) + ".provenance.json")
    if check_receipt:
        if not receipt.is_file():
            return False
        info = json.loads(receipt.read_text(encoding="utf-8"))
        if (info["configuration_sha256"] != fingerprint(cfg)
                or info["pipeline_code_sha256"] != pipeline_code_hash()
                or info["output_sha256"] != sha256(path)):
            raise RuntimeError(f"Checkpoint provenance mismatch: {path}")
    return True


def ensure_day(cfg, month, day, sources):
    """Recover only fully closed .part outputs after rename/receipt interruption.

    An unfinished .part is preserved, never accepted. Core decoder rewrites a
    missing day if neither final counterpart was committed. A rare committed
    half-pair without its complete counterpart is reported instead of overwritten.
    """
    start = datetime.fromisoformat(day)
    stamps = [start + timedelta(hours=h) for h in range(24)]
    for path in paths(cfg, month, day):
        if not path.exists():
            for candidate in sorted(path.parent.glob(path.name + ".part.*")):
                try:
                    is_valid = valid(candidate, cfg, stamps, check_receipt=False, deep=True)
                except (RuntimeError, OSError, ValueError):
                    continue
                if is_valid:
                    candidate.rename(path)
                    break
        if path.exists() and not Path(str(path) + ".provenance.json").exists():
            if valid(path, cfg, stamps, check_receipt=False, deep=True):
                provenance(path, sources, cfg, {"recovered_closed_checkpoint": True})
    exists = [p.exists() for p in paths(cfg, month, day)]
    if any(exists) and not all(exists):
        raise RuntimeError(f"Incomplete committed CRA5 pair for {day}; preserve files and inspect .part counterparts")
    return all(exists) and all(valid(p, cfg, stamps) for p in paths(cfg, month, day))


def merge_month(cfg, month, days, rows, wrapper_hash):
    """Copy F4 values exactly, with no interpolation/re-encoding of physics.

    A monthly file is a normal v1 product and can be used by the existing
    aggregator. Daily checkpoints are retained; raw files are never deleted.
    """
    stamps = [datetime.fromisoformat(row["time"]) for row in rows]
    expected = [datetime.fromisoformat(day) + timedelta(hours=h) for day in days for h in range(24)]
    if stamps != expected:
        raise ValueError("Monthly source list is not exactly the ordered complete checkpoint days")
    sources = [{k: v for k, v in row.items() if k != "time"} for row in rows]
    for index, output in enumerate(paths(cfg, month)):
        shards = [paths(cfg, month, day)[index] for day in days]
        if output.exists():
            if not valid(output, cfg, stamps, check_receipt=False):
                raise RuntimeError(f"Invalid existing monthly product: {output}")
            if not Path(str(output) + ".provenance.json").exists():
                provenance(output, sources, cfg, {"wrapper_sha256": wrapper_hash,
                                                "recovered_month_receipt": True})
            continue
        for shard, day in zip(shards, days):
            day_stamps = [datetime.fromisoformat(day) + timedelta(hours=h) for h in range(24)]
            if not valid(shard, cfg, day_stamps):
                raise RuntimeError(f"Daily checkpoint missing or without provenance: {shard}")
        with Dataset(shards[0]) as first:
            lat, lon = first["lat"][:], first["lon"][:]
            metadata = {name: first.getncattr(name) for name in first.ncattrs()}
            metadata.update(processing_complete=0, assembly="lossless_daily_checkpoint_copy",
                            orchestration_sha256=wrapper_hash)
            checkpoint, decoder = first.checkpoint_sha256, first.decoder_api_sha256
        temp = output.with_name(output.name + ".part." + uuid.uuid4().hex)
        names = cfg["cra5_variables"] + ["tau_x_proxy", "tau_y_proxy"]
        nc = create_hourly_file(temp, stamps, lat, lon, names, cfg, metadata)
        try:
            offset = 0
            for shard in shards:
                with Dataset(shard) as src:
                    if (not np.array_equal(src["lat"][:], lat) or not np.array_equal(src["lon"][:], lon)
                            or src.checkpoint_sha256 != checkpoint or src.decoder_api_sha256 != decoder):
                        raise ValueError(f"Mixed grid/model/API across checkpoints: {shard}")
                    n = len(src.dimensions["time"])
                    for name in names:
                        nc[name][offset:offset + n] = src[name][:]
                    offset += n
            nc.processing_complete = 1
        finally:
            nc.close()
        if not valid(temp, cfg, stamps, check_receipt=False):
            raise RuntimeError(f"Assembled month validation failed: {temp}")
        if output.exists():
            raise FileExistsError(f"Another process owns {output}")
        os.rename(temp, output)
        provenance(output, sources, cfg, {"days": len(days), "hours": len(stamps),
                                        "wrapper_sha256": wrapper_hash,
                                        "daily_checkpoint_values_preserved": True})
