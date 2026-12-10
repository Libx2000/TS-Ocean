"""E0 representation checks and E1 background thermohaline decomposition."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
import xarray as xr

from .common import bind, finite_json, gate, atomic_json, writer_lock
from .physics import diagnose, limited_interpolation, native_diagnose, weighted_mean


def coarse3(values, lat):
    """3x3 cos-lat block means; require all nine finite cells, no coastal filling."""
    ny, nx = values.shape[0] // 3, values.shape[1] // 3
    trimmed = values[:ny * 3, :nx * 3]
    tail = values.shape[2:]
    a = trimmed.reshape(ny, 3, nx, 3, *tail)
    w = np.cos(np.deg2rad(lat[:ny * 3])).reshape(ny, 3, 1, 1, *([1] * len(tail)))
    good = np.isfinite(a).all(axis=(1, 3))
    numerator = np.where(np.isfinite(a), a * w, 0).sum(axis=(1, 3))
    denominator = np.broadcast_to(w, a.shape).sum(axis=(1, 3))
    return np.where(good, numerator / denominator, np.nan)


def month_audit(task):
    cfg, month, pilot = task
    root, output = Path(cfg["prepared_root"]), Path(cfg["run_root"]) / "audit" / month
    output.mkdir(parents=True, exist_ok=True)
    sources = []
    for p in (root / "ocean" / f"ocean_{month}.nc", root / "en4" / f"en4_{month}.nc"):
        stat = p.stat(); sources.append({"path": str(p), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    bind(output, cfg, "audit_recipe", {"pilot_only": pilot, "sources": sources})
    if (output / "complete.json").exists():
        return month
    with xr.open_dataset(root / "ocean" / f"ocean_{month}.nc") as ocean:
        z = ocean.depth.values; indices = np.flatnonzero(z <= cfg["max_depth_m"])
        if cfg["include_next_depth"] and len(indices) < len(z):
            indices = np.r_[indices, len(indices)]
        z = z[indices]; lat, lon = ocean.lat.values, ocean.lon.values
        mid = (z[:-1] + z[1:]) / 2
        core = cfg["core_region"]
        mask = ((lat[:, None] >= core["south"]) & (lat[:, None] <= core["north"]) &
                (lon[None, :] >= core["west"]) & (lon[None, :] <= core["east"]))
        area = np.cos(np.deg2rad(lat))[:, None] * mask
        rows, counts, valid_count = [], np.zeros((6, len(lat), len(lon)), float), np.zeros((len(lat), len(lon)))
        for ti in range(0, ocean.sizes["time"], cfg["audit"]["grid_day_stride"]):
            day = str(ocean.time.values[ti].astype("datetime64[D]"))
            t = ocean.thetao.isel(time=ti, depth=indices).values.transpose(1, 2, 0)
            s = ocean.so.isel(time=ti, depth=indices).values.transpose(1, 2, 0)
            d = diagnose(t, s, z, lat[:, None], lon[None, :], cfg["physics"])
            nt, ns, n = d["N2_T"], d["N2_S"], d["N2"]
            valid = np.isfinite(n) & (mid <= 200)
            code = np.full(n.shape, 5, np.int8)
            code[(ns > abs(nt)) & (n > 1e-7)] = 4
            code[(nt >= abs(ns)) & (n > 1e-7)] = 3
            code[(ns > 0) & (nt < 0) & (n > 1e-7)] = 2
            code[n < -1e-7] = 1; code[abs(n) <= 1e-7] = 0
            for k in range(6):
                counts[k] += ((code == k) & valid).sum(axis=-1)
            valid_count += valid.sum(axis=-1)
            row = {"day": day, "sampled_day_stride": cfg["audit"]["grid_day_stride"],
                "BLT_mean_m": weighted_mean(d["blt"], area),
                "BLT_finite_fraction": weighted_mean(np.isfinite(d["blt"]), area),
                "unstable_adjacent_fraction_upper200": weighted_mean((n < 0).astype(float), area[..., None], valid),
                "N2_decomposition_max_abs_residual": float(np.nanmax(abs(n - nt - ns))),
                "N2_T_mean_upper200": weighted_mean(nt, area[..., None], valid),
                "N2_S_mean_upper200": weighted_mean(ns, area[..., None], valid)}
            ct, cs = coarse3(t, lat), coarse3(s, lat)
            cy = np.mean(lat[:len(ct) * 3].reshape(-1, 3), axis=1)
            cx = np.mean(lon[:ct.shape[1] * 3].reshape(-1, 3), axis=1)
            cd = diagnose(ct, cs, z, cy[:, None], cx[None, :], cfg["physics"])
            ccore = ((cy[:, None] >= core["south"]) & (cy[:, None] <= core["north"]) &
                     (cx[None, :] >= core["west"]) & (cx[None, :] <= core["east"]))
            for name in ("mld", "ild", "blt"):
                aggregated = coarse3(d[name], lat)
                row[name + "_diagnose_order_MAE_m"] = weighted_mean(abs(cd[name] - aggregated),
                    np.cos(np.deg2rad(cy))[:, None] * ccore)
            rows.append(row)
    profiles = []
    with xr.open_dataset(root / "en4" / f"en4_{month}.nc") as en4:
        choices = sorted(range(en4.sizes["profile"]), key=lambda i: hashlib.sha256(
            f"{month}|{en4.platform_group.values[i]}|{int(en4.source_profile_index.values[i])}|3407".encode()).digest())
        for i in choices[:cfg["audit"]["profiles_per_month"]]:
            zz, tt, ss, good = [en4[n].values[i] for n in ("native_depth", "native_potential_temperature", "native_practical_salinity", "paired_valid")]
            y, x = float(en4.latitude.values[i]), float(en4.longitude.values[i])
            for delta in cfg["physics"]["temperature_thresholds_c"]:
                settings = {**cfg["physics"], "temperature_threshold_c": delta}
                native = native_diagnose(zz, tt, ss, good.astype(bool), y, x, settings)
                row = {"month": month, "source_profile_index": int(en4.source_profile_index.values[i]),
                    "platform_group": str(en4.platform_group.values[i]), "temperature_threshold_c": delta}
                for name in ("mld", "ild", "blt"):
                    row["native_" + name] = native[name]
                for label, target in (("fine", z), ("legacy15", np.array(cfg["legacy_depths_m"]))):
                    a, b = limited_interpolation(np.where(good, zz, np.nan), np.where(good, tt, np.nan),
                                                np.where(good, ss, np.nan), target, settings)
                    d = diagnose(a, b, target, y, x, settings)
                    for name in ("mld", "ild", "blt", "mld_flag", "ild_flag"):
                        row[label + "_" + name] = float(d[name])
                    row[label + "_bottom_m"] = float(target[-1])
                profiles.append(row)
    pd.DataFrame(rows).to_csv(output / "grid_daily.csv", index=False)
    pd.DataFrame(profiles).to_csv(output / "en4_representation.csv", index=False)
    frac = np.divide(counts, valid_count[None], out=np.full_like(counts, np.nan), where=valid_count[None] > 0)
    maps = xr.Dataset({"regime_fraction_upper200": (("regime", "lat", "lon"), frac.astype("float32")),
        "valid_adjacent_pairs": (("lat", "lon"), valid_count.astype("int32"))},
        coords={"regime": ["weak", "unstable", "haline_compensated", "thermal_dominated", "haline_dominated", "other"], "lat": lat, "lon": lon})
    maps.attrs.update(weak_N2_threshold_s2=1e-7, sampled_day_stride=cfg["audit"]["grid_day_stride"],
                      regime_note="priority-ordered mutually exclusive labels; descriptive, not observed mixing rates")
    temp = output / ("regimes.nc.part." + uuid.uuid4().hex)
    maps.to_netcdf(temp, engine="netcdf4"); os.replace(temp, output / "regimes.nc")
    atomic_json(output / "complete.json", {"month": month, "grid_sampled_days": len(rows),
        "profile_sensitivity_rows": len(profiles), "pilot_only": pilot,
        "native_vs_model_independence_proven": False,
        "representation_note": "different maximum supported depths; report censoring and common-finite comparisons, never replace NaN with zero"})
    print(f"AUDIT {month} completed", flush=True)
    return month


def run(cfg, workers=1, pilot=False):
    gate(cfg, pilot)
    root = Path(cfg["prepared_root"])
    months = [p.stem[-7:] for p in sorted((root / "ocean").glob("ocean_????-??.nc"))
              if cfg["years"][0] <= int(p.stem[-7:-3]) <= cfg["years"][1]]
    with writer_lock(Path(cfg["run_root"]) / "audit", "audit"):
        tasks = [(cfg, m, pilot) for m in months]
        if workers == 1:
            for t in tasks:
                month_audit(t)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                list(pool.map(month_audit, tasks))
        frames = [pd.read_csv(Path(cfg["run_root"]) / "audit" / m / "grid_daily.csv") for m in months]
        pd.concat(frames, ignore_index=True).to_csv(Path(cfg["run_root"]) / "audit/grid_daily_all.csv", index=False)
        atomic_json(Path(cfg["run_root"]) / "audit/audit_status.json", {"status": "finished", "months": months,
            "pilot_only": pilot, "scientific_acceptance": "manual_review_required_before_training",
            "review": ["legacy/fine/native censoring", "all three temperature thresholds", "coastal exclusions",
                       "representation error relative to desired model improvement", "2019-2023 are seen discovery years"]})
