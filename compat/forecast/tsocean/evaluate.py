"""Paired gridded and EN4 validation, with block/cluster-aware uncertainty."""
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .cache import Store
from .common import atomic_json, digest, finite_json, sha256, writer_lock
from .physics import diagnose, native_diagnose, limited_interpolation, weighted_mean


def paired_stats(model, persistence, truth, weight, mask):
    good = np.isfinite(model + persistence + truth) & mask & np.broadcast_to(weight > 0, model.shape)
    return {"model_RMSE": np.sqrt(weighted_mean((model - truth) ** 2, weight, good)),
            "persistence_RMSE": np.sqrt(weighted_mean((persistence - truth) ** 2, weight, good)),
            "model_MAE": weighted_mean(abs(model - truth), weight, good),
            "persistence_MAE": weighted_mean(abs(persistence - truth), weight, good),
            "n_common": int(good.sum())}


def block_bootstrap(frame, delta, seed, n, block_days, platform=False):
    data = frame.loc[np.isfinite(frame[delta])].copy()
    if data.empty:
        return {"mean_delta": None, "ci95": None, "rows": 0, "blocks": 0}
    days = pd.to_datetime(data["target_day"]).values.astype("datetime64[D]").astype(int)
    _, blocks = np.unique(days // block_days, return_inverse=True)
    nb = int(blocks.max()) + 1; rng = np.random.default_rng(seed)
    if platform:
        _, groups = np.unique(data.platform_group.astype(str), return_inverse=True)
        ng = int(groups.max()) + 1
    else:
        ng = None
    values, boot = data[delta].to_numpy(float), []
    for _ in range(n):
        w = rng.multinomial(nb, np.full(nb, 1 / nb))[blocks]
        if platform:
            w = w * rng.multinomial(ng, np.full(ng, 1 / ng))[groups]
        if w.sum():
            boot.append(float(np.average(values, weights=w)))
    return {"mean_delta": float(values.mean()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist() if nb >= 2 and (not platform or ng >= 2) and boot else None,
            "rows": len(values), "blocks": nb, "platform_groups": ng,
            "resampling": "crossed time-block x platform product weights" if platform else "time-block weights",
            "interpretation": "mean of paired row scores, negative error difference favours model; seen-discovery data"}


def horizontal(field, indices, weights):
    """Depth-last field; zero-weight land corners must not contaminate exact nodes."""
    corners = field.reshape(-1, field.shape[-1])[indices]
    good = (np.isfinite(corners) | (weights[:, None] == 0)).all(axis=0)
    return np.where(good, (np.where(np.isfinite(corners), corners, 0) * weights[:, None]).sum(axis=0), np.nan)


def profiles_for_day(store, row, lead, pred, persistence, target_day):
    cfg = store.cfg; root = Path(cfg["prepared_root"])
    path = root / "en4" / f"en4_{target_day[:7]}.nc"
    results = []
    with xr.open_dataset(path) as ds:
        days = ds.observation_time.values.astype("datetime64[D]")
        selected = days == np.datetime64(target_day)
        if cfg["evaluation"]["observation_split"] != "all":
            selected &= ds["split"].values.astype(str) == cfg["evaluation"]["observation_split"]
        core = cfg["core_region"]
        selected &= ((ds.latitude.values >= core["south"]) & (ds.latitude.values <= core["north"]) &
                     (ds.longitude.values >= core["west"]) & (ds.longitude.values <= core["east"]))
        for i in np.flatnonzero(selected):
            z, t, s, good = [ds[v].values[i].copy() for v in ("native_depth", "native_potential_temperature", "native_practical_salinity", "paired_valid")]
            y, x = float(ds.latitude.values[i]), float(ds.longitude.values[i])
            idx, w = ds.horizontal_flat_index.values[i], ds.horizontal_weight.values[i]
            pred_t, pred_s = [horizontal(f, idx, w) for f in pred]
            per_t, per_s = [horizontal(f, idx, w) for f in persistence]
            pt, ps = limited_interpolation(store.grid["depth"], pred_t, pred_s, z, cfg["physics"])
            bt, bs = limited_interpolation(store.grid["depth"], per_t, per_s, z, cfg["physics"])
            common = good.astype(bool) & np.isfinite(z + t + s + pt + ps + bt + bs) & (z >= 0) & (z <= cfg["max_depth_m"])
            record = {"initial_day": row["day"], "target_day": target_day, "lead": lead,
                "source_profile_index": int(ds.source_profile_index.values[i]),
                "platform_group": str(ds.platform_group.values[i]), "split": row["split"],
                "latitude": y, "longitude": x, "n_common_levels": int(common.sum()),
                "independent_of_GLORYS_proven": False}
            if common.sum() < 2:
                record["excluded_reason"] = "fewer_than_two_common_levels"
                results.append(record)
                continue
            record["excluded_reason"] = ""
            for v, a, b, obs in (("T", pt, bt, t), ("S", ps, bs, s)):
                stats = paired_stats(a, b, obs, np.ones_like(z), common)
                record[v + "_RMSE_delta"] = stats["model_RMSE"] - stats["persistence_RMSE"]
                record[v + "_model_RMSE"], record[v + "_persistence_RMSE"] = stats["model_RMSE"], stats["persistence_RMSE"]
            observed_native = native_diagnose(z, t, s, good.astype(bool), y, x, cfg["physics"])
            observed_common = native_diagnose(z, t, s, common, y, x, cfg["physics"])
            pdg = native_diagnose(z, pt, ps, common, y, x, cfg["physics"])
            bdg = native_diagnose(z, bt, bs, common, y, x, cfg["physics"])
            for v in ("mld", "ild", "blt"):
                record[v + "_observed_native_m"] = observed_native[v]
                record[v + "_observed_common_m"] = observed_common[v]
                record[v + "_model_m"], record[v + "_persistence_m"] = pdg[v], bdg[v]
                record[v + "_MAE_delta"] = abs(pdg[v] - observed_common[v]) - abs(bdg[v] - observed_common[v])
            zz = np.unique(z[common]); order = np.array([np.flatnonzero(common & (z == a))[0] for a in zz])
            td = diagnose(t[order], s[order], zz, y, x, cfg["physics"])
            md = diagnose(pt[order], ps[order], zz, y, x, cfg["physics"])
            bd = diagnose(bt[order], bs[order], zz, y, x, cfg["physics"])
            gap = np.where(zz[:-1] < 200, cfg["physics"]["en4_max_gap_upper_m"], cfg["physics"]["en4_max_gap_deep_m"])
            mask = (np.diff(zz) <= gap) & ((zz[:-1] + zz[1:]) / 2 <= cfg["max_depth_m"])
            ns = paired_stats(md["N2"], bd["N2"], td["N2"], np.ones(len(zz) - 1), mask)
            record["N2_MAE_delta"] = ns["model_MAE"] - ns["persistence_MAE"]
            record["n_common_N2_pairs"] = ns["n_common"]
            results.append(record)
    return results


def run(cfg, split, pilot=False):
    store = Store(cfg); root = Path(cfg["run_root"])
    if store.meta["pilot_only"] and not pilot:
        raise RuntimeError("Refusing formal evaluation from pilot-only cache")
    files = sorted((root / "forecasts" / split).glob("????-??-??.nc"))
    if not files:
        raise FileNotFoundError("Run prediction first")
    lookup = {r["day"]: r for r in store.rows if r["split"] == split}
    z, y, x = [store.grid[k] for k in ("depth", "lat", "lon")]
    core = cfg["core_region"]
    mask = ((y[:, None] >= core["south"]) & (y[:, None] <= core["north"]) &
            (x[None, :] >= core["west"]) & (x[None, :] <= core["east"]))
    area = np.cos(np.deg2rad(y))[:, None] * mask
    ids = [cfg["ocean_variables"].index(v) for v in ("thetao", "so")]
    rows, depth_rows, obsrows = [], [], []
    out = root / "evaluation" / split
    checkpoint_hash = sha256(root / "checkpoints/best.pt")
    with writer_lock(out, "evaluate"):
        for path in files:
            row = lookup[path.stem]
            base = store.read(row["day"])[ids].transpose(0, 2, 3, 1)
            bd = diagnose(base[0], base[1], z, y[:, None], x[None, :], cfg["physics"])
            with xr.open_dataset(path) as ds:
                if ds.attrs["configuration_sha256"] != digest(cfg) or ds.attrs["checkpoint_sha256"] != checkpoint_hash:
                    raise RuntimeError("Forecast recipe/checkpoint mismatch")
                for j, lead in enumerate(cfg["lead_days"]):
                    target_day = row["targets"][j]
                    prediction = np.stack([ds[v].sel(lead=lead).values.transpose(1, 2, 0) for v in ("thetao", "so")])
                    truth = store.read(target_day)[ids].transpose(0, 2, 3, 1)
                    pdg = diagnose(prediction[0], prediction[1], z, y[:, None], x[None, :], cfg["physics"])
                    td = diagnose(truth[0], truth[1], z, y[:, None], x[None, :], cfg["physics"])
                    record = {"initial_day": row["day"], "target_day": target_day, "lead": lead, "split": split}
                    for k, v in enumerate(("T", "S")):
                        score = paired_stats(prediction[k], base[k], truth[k], area[..., None],
                                             np.broadcast_to(z <= cfg["max_depth_m"], truth[k].shape))
                        for name in ("model_RMSE", "persistence_RMSE", "model_MAE", "persistence_MAE", "n_common"):
                            record[v + "_" + name] = score[name]
                        record[v + "_RMSE_delta"] = score["model_RMSE"] - score["persistence_RMSE"]
                        for zi, depth in enumerate(z):
                            scores = paired_stats(prediction[k, ..., zi], base[k, ..., zi], truth[k, ..., zi], area, mask)
                            depth_rows.append({"initial_day": row["day"], "target_day": target_day,
                                "lead": lead, "variable": v, "depth_m": float(depth), **scores})
                    for v in ("mld", "ild", "blt", "N2", "sigma0"):
                        weight = area[..., None] if v in ("N2", "sigma0") else area
                        vm = np.ones_like(td[v], bool)
                        if v == "N2":
                            vm &= (z[:-1] + z[1:]) / 2 <= cfg["max_depth_m"]
                        if v == "sigma0":
                            vm &= z <= cfg["max_depth_m"]
                        score = paired_stats(pdg[v], bd[v], td[v], weight, vm)
                        record[v + "_MAE_delta"] = score["model_MAE"] - score["persistence_MAE"]
                        for name in ("model_MAE", "persistence_MAE", "n_common"):
                            record[v + "_" + name] = score[name]
                    for prefix, diag in (("model", pdg), ("persistence", bd), ("truth", td)):
                        record[prefix + "_BLT_finite_fraction"] = weighted_mean(np.isfinite(diag["blt"]), area)
                        record[prefix + "_unstable_adjacent_fraction"] = weighted_mean((diag["N2"] < 0).astype(float),
                            area[..., None], np.isfinite(diag["N2"]) & ((z[:-1] + z[1:]) / 2 <= cfg["max_depth_m"]))
                    record["model_out_of_range_T_or_S_cells"] = int(((prediction[0] < -3) | (prediction[0] > 40) |
                                                                                    (prediction[1] < 0) | (prediction[1] > 45)).sum())
                    rows.append(record)
                    obsrows.extend(profiles_for_day(store, row, lead, prediction, base, target_day))
            print(f"EVALUATE {path.stem} {split}", flush=True)
        frame = pd.DataFrame(rows); observations = pd.DataFrame(obsrows)
        frame.to_csv(out / "paired_grid_daily.csv", index=False)
        pd.DataFrame(depth_rows).to_csv(out / "paired_depth_daily.csv", index=False)
        observations.to_csv(out / "en4_profile_pairs.csv", index=False)
        e = cfg["evaluation"]; summary = {"split": split, "pilot_only": bool(pilot), "grid": {}, "observations": {},
            "lead_days": cfg["lead_days"], "initialization_stride_days": e["initialization_stride_days"],
            "evaluation_status": "deterministic baseline, NOT probabilistic forecast verification",
            "EN4_independence": "not proven; platform split does not remove GLORYS source overlap",
            "representativeness": "instantaneous EN4 profile vs daily mean prediction",
            "holdout_status": "validation" if split == "validation" else "seen discovery/replication, not new holdout",
            "aggregation": "equal target-date weights on daily area-weighted paired scores; grid cells are not independent replicates"}
        summary["EN4_candidate_profile_rows"] = len(observations)
        summary["EN4_excluded_too_few_common_levels"] = int((observations.excluded_reason == "fewer_than_two_common_levels").sum()) if not observations.empty else 0
        for label, data, platform in (("grid", frame, False), ("observations", observations, True)):
            if data.empty:
                continue
            for lead, part in data.groupby("lead"):
                summary[label][str(lead)] = {column: block_bootstrap(part, column, e["seed"],
                    e["bootstrap_replicates"], e["block_days"], platform) for column in part.columns if column.endswith("_delta")}
        atomic_json(out / "summary.json", finite_json(summary))
    return summary
