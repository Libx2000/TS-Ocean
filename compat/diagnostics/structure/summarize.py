"""Paired target-time / platform clustered summaries, never grid-cell replication."""
from datetime import date
import hashlib
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
import xarray as xr

from .common import atomic_json, read_json, recipe, sha256

GRID_SCORES = ("T_RMSE", "S_RMSE", "N2_MAE", "sigma0_MAE", "mld_MAE", "ild_MAE", "blt_MAE")
OBS_SCORES = ("T_RMSE", "S_RMSE", "N2_MAE", "mld_MAE", "ild_MAE", "blt_MAE")


def bootstrap_delta(frame, metric, settings, platform=False, primary=False, family_size=10, seed_offset=0):
    values = frame[metric].to_numpy(float)
    good = np.isfinite(values); data = frame.loc[good]; values = values[good]
    result = {"mean_delta": float(values.mean()) if len(values) else None, "paired_rows": len(values),
              "median_delta": float(np.median(values)) if len(values) else None,
              "ci95_low": None, "ci95_high": None, "family_ci_low": None, "family_ci_high": None}
    if not len(values):
        return result
    days = np.array([date.fromisoformat(str(x)).toordinal() for x in data.target_day])
    _, block = np.unique(days // settings["block_days"], return_inverse=True)
    nb = int(block.max()) + 1
    result.update(time_blocks=nb)
    rng = np.random.default_rng(settings["seed"] + seed_offset)
    n = max(settings["replicates"], settings["primary_replicates"]) if primary else settings["replicates"]
    wt = rng.multinomial(nb, np.full(nb, 1 / nb), size=n)
    ng = None
    if platform:
        _, groups = np.unique(data.platform_group.astype(str), return_inverse=True)
        ng = int(groups.max()) + 1
        counts = np.zeros((nb, ng)); sums = np.zeros((nb, ng))
        np.add.at(counts, (block, groups), 1.); np.add.at(sums, (block, groups), values)
        wp = rng.multinomial(ng, np.full(ng, 1 / ng), size=n)
        numerator = ((wt @ sums) * wp).sum(axis=1)
        denominator = ((wt @ counts) * wp).sum(axis=1)
    else:
        counts = np.bincount(block, minlength=nb)
        sums = np.bincount(block, weights=values, minlength=nb)
        numerator, denominator = wt @ sums, wt @ counts
    result.update(platform_groups=ng, replicates=n,
        resampling="crossed target-time-block x platform weights" if platform else "target-time-block weights")
    draws = np.divide(numerator, denominator, out=np.full(n, np.nan), where=denominator > 0)
    draws = draws[np.isfinite(draws)]
    if nb >= 2 and (not platform or ng >= 2) and len(draws):
        result["ci95_low"], result["ci95_high"] = np.quantile(draws, [.025, .975]).tolist()
        if primary:
            tail = .05 / family_size / 2
            result["family_ci_low"], result["family_ci_high"] = np.quantile(draws, [tail, 1 - tail]).tolist()
    return result


def comparisons(frame, metrics, keys, cfg, scope):
    records = []
    if frame.empty:
        return records
    if frame.duplicated([*keys, "method", "initial_day", "target_day"] +
                        (["platform_group", "source_profile_index"] if scope == "observations" else [])).any():
        raise ValueError("Duplicate score keys; do not inflate replication")
    for group_values, part in frame.groupby(keys, dropna=False, sort=True):
        group_values = group_values if isinstance(group_values, tuple) else (group_values,)
        group = dict(zip(keys, group_values))
        row_keys = ["initial_day", "target_day"] + (["platform_group", "source_profile_index"] if scope == "observations" else [])
        for reference in ("raw", "persistence", "mixing"):
            ref = part.loc[part.method == reference, [*row_keys, *metrics]]
            for method, candidate in part.groupby("method", sort=True):
                if method == reference:
                    continue
                paired = candidate.merge(ref, on=row_keys, suffixes=("", "_reference"), validate="one_to_one")
                for metric in metrics:
                    delta = paired[metric] - paired[metric + "_reference"]
                    data = paired[[*row_keys]].copy(); data[metric] = delta
                    primary = (method == "joint" and reference == "raw" and
                        group.get("region") == "core" and
                        group.get("temperature_threshold_c") == cfg["primary_temperature_threshold_c"] and
                        ((scope == "grid" and metric == "N2_MAE") or
                         (scope == "observations" and metric == "blt_MAE")))
                    identifier = str((scope, group, method, reference, metric))
                    offset = int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16)
                    stat = bootstrap_delta(data, metric, cfg["bootstrap"], scope == "observations",
                                           primary, 2 * len(cfg["lead_days"]), offset)
                    finite = np.isfinite(delta.to_numpy(float))
                    m = float(paired.loc[finite, metric].mean()) if finite.any() else None
                    r = float(paired.loc[finite, metric + "_reference"].mean()) if finite.any() else None
                    records.append({**group, "scope": scope, "method": method, "reference": reference,
                        "metric": metric, "method_mean": m, "reference_mean": r,
                        "relative_error_reduction_percent": 100 * (r - m) / r if r is not None and r > 0 else None,
                        "candidate_rows": len(paired), "oracle_not_a_forecast": method.startswith("oracle"),
                        "in_primary_family": primary,
                        "multiplicity": "Bonferroni percentile interval for 2 endpoints x all leads" if primary else "exploratory pointwise interval",
                        **stat})
    return records


def _csv(path, records):
    temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
    pd.DataFrame(records).to_csv(temp, index=False)
    os.replace(temp, path)


def _read_daily(output, rows, name):
    frames = []
    for row in rows:
        directory = output / "daily" / row["day"]
        receipt = read_json(directory / "complete.json")
        path = directory / name
        if sha256(path) != receipt["files"][name]:
            raise RuntimeError("Daily output hash changed before summary")
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def _maps(cfg, output, rows):
    if not cfg["save_maps"]:
        return
    from .common import baseline
    bcfg = baseline(cfg)
    sums, counts = {}, {}
    seasons = ["all", "DJF", "MAM", "JJA", "SON"]
    def season(month):
        return "DJF" if month in (12, 1, 2) else "MAM" if month <= 5 else "JJA" if month <= 8 else "SON"
    for row in rows:
        directory = output / "daily" / row["day"]
        receipt = read_json(directory / "complete.json")
        path = directory / "maps.npz"
        if sha256(path) != receipt["files"]["maps.npz"]:
            raise RuntimeError("Daily map changed before aggregation")
        with np.load(path, allow_pickle=False) as data:
            leads = data["lead"].copy(); lat, lon = data["lat"].copy(), data["lon"].copy()
            for name in data.files:
                if "__" not in name:
                    continue
                value = data[name]; finite = np.isfinite(value)
                for j, lead in enumerate(leads):
                    target = row["targets"][bcfg["lead_days"].index(int(lead))]
                    for label in ("all", season(int(target[5:7]))):
                        key = (name, label)
                        sums.setdefault(key, np.zeros_like(value, dtype=float))
                        counts.setdefault(key, np.zeros_like(value, dtype=np.int32))
                        sums[key][j] += np.where(finite[j], value[j], 0.)
                        counts[key][j] += finite[j]
    methods = [*cfg["methods"], "persistence"]
    dataset = xr.Dataset(coords={"season": seasons, "method": methods, "lead": leads, "lat": lat, "lon": lon})
    shape = (len(seasons), len(methods), len(leads), len(lat), len(lon))
    for quantity in ("blt_abs_error", "negative_N2_integral_upper200"):
        means = np.full(shape, np.nan, "float32"); ns = np.zeros(shape, "int32")
        for si, label in enumerate(seasons):
            for mi, method in enumerate(methods):
                key = (method + "__" + quantity, label)
                if key in counts:
                    ns[si, mi] = counts[key]
                    means[si, mi] = np.divide(sums[key], counts[key], out=np.full_like(sums[key], np.nan), where=counts[key] > 0)
        dims = ("season", "method", "lead", "lat", "lon")
        dataset[quantity] = (dims, means); dataset[quantity + "_n_dates"] = (dims, ns)
        dataset[quantity].attrs["units"] = "m" if quantity == "blt_abs_error" else "m s-2"
    dataset.attrs.update(interpretation="Paired score means, not corrected forecast fields; no causal/skill claim",
                         **{k: int(v) if isinstance(v, bool) else v for k, v in recipe(cfg, output.name == "pilot").items()})
    path = output / "summary_maps.nc"; temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
    dataset.to_netcdf(temp, engine="netcdf4", encoding={v: {"zlib": True, "complevel": 2} for v in dataset.data_vars})
    os.replace(temp, path)


def summarize(cfg, output, rows):
    grid = _read_daily(output, rows, "grid.csv.gz")
    profiles = _read_daily(output, rows, "profiles.csv.gz")
    diagnostics = _read_daily(output, rows, "diagnostics.csv.gz")
    correction = _read_daily(output, rows, "correction_metadata.csv.gz")
    density = _read_daily(output, rows, "density_interventions.csv.gz")
    keys = ["lead", "region", "temperature_threshold_c"]
    records = comparisons(grid, GRID_SCORES, keys, cfg, "grid")
    records += comparisons(profiles, OBS_SCORES, keys, cfg, "observations")
    _csv(output / "paired_comparisons.csv", records)
    dkeys = ["lead", "depth_low_m", "depth_high_m", "background_regime", "negative_threshold_s2"]
    _csv(output / "diagnostic_comparisons.csv", comparisons(diagnostics.loc[diagnostics.method != "glorys_reference"],
        ("negative_pair_fraction", "negative_amplitude_mean_s2", "N2_MAE"), dkeys, cfg, "diagnostics"))
    _csv(output / "diagnostic_means.csv", diagnostics.groupby(["method", *dkeys], dropna=False).mean(numeric_only=True).reset_index())
    support = []
    for values, part in profiles.groupby(["method", *keys], dropna=False):
        item = {**dict(zip(["method", *keys], values)), "profile_rows": len(part),
                "fewer_than_two_common_levels": int((part.excluded_reason == "fewer_than_two_common_levels").sum())}
        for layer in ("mld", "ild", "blt"):
            for label, column in (("observed_native", layer + "_observed_native_m"),
                                  ("observed_common", layer + "_observed_common_m"),
                                  ("model", layer + "_model_m"), ("fixed_common_score", layer + "_MAE")):
                good = np.isfinite(part[column].to_numpy(float))
                item[layer + "_" + label + "_finite_profiles"] = int(good.sum())
                item[layer + "_" + label + "_finite_fraction"] = float(good.mean())
        support.append(item)
    _csv(output / "observation_support.csv", support)
    correction.groupby("method").mean(numeric_only=True).to_csv(output / "correction_metadata_means.csv")
    grid["year"] = pd.to_datetime(grid.target_day).dt.year
    month = pd.to_datetime(grid.target_day).dt.month
    grid["season"] = np.select([month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8])], ["DJF", "MAM", "JJA"], default="SON")
    grouped = grid.groupby(["method", *keys, "year", "season"])
    seasonal = grouped[list(GRID_SCORES)].mean(); seasonal["n_date_rows"] = grouped.size()
    seasonal.to_csv(output / "seasonal_grid_means.csv")
    if not density.empty:
        density.groupby(["lead", "depth_low_m", "depth_high_m"]).mean(numeric_only=True).to_csv(output / "density_intervention_means.csv")
        interactions = []
        for metric in ("N2_MAE", "sigma0_MAE", "mld_MAE", "ild_MAE", "blt_MAE"):
            pivot = grid.pivot(index=["initial_day", "target_day", *keys], columns="method", values=metric)
            if not {"raw", "oracle_T", "oracle_S", "oracle_both"}.issubset(pivot.columns):
                continue
            pivot["interaction"] = pivot.raw - pivot.oracle_T - pivot.oracle_S + pivot.oracle_both
            flat = pivot.reset_index()
            for values, part in flat.groupby(keys):
                stat = bootstrap_delta(part, "interaction", cfg["bootstrap"])
                interactions.append({**dict(zip(keys, values)), "metric": metric, **stat,
                    "definition": "L_raw - L_oracle_T - L_oracle_S + L_oracle_both; diagnostic loss interaction, not a forecast or causal effect"})
        _csv(output / "oracle_loss_interactions.csv", interactions)
    _maps(cfg, output, rows)
    primary = [r for r in records if r["in_primary_family"]]
    from tsocean.common import finite_json
    atomic_json(output / "summary.json", finite_json({**recipe(cfg, output.name == "pilot"),
        "initializations": len(rows), "grid_rows": len(grid), "profile_method_threshold_rows": len(profiles),
        "comparisons": len(records), "primary_family": primary,
        "scientific_acceptance": "not automatic; inspect BLT/N2, T/S tradeoffs, censoring and controls",
        "uncertainty": "paired target-time blocks; EN4 crossed platform weights; primary family Bonferroni-adjusted percentile intervals, approximate bootstrap coverage",
        "primary_family_size": 2 * len(cfg["lead_days"]),
        "oracles": "use future GLORYS truth for error diagnosis only, NEVER a deployable forecast",
        "holdout_status": "2019-2023 are seen discovery/replication years, not a new untouched holdout",
        "EN4_independence": "not proven; platform splitting cannot remove GLORYS source overlap",
        "conservation_scope": "algorithmic depth integrals of SA and CT, NOT heat or salt mass conservation",
        "not_implemented": ["trained correction", "residual diffusion", "ensemble re-pairing", "cycling assimilation", "1D mixed-layer response"]}))
