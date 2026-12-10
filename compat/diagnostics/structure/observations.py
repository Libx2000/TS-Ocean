"""Read each target day's EN4 once and compare all methods on matched supports."""
from pathlib import Path
import numpy as np
import xarray as xr

from .metrics import all_states, diagnose_all

SCORE_COLUMNS = ("T_RMSE", "S_RMSE", "N2_MAE", "mld_MAE", "ild_MAE", "blt_MAE")
OBS_COLUMNS = ("initial_day", "target_day", "lead", "method", "region", "temperature_threshold_c",
               "platform_group", "source_profile_index", "n_common_levels", "n_common_N2_pairs",
               "excluded_reason", "oracle_not_a_forecast", "initial_BLT_m", *SCORE_COLUMNS,
               "mld_pairwise_MAE", "ild_pairwise_MAE", "blt_pairwise_MAE",
               "mld_observed_native_m", "ild_observed_native_m", "blt_observed_native_m",
               "mld_observed_common_m", "ild_observed_common_m", "blt_observed_common_m",
               "mld_model_m", "ild_model_m", "blt_model_m", "independent_of_GLORYS_proven")


def profile_scores(fields, truth, base, zgrid, target_day, cfg, bcfg):
    from tsocean.evaluate import horizontal
    from tsocean.physics import limited_interpolation, native_diagnose
    path = Path(bcfg["prepared_root"]) / "en4" / f"en4_{target_day[:7]}.nc"
    states = all_states(fields, truth, base, cfg)
    operational = [*cfg["methods"], "persistence"]
    core = bcfg["core_region"]; settings = bcfg["physics"]
    with xr.open_dataset(path) as ds:
        selected = ds.observation_time.values.astype("datetime64[D]") == np.datetime64(target_day)
        if bcfg["evaluation"]["observation_split"] != "all":
            selected &= ds.split.values.astype(str) == bcfg["evaluation"]["observation_split"]
        selected &= ((ds.latitude.values >= core["south"]) & (ds.latitude.values <= core["north"]) &
                     (ds.longitude.values >= core["west"]) & (ds.longitude.values <= core["east"]))
        day = ds.isel(profile=np.flatnonzero(selected)).load()
    records = []
    for i in range(day.sizes["profile"]):
        z, t, s, good = [day[k].values[i] for k in (
            "native_depth", "native_potential_temperature", "native_practical_salinity", "paired_valid")]
        y, x = float(day.latitude.values[i]), float(day.longitude.values[i])
        idx, w = day.horizontal_flat_index.values[i], day.horizontal_weight.values[i]
        interpolated = {}
        for method, (ft, fs) in states.items():
            a, b = horizontal(ft, idx, w), horizontal(fs, idx, w)
            interpolated[method] = limited_interpolation(zgrid, a, b, z, settings)
        initial_t, initial_s = horizontal(base[0], idx, w), horizontal(base[1], idx, w)
        initial = native_diagnose(zgrid, initial_t, initial_s, np.isfinite(initial_t + initial_s), y, x,
            {**settings, "temperature_threshold_c": cfg["primary_temperature_threshold_c"]})["blt"]
        common = good.astype(bool) & np.isfinite(z + t + s) & (z >= 0) & (z <= bcfg["max_depth_m"])
        for method in operational:
            a, b = interpolated[method]; common &= np.isfinite(a + b)
        metadata = {"region": "core", "platform_group": str(day.platform_group.values[i]),
                    "source_profile_index": int(day.source_profile_index.values[i]),
                    "n_common_levels": int(common.sum()), "independent_of_GLORYS_proven": False}
        if common.sum() < 2:
            for threshold in cfg["temperature_thresholds_c"]:
                for method in states:
                    records.append({**metadata, "method": method, "temperature_threshold_c": threshold,
                                    "excluded_reason": "fewer_than_two_common_levels",
                                    "oracle_not_a_forecast": method.startswith("oracle")})
            continue
        zz = np.unique(z[common])
        order = np.array([np.flatnonzero(common & (z == a))[0] for a in zz])
        threshold_settings = {**settings, "temperature_threshold_c": cfg["primary_temperature_threshold_c"]}
        target_diag = diagnose_all(t[order], s[order], zz, y, x, threshold_settings, cfg["temperature_thresholds_c"])
        method_diag = {m: diagnose_all(a[order], b[order], zz, y, x, threshold_settings,
                                     cfg["temperature_thresholds_c"]) for m, (a, b) in interpolated.items()}
        allowed_gap = np.where(zz[:-1] < 200, settings["en4_max_gap_upper_m"], settings["en4_max_gap_deep_m"])
        nmask = (np.diff(zz) <= allowed_gap) & ((zz[:-1] + zz[1:]) / 2 <= bcfg["max_depth_m"])
        nmask &= np.isfinite(target_diag[cfg["primary_temperature_threshold_c"]]["N2"])
        for method in operational:
            nmask &= np.isfinite(method_diag[method][cfg["primary_temperature_threshold_c"]]["N2"])
        for threshold in cfg["temperature_thresholds_c"]:
            opt = {**settings, "temperature_threshold_c": threshold}
            observed_native = native_diagnose(z, t, s, good.astype(bool), y, x, opt)
            observed_common = native_diagnose(z, t, s, common, y, x, opt)
            layers = {m: native_diagnose(z, a, b, common, y, x, opt) for m, (a, b) in interpolated.items()}
            layer_common = {v: np.isfinite(observed_common[v]) and all(
                np.isfinite(layers[m][v]) for m in operational) for v in ("mld", "ild", "blt")}
            for method, (a, b) in interpolated.items():
                md = method_diag[method][threshold]
                record = {**metadata, "method": method, "temperature_threshold_c": threshold,
                    "excluded_reason": "", "oracle_not_a_forecast": method.startswith("oracle"), "initial_BLT_m": float(initial),
                    "T_RMSE": float(np.sqrt(np.mean((a[common] - t[common]) ** 2))),
                    "S_RMSE": float(np.sqrt(np.mean((b[common] - s[common]) ** 2))),
                    "N2_MAE": float(np.mean(abs(md["N2"][nmask] - target_diag[threshold]["N2"][nmask]))) if nmask.any() else np.nan,
                    "n_common_N2_pairs": int(nmask.sum())}
                for v in ("mld", "ild", "blt"):
                    error = abs(layers[method][v] - observed_common[v])
                    record[v + "_MAE"] = float(error) if layer_common[v] else np.nan
                    record[v + "_pairwise_MAE"] = float(error)
                    record[v + "_observed_native_m"] = float(observed_native[v])
                    record[v + "_observed_common_m"] = float(observed_common[v])
                    record[v + "_model_m"] = float(layers[method][v])
                records.append(record)
                if np.isfinite(initial):
                    label = "core_initial_barrier" if initial >= settings["barrier_presence_m"] else "core_initial_no_barrier"
                    records.append({**record, "region": label})
    return records
