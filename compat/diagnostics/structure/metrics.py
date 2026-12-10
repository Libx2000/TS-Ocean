"""Common-support diagnostics; observed/counterfactual truth never enters controls."""
import gsw
import numpy as np

from .controls import layer_weights


def mean(value, weight, mask=None):
    value, weight = np.broadcast_arrays(value, weight)
    good = np.isfinite(value) & np.isfinite(weight) & (weight > 0)
    if mask is not None:
        good &= np.broadcast_to(mask, good.shape)
    denominator = np.where(good, weight, 0.).sum()
    return float(np.where(good, value * weight, 0.).sum() / denominator) if denominator > 0 else np.nan


def diagnose_all(t, s, z, y, x, baseline_settings, thresholds):
    from tsocean.physics import diagnose
    from ts_ocean_data.physics import column_layers
    primary = diagnose(t, s, z, y, x, baseline_settings)
    shape = t.shape[:-1]
    pressure = np.broadcast_to(gsw.p_from_z(-z, np.broadcast_to(y, shape)[..., None]), t.shape)
    sa = gsw.SA_from_SP(s, pressure, np.broadcast_to(x, shape)[..., None], np.broadcast_to(y, shape)[..., None])
    results = {}
    for threshold in thresholds:
        layers = column_layers(z, t.reshape(-1, len(z)).T, sa.reshape(-1, len(z)).T,
            primary["sigma0"].reshape(-1, len(z)).T,
            {**baseline_settings, "temperature_threshold_c": threshold})
        results[threshold] = {**primary, **{k: v.reshape(shape) for k, v in layers.items()}}
    return results


def background_regimes(diag, epsilon=1e-7):
    nt, ns, n = [diag[k] for k in ("N2_T", "N2_S", "N2")]
    finite = np.isfinite(n)
    labels = np.full(n.shape, "other", dtype="U24")
    labels[finite & (n < -epsilon)] = "unstable"
    labels[finite & (abs(n) <= epsilon)] = "weak"
    stable = finite & (n > epsilon)
    labels[stable & (nt >= abs(ns))] = "thermal_dominated"
    labels[stable & (ns >= abs(nt))] = "haline_dominated"
    labels[stable & (nt < 0) & (ns > 0)] = "haline_compensated"
    labels[~finite] = "missing"
    return labels


def _error(pred, truth, weight, mask, rmse=False):
    return np.sqrt(mean((pred - truth) ** 2, weight, mask)) if rmse else mean(abs(pred - truth), weight, mask)


def all_states(fields, truth, base, cfg):
    states = {**fields, "persistence": base}
    if cfg["diagnostic_oracles"]:
        # Diagnostic upper-bound interventions; masked to raw forecast support.
        support = np.isfinite(fields["raw"][0] + fields["raw"][1])
        states.update(oracle_T=(np.where(support, truth[0], np.nan), fields["raw"][1]),
                      oracle_S=(fields["raw"][0], np.where(support, truth[1], np.nan)),
                      oracle_both=(np.where(support, truth[0], np.nan), np.where(support, truth[1], np.nan)))
    return states


def grid_scores(fields, truth, base, z, lat, lon, cfg, bcfg):
    """Return compact daily scores, threshold/depth diagnostics and optional maps."""
    y, x = lat[:, None], lon[None, :]
    settings = bcfg["physics"]; thresholds = cfg["temperature_thresholds_c"]
    primary = cfg["primary_temperature_threshold_c"]
    operational = [*cfg["methods"], "persistence"]
    states = all_states(fields, truth, base, cfg)
    diag = {m: diagnose_all(t, s, z, y, x, settings, thresholds) for m, (t, s) in states.items()}
    td = diagnose_all(*truth, z, y, x, settings, thresholds)
    bg = diagnose_all(*base, z, y, x, settings, [primary])[primary]
    regime = background_regimes(bg)
    core = bcfg["core_region"]
    core_mask = (y >= core["south"]) & (y <= core["north"]) & (x >= core["west"]) & (x <= core["east"])
    regions = {"core": core_mask}
    initial_blt = bg["blt"]
    regions["core_initial_barrier"] = core_mask & np.isfinite(initial_blt) & (initial_blt >= settings["barrier_presence_m"])
    regions["core_initial_no_barrier"] = core_mask & np.isfinite(initial_blt) & (initial_blt < settings["barrier_presence_m"])
    for name, (west, east) in cfg["subregions"].items():
        regions[name] = core_mask & (x >= west) & ((x < east) if east < core["east"] else (x <= east))
    common = np.isfinite(truth[0] + truth[1])
    for method in operational:
        common &= np.isfinite(states[method][0] + states[method][1])
    pair_common = np.isfinite(td[primary]["N2"])
    for method in operational:
        pair_common &= np.isfinite(diag[method][primary]["N2"])
    midpoint = (z[:-1] + z[1:]) / 2
    grid_rows, diagnostic_rows, oracle_rows, maps = [], [], [], {}
    for region, region_mask in regions.items():
        area = np.cos(np.deg2rad(y)) * region_mask
        for threshold in thresholds:
            obs = td[threshold]
            layer_common = {v: np.isfinite(obs[v]) for v in ("mld", "ild", "blt")}
            for method in operational:
                for variable in layer_common:
                    layer_common[variable] &= np.isfinite(diag[method][threshold][variable])
            for method, (t, s) in states.items():
                d = diag[method][threshold]
                row = {"method": method, "region": region, "temperature_threshold_c": threshold,
                       "oracle_not_a_forecast": method.startswith("oracle"),
                       "n_common_TS": int((common & region_mask[..., None] & (z <= bcfg["max_depth_m"])).sum())}
                for v, prediction, target in (("T", t, truth[0]), ("S", s, truth[1])):
                    row[v + "_RMSE"] = _error(prediction, target, area[..., None], common & (z <= bcfg["max_depth_m"]), True)
                for v in ("N2", "sigma0"):
                    vm = pair_common & (midpoint <= bcfg["max_depth_m"]) if v == "N2" else common & (z <= bcfg["max_depth_m"])
                    row[v + "_MAE"] = _error(d[v], obs[v], area[..., None], vm)
                for v in ("mld", "ild", "blt"):
                    row[v + "_MAE"] = _error(d[v], obs[v], area, layer_common[v])
                    row[v + "_n_common_columns"] = int((layer_common[v] & region_mask).sum())
                    row[v + "_finite_fraction"] = mean(np.isfinite(d[v]), area)
                    # Secondary pairwise support must not replace the fixed-support primary score.
                    row[v + "_pairwise_MAE"] = _error(d[v], obs[v], area, np.isfinite(d[v] + obs[v]))
                row["out_of_range_TS_cells"] = int((((t < -3) | (t > 40) | (s < 0) | (s > 45)) & region_mask[..., None]).sum())
                grid_rows.append(row)
                if cfg["save_maps"] and region == "core" and threshold == primary and method in operational:
                    maps[method + "__blt_abs_error"] = np.where(layer_common["blt"] & region_mask, abs(d["blt"] - obs["blt"]), np.nan).astype("float32")
                    error = np.where(pair_common & (midpoint <= 200), np.maximum(-d["N2"], 0) * np.diff(z), np.nan)
                    valid = np.any(np.isfinite(error), axis=-1) & region_mask
                    maps[method + "__negative_N2_integral_upper200"] = np.where(valid, np.nansum(error, axis=-1), np.nan).astype("float32")
    area = np.cos(np.deg2rad(y)) * core_mask
    # GLORYS can also contain weak negative N2. Include its diagnostic baseline
    # rather than implying that eliminating every negative value proves skill.
    for method in [*operational, "glorys_reference"]:
        reference_only = method == "glorys_reference"
        d = td[primary] if reference_only else diag[method][primary]
        nt_error = d["N2_T"] - td[primary]["N2_T"]
        ns_error = d["N2_S"] - td[primary]["N2_S"]
        source = truth if reference_only else states[method]
        grad_t = np.diff(source[0] - truth[0], axis=-1) / np.diff(z)
        grad_s = np.diff(source[1] - truth[1], axis=-1) / np.diff(z)
        for low, high in cfg["depth_bands_m"]:
            band = (midpoint >= low) & ((midpoint < high) if high < bcfg["max_depth_m"] else (midpoint <= high))
            groups = {"all": np.ones_like(pair_common)}
            # Pre-initialization background strata, never target-skill-selected strata.
            groups.update({r: regime == r for r in ("haline_compensated", "thermal_dominated", "haline_dominated", "weak", "unstable", "other")})
            for group, group_mask in groups.items():
                mask = pair_common & band & group_mask
                epsilons = cfg["negative_N2_thresholds_s2"] if group == "all" else [1e-7]
                for epsilon in epsilons:
                    n2 = d["N2"]; negative = n2 < -epsilon
                    column_valid = np.any(mask, axis=-1)
                    diagnostic_rows.append({"method": method, "depth_low_m": low, "depth_high_m": high,
                        "diagnostic_reference_only": reference_only,
                        "background_regime": group, "negative_threshold_s2": epsilon,
                        "negative_pair_fraction": mean(negative, area[..., None], mask),
                        "negative_column_fraction": mean(np.any(negative & mask, axis=-1), area, column_valid),
                        "negative_amplitude_mean_s2": mean(np.where(negative, -n2, 0), area[..., None] * np.diff(z), mask),
                        "N2_MAE": _error(n2, td[primary]["N2"], area[..., None], mask),
                        "T_error_gradient_RMSE_C_per_m": np.sqrt(mean(grad_t ** 2, area[..., None], mask)),
                        "S_error_gradient_RMSE_per_m": np.sqrt(mean(grad_s ** 2, area[..., None], mask)),
                        "N2_T_error_MSE": mean(nt_error ** 2, area[..., None], mask),
                        "N2_S_error_MSE": mean(ns_error ** 2, area[..., None], mask),
                        "N2_component_error_cross_moment": mean(nt_error * ns_error, area[..., None], mask),
                        "n_common_pairs": int((mask & core_mask[..., None]).sum())})
    if cfg["diagnostic_oracles"]:
        rho0 = td[primary]["sigma0"]
        et = diag["oracle_S"][primary]["sigma0"] - rho0  # predicted T, true S
        es = diag["oracle_T"][primary]["sigma0"] - rho0
        joint = diag["raw"][primary]["sigma0"] - rho0
        nonlinear = joint - et - es
        for low, high in cfg["depth_bands_m"]:
            mask = common & (z >= low) & ((z < high) if high < bcfg["max_depth_m"] else (z <= high))
            oracle_rows.append({"depth_low_m": low, "depth_high_m": high,
                "temperature_density_error_MSE": mean(et ** 2, area[..., None], mask),
                "salinity_density_error_MSE": mean(es ** 2, area[..., None], mask),
                "density_error_cross_moment": mean(et * es, area[..., None], mask),
                "nonlinear_density_error_MSE": mean(nonlinear ** 2, area[..., None], mask),
                "nonlinear_cross_term": mean(2 * nonlinear * (et + es), area[..., None], mask),
                "joint_density_error_MSE": mean(joint ** 2, area[..., None], mask),
                "interpretation": "error-intervention algebra, not ensemble covariance or ocean causal attribution"})
    return grid_rows, diagnostic_rows, oracle_rows, maps
