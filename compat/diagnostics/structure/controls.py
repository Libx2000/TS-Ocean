"""Truth-blind, finite-pressure controls in SA/CT coordinates.

Depth integrals of SA and CT on declared geometric weights are conserved by
the full repair, mixing and smoother. These are NOT mass/salt/energy budgets.
The local nonlinear repair is NOT a global minimum or a published CMAS replica.
"""
import gsw
import numpy as np


def layer_weights(z):
    z = np.asarray(z, float)
    if z.ndim != 1 or len(z) < 2 or z[0] < 0 or np.any(np.diff(z) <= 0):
        raise ValueError("Need at least two increasing positive-down depths")
    edges = np.r_[0., (z[:-1] + z[1:]) / 2, z[-1] + (z[-1] - z[-2]) / 2]
    return np.diff(edges)


def coordinates(pt, sp, z, lat, lon):
    pt, sp = np.asarray(pt, float), np.asarray(sp, float)
    if pt.shape != sp.shape or pt.shape[-1] != len(z):
        raise ValueError("T/S must have equal depth-last shapes")
    y = np.broadcast_to(lat, pt.shape[:-1])
    x = np.broadcast_to(lon, pt.shape[:-1])
    p = np.broadcast_to(gsw.p_from_z(-np.asarray(z), y[..., None]), pt.shape)
    valid = np.isfinite(pt) & np.isfinite(sp)
    sa = gsw.SA_from_SP(np.where(valid, sp, np.nan), p, x[..., None], y[..., None])
    ct = gsw.CT_from_pt(sa, np.where(valid, pt, np.nan))
    if np.any(valid & ~np.isfinite(sa + ct)):
        raise ValueError("Finite source T/S falls outside the supported TEOS-10 state")
    return sa, ct, p, y, x, valid


def to_ptsp(sa, ct, p, y, x, valid):
    pt = np.where(valid, gsw.pt_from_CT(sa, ct), np.nan)
    sp = np.where(valid, gsw.SP_from_SA(sa, p, x[..., None], y[..., None]), np.nan)
    if np.any(valid & ~np.isfinite(pt + sp)):
        raise FloatingPointError("Control created nonfinite values; do not drop failed cells")
    return pt, sp


def coefficients(sa, ct, p, y):
    n2, pmid = gsw.Nsquared(sa, ct, p, y[..., None], axis=-1)
    v, a, b = gsw.specvol_alpha_beta((sa[..., 1:] + sa[..., :-1]) / 2,
                                    (ct[..., 1:] + ct[..., :-1]) / 2, pmid)
    gravity = gsw.grav(y[..., None], p)
    factor = ((gravity[..., 1:] + gravity[..., :-1]) / 2) ** 2 / (v * 1e4 * np.diff(p, axis=-1))
    return n2, factor, a, b


def _bound_scale(current, delta, low, high):
    room = np.where(delta > 0, high - current, current - low)
    return np.minimum(1., np.maximum(0., room / np.maximum(abs(delta), 1e-30)))


def repair(sa0, ct0, p, y, weights, settings, variable="joint"):
    """Alternating disjoint-pair, weighted first-order buoyancy repair.

    Every pair increment conserves the weighted SA and CT integrals. Recompute
    exact GSW N2 between sweeps; expose residual violations when iteration/bound
    limits prevent convergence rather than relabeling them as stable.
    """
    sa, ct = sa0.copy(), ct0.copy()
    vt = settings["ct_scale_c"] ** 2 if variable != "SA_only" else 0.
    vs = settings["sa_scale_gkg"] ** 2 if variable != "CT_only" else 0.
    tolerance = settings["negative_tolerance_s2"]
    limited = 0; used = 0
    for iteration in range(settings["max_iterations"]):
        n2 = gsw.Nsquared(sa, ct, p, y[..., None], axis=-1)[0]
        if not np.any(np.isfinite(n2) & (n2 < -tolerance)):
            break
        used = iteration + 1
        for parity in (0, 1):
            i = np.arange(parity, sa.shape[-1] - 1, 2); j = i + 1
            if not len(i):
                continue
            n2, factor, a, b = coefficients(sa, ct, p, y)
            active = np.isfinite(n2[..., i]) & (n2[..., i] < -tolerance)
            # Set the linearized buoyancy gap to zero, not a tuned positive floor.
            deficit = np.where(active, -n2[..., i] / factor[..., i], 0.)
            aa, bb = a[..., i], b[..., i]
            denominator = (aa * aa * vt + bb * bb * vs) * (1 / weights[i] + 1 / weights[j])
            lam = np.divide(deficit, denominator, out=np.zeros_like(deficit),
                            where=active & np.isfinite(denominator) & (denominator > 1e-30))
            dt_i = lam * aa * vt / weights[i]; dt_j = -lam * aa * vt / weights[j]
            ds_i = -lam * bb * vs / weights[i]; ds_j = lam * bb * vs / weights[j]
            steps = (dt_i, dt_j, ds_i, ds_j)
            scales = (settings["ct_scale_c"], settings["ct_scale_c"],
                      settings["sa_scale_gkg"], settings["sa_scale_gkg"])
            extent = np.maximum.reduce([abs(d) / s for d, s in zip(steps, scales)])
            scale = np.minimum(1., settings["step_limit_scale"] / np.maximum(extent, 1e-30))
            for current, delta, original, limit, lower, upper in (
                (ct[..., i], dt_i, ct0[..., i], settings["max_ct_change_c"], -4., 42.),
                (ct[..., j], dt_j, ct0[..., j], settings["max_ct_change_c"], -4., 42.),
                (sa[..., i], ds_i, sa0[..., i], settings["max_sa_change_gkg"], 0., 45.),
                (sa[..., j], ds_j, sa0[..., j], settings["max_sa_change_gkg"], 0., 45.),
            ):
                scale = np.minimum(scale, _bound_scale(current, delta,
                    np.maximum(lower, original - limit), np.minimum(upper, original + limit)))
            scale = np.where(active & np.isfinite(scale), scale, 0.)
            limited += int((active & (scale < .999999)).sum())
            # Zero inactive increments explicitly: 0 * NaN must never poison wet cells.
            dt_i, dt_j, ds_i, ds_j = [np.where(active, d * scale, 0.) for d in steps]
            ct[..., i] += dt_i; ct[..., j] += dt_j
            sa[..., i] += ds_i; sa[..., j] += ds_j
    n2 = gsw.Nsquared(sa, ct, p, y[..., None], axis=-1)[0]
    return sa, ct, {"iterations": used, "limited_pair_updates": limited,
                    "remaining_pairs_below_tolerance": int((n2 < -tolerance).sum()),
                    "claimed_global_minimum": False}


def mixing(sa0, ct0, p, y, weights, tolerance):
    """Irreversible union of neighboring unstable blocks, conserving SA/CT sums."""
    shape = sa0.shape; k = shape[-1]; n = int(np.prod(shape[:-1]))
    sa, ct = sa0.copy(), ct0.copy()
    joined = np.zeros(shape[:-1] + (k - 1,), bool)
    valid = np.isfinite(sa0 + ct0).reshape(n, k)
    offsets = np.arange(n)[:, None] * k
    used = 0
    for iteration in range(k):
        n2 = gsw.Nsquared(sa, ct, p, y[..., None], axis=-1)[0]
        newly = np.isfinite(n2) & (n2 < -tolerance) & ~joined
        if not np.any(newly):
            break
        joined |= newly; used = iteration + 1
        group = np.concatenate([np.zeros((n, 1), int), np.cumsum(~joined.reshape(n, k - 1), axis=-1)], axis=-1)
        ids = (offsets + group).ravel()
        w = np.broadcast_to(weights, (n, k)) * valid
        denominator = np.bincount(ids, weights=w.ravel(), minlength=n * k)
        for original, destination in ((sa0, sa), (ct0, ct)):
            numerator = np.bincount(ids, weights=(np.where(valid, original.reshape(n, k), 0) * w).ravel(), minlength=n * k)
            means = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
            destination[...] = np.where(valid, means[ids].reshape(n, k), np.nan).reshape(shape)
    n2 = gsw.Nsquared(sa, ct, p, y[..., None], axis=-1)[0]
    return sa, ct, {"iterations": used, "remaining_pairs_below_tolerance": int((n2 < -tolerance).sum())}


def diffuse(values, z, weights, time):
    """Batch finite-volume implicit diffusion; no flux across NaNs or endpoints."""
    values = np.asarray(values, float); valid = np.isfinite(values)
    conductance = (valid[..., 1:] & valid[..., :-1]) / np.diff(z)
    edge = np.asarray(time)[..., None] * conductance
    lower = np.concatenate([np.zeros_like(values[..., :1]), -edge], axis=-1)
    upper = np.concatenate([-edge, np.zeros_like(values[..., :1])], axis=-1)
    diagonal = weights - lower - upper
    rhs = np.where(valid, values, 0.) * weights
    b = diagonal.copy(); d = rhs.copy()
    for j in range(1, values.shape[-1]):
        ratio = lower[..., j] / b[..., j - 1]
        b[..., j] -= ratio * upper[..., j - 1]
        d[..., j] -= ratio * d[..., j - 1]
    out = np.empty_like(values); out[..., -1] = d[..., -1] / b[..., -1]
    for j in range(values.shape[-1] - 2, -1, -1):
        out[..., j] = (d[..., j] - upper[..., j] * out[..., j + 1]) / b[..., j]
    return np.where(valid, out, np.nan)


def column_norm(sa, ct, sa0, ct0, weights, settings):
    valid = np.isfinite(sa0 + ct0)
    error = ((sa - sa0) / settings["sa_scale_gkg"]) ** 2 + ((ct - ct0) / settings["ct_scale_c"]) ** 2
    return np.sqrt(np.nansum(error * weights, axis=-1) / np.maximum(np.sum(valid * weights, axis=-1), 1e-30))


def matched_smooth(sa0, ct0, reference_sa, reference_ct, z, weights, repair_settings, settings):
    """Match joint repair's standardized SA/CT RMS in EACH column, truth-blind."""
    target = column_norm(reference_sa, reference_ct, sa0, ct0, weights, repair_settings)
    lo = np.zeros_like(target); hi = np.ones_like(target)
    def candidate(time):
        a = diffuse(sa0, z, weights, time); b = diffuse(ct0, z, weights, time)
        return a, b, column_norm(a, b, sa0, ct0, weights, repair_settings)
    for _ in range(settings["bracket_iterations"]):
        _, _, norm = candidate(hi)
        too_small = norm < target
        if not np.any(too_small):
            break
        hi = np.where(too_small, hi * 4, hi)
    _, _, maximum = candidate(hi)
    attainable = maximum >= target * (1 - settings["relative_tolerance"])
    for _ in range(settings["bisection_iterations"]):
        mid = (lo + hi) / 2; _, _, norm = candidate(mid)
        small = norm < target
        lo = np.where(small, mid, lo); hi = np.where(small, hi, mid)
    time = np.where(target == 0, 0., np.where(attainable, (lo + hi) / 2, hi))
    sa, ct, norm = candidate(time)
    relative = np.divide(abs(norm - target), target, out=np.zeros_like(target), where=target > 1e-12)
    return sa, ct, {"amplitude_unattainable_columns": int((~attainable & (target > 1e-12)).sum()),
                    "amplitude_mismatch_columns": int((relative > settings["relative_tolerance"]).sum()),
                    "maximum_relative_amplitude_mismatch": float(np.max(relative)),
                    "matching_metric": "per-column depth-weighted normalized SA/CT increment RMS"}


def apply_controls(pt, sp, z, lat, lon, cfg):
    sa0, ct0, p, y, x, valid = coordinates(pt, sp, z, lat, lon)
    weights = layer_weights(z); settings = cfg["repair"]
    states = {"raw": (sa0, ct0, {})}
    states["joint"] = repair(sa0, ct0, p, y, weights, settings)
    a, b, _ = states["joint"]
    states["joint_half"] = (sa0 + .5 * (a - sa0), ct0 + .5 * (b - ct0), {})
    for method in ("CT_only", "SA_only"):
        states[method] = repair(sa0, ct0, p, y, weights, settings, method)
    states["mixing"] = mixing(sa0, ct0, p, y, weights, settings["negative_tolerance_s2"])
    states["matched_smooth"] = matched_smooth(sa0, ct0, a, b, z, weights, settings, cfg["smoothing"])
    result = {}
    for method, (sa, ct, meta) in states.items():
        # Raw is byte-value-preserving rather than round-tripped through GSW.
        t, s = (np.asarray(pt, float).copy(), np.asarray(sp, float).copy()) if method == "raw" else to_ptsp(sa, ct, p, y, x, valid)
        if not np.array_equal(np.isfinite(t + s), valid):
            raise FloatingPointError("Control changed the valid T/S support")
        drift_sa = np.nansum((sa - sa0) * weights, axis=-1)
        drift_ct = np.nansum((ct - ct0) * weights, axis=-1)
        actual_n2 = gsw.Nsquared(sa, ct, p, y[..., None], axis=-1)[0]
        amplitude = column_norm(sa, ct, sa0, ct0, weights, settings)
        wet_columns = np.any(valid, axis=-1)
        meta = {**meta, "max_abs_SA_depth_integral_change_gkg_m": float(np.max(abs(drift_sa))),
                "max_abs_CT_depth_integral_change_C_m": float(np.max(abs(drift_ct))),
                "remaining_pairs_below_tolerance": int((actual_n2 < -settings["negative_tolerance_s2"]).sum()),
                "wet_columns": int(wet_columns.sum()), "finite_adjacent_pairs": int(np.isfinite(actual_n2).sum()),
                "mean_column_increment_RMS_normalized_SACT": float(np.mean(amplitude[wet_columns])) if wet_columns.any() else 0.,
                "max_column_increment_RMS_normalized_SACT": float(np.max(amplitude)),
                "max_abs_delta_potential_T_C": float(np.max(np.where(valid, abs(t - pt), 0))),
                "max_abs_delta_practical_S": float(np.max(np.where(valid, abs(s - sp), 0))),
                "geometric_bottom_edge_m": float(z[-1] + (z[-1] - z[-2]) / 2),
                "not_a_heat_or_salt_mass_budget": True}
        result[method] = (t, s, meta)
    return result
