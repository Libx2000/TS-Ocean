"""TEOS-10, positive-down depth, potential T / practical S; no hidden repair."""
import gsw
import numpy as np
from ts_ocean_data.physics import column_layers


def diagnose(pt, sp, depth, lat, lon, settings):
    """Inputs (..., depth); broadcast profile latitude/longitude to leading axes."""
    pt, sp = np.asarray(pt, float), np.asarray(sp, float)
    z = np.asarray(depth, float)
    if pt.shape != sp.shape or pt.shape[-1] != len(z) or np.any(np.diff(z) <= 0):
        raise ValueError("Need paired T/S profiles on increasing positive-down depth")
    shape = pt.shape[:-1]; y = np.broadcast_to(lat, shape); x = np.broadcast_to(lon, shape)
    p = np.broadcast_to(gsw.p_from_z(-z, y[..., None]), pt.shape)
    sa = gsw.SA_from_SP(sp, p, x[..., None], y[..., None])
    ct = gsw.CT_from_pt(sa, pt); rho = gsw.sigma0(sa, ct)
    n2, pmid = gsw.Nsquared(sa, ct, p, y[..., None], axis=-1)
    # Algebraic decomposition identical to the installed GSW Nsquared formula.
    v, a, b = gsw.specvol_alpha_beta((sa[..., 1:] + sa[..., :-1]) / 2,
        (ct[..., 1:] + ct[..., :-1]) / 2, pmid)
    g = gsw.grav(y[..., None], p); gm = (g[..., 1:] + g[..., :-1]) / 2
    factor = gm ** 2 / (v * 1e4 * np.diff(p, axis=-1))
    nt = -factor * a * np.diff(ct, axis=-1)
    ns = factor * b * np.diff(sa, axis=-1)
    layers = column_layers(z, pt.reshape(-1, len(z)).T, sa.reshape(-1, len(z)).T,
                           rho.reshape(-1, len(z)).T, settings)
    return {**{k: value.reshape(shape) for k, value in layers.items()}, "N2": n2,
            "N2_T": nt, "N2_S": ns, "sigma0": rho}


def limited_interpolation(z, t, s, target, settings):
    from ts_ocean_data.en4 import interpolate_profile
    return interpolate_profile(z, t, s, target, settings)


def native_diagnose(z, t, s, valid, lat, lon, settings):
    from ts_ocean_data.en4 import native_layer_diagnostics
    return native_layer_diagnostics(z, t, s, valid, lat, lon,
        {**settings, "max_depth_m": 1000})


def weighted_mean(value, weight, mask=None):
    value, weight = np.broadcast_arrays(value, weight)
    good = np.isfinite(value) & np.isfinite(weight) & (weight > 0)
    if mask is not None:
        good &= np.broadcast_to(mask, value.shape)
    denominator = np.where(good, weight, 0).sum()
    return float(np.where(good, value * weight, 0).sum() / denominator) if denominator > 0 else float("nan")
