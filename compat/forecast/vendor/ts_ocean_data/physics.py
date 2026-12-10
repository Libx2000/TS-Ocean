"""TEOS-10 diagnostics. Never sort density or adjust source profiles here."""
from __future__ import annotations
import gsw
import numpy as np
import xarray as xr


def reference_value(z, values, reference):
    """Linear interpolation in depth without extrapolation or bridging NaNs."""
    j = np.searchsorted(z, reference)
    if j < len(z) and np.isclose(z[j], reference):
        return values[j]
    if j == 0 or j == len(z):
        return np.full(values.shape[1:], np.nan)
    w = (reference - z[j - 1]) / (z[j] - z[j - 1])
    return values[j - 1] * (1 - w) + values[j] * w


def first_crossing(z, anomaly, reference, threshold):
    """First upward threshold crossing; missing/censored depths are NaN, not bottom."""
    z = np.asarray(z)
    threshold = np.asarray(threshold)
    shape = anomaly.shape[1:]
    result = np.full(shape, np.nan)
    flag = np.full(shape, 1, dtype=np.int8)  # 1 right-censored
    alive = np.isfinite(threshold) & (threshold > 0)
    flag[~alive] = 2  # 2 invalid reference / profile gap
    previous_z = reference
    previous = np.zeros(shape)
    for k in np.flatnonzero(z > reference):
        current = anomaly[k]
        broken = alive & ~np.isfinite(current)
        flag[broken] = 2
        alive &= np.isfinite(current)
        hit = alive & (current >= threshold)
        if np.any(hit):
            weight = (threshold - previous) / np.where(current != previous, current - previous, np.nan)
            result[hit] = previous_z + weight[hit] * (z[k] - previous_z)
            flag[hit] = 0
            alive[hit] = False
        previous = current
        previous_z = z[k]
    return result.astype(np.float32), flag


def column_layers(z, pt, sa, sigma, cfg):
    ref = cfg["reference_depth_m"]
    delta = cfg["temperature_threshold_c"]
    tr = reference_value(z, pt, ref)
    sr = reference_value(z, sa, ref)
    rhor = reference_value(z, sigma, ref)
    # Density threshold uses the exact TEOS-10 response to cooling by delta at fixed SA.
    ctr = gsw.CT_from_pt(sr, tr)
    drho = gsw.sigma0(sr, gsw.CT_from_pt(sr, tr - delta)) - gsw.sigma0(sr, ctr)
    ild, iflag = first_crossing(z, np.abs(pt - tr), ref, np.full(tr.shape, delta))
    mld, mflag = first_crossing(z, sigma - rhor, ref, drho)
    # Both profiles must have a finite reference for either diagnostic.
    bad_ref = ~np.isfinite(tr + sr + rhor)
    ild[bad_ref], mld[bad_ref] = np.nan, np.nan
    iflag[bad_ref], mflag[bad_ref] = 2, 2
    blt = np.maximum(ild - mld, 0).astype(np.float32)
    return {"mld": mld, "ild": ild, "blt": blt,
            "mld_flag": mflag, "ild_flag": iflag,
            "density_threshold": drho.astype(np.float32)}


def diagnose_ocean(ds, cfg):
    z, lat, lon = ds.depth.values, ds.lat.values, ds.lon.values
    pt = ds.thetao.values.astype(np.float64)
    sp = ds.so.values.astype(np.float64)
    p = gsw.p_from_z(-z[:, None, None], lat[None, :, None])
    p = np.broadcast_to(p, (len(z), len(lat), len(lon)))
    sa = gsw.SA_from_SP(sp, p[None], lon[None, None, None, :], lat[None, None, :, None])
    ct = gsw.CT_from_pt(sa, pt)
    sigma = gsw.sigma0(sa, ct)
    n2, pmid = gsw.Nsquared(sa, ct, p[None], lat=lat[None, None, :, None], axis=1)
    turner, rsubrho, _ = gsw.Turner_Rsubrho(sa, ct, p[None], axis=1)
    coords = {"time": ds.time.values, "depth": z, "lat": lat, "lon": lon,
              "depth_mid": (z[:-1] + z[1:]) / 2}
    dims = ("time", "depth", "lat", "lon")
    mid_dims = ("time", "depth_mid", "lat", "lon")
    out = xr.Dataset({"SA": (dims, sa), "CT": (dims, ct), "sigma0": (dims, sigma),
                      "N2": (mid_dims, n2), "turner_angle": (mid_dims, turner)}, coords=coords)
    # Rsubrho can be singular at zero gradients; do not encode it as a bounded regime label.
    out.SA.attrs.update(units="g kg-1", long_name="Absolute Salinity")
    out.CT.attrs.update(units="degree_Celsius", long_name="Conservative Temperature")
    out.sigma0.attrs.update(units="kg m-3", long_name="Potential density anomaly referenced to 0 dbar")
    out.N2.attrs.update(units="s-2", long_name="TEOS-10 buoyancy frequency squared; negative values retained")
    out.turner_angle.attrs.update(units="degree", long_name="TEOS-10 Turner angle; not a direct mixing-rate observation")
    results = [column_layers(z, pt[i], sa[i], sigma[i], cfg) for i in range(len(pt))]
    for name in results[0]:
        out[name] = (("time", "lat", "lon"), np.stack([x[name] for x in results]))
        out[name].attrs["units"] = "kg m-3" if name == "density_threshold" else "1" if "flag" in name else "m"
    for name in ("mld_flag", "ild_flag"):
        out[name].attrs.update(flag_values=np.array([0, 1, 2], dtype=np.int8),
                               flag_meanings="crossing_found right_censored invalid_reference_or_gap")
    out.attrs.update(reference_depth_m=cfg["reference_depth_m"],
                     temperature_threshold_c=cfg["temperature_threshold_c"],
                     ild_criterion="first absolute potential-temperature departure >= threshold from reference",
                     mld_criterion="first sigma0 increase >= exact TEOS10 density response to reference cooling",
                     blt_criterion="max(ILD-MLD,0); NaN if either depth missing; no bottom substitution",
                     definition_status=cfg["blt_definition_status"], gsw_version=gsw.__version__)
    return out
