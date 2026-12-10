from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import xarray as xr
from netCDF4 import Dataset, chartostring, num2date
import gsw

from .common import atomic_netcdf, completed, provenance
from .inventory import read_manifest
from .physics import column_layers


def strings(values, join=True):
    arr = np.ma.asarray(values).filled(b"")
    if join and arr.ndim > 1:
        arr = chartostring(arr)
    if arr.dtype.kind == "S":
        arr = np.char.decode(arr, "ascii", errors="replace")
    return np.char.strip(np.asarray(arr).astype(str))


def numeric(var, indices=None):
    values = var[:] if indices is None else var[indices]
    values = np.ma.asarray(values).astype(float).filled(np.nan)
    # EN4 uses lowercase _fillvalue in addition to/instead of CF _FillValue.
    for key in ("_fillvalue", "_FillValue", "missing_value"):
        if key in var.ncattrs():
            values[np.isclose(values, float(var.getncattr(key)))] = np.nan
    return values


def stable_platform_split(project, platform, seed, fraction):
    group = project + "|" + platform
    value = int(hashlib.sha256((seed + "|" + group).encode()).hexdigest()[:16], 16) / 2**64
    return "validation" if value < fraction else "assimilation_candidate"


def canonical_group(project, platform, instrument):
    """Do not let ARGO real-time/delayed-mode suffix changes leak platforms."""
    if platform.isdigit() and len(platform) == 7:
        return "WMO", platform
    family = next((x for x in ("ARGO","GTSPP","WOD","ASBO") if project.startswith(x)), project)
    return family, platform if platform else "UNKNOWN_INSTRUMENT_"+instrument


def qc_codes(values):
    out=np.full(values.shape,-1,dtype=np.int8)
    for value in range(10):out[values==str(value)]=value
    return out


def interpolate_profile(z, t, s, target, cfg):
    valid = np.isfinite(z + t + s) & (z >= 0)
    z, t, s = z[valid], t[valid], s[valid]
    order = np.argsort(z, kind="stable")
    z, t, s = z[order], t[order], s[order]
    z, first = np.unique(z, return_index=True)
    t, s = t[first], s[first]
    ot, os = np.full(len(target), np.nan), np.full(len(target), np.nan)
    for k, depth in enumerate(target):
        j = np.searchsorted(z, depth)
        if j < len(z) and np.isclose(z[j], depth):
            ot[k], os[k] = t[j], s[j]
        elif 0 < j < len(z):
            limit = cfg["en4_max_gap_upper_m"] if z[j - 1] < 200 else cfg["en4_max_gap_deep_m"]
            if z[j] - z[j - 1] <= limit:
                w = (depth - z[j - 1]) / (z[j] - z[j - 1])
                ot[k], os[k] = t[j - 1] * (1 - w) + t[j] * w, s[j - 1] * (1 - w) + s[j] * w
    return ot.astype(np.float32), os.astype(np.float32)


def native_layer_diagnostics(z,t,s,paired,lat,lon,cfg):
    valid=paired & np.isfinite(z+t+s) & (z>=0) & (z<=cfg["max_depth_m"]+cfg["en4_max_gap_deep_m"])
    order=np.flatnonzero(valid)
    order=order[np.argsort(z[order],kind="stable")]
    zz,first=np.unique(z[order],return_index=True);order=order[first]
    tt,ss=t[order],s[order]
    bad={"mld":np.nan,"ild":np.nan,"blt":np.nan,"mld_flag":2,"ild_flag":2,"density_threshold":np.nan}
    if len(zz)<2:return bad
    p=gsw.p_from_z(-zz,lat);sa=gsw.SA_from_SP(ss,p,lon,lat)
    sigma=gsw.sigma0(sa,gsw.CT_from_pt(sa,tt))
    # A large observation gap terminates usable information; never infer BLT across it.
    for k in range(1,len(zz)):
        limit=cfg["en4_max_gap_upper_m"] if zz[k-1]<200 else cfg["en4_max_gap_deep_m"]
        if zz[k]-zz[k-1]>limit:
            tt=tt.copy();sa=sa.copy();sigma=sigma.copy()
            tt[k:]=np.nan;sa[k:]=np.nan;sigma[k:]=np.nan
            break
    result=column_layers(zz,tt[:,None],sa[:,None],sigma[:,None],cfg)
    return {k:v[0] for k,v in result.items()}


def horizontal_operator(lat, lon, model_lat, model_lon):
    iy, ix = np.searchsorted(model_lat, lat, side="right") - 1, np.searchsorted(model_lon, lon, side="right") - 1
    iy, ix = np.clip(iy, 0, len(model_lat) - 2), np.clip(ix, 0, len(model_lon) - 2)
    wy = (lat - model_lat[iy]) / (model_lat[iy + 1] - model_lat[iy])
    wx = (lon - model_lon[ix]) / (model_lon[ix + 1] - model_lon[ix])
    weights = np.stack([(1-wy)*(1-wx), (1-wy)*wx, wy*(1-wx), wy*wx], axis=1)
    indices = np.stack([iy*len(model_lon)+ix, iy*len(model_lon)+ix+1,
                        (iy+1)*len(model_lon)+ix, (iy+1)*len(model_lon)+ix+1], axis=1)
    if np.any(weights < -1e-6) or not np.allclose(weights.sum(axis=1), 1):
        raise ValueError("Observation outside model grid")
    return indices.astype(np.int32), weights.astype(np.float32)


def process_en4(cfg, month):
    sources = read_manifest(cfg, month, "en4")
    if len(sources) != 1:
        raise ValueError("Multiple EN4 versions/bias corrections found. Select ONE version per month; never concatenate duplicates")
    root = Path(cfg["output_root"])
    path = root / "en4" / f"en4_{month}.nc"
    if completed(path, cfg):
        return
    ocean_path = root / "ocean" / f"ocean_{month}.nc"
    with xr.open_dataset(ocean_path) as model:
        zmodel, model_lat, model_lon = model.depth.values, model.lat.values, model.lon.values
    with Dataset(sources[0]["path"]) as nc:
        lat, lon, juld = numeric(nc["LATITUDE"]), numeric(nc["LONGITUDE"]), numeric(nc["JULD"])
        lon %= 360
        selected = np.isfinite(lat + lon + juld)
        selected &= (lat >= model_lat.min()) & (lat <= model_lat.max()) & (lon >= model_lon.min()) & (lon <= model_lon.max())
        for name in ("POSITION_QC", "PROFILE_POTM_QC", "PROFILE_PSAL_QC"):
            selected &= strings(nc[name][:]) == "1"
        optional_blank_counts = {}
        for name in ("JULD_QC", "PROFILE_DEPH_QC"):
            if name in nc.variables:
                qc = strings(nc[name][:])
                optional_blank_counts[name] = int(np.sum(selected & (qc == "")))
                selected &= np.isin(qc, ["1", ""])
        indices = np.flatnonzero(selected)
        z, t, s = [numeric(nc[name], indices) for name in ("DEPH_CORRECTED", "POTM_CORRECTED", "PSAL_CORRECTED")]
        tq, sq = [strings(nc[name][indices], join=False) for name in ("POTM_CORRECTED_QC", "PSAL_CORRECTED_QC")]
        dq = strings(nc["DEPH_CORRECTED_QC"][indices], join=False)
        paired = (tq == "1") & (sq == "1") & np.isin(dq, ["1", ""])
        paired &= np.isfinite(z + t + s) & (z >= 0) & (t >= -3) & (t <= 40) & (s >= 0) & (s <= 45)
        project = strings(nc["PROJECT_NAME"][indices])
        platform = strings(nc["PLATFORM_NUMBER"][indices])
        station = strings(nc["DC_REFERENCE"][indices])
        instrument = strings(nc["WMO_INST_TYPE"][indices])
        retained = np.sum(paired, axis=1) >= cfg["en4_min_paired_levels"]
        indices = indices[retained]
        z, t, s, tq, sq, dq, paired = [a[retained] for a in (z, t, s, tq, sq, dq, paired)]
        project, platform, station, instrument = [a[retained] for a in (project, platform, station, instrument)]
        juld, lat, lon = juld[indices], lat[indices], lon[indices]
        units = nc["JULD"].units.replace(" utc", "").replace(" UTC", "")
        timestamps = num2date(juld, units, only_use_cftime_datetimes=False, only_use_python_datetimes=True)
    count = len(indices)
    interpolated = [interpolate_profile(np.where(q, zz, np.nan), np.where(q, tt, np.nan),
                                        np.where(q, ss, np.nan), zmodel, cfg)
                    for zz, tt, ss, q in zip(z, t, s, paired)]
    gt = np.stack([a for a,b in interpolated]) if count else np.empty((0, len(zmodel)), np.float32)
    gs = np.stack([b for a,b in interpolated]) if count else np.empty_like(gt)
    # Unknown platform stays one conservative project/instrument group across all months.
    groups = [canonical_group(p,f,i) for p,f,i in zip(project,platform,instrument)]
    split = np.array([stable_platform_split(p, f, cfg["en4_split_seed"], cfg["en4_platform_holdout_fraction"])
                      for p,f in groups], dtype=str)
    op_idx, op_w = horizontal_operator(lat, lon, model_lat, model_lon)
    ds = xr.Dataset({
        "native_depth": (("profile", "native_level"), z),
        "native_potential_temperature": (("profile", "native_level"), t),
        "native_practical_salinity": (("profile", "native_level"), s),
        "temperature_qc": (("profile", "native_level"), qc_codes(tq)),
        "salinity_qc": (("profile", "native_level"), qc_codes(sq)),
        "depth_qc": (("profile", "native_level"), qc_codes(dq)),
        "paired_valid": (("profile", "native_level"), paired.astype(np.int8)),
        "thetao_on_model_depth": (("profile", "depth"), gt),
        "so_on_model_depth": (("profile", "depth"), gs),
        "project_name": ("profile", project), "platform_number": ("profile", platform),
        "platform_group": ("profile", np.array([p+"|"+f for p,f in groups],dtype=str)),
        "dc_reference": ("profile", station), "instrument_type": ("profile", instrument),
        "split": ("profile", split), "source_profile_index": ("profile", indices.astype(np.int32)),
        "latitude": ("profile", lat), "longitude": ("profile", lon),
        "observation_time": ("profile", np.array(timestamps, dtype="datetime64[ns]")),
        "horizontal_flat_index": (("profile", "corner"), op_idx),
        "horizontal_weight": (("profile", "corner"), op_w)},
        coords={"profile": np.arange(count), "native_level": np.arange(z.shape[1]),
                "depth": zmodel, "corner": np.arange(4)})
    for name in ("native_potential_temperature", "thetao_on_model_depth"):
        ds[name].attrs.update(units="degree_Celsius", temperature_type="potential temperature referenced to sea surface")
    for name in ("native_practical_salinity", "so_on_model_depth"):
        ds[name].attrs["units"] = "1"
    ds.native_depth.attrs.update(units="m", positive="down")
    for name in ("temperature_qc","salinity_qc","depth_qc"):
        ds[name].attrs.update(note="Original one-character QC converted losslessly to integer; -1=blank, 0..9 original digits")
    native_diags=[native_layer_diagnostics(zz,tt,ss,q,y,x,cfg) for zz,tt,ss,q,y,x in zip(z,t,s,paired,lat,lon)]
    for name in ("mld","ild","blt","mld_flag","ild_flag","density_threshold"):
        ds["observed_"+name]=("profile",np.array([r[name] for r in native_diags],dtype=np.int8 if "flag" in name else np.float32))
        ds["observed_"+name].attrs.update(units="1" if "flag" in name else "kg m-3" if name=="density_threshold" else "m",
                                           note="computed on QC-selected native profile, not on model-depth interpolation; no large-gap bridging")
    ds.attrs.update(source_product="EN4.2.2 multi-source profiles; one selected correction variant",
                    interpolation="linear; no extrapolation; gap <=25 m with shallow endpoint <200 m, else <=100 m",
                    blank_depth_time_qc_note="blank flags treated as not supplied; NOT claimed QC=1; finite/range/T-S QC applied",
                    split_rule="SHA256 of canonical source family+platform across all years; numeric 7-digit WMO unified across sources; unknowns grouped conservatively",
                    observation_operator_note="horizontal weights only; apply actual-depth vertical interpolation and wet-cell checks at evaluation",
                    independence_limit="EN4 may share source profiles with GLORYS assimilation; this split is not full independence",
                    timing_note="instantaneous profile vs daily mean: representativeness error must be reported; not identical quantities")
    atomic_netcdf(ds, path, cfg)
    provenance(path, sources, cfg, {"retained_paired_profiles": count,
                                  "platform_groups": len(np.unique(ds.platform_group.values)),
                                  "finite_native_observed_blt":int(np.isfinite(ds.observed_blt).sum()),
                                  "optional_blank_qc_counts_before_level_filter": optional_blank_counts,
                                  "source_file_variant": Path(sources[0]["path"]).name})
    print(f"EN4 {month}: {count} profiles; {path}", flush=True)
