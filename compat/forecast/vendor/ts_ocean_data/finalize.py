from __future__ import annotations
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import xarray as xr

from .common import atomic_json, atomic_netcdf, completed, fingerprint, sha256
from .forcing import aggregate_daily
from .fluxes import aggregate_flux_daily


def split_for_year(year, cfg):
    for name, key in (("train", "train_years"), ("validation", "validation_years"),
                      ("test_seen_discovery", "test_years"), ("later_seen_discovery", "later_years")):
        low, high = cfg[key]
        if low <= year <= high:
            return name
    return None


def enumerate_products(root, product, prefix):
    return sorted((Path(root) / product).glob(prefix + "_????-??.nc"))


def training_statistics(cfg):
    root = Path(cfg["output_root"])
    output = root / "artifacts" / "training_ocean_statistics.nc"
    if completed(output, cfg):
        return
    paths = enumerate_products(root, "ocean", "ocean")
    sums, sums2, weights = {}, {}, {}
    clim_sum, clim_count = {}, {}
    template, mask_count, training_days = None, None, 0
    core = cfg["core_region"]
    for path in paths:
        month = path.stem[-7:]
        if split_for_year(int(month[:4]), cfg) != "train":
            continue
        with xr.open_dataset(path) as ds:
            if template is None:
                template = {k:ds[k].values for k in ("depth","lat","lon")}
                mask_count = np.zeros((len(template["depth"]), len(template["lat"]), len(template["lon"])), np.int32)
            if not all(np.array_equal(template[k], ds[k].values) for k in template):
                raise ValueError("Grid differs across months; cannot combine stats")
            lat, lon = ds.lat.values, ds.lon.values
            area = np.cos(np.deg2rad(lat))[:,None] * np.ones((1,len(lon)))
            area *= ((lat[:,None] >= core["south"]) & (lat[:,None] <= core["north"]) &
                     (lon[None,:] >= core["west"]) & (lon[None,:] <= core["east"]))
            names = [n for n in ("thetao","so","uo","vo","zos") if n in ds]
            for name in names:
                values = ds[name].values.astype(np.float64)
                finite = np.isfinite(values)
                dims = tuple(i for i,d in enumerate(ds[name].dims) if d != "depth")
                w = finite * area
                total = np.sum(np.where(finite, values, 0)*area, axis=dims)
                total2 = np.sum(np.where(finite, values, 0)**2*area, axis=dims)
                weight = w.sum(axis=dims)
                sums[name] = sums.get(name, 0) + total
                sums2[name] = sums2.get(name, 0) + total2
                weights[name] = weights.get(name, 0) + weight
                if name in ("thetao","so"):
                    if name not in clim_sum:
                        clim_sum[name] = np.zeros((12,) + values.shape[1:], np.float64)
                        clim_count[name] = np.zeros_like(clim_sum[name], np.int32)
                    m = int(month[5:])-1
                    clim_sum[name][m] += np.where(finite,values,0).sum(axis=0)
                    clim_count[name][m] += finite.sum(axis=0)
            mask_count += ds.valid_ts.values.sum(axis=0).astype(np.int32)
            training_days += ds.sizes["time"]
        print(f"Training-only statistics {month}",flush=True)
    if template is None:
        raise ValueError("No training ocean data")
    fields = {}
    for name in sums:
        mean = np.divide(sums[name], weights[name], out=np.full_like(sums[name],np.nan), where=weights[name]>0)
        variance = np.divide(sums2[name], weights[name], out=np.full_like(sums2[name],np.nan),where=weights[name]>0)-mean**2
        dims = ("depth",) if mean.ndim else ()
        fields[name+"_mean"] = (dims,mean)
        fields[name+"_std"] = (dims,np.sqrt(np.maximum(variance,0)))
        fields[name+"_weight_sum"] = (dims,weights[name])
    fields["training_valid_count"] = (("depth","lat","lon"),mask_count)
    fields["wet_mask_training_only"] = (("depth","lat","lon"),(mask_count>0).astype(np.int8))
    stats = xr.Dataset(fields,coords=template)
    stats.attrs.update(training_years=str(cfg["train_years"]),training_days=training_days,
                       reduction="cos(latitude) weighted core region; per-depth population moments; NaNs excluded",
                       boundary_rule="input/target dates must stay in same split; no validation/test in moments",
                       mask_note="training-only availability, not bathymetry; per-time finite masks still required")
    atomic_netcdf(stats,output,cfg)
    clim = xr.Dataset({name: (("month","depth","lat","lon"), np.divide(
        clim_sum[name],clim_count[name],out=np.full_like(clim_sum[name],np.nan),where=clim_count[name]>0))
        for name in clim_sum},coords={"month":np.arange(1,13),**template})
    clim.attrs.update(training_years=str(cfg["train_years"]), purpose="training-only monthly climatology; not fitted on test")
    clim_path=root/"artifacts"/"training_monthly_climatology.nc"
    if not completed(clim_path,cfg):
        atomic_netcdf(clim,clim_path,cfg)


def training_atmosphere_statistics(cfg):
    root=Path(cfg["output_root"])
    output=root/"artifacts"/"training_atmosphere_statistics.nc"
    if completed(output,cfg):return
    sums,sums2,weights={},{},{}
    days=0;core=cfg["core_region"]
    for path in enumerate_products(root,"atmosphere_daily","atmosphere"):
        if split_for_year(int(path.stem[-7:-3]),cfg)!="train":continue
        with xr.open_dataset(path) as ds:
            lat,lon=ds.lat.values,ds.lon.values
            area=np.cos(np.deg2rad(lat))[:,None]*np.ones((1,len(lon)))
            area*=((lat[:,None]>=core["south"])&(lat[:,None]<=core["north"])&
                   (lon[None,:]>=core["west"])&(lon[None,:]<=core["east"]))
            for name in ds.data_vars:
                if ds[name].dims!=("time","lat","lon") or ds[name].dtype.kind!="f":continue
                a=ds[name].values.astype(np.float64);valid=np.isfinite(a)
                sums[name]=sums.get(name,0.)+float(np.sum(np.where(valid,a,0)*area))
                sums2[name]=sums2.get(name,0.)+float(np.sum(np.where(valid,a,0)**2*area))
                weights[name]=weights.get(name,0.)+float(np.sum(valid*area))
            days+=ds.sizes["time"]
    if not sums:raise ValueError("No training-period daily atmosphere for normalization")
    fields={}
    for name in sums:
        mean=sums[name]/weights[name] if weights[name]>0 else np.nan
        variance=sums2[name]/weights[name]-mean**2 if weights[name]>0 else np.nan
        fields[name+"_mean"]=((),mean)
        fields[name+"_std"]=((),np.sqrt(max(variance,0)))
        fields[name+"_weight_sum"]=((),weights[name])
    out=xr.Dataset(fields)
    out.attrs.update(training_years=str(cfg["train_years"]),training_days=days,
                     purpose="optional historical meteorological inputs; trained core-region cos-latitude moments",
                     codec_normalization_note="research-input moments, not CRA5 compressor mean/std")
    atomic_netcdf(out,output,cfg)


def generate_sample_index(cfg):
    root=Path(cfg["output_root"])
    ocean, atm = {}, {}
    for product,prefix,table in (("ocean","ocean",ocean),("atmosphere_daily","atmosphere",atm)):
        for path in enumerate_products(root,product,prefix):
            with xr.open_dataset(path) as ds:
                for i,date in enumerate(ds.time.values):
                    day=np.datetime_as_string(date,unit="D")
                    if day in table:
                        raise ValueError("Duplicate prepared dates")
                    if product == "atmosphere_daily" and np.any(ds.hour_count.isel(time=i).values != 24):
                        continue
                    table[day]=(str(path),i)
    output=root/"artifacts"/"sample_index.csv"
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError("Index exists; preserve and inspect before rebuilding")
    fields=["initial_day_label","initial_available_utc","split","input_days","target_days",
            "lead_days","input_ocean_locations","target_ocean_locations","historical_atmosphere_locations"]
    count=0
    with output.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for day in sorted(ocean):
            d=datetime.fromisoformat(day)
            inputs=[(d-timedelta(days=k)).strftime("%Y-%m-%d") for k in reversed(range(cfg["history_days"]))]
            targets=[(d+timedelta(days=k)).strftime("%Y-%m-%d") for k in cfg["lead_days"]]
            group=split_for_year(d.year,cfg)
            if not group or not all(x in ocean for x in inputs+targets):
                continue
            if any(split_for_year(int(x[:4]),cfg)!=group for x in inputs+targets):
                continue
            if cfg["require_atmosphere_for_samples"] and not all(x in atm for x in inputs):
                continue
            writer.writerow({"initial_day_label":day,"initial_available_utc":(d+timedelta(days=1)).isoformat()+"Z",
                "split":group,"input_days":json.dumps(inputs),"target_days":json.dumps(targets),
                "lead_days":json.dumps(cfg["lead_days"]),"input_ocean_locations":json.dumps([ocean[x] for x in inputs]),
                "target_ocean_locations":json.dumps([ocean[x] for x in targets]),
                "historical_atmosphere_locations":json.dumps([atm.get(x) for x in inputs])})
            count+=1
    atomic_json(str(output)+".metadata.json",{"samples":count,"configuration_sha256":fingerprint(cfg),
        "future_forcing_available_to_model":False,"future_forcing_allowed_for_E5_conditional_hindcast_only":True,
        "seen_test_years_note":"2019-2023 already explored in legacy project; not a newly unseen holdout",
        "sha256":sha256(output)})
    print(f"Sample index: {count} rows",flush=True)


def audit_products(cfg, verify_hashes=False):
    root=Path(cfg["output_root"])
    expected=[f"{year}-{month:02d}" for year in range(cfg["years"][0],cfg["years"][1]+1) for month in range(1,13)]
    missing={};problems=[];days={}
    for folder,prefix in (("ocean","ocean"),("diagnostics","teos10"),("atmosphere_hourly","cra5"),
                          ("atmosphere_daily","atmosphere"),("en4","en4")):
        missing[folder]=[]
        for month in expected:
            path=root/folder/f"{prefix}_{month}.nc"
            if not path.exists():
                missing[folder].append(month);continue
            if not completed(path,cfg):
                problems.append(str(path));continue
            with xr.open_dataset(path) as ds:
                if "time" in ds.coords:
                    times=ds.time.values
                    if len(np.unique(times)) != len(times) or np.any(np.diff(times.astype("datetime64[ns]"))<=np.timedelta64(0,"ns")):
                        problems.append(f"Duplicate/nonmonotonic time: {path}")
                    days.setdefault(folder,0);days[folder]+=len(times)
            receipt=Path(str(path)+".provenance.json")
            if not receipt.exists():
                problems.append(f"Missing provenance: {path}")
            elif verify_hashes and json.loads(receipt.read_text(encoding="utf-8"))["output_sha256"] != sha256(path):
                problems.append(f"Hash mismatch: {path}")
    all_complete=not problems and not any(missing.values())
    heat_paths=enumerate_products(root,"fluxes_daily","fluxes_daily")
    heat_ready=len(heat_paths)==len(expected)
    if heat_ready:
        for path in heat_paths:
            with xr.open_dataset(path) as ds:
                heat_ready &= bool((ds.hour_count==24).all())
                for name in ("net_heat_down","freshwater_down","tau_eastward","tau_northward"):
                    heat_ready &= name in ds and bool(np.isfinite(ds[name]).all())
    result={"configuration_sha256":fingerprint(cfg),"prepared_all_main_sources_complete":all_complete,
            "missing_months":missing,"problems":problems,"records":days,
            "full_heat_freshwater_E5_ready":heat_ready,
            "E5_status":"ready_for_further_model_validation" if heat_ready else "BLOCKED_MISSING_OR_INCOMPLETE_ORIGINAL_FLUX_SUPPLEMENT",
            "cra5_tp_semantics":cfg["cra5_tp_semantics"],"models_trained":False,
            "verification_scope":"prepared products only; inventory checks source availability"}
    atomic_json(root/"qc"/"final_audit.json",result)
    print(json.dumps({k:result[k] for k in ("prepared_all_main_sources_complete","full_heat_freshwater_E5_ready","problems")}),flush=True)
    return result


def finalize(cfg, verify_hashes=False, partial=False):
    initial=audit_products(cfg,verify_hashes)
    # Daily atmosphere is not present yet, so only require the upstream four products.
    upstream=("ocean","diagnostics","atmosphere_hourly","en4")
    if not partial and (initial["problems"] or any(initial["missing_months"][k] for k in upstream)):
        raise RuntimeError("Upstream preparation incomplete. Inspect qc/final_audit.json; do not fabricate missing days")
    aggregate_daily(cfg)
    if cfg["flux_root"]:
        aggregate_flux_daily(cfg)
    training_statistics(cfg)
    training_atmosphere_statistics(cfg)
    if not (Path(cfg["output_root"])/"artifacts"/"sample_index.csv").exists():
        generate_sample_index(cfg)
    return audit_products(cfg,verify_hashes)
