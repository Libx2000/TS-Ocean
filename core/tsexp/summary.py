"""Target-time/platform paired uncertainty; seed-mean SCORES are not ensembles."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

from .common import atomic_json,binding,read_json,sha

GRID=("T_RMSE","S_RMSE","N2_MAE","sigma0_MAE","mld_MAE","ild_MAE","blt_MAE")
OBS=("T_RMSE","S_RMSE","N2_MAE","mld_MAE","ild_MAE","blt_MAE")
KEYS=["lead","region","temperature_threshold_c"]


def read_daily(folder,rows,name):
    frames=[]
    for row in rows:
        d=folder/"daily"/row["day"];r=read_json(d/"complete.json")
        if sha(d/name)!=r["files"][name]:raise ValueError("Daily result changed before summary")
        frames.append(pd.read_csv(d/name))
    result=pd.concat(frames,ignore_index=True)
    columns=set(GRID)|set(OBS)
    if name=="profiles.csv.gz":
        columns.update(q for q in result.columns if q.endswith("_m") or q.endswith("_pairwise_MAE"))
    for key in columns & set(result.columns):
        result[key]=pd.to_numeric(result[key],errors="raise").astype(float)
    return result


def seed_means(frame,c,profile=False):
    if frame.empty:return frame
    keys=["initial_day","target_day",*KEYS]+(["platform_group","source_profile_index"] if profile else [])
    extras=[];metrics=OBS if profile else GRID
    for variant in c["corrector"]["variants"]:
        names=[f"{variant}_s{s}" for s in c["corrector"]["seeds"]]
        sub=frame.loc[frame.method.isin(names)]
        if sub.duplicated([*keys,"method"]).any():raise ValueError("Duplicate seed comparison keys")
        grouped=sub.groupby(keys,dropna=False)
        counts=grouped[list(metrics)].count();means=grouped[list(metrics)].mean()
        means=means.where(counts==len(names));means["method"]=variant+"_seedmean"
        extras.append(means.reset_index())
    return pd.concat([frame,*extras],ignore_index=True)


def compare(frame,c,scope):
    if frame.empty:return []
    from structure.summarize import bootstrap_delta
    metrics=OBS if scope=="observations" else GRID
    # An empty/all-missing observation endpoint can acquire object dtype when
    # seed-score rows are concatenated. Missing is not zero and not a failure.
    frame=frame.copy()
    for metric in metrics:
        frame[metric]=pd.to_numeric(frame[metric],errors="raise").astype(float)
    rowkeys=["initial_day","target_day"]+(["platform_group","source_profile_index"] if scope=="observations" else [])
    if frame.duplicated([*KEYS,*rowkeys,"method"]).any():raise ValueError("Duplicate comparison keys")
    result=[]
    for values,part in frame.groupby(KEYS,dropna=False):
        group=dict(zip(KEYS,values));primary_region=group["region"]=="core" and group["temperature_threshold_c"]==.2
        refs=["raw"]+(["persistence","joint_reference","mixing_full","mixing_equal","unconstrained_seedmean"] if primary_region else [])
        for reference in refs:
            ref=part.loc[part.method==reference,[*rowkeys,*metrics]]
            if ref.empty:continue
            for method,candidate in part.groupby("method"):
                if method==reference:continue
                if reference!="raw" and method not in ("physical_seedmean","unconstrained_seedmean","joint_reference"):
                    continue
                pair=candidate.merge(ref,on=rowkeys,suffixes=("","_ref"),validate="one_to_one")
                for metric in metrics:
                    delta=pair[metric]-pair[metric+"_ref"];valid=np.isfinite(delta.to_numpy(dtype=float))
                    frame_delta=pair[rowkeys].copy();frame_delta[metric]=delta
                    primary=primary_region and method=="physical_seedmean" and reference=="unconstrained_seedmean" and (
                        (scope=="grid" and metric=="N2_MAE") or (scope=="observations" and metric=="blt_MAE"))
                    ident=str((scope,group,method,reference,metric));offset=int(hashlib.sha256(ident.encode()).hexdigest()[:8],16)
                    stat=bootstrap_delta(frame_delta,metric,c["bootstrap"],scope=="observations",primary,2*len(c["lead_days"]),offset)
                    a=float(pair.loc[valid,metric].mean()) if valid.any() else None
                    b=float(pair.loc[valid,metric+"_ref"].mean()) if valid.any() else None
                    result.append({**group,"scope":scope,"method":method,"reference":reference,"metric":metric,
                        "method_mean":a,"reference_mean":b,"relative_error_reduction_percent":100*(b-a)/b if b is not None and b>0 else None,
                        "in_primary_family":primary,"seedmean_is_not_ensemble":True,
                        "interval_scope":"conditional on these trained seeds; target-time/platform resampling",**stat})
    return result


def maps(c,folder,rows):
    totals={};counts={};seasons=["all","DJF","MAM","JJA","SON"]
    def season(month):return "DJF" if month in (12,1,2) else "MAM" if month<=5 else "JJA" if month<=8 else "SON"
    for row in rows:
        day=folder/"daily"/row["day"];r=read_json(day/"complete.json")
        if sha(day/"maps.npz")!=r["files"]["maps.npz"]:raise ValueError("Map artifact differs")
        with np.load(day/"maps.npz",allow_pickle=False) as data:
            leads=data["lead"];lat=data["lat"];lon=data["lon"]
            for name in data.files:
                if "__" not in name:continue
                value=data[name];good=np.isfinite(value)
                for j,target in enumerate(r["target_days"]):
                    for label in ("all",season(int(target[5:7]))):
                        key=name,label
                        totals.setdefault(key,np.zeros_like(value,dtype=float));counts.setdefault(key,np.zeros_like(value,dtype="int32"))
                        totals[key][j]+=np.where(good[j],value[j],0);counts[key][j]+=good[j]
    methods=sorted({key[0].split("__")[0] for key in totals})
    ds=xr.Dataset(coords={"season":seasons,"method":methods,"lead":leads,"lat":lat,"lon":lon})
    shape=(len(seasons),len(methods),len(leads),len(lat),len(lon));dims=("season","method","lead","lat","lon")
    for quantity in ("blt_abs_error","negative_N2_integral_upper200"):
        mean=np.full(shape,np.nan,"float32");ns=np.zeros(shape,"int32")
        for si,label in enumerate(seasons):
            for mi,method in enumerate(methods):
                key=method+"__"+quantity,label
                if key in counts:
                    ns[si,mi]=counts[key]
                    mean[si,mi]=np.divide(totals[key],counts[key],out=np.full_like(totals[key],np.nan),where=counts[key]>0)
        ds[quantity]=(dims,mean);ds[quantity+"_n_dates"]=(dims,ns)
        ds[quantity].attrs["units"]="m" if quantity=="blt_abs_error" else "m s-2"
    ds.attrs.update(interpretation="score means, not forecast fields; no ensemble inferred",
        configuration_sha256=binding(c)["configuration_sha256"],code_sha256=binding(c)["code_sha256"])
    ds.to_netcdf(folder/"summary_maps.nc",engine="netcdf4",encoding={q:{"zlib":True,"complevel":2} for q in ds.data_vars})


def summarize(c,folder,rows):
    grid=read_daily(folder,rows,"grid.csv.gz");obs=read_daily(folder,rows,"profiles.csv.gz")
    diag=read_daily(folder,rows,"diagnostics.csv.gz");meta=read_daily(folder,rows,"control_metadata.csv.gz")
    paths=read_daily(folder,rows,"layer_paths.csv.gz")
    comparisons=compare(seed_means(grid,c),c,"grid")+compare(seed_means(obs,c,True),c,"observations")
    pd.DataFrame(comparisons).to_csv(folder/"paired_comparisons.csv",index=False)
    grid.groupby(["method",*KEYS]).mean(numeric_only=True).reset_index().to_csv(folder/"grid_means_and_support.csv",index=False)
    dkeys=["method","lead","depth_low_m","depth_high_m","background_regime","negative_threshold_s2"]
    diag.groupby(dkeys).mean(numeric_only=True).reset_index().to_csv(folder/"diagnostic_means.csv",index=False)
    meta.groupby(["method","lead"]).mean(numeric_only=True).reset_index().to_csv(folder/"control_metadata_means.csv",index=False)
    paths.groupby(["method","lead"]).mean(numeric_only=True).reset_index().to_csv(folder/"layer_error_paths.csv",index=False)
    support=[]
    for keys,part in obs.groupby(["method",*KEYS],dropna=False):
        r={**dict(zip(["method",*KEYS],keys)),"profile_rows":len(part)}
        for key in ("blt_MAE","mld_MAE","ild_MAE","blt_observed_native_m","blt_observed_common_m","blt_model_m"):
            r[key+"_finite_profiles"]=int(np.isfinite(part[key]).sum())
            r[key+"_finite_fraction"]=float(np.isfinite(part[key]).mean())
        support.append(r)
    pd.DataFrame(support,columns=None if support else ["method",*KEYS,"profile_rows"]).to_csv(folder/"observation_support.csv",index=False)
    seed_rows=[]
    for scope,data,metrics in (("grid",grid,GRID),("observations",obs,OBS)):
        if data.empty:continue
        sub=data.loc[(data.region=="core")&(data.temperature_threshold_c==.2)]
        means=sub.groupby(["method","lead"])[list(metrics)].mean()
        for variant in c["corrector"]["variants"]:
            for lead in c["lead_days"]:
                for metric in metrics:
                    v=[means.loc[(f"{variant}_s{s}",lead),metric] if (f"{variant}_s{s}",lead) in means.index else np.nan for s in c["corrector"]["seeds"]]
                    complete_seeds=bool(np.isfinite(v).all())
                    seed_rows.append({"scope":scope,"variant":variant,"lead":lead,"metric":metric,
                        "mean_of_seed_scores":float(np.mean(v)) if complete_seeds else None,
                        "SD_between_seed_scores":float(np.std(v,ddof=1)) if complete_seeds else None,
                        "finite_seed_scores":int(np.isfinite(v).sum()),
                        "seeds":len(v),"not_ensemble_spread":True})
    pd.DataFrame(seed_rows).to_csv(folder/"seed_variability.csv",index=False)
    grid["year"]=pd.to_datetime(grid.target_day).dt.year
    grid.groupby(["method",*KEYS,"year"])[list(GRID)].mean().to_csv(folder/"annual_grid_scores.csv")
    maps(c,folder,rows)
    from tsocean.common import finite_json
    atomic_json(folder/"summary.json",finite_json({**binding(c),"initializations":len(rows),"comparisons":len(comparisons),
        "primary_family":[r for r in comparisons if r["in_primary_family"]],"primary_family_size":2*len(c["lead_days"]),
        "primary_comparisons_with_rows":sum(r["in_primary_family"] for r in comparisons),
        "primary_question":"physical minus unconstrained, mean of three seed SCORES; not an ensemble forecast",
        "uncertainty":"paired 28-day target-time blocks; crossed platform weights for EN4; training-seed SD separately",
        "EN4_independence":"unresolved unless independently documented; platform separation alone is insufficient",
        "scientific_acceptance":"manual; report failures, supports, physical/probability scope and all seeds"}))
    return [p.name for p in folder.iterdir() if p.is_file() and p.name!="status.json"]
