"""2018-only convergence traces and truth-blind, per-column cost matching."""
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
import gsw
import xarray as xr

from .common import (atomic_json,binding,checkpoint_status,complete,dependencies,finished,
                     period_rows,read_json,root,sha)
from .data import old_store
from .pairs import to_sact


def trace_repair(sa0,ct0,p,lat,weights,settings,budgets,variable="joint"):
    """Same v2 disjoint-pair updates, now with explicit convergence/bound traces.

    No global minimum, feasibility or physical mass/energy conservation claim.
    Bounds always refer to ORIGINAL values, not a repeatedly reset origin.
    """
    from structure.controls import coefficients,_bound_scale
    sa,ct=sa0.copy(),ct0.copy();vt=settings["ct_scale_c"]**2 if variable!="SA_only" else 0.
    vs=settings["sa_scale_gkg"]**2 if variable!="CT_only" else 0.
    tol=settings["negative_tolerance_s2"];snapshots={};trace=[];limited=0
    record_at={0,1,2,5,10,20,50,*budgets};last=max(budgets)
    for iteration in range(last+1):
        n=gsw.Nsquared(sa,ct,p,lat[...,None],axis=-1)[0]
        bad=np.isfinite(n)&(n < -tol)
        if iteration in record_at or not bad.any():
            finite=np.isfinite(sa0+ct0)
            trace.append({"iteration":iteration,"remaining_pairs":int(bad.sum()),
                "finite_pairs":int(np.isfinite(n).sum()),"max_negative_N2_s2":float(np.nanmax(np.maximum(-n,0))) if np.isfinite(n).any() else 0.,
                "sum_negative_N2_s2":float(np.nansum(np.maximum(-n,0))),"limited_pair_updates_cumulative":limited,
                "SA_integral_drift_max":float(np.max(abs(np.nansum((sa-sa0)*weights,axis=-1)))),
                "CT_integral_drift_max":float(np.max(abs(np.nansum((ct-ct0)*weights,axis=-1)))),
                "columns_at_any_total_increment_bound":int(np.any(finite & ((abs(sa-sa0)>=settings["max_sa_change_gkg"]-1e-7)|
                    (abs(ct-ct0)>=settings["max_ct_change_c"]-1e-7)),axis=-1).sum())})
        if iteration in budgets:snapshots[iteration]=(sa.copy(),ct.copy())
        if not bad.any():
            for b in budgets:
                if b>=iteration:snapshots[b]=(sa.copy(),ct.copy())
            break
        if iteration==last:break
        for parity in (0,1):
            i=np.arange(parity,sa.shape[-1]-1,2);j=i+1
            if not len(i):continue
            n,factor,a,b=coefficients(sa,ct,p,lat)
            active=np.isfinite(n[...,i])&(n[...,i]<-tol)
            deficit=np.where(active,-n[...,i]/factor[...,i],0.)
            aa,bb=a[...,i],b[...,i]
            denominator=(aa*aa*vt+bb*bb*vs)*(1/weights[i]+1/weights[j])
            lam=np.divide(deficit,denominator,out=np.zeros_like(deficit),where=active&np.isfinite(denominator)&(denominator>1e-30))
            dti=lam*aa*vt/weights[i];dtj=-lam*aa*vt/weights[j]
            dsi=-lam*bb*vs/weights[i];dsj=lam*bb*vs/weights[j]
            updates=(dti,dtj,dsi,dsj);scales=(settings["ct_scale_c"],settings["ct_scale_c"],settings["sa_scale_gkg"],settings["sa_scale_gkg"])
            extent=np.maximum.reduce([abs(d)/s for d,s in zip(updates,scales)])
            scale=np.minimum(1.,settings["step_limit_scale"]/np.maximum(extent,1e-30))
            for current,delta,original,limit,low,high in (
                (ct[...,i],dti,ct0[...,i],settings["max_ct_change_c"],-4.,42.),
                (ct[...,j],dtj,ct0[...,j],settings["max_ct_change_c"],-4.,42.),
                (sa[...,i],dsi,sa0[...,i],settings["max_sa_change_gkg"],0.,45.),
                (sa[...,j],dsj,sa0[...,j],settings["max_sa_change_gkg"],0.,45.)):
                scale=np.minimum(scale,_bound_scale(current,delta,np.maximum(low,original-limit),np.minimum(high,original+limit)))
            scale=np.where(active&np.isfinite(scale),scale,0.);limited+=int((active&(scale<.999999)).sum())
            dti,dtj,dsi,dsj=[np.where(active,d*scale,0.) for d in updates]
            ct[...,i]+=dti;ct[...,j]+=dtj;sa[...,i]+=dsi;sa[...,j]+=dsj
    return snapshots,trace


def match_path(sa0,ct0,sa,ct,target,weights,settings):
    from structure.controls import column_norm
    norm=column_norm(sa,ct,sa0,ct0,weights,settings)
    scale=np.minimum(1.,np.divide(target,norm,out=np.zeros_like(target),where=norm>1e-15))
    a=sa0+(sa-sa0)*scale[...,None];b=ct0+(ct-ct0)*scale[...,None]
    return a,b,{"unattainable_columns":int((target>norm*(1+.002)+1e-12).sum()),
        "amplitude_match_rule":"scale down path only; never amplify past full-control bounds"}


def controlled_fields(raw,z,lat,lon,c,sweep=False):
    from structure.controls import (coordinates,layer_weights,repair,mixing,column_norm,to_ptsp,matched_smooth)
    sa0,ct0,p,y,x,valid=coordinates(*raw,z,lat,lon);w=layer_weights(z)
    settings={**c["repair"],"max_iterations":c["numerical"]["selected_budget"]}
    states={"raw":(sa0,ct0,{})}
    for name,variable in (("joint_reference","joint"),("CT_full","CT_only"),("SA_full","SA_only")):
        states[name]=repair(sa0,ct0,p,y,w,settings,variable)
    states["mixing_full"]=mixing(sa0,ct0,p,y,w,settings["negative_tolerance_s2"])
    aa,bb,_=states["joint_reference"];target=column_norm(aa,bb,sa0,ct0,w,settings)
    states["smooth_equal"]=matched_smooth(sa0,ct0,aa,bb,z,w,settings,c["smoothing"])
    for source,label in (("CT_full","CT_equal"),("SA_full","SA_equal"),("mixing_full","mixing_equal")):
        a,b,_=states[source]
        states[label]=match_path(sa0,ct0,a,b,target,w,settings)
        if sweep:
            for strength in c["numerical"]["strengths"]:
                states[label+f"_cost{strength:g}"]=match_path(sa0,ct0,a,b,target*strength,w,settings)
    fields={};meta=[]
    for name,(a,b,record) in states.items():
        fields[name]=raw if name=="raw" else to_ptsp(a,b,p,y,x,valid)
        n=gsw.Nsquared(a,b,p,y[...,None],axis=-1)[0]
        amplitude=column_norm(a,b,sa0,ct0,w,settings);wet=valid.any(axis=-1)
        meta.append({"method":name,**record,"remaining_pairs":int((n < -settings["negative_tolerance_s2"]).sum()),
            "finite_pairs":int(np.isfinite(n).sum()),"mean_increment_norm":float(amplitude[wet].mean()) if wet.any() else 0.,
            "SA_integral_drift_max":float(np.max(abs(np.nansum((a-sa0)*w,axis=-1)))),
            "CT_integral_drift_max":float(np.max(abs(np.nansum((b-ct0)*w,axis=-1))))})
    return fields,meta


def selected_dates(c,store,pilot=False):
    rows=period_rows(store.rows,c["periods"]["validation"],c["initialization_stride_days"])
    if pilot:return [rows[0],rows[-1]]
    def season(day):
        month=int(day[5:7]);return "DJF" if month in (12,1,2) else "MAM" if month<=5 else "JJA" if month<=8 else "SON"
    result=[]
    for label in ("DJF","MAM","JJA","SON"):
        group=[r for r in rows if season(r["day"])==label]
        ids=np.linspace(0,len(group)-1,min(len(group),c["numerical"]["dates_per_season"]),dtype=int)
        result.extend(group[i] for i in ids)
    return sorted(result,key=lambda r:r["day"])


def _diagnose_day(task):
    c,row,pilot=task;store=old_store(c)
    from structure.controls import coordinates,layer_weights,to_ptsp
    from structure.metrics import diagnose_all
    z,lat,lon=[store.grid[q] for q in ("depth","lat","lon")]
    ids=[store.cfg["ocean_variables"].index(q) for q in ("thetao","so")]
    path=Path(store.cfg["run_root"])/"forecasts/validation"/(row["day"]+".nc")
    output=root(c)/("numeric_pilot" if pilot else "numeric")/"daily"/row["day"]
    receipt=output/"complete.json";source=sha(path)
    if receipt.exists():
        record=read_json(receipt)
        if record["binding"]!=binding(c) or record["source_sha256"]!=source:raise ValueError("Numerical day source differs")
        for name,expected in record["files"].items():
            if sha(output/name)!=expected:raise ValueError("Numerical day output differs")
        return str(receipt.relative_to(root(c)/("numeric_pilot" if pilot else "numeric")))
    traces=[];scores=[];metadata=[]
    with xr.open_dataset(path) as ds:
        if (ds.attrs.get("configuration_sha256")!=c["expected_baseline_config_sha256"] or
                ds.attrs.get("code_sha256")!=c["expected_baseline_code_sha256"] or
                bool(ds.attrs.get("pilot_only",1))!=bool(c["explicit_synthetic_test"])):
            raise ValueError("Original forecast recipe/pilot status differs")
        for key,expected in (("depth",z),("lat",lat),("lon",lon)):
            if not np.array_equal(ds[key].values,expected):raise ValueError("Original forecast grid differs")
        targets=np.array(row["targets"],dtype="datetime64[D]")
        if (not np.array_equal(ds.lead.values,store.cfg["lead_days"]) or
                not np.array_equal(ds.target_day.values.astype("datetime64[D]"),targets) or
                ds.attrs.get("initial_day_label")!=row["day"]):
            raise ValueError("Original forecast dates/leads differ")
        for lead in ([1] if pilot else c["numerical"]["lead_days"]):
            raw=np.stack([ds[q].sel(lead=lead).transpose("lat","lon","depth").values for q in ("thetao","so")]).astype(float)
            sa,ct,p,y,x,valid=coordinates(*raw,z,lat[:,None],lon[None,:])
            n=gsw.Nsquared(sa,ct,p,y[...,None],axis=-1)[0]
            strength=np.nanmax(np.where(np.isfinite(n),np.maximum(-n,0),0),axis=-1)
            region=store.cfg["core_region"];core=(lat[:,None]>=region["south"])&(lat[:,None]<=region["north"])&(lon[None,:]>=region["west"])&(lon[None,:]<=region["east"])
            bins=np.digitize(strength,[1e-8,1e-6,1e-4]);selected=[]
            rng=np.random.default_rng(c["numerical"]["seed"]+int(row["day"].replace("-",""))+lead)
            for group in range(4):
                choices=np.flatnonzero(core & valid.any(axis=-1) & (bins==group))
                if len(choices):selected.extend(rng.choice(choices,min(len(choices),c["numerical"]["columns_per_stratum"]),replace=False))
            if not selected:raise ValueError("No valid core columns in numerical diagnostic")
            iy,ix=np.unravel_index(selected,core.shape)
            aa,bb,pp,yy,xx=sa[iy,ix],ct[iy,ix],p[iy,ix],y[iy,ix],x[iy,ix]
            validc=valid[iy,ix];w=layer_weights(z)
            target=row["targets"][store.cfg["lead_days"].index(lead)]
            truth=store.read(target)[ids].transpose(0,2,3,1)[:,iy,ix]
            settings=store.cfg["physics"]
            td=diagnose_all(*truth,z,yy,xx,settings,[.2])[.2]
            for variable in ("joint","CT_only","SA_only"):
                snapshots,trace=trace_repair(aa,bb,pp,yy,w,c["repair"],c["numerical"]["iteration_budgets"],variable)
                traces.extend([{**r,"initial_day":row["day"],"lead":lead,"variable":variable,"columns":len(iy)} for r in trace])
                for budget,(a,b) in snapshots.items():
                    pt,sp=to_ptsp(a,b,pp,yy,xx,validc);dd=diagnose_all(pt,sp,z,yy,xx,settings,[.2])[.2]
                    scores.append({"initial_day":row["day"],"lead":lead,"method":variable,"iterations_budget":budget,
                        "N2_MAE":float(np.nanmean(abs(dd["N2"]-td["N2"]))),
                        "BLT_MAE":float(np.nanmean(abs(dd["blt"]-td["blt"]))) if np.isfinite(dd["blt"]+td["blt"]).any() else None,
                        "sample_scope":"stratified input-instability columns, NOT area-representative"})
            sampled=(raw[0][iy,ix],raw[1][iy,ix])
            fields,meta=controlled_fields(sampled,z,yy,xx,c,sweep=True)
            metadata.extend([{**r,"initial_day":row["day"],"lead":lead} for r in meta])
            diagnoses={m:diagnose_all(t,ss,z,yy,xx,settings,[.2])[.2] for m,(t,ss) in fields.items()}
            common=np.isfinite(td["blt"])
            for dd in diagnoses.values():common &= np.isfinite(dd["blt"])
            for method,(t,ss) in fields.items():
                dd=diagnoses[method]
                scores.append({"initial_day":row["day"],"lead":lead,"method":method,
                    "iterations_budget":c["numerical"]["selected_budget"],"comparison":"equal-cost and full-path controls",
                    "N2_MAE":float(np.nanmean(abs(dd["N2"]-td["N2"]))),
                    "BLT_MAE":float(np.mean(abs(dd["blt"][common]-td["blt"][common]))) if common.any() else None,
                    "BLT_common_columns":int(common.sum()),
                    "T_RMSE":float(np.sqrt(np.nanmean((t-truth[0])**2))),
                    "S_RMSE":float(np.sqrt(np.nanmean((ss-truth[1])**2))),
                    "sample_scope":"same input-stratified columns; fixed BLT support across equal-cost controls"})
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in (("traces.csv",traces),("scores.csv",scores),("equal_cost_metadata.csv",metadata)):
        pd.DataFrame(rows).to_csv(output/name,index=False)
    if sha(path)!=source:raise ValueError("Original forecast changed during numerical diagnostic")
    atomic_json(receipt,{"binding":binding(c),"source_sha256":source,"files":{q:sha(output/q) for q in ("traces.csv","scores.csv","equal_cost_metadata.csv")}})
    return str(receipt.relative_to(root(c)/("numeric_pilot" if pilot else "numeric")))


def run(c,budget,workers=4,pilot=False):
    directory="numeric_pilot" if pilot else "numeric"
    if finished(c,directory):return 0
    s=old_store(c);rows=selected_dates(c,s,pilot);files=[]
    # Submit at most one worker-sized wave; budget checked between waves.
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        for start in range(0,len(rows),workers):
            if budget.expired():
                checkpoint_status(c,directory,"checkpointed_budget",days_completed=len(files));return 75
            tasks=[(c,r,pilot) for r in rows[start:start+workers]]
            files.extend(pool.map(_diagnose_day,tasks))
    traces=[];scores=[];meta=[]
    for name in files:
        folder=(root(c)/directory/name).parent
        traces.append(pd.read_csv(folder/"traces.csv"));scores.append(pd.read_csv(folder/"scores.csv"));meta.append(pd.read_csv(folder/"equal_cost_metadata.csv"))
    for name,frames in (("traces.csv",traces),("scores.csv",scores),("equal_cost_metadata.csv",meta)):
        pd.concat(frames,ignore_index=True).to_csv(root(c)/directory/name,index=False);files.append(name)
    complete(c,directory,files,scope="2018 input-instability-stratified diagnostic; not a paper global score",pilot_only=pilot)
    return 0
