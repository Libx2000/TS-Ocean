"""Paired exact-GSW evaluation of all seeds and equal-cost classical controls."""
import os
from pathlib import Path
import uuid
import numpy as np
import pandas as pd
import gsw
import torch

from .common import (atomic_json,binding,checkpoint_status,complete,finished,period_rows,
                     read_json,root,sha)
from .data import access,save_npz,snapshot
from .network import Corrector
from .numerical import controlled_fields
from .pairs import features,forecast_path,verify_forecast
from .train import configure_device,load_correctors


def metric_config(c,methods):
    return {**c["evaluation"],"methods":list(methods),"diagnostic_oracles":False,"save_maps":True,
            "lead_days":c["lead_days"],"bootstrap":c["bootstrap"]}


def corrected_fields(models,raw,base,z,lat,lon,lead,c,device):
    x,a,p,mask=features(raw,base,z,lat,lon,lead)
    shape=mask.shape;xx=x.reshape(-1,x.shape[-2],len(z));aa=a.reshape(-1,2,len(z));mm=mask.reshape(-1,len(z))
    result={};size=c["evaluation"]["inference_batch_columns"]
    for name,model in models.items():
        values=[]
        with torch.inference_mode():
            for start in range(0,len(xx),size):
                vals=[torch.from_numpy(v[start:start+size].copy()).to(device) for v in (xx,aa,mm)]
                values.append(model(*vals).cpu().numpy())
        pred=np.concatenate(values).reshape(*shape[:-1],2,len(z))
        sa,ct=pred[...,0,:],pred[...,1,:]
        pt=gsw.pt_from_CT(sa,ct)
        sp=gsw.SP_from_SA(sa,p,lon[None,:,None],lat[:,None,None])
        if np.any(mask & ~np.isfinite(pt+sp)):raise FloatingPointError("Learned corrector created invalid finite state")
        result[name]=(np.where(mask,pt,np.nan),np.where(mask,sp,np.nan))
    return result


def layer_paths(fields,truth,z,lat,lon,bcfg):
    from structure.metrics import diagnose_all
    core=bcfg["core_region"]
    area=np.cos(np.deg2rad(lat))[:,None]*((lat[:,None]>=core["south"])&(lat[:,None]<=core["north"])&(lon[None,:]>=core["west"])&(lon[None,:]<=core["east"]))
    td=diagnose_all(*truth,z,lat[:,None],lon[None,:],bcfg["physics"],[.2])[.2]
    dd={m:diagnose_all(t,s,z,lat[:,None],lon[None,:],bcfg["physics"],[.2])[.2] for m,(t,s) in fields.items()}
    common=np.isfinite(td["mld"]+td["ild"])
    for d in dd.values():common &= np.isfinite(d["mld"]+d["ild"])
    from structure.metrics import mean
    rows=[]
    for method,d in dd.items():
        em=d["mld"]-td["mld"];ei=d["ild"]-td["ild"];eb=d["blt"]-td["blt"]
        actual=td["blt"]>=bcfg["physics"]["barrier_presence_m"];pred=d["blt"]>=bcfg["physics"]["barrier_presence_m"]
        rows.append({"method":method,"mld_bias_m":mean(em,area,common),"ild_bias_m":mean(ei,area,common),
            "blt_bias_m":mean(eb,area,common),"mld_error_MSE":mean(em**2,area,common),
            "ild_error_MSE":mean(ei**2,area,common),"mld_ild_error_cross_moment":mean(em*ei,area,common),
            "false_barrier_fraction_all_valid":mean(pred&~actual,area,common),
            "missed_barrier_fraction_all_valid":mean(actual&~pred,area,common),
            "common_layer_columns":int((common&(area>0)).sum()),"note":"cross moment is not ensemble covariance; clipped BLT is nonlinear"})
    return rows


def _write(path,rows,columns=None):
    p=Path(path);t=p.with_name(p.name+".part."+uuid.uuid4().hex)
    pd.DataFrame(rows,columns=columns).to_csv(t,index=False,compression="gzip");os.replace(t,p)


def run(c,budget,period="validation",device="cuda",store=None):
    if period!="validation":
        from .governance import require_frozen
        require_frozen(c)
    directory="evaluation/"+period
    if finished(c,directory):return 0
    if period=="validation" and (root(c)/"design_lock.json").exists():
        raise ValueError("Validation is already locked; do not rewrite")
    store=access(c) if store is None else store
    configure_device(device,c["upstream"]["seed"]);models=load_correctors(c,device)
    bcfg={**store.cfg,"evaluation":{**store.cfg["evaluation"],"observation_split":c["evaluation"]["observation_split"]}}
    from structure.metrics import grid_scores
    from structure.observations import profile_scores,OBS_COLUMNS
    z,lat,lon=[store.grid[q] for q in ("depth","lat","lon")]
    ids=[store.cfg["ocean_variables"].index(q) for q in ("thetao","so")]
    rows=store.rows if period=="blind" else period_rows(store.rows,c["periods"][period],c["initialization_stride_days"])
    model_hashes={q:sha(root(c)/f"correctors/{q.replace('_s','_seed')}/checkpoints/best.pt") for q in models}
    receipts=[]
    for row in rows:
        folder=root(c)/directory/"daily"/row["day"];receipt=folder/"complete.json"
        forecast=forecast_path(c,period,row["day"]);fhash=sha(forecast)
        data_sources=snapshot(store,row,c["lead_days"],observations=True)
        if receipt.exists():
            r=read_json(receipt)
            if (r["binding"]!=binding(c) or r["forecast_sha256"]!=fhash or r["model_hashes"]!=model_hashes
                    or r["data_sources"]!=data_sources):
                raise ValueError("Evaluation recipe/source changed")
            for q,h in r["files"].items():
                if sha(folder/q)!=h:raise ValueError("Evaluation artifact changed")
            receipts.append(str(receipt.relative_to(root(c)/directory)));continue
        if budget.expired():
            checkpoint_status(c,directory,"checkpointed_budget",initializations_completed=len(receipts));return 75
        base=store.read(row["day"])[ids].transpose(0,2,3,1).astype(float)
        gr=[];pr=[];dr=[];mr=[];lr=[];maps={}
        with verify_forecast(c,forecast,row,store) as ds:
            for lead in c["lead_days"]:
                target=row["targets"][store.cfg["lead_days"].index(lead)]
                raw=np.stack([ds[q].sel(lead=lead).transpose("lat","lon","depth").values for q in ("thetao","so")]).astype(float)
                truth=store.read(target)[ids].transpose(0,2,3,1).astype(float)
                fields,meta=controlled_fields(raw,z,lat[:,None],lon[None,:],c)
                fields.update(corrected_fields(models,raw,base,z,lat,lon,lead,c,device))
                cfg=metric_config(c,fields)
                grid,diag,_,map_values=grid_scores(fields,truth,base,z,lat,lon,cfg,bcfg)
                profiles=profile_scores(fields,truth,base,z,target,cfg,bcfg)
                paths=layer_paths({**fields,"persistence":base},truth,z,lat,lon,bcfg)
                md={"initial_day":row["day"],"target_day":target,"lead":lead,"period":period}
                for destination,records in ((gr,grid),(pr,profiles),(dr,diag),(mr,meta),(lr,paths)):
                    destination.extend([{**r,**md} for r in records])
                for key,value in map_values.items():maps.setdefault(key,[]).append(value)
        if snapshot(store,row,c["lead_days"],observations=True)!=data_sources:raise ValueError("Evaluation data changed during initialization")
        folder.mkdir(parents=True,exist_ok=True)
        for name,data,columns in (("grid.csv.gz",gr,None),("profiles.csv.gz",pr,[*OBS_COLUMNS,"period"]),
                ("diagnostics.csv.gz",dr,None),("control_metadata.csv.gz",mr,None),("layer_paths.csv.gz",lr,None)):
            _write(folder/name,data,columns)
        save_npz(folder/"maps.npz",**{q:np.stack(v) for q,v in maps.items()},lead=np.array(c["lead_days"]),lat=lat,lon=lon)
        names=["grid.csv.gz","profiles.csv.gz","diagnostics.csv.gz","control_metadata.csv.gz","layer_paths.csv.gz","maps.npz"]
        atomic_json(receipt,{"binding":binding(c),"forecast_sha256":fhash,"model_hashes":model_hashes,"data_sources":data_sources,
            "files":{q:sha(folder/q) for q in names},"target_days":[row["targets"][store.cfg["lead_days"].index(lead)] for lead in c["lead_days"]]})
        receipts.append(str(receipt.relative_to(root(c)/directory)));print(f"EVALUATE {period} {row['day']}",flush=True)
    from .summary import summarize
    outputs=summarize(c,root(c)/directory,rows)
    complete(c,directory,[*receipts,*outputs],initializations=len(rows),model_hashes=model_hashes,
        holdout_status="user-attested unseen new years" if period=="blind" else "2018 selection or already-seen replication")
    return 0
