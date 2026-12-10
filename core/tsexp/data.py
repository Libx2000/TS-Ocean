"""New early-period statistics over immutable old arrays; no reuse of later norms."""
import os
from pathlib import Path
import uuid
import numpy as np

from .common import (atomic_json,binding,complete,dependencies,digest,finished,period_rows,
                     read_json,require,root,sha,checkpoint_status)


def save_npz(path,**values):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+".part."+uuid.uuid4().hex)
    with t.open("wb") as f:
        np.savez(f,**values)
    os.replace(t,p)


def save_npy(path,array):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+".part."+uuid.uuid4().hex)
    with t.open("wb") as f:
        np.save(f,array,allow_pickle=False)
    os.replace(t,p)


def old_store(c):
    b=dependencies(c)
    from tsocean.cache import Store
    s=Store(b,verify_hashes=False)
    if s.meta["pilot_only"] and not c["explicit_synthetic_test"]:
        raise ValueError("Formal v3 cannot use a pilot cache")
    return s


def normalize(c,budget):
    if finished(c,"normalization"):
        return 0
    s=old_store(c); cfg=s.cfg; z=s.grid["depth"]
    low,high=c["periods"]["upstream_fit"]
    months=[m for m in s.meta["months"] if low<=int(m[:4])<=high]
    if not months:
        raise ValueError("No early-period normalization months")
    v,k=len(cfg["ocean_variables"]),len(z); a=len(cfg["atmosphere_variables"])
    signature=digest({**binding(c),"cache":sha(Path(cfg["cache_root"])/"cache_manifest.json")})
    state={"count":np.zeros((v,k),"int64"),"sum":np.zeros((v,k)),"square":np.zeros((v,k)),
           "wet_count":np.zeros(s.grid["wet_mask"].shape,"int64"),"days":np.array(0,"int64"),
           "acount":np.zeros(a,"int64"),"asum":np.zeros(a),"asquare":np.zeros(a)}
    progress=root(c)/"normalization/progress.npz"; done=[]
    if progress.exists():
        with np.load(progress,allow_pickle=False) as data:
            if str(data["signature"])!=signature:
                raise ValueError("Normalization progress source/recipe differs")
            done=data["months"].tolist()
            state={key:data[key].copy() for key in state}
        if done!=months[:len(done)]:
            raise ValueError("Normalization month order differs")
    ids=[cfg["ocean_variables"].index(q) for q in ("thetao","so")]
    for month in months[len(done):]:
        if budget.expired():
            checkpoint_status(c,"normalization","checkpointed_budget",months_completed=len(done))
            return 75
        days=[d for d in s.days if d[:7]==month]
        for day in sorted(days):
            x=s.read(day).astype("float64"); good=np.isfinite(x)
            state["count"]+=good.sum(axis=(-2,-1))
            state["sum"]+=np.where(good,x,0).sum(axis=(-2,-1))
            state["square"]+=np.where(good,x*x,0).sum(axis=(-2,-1))
            state["wet_count"]+=good[ids].all(axis=0)
            state["days"]+=1
            if cfg["use_atmosphere"]:
                x=s.read(day,"atmosphere").astype("float64");good=np.isfinite(x)
                if not good.all():
                    raise ValueError("Incomplete historical atmospheric fields")
                state["acount"]+=good.sum(axis=(-2,-1))
                state["asum"]+=x.sum(axis=(-2,-1));state["asquare"]+=(x*x).sum(axis=(-2,-1))
        done.append(month)
        save_npz(progress,**state,months=np.array(done,dtype="U7"),signature=np.array(signature))
        print(f"NORMALIZE {month} days={int(state['days'])}",flush=True)
    def moments(n,su,sq):
        if np.any(n<=0):
            raise ValueError("No fit-period support for a normalization variable/depth")
        mean=su/n;std=np.sqrt(np.maximum(sq/n-mean*mean,0))
        return mean.astype("float32"),np.maximum(std,1e-5).astype("float32")
    om,osd=moments(state["count"],state["sum"],state["square"])
    values={"ocean_mean":om,"ocean_std":osd,
            "wet_mask":state["wet_count"]/int(state["days"])>=c["normalization"]["minimum_valid_day_fraction"]}
    if cfg["use_atmosphere"]:
        values["atmosphere_mean"],values["atmosphere_std"]=moments(state["acount"],state["asum"],state["asquare"])
    final=root(c)/"normalization/early_statistics.npz";save_npz(final,**values)
    atomic_json(root(c)/"normalization/scope.json",{"fit_years":[low,high],"days":int(state["days"]),
        "months":months,"old_normalization_and_wet_mask_not_used":True,"cache_manifest_sha256":sha(Path(cfg["cache_root"])/"cache_manifest.json")})
    complete(c,"normalization",["early_statistics.npz","scope.json"],fit_years=[low,high])
    return 0


def access(c):
    require(c,"normalization");s=old_store(c)
    with np.load(root(c)/"normalization/early_statistics.npz",allow_pickle=False) as values:
        # Completely replace every statistic and the future-informed old wet mask.
        s.norm={q:values[q].copy() for q in values.files if q!="wet_mask"}
        s.grid={**s.grid,"wet_mask":values["wet_mask"].copy()}
    return s


def snapshot(store,row,leads,observations=False):
    """Size/mtime source binding, not a claim of fresh full payload hashing."""
    months={row["day"][:7]}
    months.update(row["targets"][store.cfg["lead_days"].index(lead)][:7] for lead in leads)
    paths=[]
    if hasattr(store,"root"):
        paths.extend([store.root/"cache_manifest.json",store.root/"sample_index.json"])
        for month in months:paths.extend([store.root/f"ocean_{month}.npy",store.root/f"{month}.complete.json"])
    else:
        paths.extend(store.prepared/"ocean"/f"ocean_{month}.nc" for month in months)
    if observations:
        paths.extend(Path(store.cfg["prepared_root"])/"en4"/f"en4_{month}.nc" for month in months)
    result=[]
    for path in sorted(set(paths)):
        info=path.stat();result.append({"path":str(path),"bytes":info.st_size,"mtime_ns":info.st_mtime_ns})
    return result


class ForecastDataset:
    def __init__(self,c,period,validation=False):
        self.c=c;self.store=access(c);self.validation=validation;self.epoch=0
        self.rows=period_rows(self.store.rows,c["periods"][period])
    def __len__(self):
        return len(self.rows)*len(self.c["lead_days"])
    def __getitem__(self,index):
        from tsocean.dataset import make_input
        s=self.store;t=self.c["upstream"];leads=self.c["lead_days"]
        row=self.rows[index//len(leads)];lead=leads[index%len(leads)]
        j=s.cfg["lead_days"].index(lead);epoch=0 if self.validation else self.epoch
        rng=np.random.default_rng(t["seed"]+index+1000003*epoch+(999983 if self.validation else 0))
        lat,lon=s.grid["lat"],s.grid["lon"]
        h,w=min(t["patch_lat"],len(lat)),min(t["patch_lon"],len(lon))
        for _ in range(20):
            y=int(rng.integers(len(lat)-h+1));x=int(rng.integers(len(lon)-w+1))
            sy,sx=slice(y,y+h),slice(x,x+w)
            if s.grid["wet_mask"][:,sy,sx].mean()>.3:
                break
        xx,base,history=make_input(s,row,(sy,sx));ids=[s.cfg["ocean_variables"].index(q) for q in ("thetao","so")]
        truth=s.read(row["targets"][j])[ids,:,sy,sx].copy()
        truth=(truth-s.norm["ocean_mean"][ids,:,None,None])/s.norm["ocean_std"][ids,:,None,None]
        valid=history & np.isfinite(truth)
        return {"x":xx,"base":base,"truth":np.nan_to_num(truth).astype("float32"),"valid":valid,
            "lead":np.float32(lead),"depth":s.grid["depth"].astype("float32"),"latitude":lat[sy].astype("float32")}
