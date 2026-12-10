"""Truth-blind features and labeled calibration columns from OOF forecasts."""
from collections import OrderedDict
from pathlib import Path
import numpy as np
import gsw
import xarray as xr

from .common import (atomic_json,binding,complete,dependencies,finished,period_rows,
                     read_json,require,root,sha,checkpoint_status)
from .data import access,save_npy,snapshot


def to_sact(pt,sp,z,lat,lon):
    pressure=np.broadcast_to(gsw.p_from_z(-np.asarray(z),np.asarray(lat)[...,None]),pt.shape)
    valid=np.isfinite(pt+sp)
    sa=gsw.SA_from_SP(np.where(valid,sp,np.nan),pressure,np.asarray(lon)[...,None],np.asarray(lat)[...,None])
    ct=gsw.CT_from_pt(sa,np.where(valid,pt,np.nan))
    if np.any(valid & ~np.isfinite(sa+ct)):
        raise ValueError("Invalid finite source PT/SP for GSW")
    return np.stack([sa,ct],axis=-2),pressure,valid


def local_mean(a):
    # a=(lat,lon,coordinate,depth). Never wrap opposite regional boundaries.
    finite=np.isfinite(a);v=np.pad(np.where(finite,a,0),((1,1),(1,1),(0,0),(0,0)))
    n=np.pad(finite.astype(float),((1,1),(1,1),(0,0),(0,0)))
    total=np.zeros_like(a);count=np.zeros_like(a)
    for j in range(3):
        for k in range(3):
            total+=v[j:j+a.shape[0],k:k+a.shape[1]];count+=n[j:j+a.shape[0],k:k+a.shape[1]]
    return np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)


def features(raw,initial,z,lat,lon,lead):
    """No target/truth argument. Model mask and local context depend only on inputs."""
    a,p,valid=to_sact(*raw,z,lat[:,None],lon[None,:])
    b,_,bg=to_sact(*initial,z,lat[:,None],lon[None,:]);valid &= bg
    aa=np.where(valid[:,:,None,:],a,np.nan);bb=np.where(valid[:,:,None,:],b,np.nan)
    def standard(q):
        return np.stack([(q[:,:,0]-35)/2,(q[:,:,1]-20)/10],axis=-2)
    parts=[standard(aa),standard(bb),standard(local_mean(aa)),standard(local_mean(bb))]
    shape=valid.shape
    extras=[np.broadcast_to(z/500,shape),valid,np.full(shape,lead/10),
            np.broadcast_to(lat[:,None,None]/10,shape),
            np.broadcast_to(np.sin(np.deg2rad(lon))[None,:,None],shape),
            np.broadcast_to(np.cos(np.deg2rad(lon))[None,:,None],shape)]
    parts.extend([np.stack(extras,axis=-2),standard(aa)-standard(bb)])
    x=np.nan_to_num(np.concatenate(parts,axis=-2)).astype("float32")
    a=np.where(valid[:,:,None,:],a,np.array([35.,20.])[None,None,:,None])
    return x,a.astype("float32"),p.astype("float32"),valid


def forecast_path(c,period,day):
    return root(c)/"upstream_forecasts"/period/(day+".nc")


def verify_forecast(c,path,row,store):
    ds=xr.open_dataset(path)
    try:
        if (ds.attrs.get("v3_configuration_sha256")!=binding(c)["configuration_sha256"] or
                ds.attrs.get("v3_code_sha256")!=binding(c)["code_sha256"] or
                ds.attrs.get("upstream_checkpoint_sha256")!=sha(root(c)/"upstream/checkpoints/best.pt") or
                ds.attrs.get("normalization_sha256")!=sha(root(c)/"normalization/early_statistics.npz")):
            raise ValueError("OOF forecast provenance differs")
        if (int(ds.attrs["upstream_fit_last_year"])!=c["periods"]["upstream_fit"][1] or
                int(ds.attrs["upstream_selection_last_year"])!=c["periods"]["upstream_selection"][1]):
            raise ValueError("OOF forecast fit/selection interval differs")
        if (ds.thetao.attrs.get("temperature_type")!="potential_temperature_surface_reference" or
                ds.so.attrs.get("salinity_type")!="practical_salinity"):
            raise ValueError("Forecast T/S convention not declared")
        for name in ("depth","lat","lon"):
            if not np.array_equal(ds[name].values,store.grid[name]):
                raise ValueError("Forecast grid differs from frozen training grid")
        for lead in c["lead_days"]:
            day=row["targets"][store.cfg["lead_days"].index(lead)]
            if str(ds.target_day.sel(lead=lead).values.astype("datetime64[D]"))!=day:
                raise ValueError("Forecast target date differs")
        return ds
    except Exception:
        ds.close();raise


def build(c,budget):
    require(c,"upstream");s=access(c)
    from structure.metrics import diagnose_all
    z,lat,lon=[s.grid[q] for q in ("depth","lat","lon")]
    ids=[s.cfg["ocean_variables"].index(q) for q in ("thetao","so")]
    core=s.cfg["core_region"]
    core_mask=(lat[:,None]>=core["south"])&(lat[:,None]<=core["north"])&(lon[None,:]>=core["west"])&(lon[None,:]<=core["east"])
    all_files=[]
    for period in ("correction_fit","validation"):
        rows=period_rows(s.rows,c["periods"][period],c["initialization_stride_days"])
        for row in rows:
            output=root(c)/"pairs"/period/row["day"];receipt=output/"complete.json"
            source=forecast_path(c,period,row["day"]);source_sha=sha(source)
            data_sources=snapshot(s,row,c["lead_days"])
            if receipt.exists():
                old=read_json(receipt)
                if old["binding"]!=binding(c) or old["forecast_sha256"]!=source_sha or old["data_sources"]!=data_sources:
                    raise ValueError("Pair recipe/source changed")
                for name,expected in old["files"].items():
                    if sha(output/name)!=expected:raise ValueError("Pair array changed")
                all_files.append(str(receipt.relative_to(root(c)/"pairs")));continue
            if budget.expired():
                checkpoint_status(c,"pairs","checkpointed_budget",days_completed=len(all_files));return 75
            if int(row["day"][:4])<=c["periods"]["upstream_selection"][1]:
                raise ValueError("Correction labels overlap upstream fit/selection")
            base=s.read(row["day"])[ids].transpose(0,2,3,1).astype(float)
            packed={q:[] for q in ("x","raw","truth","mask","input_mask","pressure","lat","lon","layers","density_threshold","lead")}
            with verify_forecast(c,source,row,s) as ds:
                for lead in c["lead_days"]:
                    raw=np.stack([ds[q].sel(lead=lead).transpose("lat","lon","depth").values for q in ("thetao","so")]).astype(float)
                    xx,aa,p,im=features(raw,base,z,lat,lon,lead)
                    candidates=np.flatnonzero(core_mask & im.any(axis=-1))
                    if not len(candidates):raise ValueError("No input-supported correction columns")
                    seed=c["pairs"]["seed"]+int(row["day"].replace("-",""))+lead*1000003
                    n=c["pairs"]["validation_columns_per_initialization_lead"] if period=="validation" else c["pairs"]["columns_per_initialization_lead"]
                    selected=np.random.default_rng(seed).choice(candidates,min(n,len(candidates)),replace=False)
                    iy,ix=np.unravel_index(selected,core_mask.shape)
                    target=row["targets"][s.cfg["lead_days"].index(lead)]
                    ts=s.read(target)[ids].transpose(0,2,3,1).astype(float)
                    truth,_,tv=to_sact(*ts,z,lat[:,None],lon[None,:]);mask=im & tv
                    # Labels may depend on truth; input_mask/features NEVER do.
                    settings=s.cfg["physics"]
                    targetdiag=diagnose_all(np.where(mask,ts[0],np.nan),np.where(mask,ts[1],np.nan),z,lat[:,None],lon[None,:],settings,[.2])[.2]
                    rawdiag=diagnose_all(*raw,z,lat[:,None],lon[None,:],settings,[.2])[.2]
                    truth=np.where(mask[:,:,None,:],truth,np.array([35.,20.])[None,None,:,None])
                    values={"x":xx[iy,ix],"raw":aa[iy,ix],"truth":truth[iy,ix].astype("float32"),
                        "mask":mask[iy,ix],"input_mask":im[iy,ix],"pressure":p[iy,ix],
                        "lat":lat[iy].astype("float32"),"lon":lon[ix].astype("float32"),
                        "layers":np.stack([targetdiag[q][iy,ix] for q in ("mld","ild","blt")],axis=-1).astype("float32"),
                        "density_threshold":rawdiag["density_threshold"][iy,ix].astype("float32"),
                        "lead":np.full(len(iy),lead,"float32")}
                    for key,value in values.items():packed[key].append(value)
            if snapshot(s,row,c["lead_days"])!=data_sources:raise ValueError("Cached source changed while building pairs")
            files={}
            for key,parts in packed.items():
                path=output/(key+".npy");save_npy(path,np.concatenate(parts));files[path.name]=sha(path)
            atomic_json(receipt,{"binding":binding(c),"forecast_sha256":source_sha,"files":files,"data_sources":data_sources,
                "columns":sum(len(q) for q in packed["lat"]),"input_selection":"core, input-valid; random without target-skill selection",
                "normalization_sha256":sha(root(c)/"normalization/early_statistics.npz"),"upstream_selection_last_year":c["periods"]["upstream_selection"][1]})
            all_files.append(str(receipt.relative_to(root(c)/"pairs")))
            print(f"PAIRS {period} {row['day']}",flush=True)
    save_npy(root(c)/"pairs/depth.npy",z.astype("float32"));all_files.append("depth.npy")
    complete(c,"pairs",all_files,upstream_fit_years=c["periods"]["upstream_fit"],
        upstream_selection_years=c["periods"]["upstream_selection"],correction_fit_years=c["periods"]["correction_fit"],
        correction_selection_years=c["periods"]["validation"])
    return 0


class PairDataset:
    def __init__(self,c,period):
        self.directory=root(c)/"pairs"/period
        self.paths=sorted(self.directory.glob("????-??-??/complete.json"))
        if not self.paths:raise ValueError("No OOF pair receipts")
        counts=[]
        for p in self.paths:
            r=read_json(p)
            if r["binding"]!=binding(c):raise ValueError("Pair binding differs")
            for name,expected in r["files"].items():
                if Path(name).name!=name or sha(p.parent/name)!=expected:
                    raise ValueError("Committed pair array content differs")
            counts.append(r["columns"])
        self.ends=np.cumsum(counts);self.cache=OrderedDict()
        self.depth=np.load(root(c)/"pairs/depth.npy",allow_pickle=False)
    def __len__(self):return int(self.ends[-1])
    def __getitem__(self,index):
        j=int(np.searchsorted(self.ends,index,side="right"));i=index-(0 if j==0 else int(self.ends[j-1]))
        if j not in self.cache:
            if len(self.cache)>=4:self.cache.popitem(last=False)
            folder=self.paths[j].parent
            self.cache[j]={p.stem:np.load(p,mmap_mode="r",allow_pickle=False) for p in folder.glob("*.npy")}
        result={q:a[i].copy() for q,a in self.cache[j].items()}
        result["depth"]=self.depth.copy()
        return result
    def __getstate__(self):return {**self.__dict__,"cache":OrderedDict()}
