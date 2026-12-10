"""Frozen OOF upstream prediction; whole buffered fields, no future forcing."""
import os
from pathlib import Path
import uuid
import numpy as np
import torch
import xarray as xr

from .common import (binding,checkpoint_status,complete,finished,period_rows,read_json,
                     require,root,sha)
from .data import access
from .pairs import forecast_path,verify_forecast
from .train import configure_device,load_upstream


def forecast(c,budget,device="cuda",periods=None,store=None):
    periods=periods or ("correction_fit","validation","test_seen","later_seen")
    store=access(c) if store is None else store
    configure_device(device,c["upstream"]["seed"]);model=load_upstream(c,device)
    from tsocean.dataset import make_input
    ids=[store.cfg["ocean_variables"].index(q) for q in ("thetao","so")]
    means,std=[store.norm["ocean_"+q][ids,:,None,None] for q in ("mean","std")]
    model_sha=sha(root(c)/"upstream/checkpoints/best.pt")
    normalization_sha=sha(root(c)/"normalization/early_statistics.npz")
    for period in periods:
        directory="upstream_forecasts/"+period
        if finished(c,directory):continue
        rows=period_rows(store.rows,c["periods"][period],c["initialization_stride_days"]) if period!="blind" else store.rows
        files=[]
        for row in rows:
            path=forecast_path(c,period,row["day"])
            if path.exists():
                with verify_forecast(c,path,row,store):pass
                files.append(path.name);continue
            if budget.expired():
                checkpoint_status(c,directory,"checkpointed_budget",initializations_completed=len(files));return 75
            x,base,mask=make_input(store,row);values=[]
            with torch.inference_mode():
                tensor=torch.from_numpy(x[None]).to(device)
                for lead in c["lead_days"]:
                    delta=model(tensor,torch.tensor([lead],dtype=torch.float32,device=device))[0].cpu().numpy()
                    values.append(np.where(mask,(base+delta)*std+means,np.nan).astype("float32"))
            values=np.stack(values)
            ds=xr.Dataset({q:(("lead","depth","lat","lon"),values[:,j]) for j,q in enumerate(("thetao","so"))},
                coords={"lead":c["lead_days"],"depth":store.grid["depth"],"lat":store.grid["lat"],"lon":store.grid["lon"],
                        "target_day":("lead",np.array([row["targets"][store.cfg["lead_days"].index(lead)] for lead in c["lead_days"]],"datetime64[ns]"))})
            ds.thetao.attrs.update(units="degree_Celsius",temperature_type="potential_temperature_surface_reference")
            ds.so.attrs.update(units="1",salinity_type="practical_salinity")
            ds.attrs.update(v3_configuration_sha256=binding(c)["configuration_sha256"],v3_code_sha256=binding(c)["code_sha256"],
                upstream_checkpoint_sha256=model_sha,normalization_sha256=normalization_sha,
                upstream_fit_last_year=c["periods"]["upstream_fit"][1],upstream_selection_last_year=c["periods"]["upstream_selection"][1],
                future_reanalysis_forcing_used=0,initial_day=row["day"],period=period,explicit_synthetic_test=int(c["explicit_synthetic_test"]),
                ensemble_members=1,not_original_v1_model=1)
            path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+".part."+uuid.uuid4().hex)
            ds.to_netcdf(temp,engine="netcdf4",encoding={q:{"dtype":"float32","zlib":True,"complevel":2,"_FillValue":np.nan} for q in ds.data_vars})
            os.replace(temp,path);files.append(path.name);print(f"FORECAST OOF {period} {row['day']}",flush=True)
        complete(c,directory,files,initializations=len(rows),upstream_checkpoint_sha256=model_sha)
    return 0
