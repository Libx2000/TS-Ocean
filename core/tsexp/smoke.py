"""One synthetic optimizer step per arm on the requested CPU/CUDA device.

This is an installation/gradient check, NEVER a scientific training result.
No model checkpoint is saved or accepted by formal stages.
"""
import gsw
import numpy as np
import torch

from .common import atomic_json,binding,root
from .data import old_store
from .network import Corrector
from .physics_torch import losses
from .train import configure_device


def run(c,device):
    s=old_store(c);z=s.grid["depth"].astype(float);n=8
    lat=np.linspace(-8,8,n);p=gsw.p_from_z(-z[None,:],lat[:,None])
    sa=np.broadcast_to(34.5+.001*z,(n,len(z))).copy()
    ct=np.broadcast_to(28-.035*z,(n,len(z))).copy()
    raw=np.stack([sa,ct],axis=1).astype("float32")
    truth=raw.copy();truth[:,0]+=.01;truth[:,1]-=.1
    from ts_ocean_data.physics import column_layers
    pt=gsw.pt_from_CT(truth[:,0],truth[:,1]);rho=gsw.sigma0(truth[:,0],truth[:,1])
    d=column_layers(z,pt.T,truth[:,0].T,rho.T,{"reference_depth_m":10.,"temperature_threshold_c":.2})
    labels=np.stack([d[q] for q in ("mld","ild","blt")],axis=-1).astype("float32")
    generator=np.random.default_rng(5129)
    values={"x":generator.normal(size=(n,16,len(z))).astype("float32"),"raw":raw,"truth":truth,
        "input_mask":np.ones((n,len(z)),bool),"mask":np.ones((n,len(z)),bool),
        "pressure":p.astype("float32"),"lat":lat.astype("float32"),
        "depth":np.broadcast_to(z,(n,len(z))).astype("float32"),"layers":labels,
        "density_threshold":np.full(n,.03,"float32")}
    batch={k:torch.as_tensor(v,device=device) for k,v in values.items()}
    records=[]
    for variant in c["corrector"]["variants"]:
        configure_device(device,5129);model=Corrector(c["corrector"]).to(device)
        before=[v.detach().clone() for v in model.parameters()]
        optimizer=torch.optim.AdamW(model.parameters(),lr=c["corrector"]["learning_rate"])
        prediction=model(batch["x"],batch["raw"],batch["input_mask"])
        loss,terms=losses(prediction,batch,c,variant)
        if not torch.isfinite(loss):raise FloatingPointError("Synthetic smoke loss is nonfinite")
        loss.backward()
        if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in model.parameters()):
            raise FloatingPointError("Synthetic smoke gradient is nonfinite")
        optimizer.step()
        changed=any(not torch.equal(old,new.detach()) for old,new in zip(before,model.parameters()))
        if not changed:raise RuntimeError("Synthetic optimizer step changed no parameter")
        records.append({"variant":variant,"loss":float(loss.detach()),"parameters_changed":changed,
            "terms":{k:float(v.detach()) for k,v in terms.items()}})
    atomic_json(root(c)/"smoke.json",{**binding(c),"synthetic_smoke_only":True,"device":device,
        "torch_version":str(torch.__version__),"cuda_runtime":torch.version.cuda,
        "gpu":torch.cuda.get_device_name(0) if device=="cuda" else None,"runs":records,
        "not_a_checkpoint_or_scientific_result":True})
    print("Synthetic loss/backward/optimizer smoke passed for both arms on "+device,flush=True)
    return 0
