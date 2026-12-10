"""Resumable upstream refit and six independently trained correction runs."""
import json
import math
import os
import random
from pathlib import Path
import uuid
import gsw
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

from .common import (atomic_json,binding,checkpoint_status,complete,dependencies,
                     finished,read_json,require,root,sha)
from .data import ForecastDataset
from .network import Corrector
from .pairs import PairDataset
from .physics_torch import losses,physical


def save_checkpoint(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+".part."+uuid.uuid4().hex)
    torch.save(value,t);os.replace(t,p)


def configure_device(device,seed):
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU use must be explicit")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def model_directory(variant,seed):
    return f"correctors/{variant}_seed{seed}"


def sources(c,upstream):
    b=dependencies(c)
    r={"normalization_sha256":sha(root(c)/"normalization/early_statistics.npz"),
       "cache_manifest_sha256":sha(Path(b["cache_root"])/"cache_manifest.json")}
    if not upstream:
        r.update(pairs_status_sha256=sha(root(c)/"pairs/status.json"),
                 upstream_checkpoint_sha256=sha(root(c)/"upstream/checkpoints/best.pt"))
    return r


def selection_score(pred,batch,c):
    """Common exact-physics selection score for BOTH training-loss variants.

    Missing predicted layer on an observed finite target gets an explicit 500m
    selection penalty. This is NOT a substituted formal MAE observation.
    """
    opt=c["loss"];mask=batch["mask"].bool();truth=batch["truth"]
    scale=pred.new_tensor([opt["SA_scale_gkg"],opt["CT_scale_C"]])[None,:,None]
    point=(((pred-truth)/scale).square()*mask[:,None]).sum()/(2*mask.sum()).clamp(min=1)
    pt,rho,n2=physical(pred[:,0],pred[:,1],batch["pressure"],batch["lat"])
    _,tr,tn=physical(truth[:,0],truth[:,1],batch["pressure"],batch["lat"])
    from .physics_torch import weighted_mean
    density=weighted_mean(abs(rho-tr)/opt["sigma0_scale_kgm3"],mask)
    nloss=weighted_mean(abs(n2-tn)/opt["N2_scale_s2"],mask[:,:-1]&mask[:,1:])
    from ts_ocean_data.physics import column_layers
    z=batch["depth"][0].cpu().numpy();valid=mask.cpu().numpy()
    pp=np.where(valid,pt.cpu().numpy(),np.nan);ss=np.where(valid,pred[:,0].cpu().numpy(),np.nan)
    rr=np.where(valid,rho.cpu().numpy(),np.nan)
    d=column_layers(z,pp.T,ss.T,rr.T,{"reference_depth_m":10.,"temperature_threshold_c":.2})
    values=np.stack([d[q] for q in ("mld","ild","blt")],axis=-1)
    target=batch["layers"].cpu().numpy();good=np.isfinite(target)
    errors=np.where(np.isfinite(values),abs(values-target),500.)
    layer=float(errors[good].mean()/opt["layer_scale_m"]) if good.any() else 0.
    return float(point+opt["sigma0_weight"]*density+opt["N2_weight"]*nloss)+opt["layers_weight"]*layer


def fit(c,budget,device="cuda",variant=None,seed=None):
    upstream=variant is None;directory="upstream" if upstream else model_directory(variant,seed)
    if finished(c,directory):return 0
    require(c,"normalization")
    if not upstream:require(c,"pairs")
    t=c["upstream"] if upstream else c["corrector"];seed=t["seed"] if upstream else seed
    configure_device(device,seed);b=dependencies(c)
    if upstream:
        from tsocean.model import ForecastUNet,channel_count
        model=ForecastUNet(channel_count(b),t["base_channels"]).to(device)
        train=ForecastDataset(c,"upstream_fit");val=ForecastDataset(c,"upstream_selection",validation=True)
    else:
        if variant not in c["corrector"]["variants"] or seed not in c["corrector"]["seeds"]:
            raise ValueError("Undeclared correction variant/seed")
        model=Corrector(t).to(device);train=PairDataset(c,"correction_fit");val=PairDataset(c,"validation")
    source=sources(c,upstream);manifest={**binding(c),"sources":source,"variant":"upstream" if upstream else variant,"seed":seed}
    mpath=root(c)/directory/"manifest.json"
    if mpath.exists() and read_json(mpath)!=manifest:raise ValueError("Training inputs differ; use a new version")
    atomic_json(mpath,manifest)
    optimizer=torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])
    latest=root(c)/directory/"checkpoints/latest.pt";best_path=latest.with_name("best.pt")
    epoch=cursor=steps=stale=0;best=math.inf
    if latest.exists():
        state=torch.load(latest,map_location="cpu",weights_only=True)
        if state["manifest"]!=manifest:raise ValueError("Checkpoint source/recipe differs")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        for params in optimizer.state.values():
            for key,value in params.items():
                if isinstance(value,torch.Tensor):params[key]=value.to(device)
        epoch,cursor,steps,stale,best=[state[q] for q in ("epoch","cursor","steps","stale","best")]
        torch.set_rng_state(state["torch_rng"].cpu())
        if device=="cuda" and state["cuda_rng"]:torch.cuda.set_rng_state_all(state["cuda_rng"])
    def checkpoint():
        return {"manifest":manifest,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                "epoch":epoch,"cursor":cursor,"steps":steps,"stale":stale,"best":best,
                "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device=="cuda" else []}
    vid=np.linspace(0,len(val)-1,min(len(val),t["validation_samples"]),dtype=int)
    val_loader=DataLoader(Subset(val,vid.tolist()),batch_size=t["batch_size"],shuffle=False,num_workers=0)
    def forward(batch,validation=False):
        batch={key:value.to(device) for key,value in batch.items()}
        if upstream:
            from tsocean.model import masked_loss
            pred=batch["base"]+model(batch["x"],batch["lead"])
            return masked_loss(pred,batch["truth"],batch["valid"],batch["depth"][0],batch["latitude"],t["depth_weight_scale_m"])
        pred=model(batch["x"],batch["raw"],batch["input_mask"].bool())
        if validation:return selection_score(pred,batch,c)
        return losses(pred,batch,c,variant)[0]
    while epoch<t["epochs"] and stale<t["early_stopping_patience"]:
        if budget.expired():
            save_checkpoint(latest,checkpoint());checkpoint_status(c,directory,"checkpointed_budget",epoch=epoch,steps=steps);return 75
        if upstream:train.epoch=epoch
        order=np.random.default_rng(seed+epoch).permutation(len(train))[:t["steps_per_epoch"]*t["batch_size"]]
        loader=DataLoader(Subset(train,order[cursor:].tolist()),batch_size=t["batch_size"],shuffle=False,
            num_workers=t["num_workers"],multiprocessing_context="spawn" if t["num_workers"] else None,
            pin_memory=device=="cuda")
        model.train();values=[]
        for batch in loader:
            optimizer.zero_grad(set_to_none=True);loss=forward(batch)
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite loss; preserve checkpoint and diagnose")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),t["gradient_clip"],error_if_nonfinite=True)
            optimizer.step();steps+=1;cursor+=len(batch["x"]);values.append(float(loss.detach()))
            if steps%t["checkpoint_every_steps"]==0:
                save_checkpoint(latest,checkpoint());print(f"TRAIN {directory} epoch={epoch} step={steps} loss={np.mean(values):.6g}",flush=True)
            if budget.expired():
                save_checkpoint(latest,checkpoint());checkpoint_status(c,directory,"checkpointed_budget",epoch=epoch,steps=steps);return 75
        model.eval();scores=[]
        with torch.inference_mode():
            for batch in val_loader:
                value=forward(batch,validation=True);scores.append(float(value))
        metric=float(np.mean(scores))
        if not math.isfinite(metric):raise FloatingPointError("Nonfinite validation score")
        improved=metric<best;stale=0 if improved else stale+1;best=min(best,metric);epoch+=1;cursor=0
        if improved:save_checkpoint(best_path,checkpoint())
        save_checkpoint(latest,checkpoint())
        record={"epoch":epoch,"steps":steps,"training_loss":float(np.mean(values)) if values else None,
                "validation_score":metric,"best":best,"selection_period":c["periods"]["upstream_selection" if upstream else "validation"],
                "selection_score":"normalized T/S loss" if upstream else "common exact-physics risk; explicit censored-prediction penalty"}
        atomic_json(root(c)/directory/"history"/f"epoch_{epoch:03d}.json",record);print(json.dumps(record),flush=True)
    complete(c,directory,["manifest.json","checkpoints/best.pt","checkpoints/latest.pt"],epoch=epoch,steps=steps,best_validation_score=best)
    return 0


def fit_all(c,budget,device="cuda"):
    for seed in c["corrector"]["seeds"]:
        for variant in c["corrector"]["variants"]:
            result=fit(c,budget,device,variant,seed)
            if result:return result
            if device=="cuda":torch.cuda.empty_cache()
    return 0


def load_upstream(c,device):
    require(c,"upstream");b=dependencies(c)
    from tsocean.model import ForecastUNet,channel_count
    state=torch.load(root(c)/"upstream/checkpoints/best.pt",map_location="cpu",weights_only=True)
    if state["manifest"]["sources"]!=sources(c,True):raise ValueError("Upstream sources changed")
    model=ForecastUNet(channel_count(b),c["upstream"]["base_channels"]).to(device)
    model.load_state_dict(state["model"]);model.eval();return model


def load_correctors(c,device):
    result={}
    for seed in c["corrector"]["seeds"]:
        for variant in c["corrector"]["variants"]:
            directory=model_directory(variant,seed);require(c,directory)
            state=torch.load(root(c)/directory/"checkpoints/best.pt",map_location="cpu",weights_only=True)
            if state["manifest"]["sources"]!=sources(c,False):raise ValueError("Corrector sources changed")
            model=Corrector(c["corrector"]).to(device);model.load_state_dict(state["model"]);model.eval()
            result[f"{variant}_s{seed}"]=model
    return result
