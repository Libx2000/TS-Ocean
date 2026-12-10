"""GSW forward physics with tested local numerical/analytic backward derivatives.

Forward PT, sigma0 and finite-pressure N2 are GSW outputs, not a new equation of
state. Backward is first-order only: analytic density derivatives, centered
1e-3-unit differences for PT and the local N2 stencil. No second derivatives.
Layer losses are explicitly smooth, censored-depth proxies; final scores are
the original exact threshold diagnostics, never these proxies.
"""
import gsw
import numpy as np
import torch
from torch.nn import functional as F


def _numpy(t):
    return t.detach().cpu().double().numpy()


def _tensor(a,like):
    return torch.as_tensor(np.ascontiguousarray(a),device=like.device,dtype=like.dtype)


class GSW(torch.autograd.Function):
    @staticmethod
    def forward(ctx,sa,ct,p,lat):
        a,b,pr,y=map(_numpy,(sa,ct,p,lat))
        pt=gsw.pt_from_CT(a,b);rho=gsw.sigma0(a,b)
        n2=gsw.Nsquared(a,b,pr,y[:,None],axis=-1)[0]
        if not all(np.isfinite(q).all() for q in (pt,rho,n2)):
            raise FloatingPointError("Nonfinite GSW state; cannot hide invalid physics in training")
        ctx.save_for_backward(sa,ct,p,lat)
        return _tensor(pt,sa),_tensor(rho,sa),_tensor(n2,sa)

    @staticmethod
    def backward(ctx,gpt,grho,gn2):
        sa,ct,p,lat=ctx.saved_tensors;a,b,pr,y=map(_numpy,(sa,ct,p,lat))
        h=1e-3;am=np.maximum(a-h,0.);ap=a+h
        dpt_da=(gsw.pt_from_CT(ap,b)-gsw.pt_from_CT(am,b))/(ap-am)
        dpt_db=(gsw.pt_from_CT(a,b+h)-gsw.pt_from_CT(a,b-h))/(2*h)
        rho,alpha,beta=gsw.rho_alpha_beta(a,b,0.)
        gp=np.zeros_like(a) if gpt is None else _numpy(gpt)
        gr=np.zeros_like(a) if grho is None else _numpy(grho)
        da=gp*dpt_da+gr*rho*beta;db=gp*dpt_db-gr*rho*alpha
        if gn2 is not None:
            g=_numpy(gn2);pm=(pr[:,:-1]+pr[:,1:])/2
            gravity=gsw.grav(y[:,None],pr)
            factor=((gravity[:,:-1]+gravity[:,1:])/2)**2/(1e4*np.diff(pr,axis=-1))
            def n2(al,ar,bl,br):
                v,aa,bb=gsw.specvol_alpha_beta((al+ar)/2,(bl+br)/2,pm)
                return factor*(bb*(ar-al)-aa*(br-bl))/v
            args=[a[:,:-1],a[:,1:],b[:,:-1],b[:,1:]]
            derivatives=[]
            for j in range(4):
                plus=[q.copy() for q in args];minus=[q.copy() for q in args]
                plus[j]+=h;minus[j]=np.maximum(minus[j]-h,0.) if j<2 else minus[j]-h
                derivatives.append((n2(*plus)-n2(*minus))/(plus[j]-minus[j]))
            da[:,:-1]+=g*derivatives[0];da[:,1:]+=g*derivatives[1]
            db[:,:-1]+=g*derivatives[2];db[:,1:]+=g*derivatives[3]
        if not np.isfinite(da+db).all():
            raise FloatingPointError("Nonfinite GSW backward derivative")
        return _tensor(da,sa),_tensor(db,ct),None,None


def physical(sa,ct,p,lat):
    return GSW.apply(sa,ct,p,lat)


def reference(values,z,depth=10.):
    z=z.contiguous()
    j=int(torch.searchsorted(z,torch.tensor(depth,device=z.device,dtype=z.dtype)).item())
    if j==0 or j>=len(z):
        raise ValueError("Reference depth must be bracketed, without extrapolation")
    w=(depth-z[j-1])/(z[j]-z[j-1])
    return values[:,j-1]*(1-w)+values[:,j]*w


def soft_layers(pt,sigma,z,valid,density_threshold,settings,delta=.2):
    """Restricted expected first-crossing depths, capped ONLY for optimization.

    Truth labels with censored/gapped layers have no layer regression loss.
    Final evaluation never substitutes this cap for a missing layer depth.
    Density threshold is frozen at the input profile's reference state here.
    """
    density_threshold=torch.nan_to_num(density_threshold,nan=.03).clamp(min=1e-6)
    after=z>10.;zz=z[after]
    if not len(zz):
        raise ValueError("Need nodes below the reference")
    t0=reference(pt,z);r0=reference(sigma,z)
    prefix=torch.cumprod(valid[:,after].to(pt.dtype),dim=-1)
    def crossing(anomaly,threshold,temperature):
        softness=settings["temperature_softness_C"] if temperature else settings["density_softness_kgm3"]
        hazard=torch.sigmoid((anomaly-threshold[:,None])/softness)*prefix
        survival=torch.cumprod(1-hazard.clamp(max=1-1e-6),dim=-1)
        previous=torch.cat([torch.ones_like(survival[:,:1]),survival[:,:-1]],dim=-1)
        # Expected crossing at sampled depths; uncrossed mass remains at last depth.
        return (previous*hazard*zz).sum(-1)+survival[:,-1]*zz[-1]
    ild=crossing(abs(pt[:,after]-t0[:,None]),torch.full_like(t0,delta),True)
    mld=crossing(sigma[:,after]-r0[:,None],density_threshold,False)
    blt=2*F.softplus((ild-mld)/2)
    return torch.stack([mld,ild,blt],dim=-1)


def weighted_mean(value,mask,weights=None):
    w=mask.to(value.dtype)
    if weights is not None:
        w=w*weights
    den=w.sum()
    if den<=0:
        return value.sum()*0
    return torch.where(mask,value*w,torch.zeros_like(value)).sum()/den


def losses(pred,batch,c,variant):
    opt=c["loss"];truth=batch["truth"];raw=batch["raw"];valid=batch["mask"].bool()
    scales=pred.new_tensor([opt["SA_scale_gkg"],opt["CT_scale_C"]])[None,:,None]
    point=weighted_mean(((pred-truth)/scales).square(),valid[:,None,:].expand_as(pred))
    delta=weighted_mean(((pred-raw)/scales).square(),valid[:,None,:].expand_as(pred))
    total=point+opt["increment_weight"]*delta
    result={"point":point,"increment":delta}
    if variant=="unconstrained":
        return total,result
    pt,rho,n2=physical(pred[:,0],pred[:,1],batch["pressure"],batch["lat"])
    with torch.no_grad():
        _,tr,tn=physical(truth[:,0],truth[:,1],batch["pressure"],batch["lat"])
    pair=valid[:,:-1]&valid[:,1:]
    rloss=weighted_mean(((rho-tr)/opt["sigma0_scale_kgm3"]).square(),valid)
    nloss=weighted_mean(F.smooth_l1_loss(n2/opt["N2_scale_s2"],tn/opt["N2_scale_s2"],reduction="none"),pair)
    stable=weighted_mean((torch.relu(-n2-c["repair"]["negative_tolerance_s2"])/opt["N2_scale_s2"]).square(),pair)
    layers=soft_layers(pt,rho,batch["depth"][0],valid,batch["density_threshold"],opt)
    target=batch["layers"];lm=torch.isfinite(target)
    layerloss=weighted_mean(F.smooth_l1_loss(layers/opt["layer_scale_m"],torch.nan_to_num(target)/opt["layer_scale_m"],reduction="none"),lm)
    total=total+opt["sigma0_weight"]*rloss+opt["N2_weight"]*nloss+opt["layers_weight"]*layerloss+opt["stability_weight"]*stable
    result.update(density=rloss,N2=nloss,layers=layerloss,stability=stable)
    return total,result
