import gsw
import numpy as np
import torch
import pytest

from tsexp.physics_torch import physical,soft_layers,losses
from tsexp.network import Corrector
from tsexp.numerical import trace_repair,match_path
from tsexp.pairs import features


def profile():
    z=np.array([.5,3,6,10,20,40,80,160.]);lat=np.array([0.,1.])
    sa=np.broadcast_to(34.7+.003*z,(2,len(z))).copy()
    ct=np.broadcast_to(28-.035*z,(2,len(z))).copy()
    p=gsw.p_from_z(-z,lat[:,None])
    return z,lat,sa,ct,p


def test_gsw_forward_exact_and_gradient():
    z,y,a,b,p=profile();aa=torch.tensor(a,requires_grad=True);bb=torch.tensor(b,requires_grad=True)
    pressure=torch.tensor(p);latitude=torch.tensor(y)
    pt,r,n=physical(aa,bb,pressure,latitude)
    np.testing.assert_allclose(pt.detach(),gsw.pt_from_CT(a,b),atol=1e-12)
    np.testing.assert_allclose(r.detach(),gsw.sigma0(a,b),atol=1e-12)
    np.testing.assert_allclose(n.detach(),gsw.Nsquared(a,b,p,y[:,None],axis=-1)[0],atol=1e-15)
    assert torch.autograd.gradcheck(lambda a,b:physical(a,b,pressure,latitude),(aa,bb),eps=1e-5,atol=1e-6,rtol=2e-3)


def test_density_analytic_backward_matches_finite_difference():
    _,y,a,b,p=profile();aa=torch.tensor(a,requires_grad=True);bb=torch.tensor(b,requires_grad=True)
    physical(aa,bb,torch.tensor(p),torch.tensor(y))[1].sum().backward()
    h=1e-3
    np.testing.assert_allclose(aa.grad,(gsw.sigma0(a+h,b)-gsw.sigma0(a-h,b))/(2*h),rtol=1e-5)
    np.testing.assert_allclose(bb.grad,(gsw.sigma0(a,b+h)-gsw.sigma0(a,b-h))/(2*h),rtol=1e-5)


def test_soft_layers_are_finite_with_missing_reference_threshold(cfg):
    z,y,a,b,p=profile();aa=torch.tensor(a,dtype=torch.float32,requires_grad=True);bb=torch.tensor(b,dtype=torch.float32,requires_grad=True)
    pt,r,_=physical(aa,bb,torch.tensor(p,dtype=torch.float32),torch.tensor(y,dtype=torch.float32))
    layers=soft_layers(pt,r,torch.tensor(z,dtype=torch.float32),torch.ones_like(aa,dtype=torch.bool),torch.tensor([.03,float('nan')]),cfg['loss'])
    assert torch.isfinite(layers).all();layers.sum().backward();assert torch.isfinite(aa.grad).all()


def test_both_loss_variants_backpropagate(cfg):
    z,y,a,b,p=profile();raw=torch.tensor(np.stack([a,b],axis=1),dtype=torch.float32)
    batch={'raw':raw,'truth':raw+torch.tensor([.02,.1])[None,:,None],
        'mask':torch.ones(2,len(z),dtype=torch.bool),'pressure':torch.tensor(p,dtype=torch.float32),
        'lat':torch.tensor(y,dtype=torch.float32),'depth':torch.tensor(z,dtype=torch.float32)[None].expand(2,-1),
        'density_threshold':torch.full((2,),.03),'layers':torch.tensor([[20.,30.,10.],[20.,30.,10.]])}
    for variant in ('physical','unconstrained'):
        pred=raw.clone().requires_grad_();loss,_=losses(pred,batch,cfg,variant)
        assert torch.isfinite(loss);loss.backward();assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum()>0


def test_features_are_input_only_and_keep_mask():
    z=np.array([.5,3,6,10,20,40,80,160.]);y=np.array([-1.,0.,1.]);x=np.array([160.,161.,162.])
    t=np.broadcast_to(28-.03*z,(3,3,len(z))).copy();s=np.broadcast_to(34+.003*z,t.shape).copy()
    t[0,0]=np.nan;s[0,0]=np.nan
    f,raw,p,mask=features((t,s),(t-.1,s),z,y,x,5)
    assert f.shape==(3,3,16,len(z));assert not mask[0,0].any();assert np.isfinite(f).all()
    assert 'truth' not in __import__('inspect').signature(features).parameters


def test_network_same_identity_at_zero_head_and_bounds(cfg):
    settings={**cfg['corrector'],'width':8,'blocks':1};model=Corrector(settings)
    raw=torch.zeros(2,2,8);raw[:,0]=35;raw[:,1]=25;mask=torch.ones(2,8,dtype=torch.bool)
    x=torch.randn(2,16,8);out=model(x,raw,mask)
    torch.testing.assert_close(out,raw)
    with torch.no_grad():model.head.bias.fill_(100)
    out=model(x,raw,mask)
    assert (out[:,0]-raw[:,0]).max()<=settings['max_sa_increment_gkg']+1e-6
    assert (out[:,1]-raw[:,1]).max()<=settings['max_ct_increment_C']+1e-6


def test_trace_budgets_conserve_and_keep_original_bounds(cfg):
    from structure.controls import layer_weights
    z,y,a,b,p=profile();a[:,1]-=.2;b[:,1]+=.4;w=layer_weights(z)
    snaps,trace=trace_repair(a,b,p,y,w,cfg['repair'],[2,8])
    assert set(snaps)=={2,8};assert trace[0]['iteration']==0
    for sa,ct in snaps.values():
        np.testing.assert_allclose(np.sum(sa*w,axis=-1),np.sum(a*w,axis=-1),atol=1e-10)
        np.testing.assert_allclose(np.sum(ct*w,axis=-1),np.sum(b*w,axis=-1),atol=1e-10)
        assert np.max(abs(sa-a))<=cfg['repair']['max_sa_change_gkg']+1e-10
        assert np.max(abs(ct-b))<=cfg['repair']['max_ct_change_c']+1e-10


def test_equal_cost_paths_do_not_amplify_unattainable_targets(cfg):
    from structure.controls import layer_weights,column_norm
    z,_,a,b,_=profile();w=layer_weights(z);target=np.array([.05,1000.])
    aa,bb,meta=match_path(a,b,a+.001,b+.01,target,w,cfg['repair'])
    actual=column_norm(aa,bb,a,b,w,cfg['repair'])
    assert meta['unattainable_columns']==1
    assert actual[0]==pytest.approx(.05,rel=1e-5)
    np.testing.assert_allclose(aa[1],a[1]+.001)
