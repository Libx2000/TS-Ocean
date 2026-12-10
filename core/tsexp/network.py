"""Same bounded SA/CT residual architecture for both loss ablations."""
import torch
from torch import nn
from torch.nn import functional as F

FEATURES=16


class Residual(nn.Module):
    def __init__(self,width):
        super().__init__();g=min(8,width)
        while width%g:g-=1
        self.net=nn.Sequential(nn.Conv1d(width,width,3,padding=1),nn.GroupNorm(g,width),nn.SiLU(),
                               nn.Conv1d(width,width,3,padding=1),nn.GroupNorm(g,width))
    def forward(self,x):
        return F.silu(x+self.net(x))


class Corrector(nn.Module):
    def __init__(self,settings):
        super().__init__();w=settings["width"]
        self.net=nn.Sequential(nn.Conv1d(FEATURES,w,3,padding=1),nn.SiLU(),*[Residual(w) for _ in range(settings["blocks"])])
        self.head=nn.Conv1d(w,2,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.register_buffer("limits",torch.tensor([settings["max_sa_increment_gkg"],settings["max_ct_increment_C"]])[None,:,None])
    def forward(self,x,raw,mask):
        delta=torch.tanh(self.head(self.net(x)))*self.limits
        changed=raw+delta
        changed=torch.stack([changed[:,0].clamp(0,45),changed[:,1].clamp(-4,42)],dim=1)
        return torch.where(mask[:,None,:],changed,raw)
