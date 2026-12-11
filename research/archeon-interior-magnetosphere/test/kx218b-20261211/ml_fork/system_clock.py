"""A single whole-system event distribution using the transferred SPOCK encoder and every named pair."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from deep_clock import DeepClock


EDGES = [4,16,64,256,1024]
SCHEMA = "kx218b-whole-system-first-event-v0.5"


class SystemClock(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.encoder = parent.encoder
        for key in ("mean","scale","active"):
            self.register_buffer(key,getattr(parent,key).clone())
        for key,width in (("trio",8),("pair",13),("system",13)):
            self.register_buffer(key+"_mean",torch.zeros(width))
            self.register_buffer(key+"_scale",torch.ones(width))
        self.trios = nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.pairs = nn.Sequential(nn.Linear(13,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.system = nn.Sequential(nn.Linear(4*24+13,64),nn.SiLU(),nn.Linear(64,40),nn.SiLU())
        self.hazard = nn.Linear(40,len(EDGES))
        self.pair_relative = nn.Linear(24,1)
        self.pair_context = nn.Linear(40,24)

    def normalize(self,x,key):
        return (x-getattr(self,key+"_mean"))/getattr(self,key+"_scale")

    def prepare_series(self,x):
        return self.encoder[:4](((x-self.mean)/self.scale)*self.active)

    @staticmethod
    def pool(z,mask):
        mask=mask.unsqueeze(-1)
        avg=z.masked_fill(~mask,0).sum(1)/mask.sum(1).clamp_min(1)
        upper=z.masked_fill(~mask,-1e6).amax(1)
        return torch.cat((avg,upper),dim=-1)

    def forward(self,series,trio,tm,pair,pm,field):
        latent=self.encoder[4](series)
        summary=torch.cat((latent.mean(2),torch.sqrt(latent.var(2)+1e-5)),dim=-1)
        z=self.trios(torch.cat((summary,self.normalize(trio,"trio")),dim=-1))
        p=self.pairs(self.normalize(pair,"pair"))
        h=self.system(torch.cat((self.pool(z,tm),self.pool(p,pm),self.normalize(field,"system")),dim=-1))
        logits=self.pair_relative(p).squeeze(-1)+(p*self.pair_context(h)[:,None]).sum(-1)/(24**.5)
        return F.logsigmoid(-self.hazard(h)).cumsum(1),logits.masked_fill(~pm,-1e6)


def from_parent(path):
    parent=DeepClock()
    parent.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    return SystemClock(parent)


def pack(rows,device):
    batch=len(rows)
    nt=max(len(r["local"]) for r in rows);npair=max(len(r["pairs"]) for r in rows)
    ntimes=rows[0]["series"].shape[1]
    series=np.zeros((batch,nt,ntimes,40),np.float32)
    local=np.zeros((batch,nt,8),np.float32);tm=np.zeros((batch,nt),bool)
    pairs=np.zeros((batch,npair,13),np.float32);pm=np.zeros((batch,npair),bool)
    for i,r in enumerate(rows):
        a,b=len(r["local"]),len(r["pairs"])
        series[i,:a]=r["series"];local[i,:a]=r["local"];tm[i,:a]=True
        pairs[i,:b]=r["pairs"];pm[i,:b]=True
    return [torch.as_tensor(v,device=device) for v in (series,local,tm,pairs,pm,np.stack([r["system"] for r in rows]))]
