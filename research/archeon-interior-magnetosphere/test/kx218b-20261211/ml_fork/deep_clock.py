"""Transfer of SPOCK's instability encoder with two explicitly conditioned clocks."""
from pathlib import Path
import sys

import numpy as np
import rebound
import torch
from spock import DeepRegressor
from spock.spock_reg_model import soft_clamp
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"qualification"))
from orbit_pilot import PAIRS,new_sim


SHORT_EDGES=np.asarray([4,16,64,256,1024,4096,16384],dtype=int)
LATE_EDGES=np.asarray([1e5,1e6,1e7,1e8,1e9])
SCHEMA="kx218b-deep-clock-v0.2.0"
MASKED=[1,2,3,4,5,6,7,38,39,40]  # These channels are disabled in the released ensemble.


def context(mass,cart,radii,period):
    """Physical snapshots through exactly 1P; no access to any future label."""
    mass=np.asarray(mass,dtype=float)
    sim=new_sim(mass,cart)
    sim.rotate(rebound.Rotation.to_new_axes(newz=sim.angular_momentum()))
    xs=np.zeros((32,41),dtype=np.float32)
    xs[:,35:38]=mass[1:]/mass[0]
    initial_a=sim.particles[1].a
    for i,t in enumerate(np.linspace(0,period,len(xs))):
        sim.integrate(t)
        xs[i,0]=sim.t/period
        for j,orb in enumerate(sim.orbits()):
            if not 0<=orb.e<1 or orb.a<=0:
                raise ValueError("unbound orbit during the context")
            base=8+9*j
            xs[i,base:base+3]=[orb.a/initial_a,orb.e,orb.inc]
            for k,angle in enumerate((orb.Omega,orb.pomega,orb.theta)):
                xs[i,base+3+2*k:base+5+2*k]=[np.cos(angle),np.sin(angle)]
    aux=list(np.log10(mass[1:]/mass[0]))
    ps=sim.particles
    orbits=[p.orbit(primary=ps[0]) for p in ps[1:]]
    for j,k in PAIRS:
        r=np.asarray(ps[j].xyz)-ps[k].xyz
        v=np.asarray(ps[j].vxyz)-ps[k].vxyz
        left,right=orbits[j-1],orbits[k-1]
        hill=radii[j-1]+radii[k-1]
        aux.extend((np.arcsinh((right.a*(1-right.e)-left.a*(1+left.e))/hill),
                    np.log(np.linalg.norm(r)/hill),r@v/(np.linalg.norm(r)*np.linalg.norm(v))))
    return xs,np.asarray(aux,dtype=np.float32)


class DeepClock(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()
        published=DeepRegressor()
        member=published.swag_ensemble[0]
        member.load(member.w_avg)
        self.encoder=member.feature_nn
        self.regressor=member.regress_nn
        if not pretrained:
            for layer in (*self.encoder,*self.regressor):
                if isinstance(layer,nn.Linear):
                    layer.reset_parameters()
        self.register_buffer("mean",torch.tensor(published.mean_,dtype=torch.float32))
        self.register_buffer("scale",torch.tensor(published.scale_,dtype=torch.float32))
        active=torch.ones(41)
        active[MASKED]=0
        self.register_buffer("active",active)
        self.register_buffer("aux_mean",torch.zeros(12))
        self.register_buffer("aux_scale",torch.ones(12))
        self.early=nn.Sequential(nn.Linear(40+12,48),nn.SiLU(),nn.Linear(48,len(SHORT_EDGES)))
        self.pairs=nn.Linear(40+12,3)

    def summary(self,x):
        z=self.encoder(((x-self.mean)/self.scale)*self.active)
        # Deterministic posterior-mean features. The released ensemble samples these moments at inference.
        return torch.cat([z.mean(1),torch.sqrt(z.var(1)+1e-5)],dim=1)

    def local(self,x,aux):
        z=torch.cat((self.summary(x),(aux-self.aux_mean)/self.aux_scale),dim=1)
        return F.logsigmoid(-self.early(z)).cumsum(1),self.pairs(z)

    def published(self,x):
        raw=self.regressor(self.summary(x))
        mu=soft_clamp(raw[:,0:1],4.,12.)
        width=soft_clamp(raw[:,1:2],.5,6.)
        edges=torch.arange(4,10,device=x.device,dtype=x.dtype)
        survival=.5*torch.special.erfc((edges-mu)/(width*2**.5))
        logs=survival.clamp_min(1e-30).log()
        return logs[:,1:]-logs[:,:1]


def bounds(known):
    """Indices into [S(context), S(edge1), ...], retaining interval censoring."""
    y=np.asarray(known)
    last_zero=np.max(np.where(y==0,np.arange(1,len(y)+1),0))
    first_one=np.min(np.where(y==1,np.arange(1,len(y)+1),len(y)+1))
    if first_one<=last_zero:
        raise ValueError("nonmonotone cumulative event labels")
    return [last_zero,first_one if first_one<=len(y) else -1]


def interval_nll(log_survival,limits):
    # A censored observation contributes S(last known survival). A known event
    # contributes S(left)-S(right), including when one or more boundaries are unresolved.
    s=F.pad(log_survival,(1,0))
    left=s.gather(1,limits[:,0:1]).flatten()
    right=s.gather(1,limits[:,1:].clamp_min(0)).flatten()
    log_mass=left+torch.log((-torch.expm1((right-left).clamp_max(-1e-7))).clamp_min(1e-30))
    return -torch.where(limits[:,1]<0,left,log_mass)
