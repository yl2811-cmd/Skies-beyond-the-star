"""Sample stellar-perturbed closest approach conditional on an incoming Hill-boundary orbit."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA="kx218b-relative-flyby-v0.4.0"


def geometry_inputs(r,v,mu,hill,surface,mass_ratio,giant_rock):
    r=np.asarray(r,dtype=float);v=np.asarray(v,dtype=float)
    if r.shape!=(3,) or v.shape!=(3,) or not np.isfinite(np.r_[r,v,mu,hill,surface,mass_ratio]).all():
        raise ValueError("invalid relative orbit")
    dist=np.linalg.norm(r)
    if not (0<surface<hill and 0<mass_ratio<=1 and mu>0 and dist>0):
        raise ValueError("invalid scales for a Hill passage")
    speed=math.sqrt(mu/hill)
    h=np.cross(r,v)
    radial=(r@v)/dist
    tangential=np.linalg.norm(h)/dist
    energy=(v@v)/2-mu/dist
    conic=(h@h)/(mu*(1+math.sqrt(max(0.,1+2*energy*(h@h)/mu**2))))
    return np.array([np.log(max(conic/hill,1e-15)),np.log(surface/hill),np.log(mass_ratio),
                     np.arcsinh(radial/speed),np.arcsinh(tangential/speed),float(giant_rock)],dtype=np.float32)


class FlybyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(6));self.register_buffer("scale",torch.ones(6))
        self.net=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        raw=self.net((x-self.mean)/self.scale)
        loc=x[:,0]+raw[:,0]
        width=.03+F.softplus(raw[:,1])
        return loc,width


def logcdf(z):
    # erfc is stable on the lower side to ~-13 sigma in float32. Use the
    # asymptotic Gaussian expansion on the tail to retain finite gradients.
    t=(-z).clamp_min(8)
    tail=-.5*t.square()-t.log()-.5*math.log(2*math.pi)+torch.log1p(-1/t.square()+3/t.pow(4))
    regular=torch.log((.5*torch.special.erfc(-z.clamp_min(-8.)/math.sqrt(2))).clamp_min(1e-30))
    return torch.where(z<-8,tail,regular)


def likelihood(model,x,log_distance,is_contact):
    mu,sigma=model(x)
    z=(log_distance-mu)/sigma
    normalizer=logcdf(-mu/sigma)
    # The post-contact formal point-mass periapse is unobservable. Its entire
    # left tail contributes one censored probability.
    ll=torch.where(is_contact,logcdf(z),-.5*z.square()-sigma.log()-.5*math.log(2*math.pi))
    return (normalizer-ll).mean()


def probabilities(model,x,log_cut):
    mu,sig=model(x)
    return torch.exp((logcdf((log_cut-mu)/sig)-logcdf(-mu/sig)).clamp_max(0))
