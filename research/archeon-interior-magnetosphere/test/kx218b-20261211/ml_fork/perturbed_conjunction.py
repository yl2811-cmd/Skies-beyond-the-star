"""First-order forced Kepler displacements for a short conjunction forecast; independent of future labels."""
import numpy as np
from numba_kernel import njit
import torch
from torch import nn
from kepler_flow import kepler
from orbit_pilot import new_sim

SCHEMA="kx218b-variational-conjunction-1"


@njit
def variation(orbit,mass,hill,dt):
    nt,n,_=orbit.shape;dr=np.zeros((n,3));dv=np.zeros((n,3));last=np.zeros((n,3))
    projected=orbit[:,:,:3].copy()
    for it in range(nt):
        if it:dr+=dv*dt+.5*last*dt**2
        r=orbit[it,:,:3];rad=np.sqrt((r*r).sum(axis=1))
        bary=np.zeros(3)
        for j in range(n):bary+=mass[j]*r[j]/rad[j]**3
        acc=np.empty((n,3))
        for j in range(n):
            # First variation of the central acceleration along the unperturbed orbit.
            raw=(1+mass[j])*(3*r[j]*np.dot(r[j],dr[j])/rad[j]**2-dr[j])/rad[j]**3
            raw+=mass[j]*r[j]/rad[j]**3-bary
            for k in range(n):
                if k==j:continue
                delta=r[k]-r[j]
                den=max(np.dot(delta,delta),(.7*(hill[j]+hill[k]))**2)
                raw+=mass[k]*delta/den**1.5
            acc[j]=raw;projected[it,j]+=dr[j]
        if it:dv+=.5*(last+acc)*dt
        last=acc
    return projected


def geometry(xyz,t,q,h,a,period):
    ii,jj=np.triu_indices(len(q),1);r=xyz[:,ii]-xyz[:,jj];delta=np.diff(r,axis=0)
    d2=(delta*delta).sum(-1);u=np.clip(-np.sum(r[:-1]*delta,axis=-1)/d2.clip(1e-30),0,1)
    scale=h[ii]+h[jj];val=np.linalg.norm(r[:-1]+u[:,:,None]*delta,axis=-1)/scale
    speed=np.sqrt(d2)/((t[1]-t[0])*period);out=[]
    for start,end in ((1,4),(4,16)):
        mask=(t[:-1]>=start)&(t[:-1]<end);d=val[mask];v=speed[mask];times=t[:-1][mask]
        minima=d.min(0);features=[]
        for pair in np.argsort(minima)[:3]:
            j,k=ii[pair],jj[pair];ind=np.argmin(d[:,pair]);velscale=np.sqrt((q[j]+q[k])/scale[pair])
            features.extend((np.log(max(minima[pair],1e-7)),np.log(max(v[ind,pair]/velscale,1e-7)),
                        (times[ind]-start)/(end-start),np.log10(q[j]+q[k]),np.log(a[k]/a[j])))
        features.extend(np.log1p([(minima<edge).sum() for edge in (1.,2.,4.)]))
        out.append(features)
    return np.array(out)


def features(row):
    sim=new_sim(row["mass"],row["cartesian"]);period=row["period"];sim.integrate(period)
    h=np.asarray(row["birth_hill"]);host=sim.particles[0];ps=list(sim.particles)[1:]
    q=np.array([p.m for p in ps]);a=np.array([p.orbit(primary=host).a for p in ps])
    ic=np.array([np.r_[p.xyz,p.vxyz]-np.r_[host.xyz,host.vxyz] for p in ps])
    t=1+np.arange(15*96+1)/96.;ref=kepler(ic[None,:,:],1+q,(t[:,None]-1)*period)
    pert=variation(ref,q,h,period/96)
    fixed=geometry(pert,t,q,h,a,period);uncorrected=geometry(ref[:,:,:3],t,q,h,a,period)
    return np.concatenate((fixed,uncorrected),axis=1).astype(np.float32)


class ProjectedClock(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer("mean",torch.zeros(36));self.register_buffer("scale",torch.ones(36))
        self.net=nn.Sequential(nn.Linear(36,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        self.offset=nn.Parameter(torch.zeros(2));self.variational=True
    def forward(self,x):
        logits=-5*x[:,:,0]+self.net((x-self.mean)/self.scale).squeeze(-1)+self.offset
        return 1-torch.cumprod(torch.sigmoid(-logits),dim=1)
