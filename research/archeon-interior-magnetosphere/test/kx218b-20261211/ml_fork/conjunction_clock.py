"""Project the osculating trajectories to their upcoming conjunctions before scoring early eight-body risk."""
import numpy as np
import torch
from torch import nn
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"qualification"))
from orbit_pilot import new_sim
from secular_orbits import cartesian


SCHEMA="kx218b-osculating-conjunction-risk-1"


def eligible(row):
    ratio=row["outer_giant_ratio"] if "outer_giant_ratio" in row else row.get("mars_jupiter_axis_ratio",0.)
    return row["named"]==8 and row["nrock"]==4 and row["nfield"]==0 and 2.75<=ratio<=4.15


def encounter_inputs(row):
    """Integrate only the observed first orbit. All future positions here are uncoupled Kepler projections."""
    sim=new_sim(row["mass"],row["cartesian"]);sim.integrate(row["period"])
    ps=list(sim.particles)[1:];orbs=[p.orbit(primary=sim.particles[0]) for p in ps]
    q=np.array([p.m for p in ps]);h=np.array(row["birth_hill"])
    a,e,inc,node,wp,lon=np.array([[getattr(o,k) for o in orbs] for k in ("a","e","inc","Omega","pomega","l")])
    nt=15*48+1;t=1+np.arange(nt)/48.
    mm=row["period"]*np.sqrt((1+q)/a**3)
    values=np.broadcast_to(np.stack((a,e*np.cos(wp),e*np.sin(wp),np.sin(inc/2)*np.cos(node),
                  np.sin(inc/2)*np.sin(node),lon),axis=1),(nt,len(a),6)).copy()
    values[:,:,5]+=(t-1.)[:,None]*mm
    xyz=cartesian(values);i,j=np.triu_indices(len(a),1);Hill=h[i]+h[j]
    rel=xyz[:,i]-xyz[:,j]
    delta=np.diff(rel,axis=0);l2=np.sum(delta**2,axis=-1)
    u=np.clip(-np.sum(rel[:-1]*delta,axis=-1)/np.maximum(l2,1e-30),0.,1.)
    dist=np.linalg.norm(rel[:-1]+u[:,:,None]*delta,axis=-1)/Hill
    speed=np.sqrt(l2)/(t[1]-t[0])/row["period"]
    out=[]
    for low,high in ((1,4),(4,16)):
        allowed=(t[:-1]>=low)&(t[:-1]<high)
        d=dist[allowed];sp=speed[allowed];time=t[:-1][allowed]
        minima=d.min(0);order=np.argsort(minima)
        summary=[]
        for pair in order[:3]:
            k=np.argmin(d[:,pair]);j1,k1=i[pair],j[pair]
            rate=sp[k,pair]/np.sqrt((q[j1]+q[k1])/Hill[pair])
            summary.extend((np.log(max(minima[pair],1e-6)),np.log(max(rate,1e-6)),
                    (time[k]-low)/(high-low),np.log10(q[j1]+q[k1]),np.log(a[k1]/a[j1])))
        summary.extend([np.log1p((minima<z).sum()) for z in (1.,2.,4.)])
        out.append(summary)
    return np.asarray(out,np.float32)


class ConjunctionClock(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(18));self.register_buffer("scale",torch.ones(18))
        self.net=nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,20),nn.SiLU(),nn.Linear(20,1))
        self.offset=nn.Parameter(torch.zeros(2))

    def forward(self,x):
        # Two conditional hazards ensure that the cumulative 16P risk contains the 4P risk.
        raw=-4*x[:,:,0]+self.net((x-self.mean)/self.scale).squeeze(-1)+self.offset
        return 1-torch.cumprod(torch.sigmoid(-raw),dim=1)


def load_model(weight):
    ck=torch.load(weight,map_location="cpu",weights_only=True)
    if ck["schema"]==SCHEMA:net=ConjunctionClock()
    elif ck["schema"]=="kx218b-variational-conjunction-1":
        from perturbed_conjunction import ProjectedClock
        net=ProjectedClock()
    else:raise ValueError("incompatible conjunction clock")
    net.load_state_dict(ck["model"]);return net.eval()


@torch.no_grad()
def refine(net,row,pred,composition="cap_at_64P"):
    if not eligible(row) or pred.get("status")!="whole_system_research_prediction":return pred
    method=encounter_inputs
    if getattr(net,"variational",False):
        from perturbed_conjunction import features
        method=features
    early=net(torch.tensor(method(row)[None,:]))[0].numpy()
    prob=np.array(pred["cumulative_first_event_probability"])
    if composition=="cap_at_64P":
        prob[:2]=np.minimum(early,prob[2])
    elif composition=="conditional_survival_after_16P":
        conditioning_survival=1.-prob[1]
        if conditioning_survival<=1e-12:
            return dict(pred,early_method="original clock; post-16P conditional survival numerically unresolved")
        conditional=(1-prob[2:])/conditioning_survival
        prob[2:]=1-(1-early[1])*np.clip(conditional,0.,1.)
        prob[:2]=early
    else:raise ValueError("unknown clock composition")
    return dict(pred,cumulative_first_event_probability=prob.tolist(),
                early_method=("learned perturbed-Kepler conjunction, 1–16 inner periods" if getattr(net,"variational",False)
                              else "learned osculating-conjunction geometry, 1–16 inner periods"),composition=composition)
