"""Run version 0.2.0 on a dimensioned three-body JSON input with an explicit observation window."""
import argparse
import json
from pathlib import Path

import numpy as np
import rebound
import torch
from spock.deepregressor import generate_dataset

from deep_clock import DeepClock,LATE_EDGES,SCHEMA,SHORT_EDGES,context
from orbit_pilot import PAIRS,distances,ias_reference,state


def decode(config):
    star=float(config["star_mass_msun"])
    bodies=sorted(config["bodies"],key=lambda b:b["a_au"])
    if len(bodies)!=3 or len({p["id"] for p in bodies})!=3 or not np.isfinite(star) or star<=0:
        raise ValueError("use one positive stellar mass and three distinct bodies")
    axes=np.array([p["a_au"] for p in bodies],dtype=float)
    mass=np.array([p["mass_msun"]/star for p in bodies],dtype=float)
    elems=np.array([[p[k] for k in ("e","inc_rad","omega_rad","node_rad","M_rad")] for p in bodies])
    if not np.isfinite(np.r_[axes,mass,elems.ravel()]).all() or np.any(axes<=0) or np.any(mass<=0):
        raise ValueError("orbital elements, axes and masses must be finite and physical")
    sim=rebound.Simulation();sim.G=1.
    sim.add(m=1.)
    for q,a,(e,i,w,n,M) in zip(mass,axes/axes[0],elems):
        if not (0<=e<1 and 0<=i<=np.pi): raise ValueError("require a bound, elliptic birth orbit")
        sim.add(primary=sim.particles[0],m=q,a=a,e=e,inc=i,omega=w,Omega=n,M=M)
    sim.move_to_com()
    return sim,np.r_[1,mass],axes/axes[0],elems,[p["id"] for p in bodies]


def envelope(m,a,el,mode):
    inside=lambda v,lo,hi: bool(np.all((v>=lo)&(v<=hi)))
    ratios=a[1:]/a[:-1]
    orig=inside(m,1e-7,1e-4)
    if mode=="published":
        # Screening envelope, not a promise of pointwise accuracy at all resonances.
        return orig and inside(ratios,1.01,1.6) and inside(el[:,0],0,.2) and inside(el[:,1],0,.3)
    gr=inside(m[:2],10**-7.6,10**-5.4) and inside(m[2:],1e-4,.01)
    gg=inside(m[:1],1e-7,1e-4) and inside(m[1:],1e-4,.01)
    ast=inside(m[:1],1e-20,1e-8) and inside(m[1:],1e-7,1e-4)
    compact=inside(ratios,1.055,1.46)
    return ((compact and (orig or gr or gg or ast)) or
            (gr and inside(ratios[:1],1.055,1.46) and inside(ratios[1:],1.7,3.4))) and (
            inside(el[:,0],.001,.12) and inside(el[:,1],.001,.04))


def load_model(checkpoint):
    data=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if data["schema"]!=SCHEMA: raise ValueError("incompatible checkpoint")
    model=DeepClock()
    model.load_state_dict(data["model"],strict=True)
    return model.eval()


@torch.no_grad()
def forecast(model,config,mode):
    sim,mass,axes,elems,ids=decode(config)
    if not envelope(mass[1:],axes,elems,mode): return dict(status="outside_sampled_envelope",mode=mode)
    rows=state(sim);radii=axes*np.cbrt(mass[1:]/3)
    j,k=PAIRS.T
    if np.any(distances(rows)<=radii[j-1]+radii[k-1]): return dict(status="inside_hill_at_birth")
    period=2*np.pi/np.sqrt(1+mass[1])
    if mode=="published":
        x=generate_dataset(sim)
        if not isinstance(x,np.ndarray):
            # Upstream detects either an encounter or an escape inside its context.
            return dict(status="upstream_context_terminated",observed_periods=float(x))
        logs=model.published(torch.tensor(x.reshape(1,100,41),dtype=torch.float32))
        return dict(status="published_domain_experiment",conditioning_periods=10000,
                    edges=LATE_EDGES.tolist(),cumulative_probability=(-torch.expm1(logs[0])).tolist())
    candidates,t,_=ias_reference(mass,rows,radii,period,periods=1)
    if candidates:
        return dict(status="observed_hill_in_context",observed_periods=t/period,
                    pairs=[[ids[j-1],ids[k-1]] for j,k in candidates])
    x,aux=context(mass,rows,radii,period)
    logs,pairs=model.local(torch.from_numpy(x[None]),torch.from_numpy(aux[None]))
    return dict(status="expanded_domain_experiment",conditioning_periods=1,edges=SHORT_EDGES.tolist(),
                cumulative_probability=(-torch.expm1(logs[0])).tolist(),pair_given_entry=[
                    dict(ids=[ids[j-1],ids[k-1]],probability=p) for (j,k),p in
                    zip(PAIRS,pairs[0].softmax(0).tolist())])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path);p.add_argument("weights",type=Path)
    p.add_argument("--mode",choices=("local","published"),default="local")
    a=p.parse_args()
    print(json.dumps(forecast(load_model(a.weights),json.loads(a.config.read_text()),a.mode),indent=2,allow_nan=False))
