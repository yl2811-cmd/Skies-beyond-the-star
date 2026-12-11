"""Score a JSON three-body initial condition using the pilot's single observed orbit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rebound
import torch
from hill_transfer import EDGES,HillModel,SCHEMA,features
from orbit_pilot import PAIRS,distances,ias_reference,state


def predict(config, weights):
    star = config["star_mass_msun"]
    bodies = sorted(config["bodies"], key=lambda b:b["a_au"])
    if len(bodies)!=3 or len({b["id"] for b in bodies})!=3 or not np.isfinite(star) or star<=0:
        raise ValueError("supply one positive stellar mass and three unique body IDs")
    axes = np.asarray([b["a_au"] for b in bodies],dtype=float)
    q = np.asarray([b["mass_msun"]/star for b in bodies])
    ratios = axes[1:]/axes[:-1]
    elements = np.asarray([[b[k] for k in ("e","inc_rad","omega_rad","node_rad","M_rad")] for b in bodies])
    if not np.isfinite(np.r_[axes,q,elements.ravel()]).all() or not (axes>0).all():
        raise ValueError("positive finite axes and finite orbital elements are required")
    within = lambda arr,lo,hi: np.all((arr>=lo)&(arr<=hi))
    # Grid envelopes refer to populations in the label generator, including the
    # radial order of masses. Passing this check only admits research inference.
    mass_family = (within(q,1e-7,1e-4) or
        (within(q[:2],10**-7.6,10**-5.4) and within(q[2:],1e-4,.01)) or
        (within(q[:1],1e-7,1e-4) and within(q[1:],1e-4,.01)) or
        (within(q[:1],1e-20,1e-8) and within(q[1:],1e-7,1e-4)))
    if not (mass_family and within(ratios,1.055,1.46) and within(elements[:,0],.001,.12)
            and within(elements[:,1],.001,.04)):
        return dict(status="outside_pilot_domain",scope=SCHEMA)
    sim = rebound.Simulation()
    sim.G = 1
    sim.add(m=1)
    for m,a,(e,i,w,node,M) in zip(q,axes/axes[0],elements):
        sim.add(primary=sim.particles[0],m=m,a=a,e=e,inc=i,omega=w,Omega=node,M=M)
    sim.move_to_com()
    cart = state(sim)
    mass = np.r_[1,q]
    radii = (axes/axes[0])*np.cbrt(q/3)
    period = 2*np.pi/np.sqrt(1+q[0])
    j,k = PAIRS.T
    if np.any(distances(cart) <= radii[j-1]+radii[k-1]):
        return dict(status="inside_hill_at_birth",scope=SCHEMA)
    pairs,_,_ = ias_reference(mass,cart,radii,period,periods=1)
    if pairs:
        return dict(status="hill_entry_in_context",pairs=[[bodies[j-1]["id"],bodies[k-1]["id"]]
                                                          for j,k in pairs],scope=SCHEMA)
    checkpoint = torch.load(weights,map_location="cpu",weights_only=True)
    if checkpoint["schema"]!=SCHEMA:
        raise ValueError("incompatible model")
    model = HillModel()
    model.load_state_dict(checkpoint["model"],strict=True)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(features(mass,cart,radii,period)[None,:])
        times,logits = model(x)
        cumulative = 1-torch.cumprod(torch.sigmoid(-times),dim=1)
        probs = torch.softmax(logits,dim=1)[0]
    return dict(status="pilot_prediction",scope=SCHEMA,model_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                observed_through_inner_period=1,through_inner_periods=EDGES,
                cumulative_hill_probability=cumulative[0].tolist(),
                pair_given_entry=[dict(ids=[bodies[j-1]["id"],bodies[k-1]["id"]],probability=float(v))
                                  for (j,k),v in zip(PAIRS,probs)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("weights",type=Path)
    args=p.parse_args()
    print(json.dumps(predict(json.loads(args.config.read_text()),args.weights),indent=2,allow_nan=False))
