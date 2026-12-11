"""Dimensioned input for the gas-free full-system clock with explicitly resolved disk members."""
import math
from pathlib import Path
import sys

import numpy as np
import rebound
import torch

from deep_clock import DeepClock
from system_clock import EDGES,SCHEMA,SystemClock,pack
from system_inputs import system_inputs

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"qualification"))
from orbit_pilot import state
from system_reference import track


def decode_system(cfg,named_q_bounds=None):
    star=cfg["star"];unit=float(star["mass_msun"])
    bodies=sorted(cfg["bodies"],key=lambda b:b["a_au"]);members=cfg.get("disk_members",[])
    ids=[r["id"] for r in bodies+members]
    if len(ids)!=len(set(ids)) or not all(isinstance(v,str) and v for v in ids):
        raise ValueError("each body and individually resolved disk member needs a unique ID")
    if not (np.isfinite(unit) and unit>0 and np.isfinite(star["radius_au"]) and star["radius_au"]>0):
        raise ValueError("invalid stellar mass or radius")
    if not 4<=len(bodies)<=34 or len(members) not in (0,8,16):
        return None,"body_count_or_disk_resolution_outside_training"
    rock=[b["kind"]=="rock" for b in bodies];nrock=sum(rock)
    if (not 3<=nrock<=32 or rock!=[True]*nrock+[False]*(len(bodies)-nrock) or
            any(b["kind"]!="gas_giant" for b in bodies[nrock:]) or len(bodies)-nrock not in (0,2,3,4)):
        return None,"orbital_mass_order_outside_training"
    if cfg.get("forces","newtonian")!="newtonian":
        return None,"forces_outside_training"
    if cfg.get("disk_representation","individual")!="individual":
        return None,"requires_resolved_disk_realization"
    scale=float(bodies[0]["a_au"])
    sim=rebound.Simulation();sim.G=1
    if not math.isfinite(scale) or scale<=0:raise ValueError("invalid orbital distance")
    sim.add(m=1.,r=star["radius_au"]/scale)
    axes=[]
    for index,b in enumerate(bodies+members):
        a,e,inc,w,node,M,q,r=[float(b[k]) for k in ("a_au","e","inc_rad","omega_rad","node_rad","M_rad","mass_msun","radius_au")]
        if not np.isfinite([a,e,inc,w,node,M,q,r]).all() or min(a,q,r)<=0 or not 0<=e<1 or not 0<=inc<=np.pi:
            raise ValueError("invalid mass, radius or bound orbit")
        if index>=len(bodies) and b.get("multiplicity",1)!=1:return None,"requires_individual_member_mass"
        if index<len(bodies):
            ranges=named_q_bounds or [(10**-7.7,10**-4.8),(10**-4.4,10**-2.3)]
            low,high=ranges[0 if index<nrock else 1]
            if not low<=q/unit<=high:return None,"named_mass_outside_training"
        axes.append(a/scale)
        sim.add(primary=sim.particles[0],m=q/unit,a=a/scale,e=e,inc=inc,omega=w,Omega=node,M=M,r=r/scale)
    sim.move_to_com();named=len(bodies);mass=np.array([p.m for p in sim.particles])
    rh=np.asarray(axes[:named])*np.cbrt(mass[1:named+1]/3)
    return dict(named=named,nrock=nrock,nfield=len(members),cartesian=state(sim),mass=mass,
                birth_hill=rh,radii=[p.r for p in sim.particles],period=2*np.pi/np.sqrt(1+mass[1]),
                ids=ids,inner_au=scale,star_msun=unit,
                outer_giant_ratio=axes[nrock]/axes[nrock-1] if nrock<named else None),None


def to_request(row):
    """Round-trip the reference barycentric state through its dimensioned orbit representation."""
    from orbit_pilot import new_sim
    sim=new_sim(row["mass"],row["cartesian"]);unit=row["stellar_mass_msun"];scale=row["inner_axis_au"]
    objects=[]
    for j,p in enumerate(list(sim.particles)[1:],1):
        o=p.orbit(primary=sim.particles[0])
        objects.append(dict(id=f"body-{j}",kind="rock" if j<=row["nrock"] or j>row["named"] else "gas_giant",
            a_au=o.a*scale,e=o.e,inc_rad=o.inc,omega_rad=o.omega,node_rad=o.Omega,M_rad=o.M,
            mass_msun=p.m*unit,radius_au=row["radii"][j]*scale))
    return dict(star=dict(mass_msun=unit,radius_au=row["radii"][0]*scale),bodies=objects[:row["named"]],
                disk_members=objects[row["named"]:],forces="newtonian")


def load_system_model(path):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["schema"]!=SCHEMA:raise ValueError("incompatible system weights")
    model=SystemClock(DeepClock());model.load_state_dict(ck["model"]);model.eval()
    return model,ck


@torch.no_grad()
def forecast_loaded(model,ck,cfg):
    row,reason=decode_system(cfg,ck.get("named_q_bounds"))
    if reason:return dict(status="outside_whole_system_support",reason=reason)
    ratio=row["outer_giant_ratio"]
    lo,hi=ck.get("rock_to_giant_ratio_bounds",[1.35,2.7])
    if ratio is not None and not lo<=ratio<=hi:
        return dict(status="outside_whole_system_support",reason="outer_giant_gap",ratio=ratio,trained_bounds=[lo,hi])
    feedback=cfg.get("disk_feedback",True)
    if type(feedback) is not bool:raise ValueError("disk_feedback must be boolean")
    named=row["named"];cart=row["cartesian"][:,:3]
    j,k=np.triu_indices(len(cart),1)
    rad=np.asarray(row["radii"]);hits=np.linalg.norm(cart[j]-cart[k],axis=1)<=rad[j]+rad[k]
    jn,kn=np.triu_indices(named,1);rh=row["birth_hill"]
    inside=np.linalg.norm(cart[jn+1]-cart[kn+1],axis=1)<=rh[jn]+rh[kn]
    if hits.any() or inside.any():return dict(status="event_at_birth")
    traces=[track(row,m,feedback,1.) for m in ("ias15","bs")]
    if any(v["cause"] is not None or v["conservation_max"]>2e-8 for v in traces):
        return dict(status="observed_or_unresolved_during_context",traces=traces)
    x,l,p,s=system_inputs(row,feedback)
    tol=1e-6+1e-5*np.maximum(abs(ck["domain_min"].numpy()),abs(ck["domain_max"].numpy()))
    outside=(s<ck["domain_min"].numpy()-tol)|(s>ck["domain_max"].numpy()+tol)
    if outside.any():return dict(status="outside_whole_system_support",reason="system_feature_range",
                                 outside_columns=np.flatnonzero(outside).tolist())
    z=model.prepare_series(torch.tensor(x)).numpy()
    logs,logits=model(*pack([dict(series=z,local=l,pairs=p,system=s)],"cpu"))
    probs=logits[0].softmax(0).numpy()
    return dict(status="whole_system_research_prediction",conditioning_inner_periods=1,edges=EDGES,
        cumulative_first_event_probability=(-torch.expm1(logs[0])).tolist(),modeled_forces="newtonian",
        event_definition="first named-pair Hill entry or earlier physical surface contact of any object",
        pair_given_named_hill=[dict(ids=[row["ids"][j],row["ids"][k]],probability=float(v))
                               for j,k,v in zip(jn,kn,probs)],
        disk_representation="individually resolved finite bodies",disk_feedback=feedback,
        time_unit_years=(row["inner_au"]**3/(row["star_msun"]*(1+row["mass"][1])))**.5)


def forecast(path,cfg):
    model,ck=load_system_model(path)
    return forecast_loaded(model,ck,cfg)
