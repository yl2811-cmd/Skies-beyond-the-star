"""Evaluate a physical rock-rock contact and hand its funded masses to the field/body ledger."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from sph_outcomes import CHANNELS,DOI,SCHEMA,MaterialNet,inputs,settle_fractions

M_EARTH_KG=5.9722e24
G=6.67430e-11


def contact_features(event):
    bodies=sorted(event["bodies"],key=lambda b:b["mass_earth"],reverse=True)
    if len(bodies)!=2 or bodies[0]["id"]==bodies[1]["id"]: raise ValueError("contact needs a distinct pair")
    for b in bodies:
        if b.get("material")!="differentiated_iron_silicate" or b.get("spin_rad_s")!=0:
            return dict(status="material_outside_sph_table")
        if not 0<=b["core_fraction"]<=1 or min(b["radius_km"],b["mass_earth"])<=0:
            raise ValueError("invalid physical body")
    if event.get("geometry_source") not in ("integrated_relative_state","sampled_relative_orbit"):
        raise ValueError("record the source of the relative state")
    r=np.asarray(event["relative_position_km"],dtype=float)*1000
    v=np.asarray(event["relative_velocity_km_s"],dtype=float)*1000
    if r.shape!=(3,) or v.shape!=(3,) or not np.isfinite(np.r_[r,v]).all() or np.linalg.norm(r)==0:
        raise ValueError("invalid relative state")
    if r@v>=0: return dict(status="outgoing_or_tangent")
    total=sum(b["mass_earth"] for b in bodies)
    mu=G*total*M_EARTH_KG
    surface=sum(b["radius_km"] for b in bodies)*1000
    separation=float(np.linalg.norm(r))
    if separation<surface*(1-1e-5):
        return dict(status="requires_incoming_precontact_state")
    if separation>surface*1.001 and "isolated_two_body"!=event.get("transport_assumption"):
        return dict(status="requires_local_contact_geometry")
    h=float(np.linalg.norm(np.cross(r,v)))
    speed2=float(v@v)+2*mu*(1/surface-1/separation)
    if speed2<=0: return dict(status="no_surface_crossing")
    sin_angle=h/(surface*math.sqrt(speed2))
    if sin_angle>1+1e-10: return dict(status="exterior_flyby")
    angle=math.degrees(math.asin(min(1.,sin_angle)))
    speed=math.sqrt(speed2*surface/(2*mu))
    first,second=bodies
    x=inputs(first["mass_earth"],second["mass_earth"]/first["mass_earth"],
             first["core_fraction"],second["core_fraction"],speed,angle)
    return dict(status="contact",x=x,mass_earth=total,angle_deg=angle,speed_over_escape=speed,
                geometry_source=event["geometry_source"],two_body_transport=separation>surface*1.001)


@torch.no_grad()
def resolve(event,path):
    geometry=contact_features(event)
    if geometry["status"]!="contact":return geometry
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["schema"]!=SCHEMA:raise ValueError("unexpected material weights")
    model=MaterialNet();model.load_state_dict(data["model"],strict=True);model.eval()
    x=torch.tensor([geometry["x"]],dtype=torch.float32)
    z=(x-model.mean)/model.scale;support=data["support_examples"]
    dist=torch.linalg.vector_norm(support-z,dim=1).kthvalue(8).values
    if (float(dist)>data["support_radius"] or (z<support.amin(0)).any() or (z>support.amax(0)).any()):
        return dict(status="outside_measured_sph_support",geometry=geometry,source_doi=DOI)
    frac,gate,pred=model(x)
    p=float(gate.sigmoid()[0])
    if type(event.get("draw_seed")) is not int: raise ValueError("supply an integer draw_seed for the contact realization")
    rng=np.random.default_rng(event["draw_seed"])
    second=float(frac[0,1]) if rng.random()<p else 0.
    debris=float(frac[0,2])
    masses=[1-second-debris,second,debris]
    ledger=settle_fractions(geometry["mass_earth"],masses,event["explicit_mass_earth"],
                            event.get("resolved_debris_masses_earth"))
    aux=(pred*model.aux_scale+model.aux_mean)[0].numpy()
    aux[2]=np.sinh(aux[2]);aux[6]=np.exp(aux[6])
    # Orbital/chemical outputs are conditional table predictions. No velocities
    # or elemental inventories are inferred for unresolved fragments.
    diagnostics=dict(zip(CHANNELS,aux.astype(float).tolist()))
    if second==0:
        for k in CHANNELS[1:6]: diagnostics[k]=None
    return dict(status="sph_first_contact",geometry=geometry,source_doi=DOI,
                runner_nonzero_probability=p,first_contact_fractions=masses,ledger=ledger,
                conditional_auxiliary=diagnostics,draw_seed=event["draw_seed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("event",type=Path);p.add_argument("weights",type=Path)
    a=p.parse_args()
    print(json.dumps(resolve(json.loads(a.event.read_text()),a.weights),allow_nan=False,indent=2))
