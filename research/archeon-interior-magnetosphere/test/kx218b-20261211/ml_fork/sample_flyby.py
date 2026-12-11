"""Draw geometry for an incoming predicted pair and route a giant–rock exterior pass to its own tidal rule."""
import json
import math
import numpy as np
from scipy.special import log_ndtr,ndtri_exp
import torch
from flyby_model import FlybyNet,SCHEMA,geometry_inputs
from tidal_rubble import G_KM,apply


@torch.no_grad()
def sample(event,weights,calibration):
    star=event["star_mass_kg"]
    b=event["bodies"]
    if len(b)!=2 or b[0]["id"]==b[1]["id"] or not np.isfinite(star) or star<=0:
        raise ValueError("specify a star and a distinct encountering pair")
    for p in b:
        scales=np.array([p[k] for k in ("mass_kg","radius_km","birth_a_km")])
        if not np.isfinite(scales).all() or scales.min()<=0:raise ValueError("positive finite body scales required")
    mass=[p["mass_kg"] for p in b];mu=G_KM*sum(mass)
    surface=sum(p["radius_km"] for p in b)
    hill=sum(p["birth_a_km"]*np.cbrt(p["mass_kg"]/(3*star)) for p in b)
    r=np.asarray(event["relative_position_km"],dtype=float)
    v=np.asarray(event["relative_velocity_km_s"],dtype=float)
    distance=float(np.linalg.norm(r))
    if not math.isclose(distance,hill,rel_tol=5e-4) or r@v>=0:
        return dict(status="requires_incoming_relative_orbit_at_hill_boundary")
    giant=[j for j,p in enumerate(b) if p["kind"]=="gas_giant"]
    feature=geometry_inputs(r,v,mu,hill,surface,min(mass)/max(mass),len(giant)==1)
    data=torch.load(weights,map_location="cpu",weights_only=True)
    if data["schema"]!=SCHEMA:raise ValueError("incompatible flyby checkpoint")
    x=torch.from_numpy(feature[None])
    if ((x<data["minimum"]-1e-5)|(x>data["maximum"]+1e-5)).any():
        return dict(status="outside_flyby_feature_envelope")
    model=FlybyNet();model.load_state_dict(data["model"],strict=True);model.eval()
    loc,width=model(x);loc=float(loc);width=float(width)
    if type(event.get("draw_seed")) is not int:raise ValueError("orbit sampling requires an integer seed")
    rng=np.random.default_rng(event["draw_seed"])
    upper=log_ndtr(-loc/width)
    probability=math.exp(min(0.,log_ndtr((math.log(surface/hill)-loc)/width)-upper))
    u=max(float(rng.random()),np.finfo(float).tiny)
    peri=hill*math.exp(loc+width*ndtri_exp(math.log(u)+upper))
    eclipse=peri<=surface
    result=dict(status="sampled_surface_contact" if eclipse else "sampled_exterior_flyby",
                geometry_source="sampled_relative_orbit",approximation="censored learned periapse distribution conditional on the measured incoming orbit",
                sampled_closest_approach_km=None if eclipse else peri,contact_probability=probability,
                input_osculating_peri_km=float(hill*math.exp(feature[0])),draw_seed=event["draw_seed"])
    if eclipse:
        # Below the surface the formal point-mass orbit was only a censored target.
        # Do not hand the unobserved virtual periapse to a collision material model.
        result["followup"]="resolve incoming surface velocity and angle before applying a material response"
    elif len(giant)==1:
        v_inf_sq=float(v@v)-2*mu/distance
        result["tidal"]=apply(json.loads(calibration.read_text()),b[giant[0]],b[1-giant[0]],peri,
                              math.sqrt(v_inf_sq) if v_inf_sq>0 else None)
    return result
