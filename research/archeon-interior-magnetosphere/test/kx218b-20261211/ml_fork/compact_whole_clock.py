"""Scope a separately trained 34-body hazard to its exact field/force and orbital envelope."""
import numpy as np
from scipy.special import expit,logit
from system_forecast import forecast_loaded


def valid(cfg,spec):
    if cfg.get("forces","newtonian")!="newtonian" or cfg.get("disk_representation","individual")!="individual" or cfg.get("disk_members") or cfg.get("field_mass_msun",0):
        return False
    b=sorted(cfg["bodies"],key=lambda z:z["a_au"]);star=cfg["star"]["mass_msun"]
    if len(b)!=34 or [r["kind"] for r in b] != ["rock"]*32+["gas_giant"]*2:return False
    def inside(x,b):return np.all((x>=b[0]*(1-1e-8))&(x<=b[1]*(1+1e-8)))
    a,e,inc,q=np.array([[z[k] for z in b] for k in ("a_au","e","inc_rad","mass_msun")]);q/=star;ratio=a[1:]/a[:-1]
    return bool(inside(star,spec["stellar_mass_solar"]) and inside(a[0],spec["inner_axis_au"]) and
        inside(q[:32],spec["rock_q"]) and inside(q[32],spec["inner_giant_q"]) and inside(q[33],spec["outer_giant_q"])
        and inside(ratio[:31],spec["adjacent_rock_axis_ratio"]) and inside(ratio[31],spec["rock_to_giant_axis_ratio"])
        and inside(ratio[32],spec["giant_to_giant_axis_ratio"]) and inside(e[:32],[spec["quiet_e"][0],spec["excited_e"][1]])
        and inside(inc[:32],spec["i_rad"]) and inside(e[32:],[.002,.065]) and inside(inc[32:],[.0001,.014]))


def evaluate(model,ck,cfg,confirmed=True):
    if not valid(cfg,ck["compact_design"]):return dict(status="outside_compact_34_body_domain")
    result=forecast_loaded(model,ck,cfg)
    if result["status"]!="whole_system_research_prediction":return result
    if "hazard_adjust" in ck:
        pp=correct(ck["hazard_adjust"],result["cumulative_first_event_probability"][:4],architecture_features(cfg))
        result["cumulative_first_event_probability"]=[*pp,*result["cumulative_first_event_probability"][4:]]
    edges=result["edges"];required=set(ck["qualified_edges"] if confirmed else ck["compact_design"]["epochs_P"][1:])
    indices=[j for j,e in enumerate(edges) if e in required]
    if not indices:return dict(status="compact_34_body_clock_unqualified")
    return dict(result,edges=[edges[j] for j in indices],cumulative_first_event_probability=[result["cumulative_first_event_probability"][j] for j in indices],
        qualified_horizons_P=ck["qualified_edges"],clock_domain="compact_32_embryos_2_giants_no_field",
        scope="First physical or Hill event in the entire 34-body Newtonian system. Requires no unresolved field or additional forces.")


def architecture_features(cfg):
    b=sorted(cfg["bodies"],key=lambda x:x["a_au"])[:32]
    a=np.array([p["a_au"] for p in b]);q=np.array([p["mass_msun"]/cfg["star"]["mass_msun"] for p in b]);gap=np.diff(np.log(a))
    e=np.array([p["e"] for p in b]);hill=(a[1:]+a[:-1])*.5*((q[:-1]+q[1:])/3)**(1/3)
    return np.array([np.std(np.log(q)),gap.std()/gap.mean(),e.mean()/gap.mean(),np.min(np.diff(a)/hill)])


def log_hazard(risk):
    r=np.atleast_2d(risk);S=(1-r).clip(1e-8,1)
    H=1-S/np.c_[np.ones(len(S)),S[:,:-1]];return logit(H.clip(1e-6,1-1e-6))


def correct(par,risk,features):
    old=log_hazard(risk)[0];x=np.clip((features-np.array(par["mean"]))/np.array(par["scale"]),-4,4)
    b=np.array(par["coefficients"]);h=expit(old*(1+b[4])+b[:4]+x@b[5:])
    return (1-np.cumprod(1-h)).tolist()
