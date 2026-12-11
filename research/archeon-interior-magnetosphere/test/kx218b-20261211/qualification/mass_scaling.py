"""Same q, period ratios and dimensionless clock in 1.00 and 0.91 solar-mass systems."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import rebound

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from four_release_audit import config
from formation_births import MU_SUN
from solar_replay import IDS,build
from solar_siblings import RECIPE,birth
from system_forecast import forecast_loaded,load_system_model,to_request
from kx218b import weight


def dimensional_controls():
    from dust_controls import example
    from dust_field import step
    ratios={}
    for mode in ("fragmentation","growth_and_fragmentation"):
        base=example(1.,mode);beta=np.asarray(step(base)["beta"])
        fixed=example(1.,mode);fixed["star"]["mass_msun"]=.91
        matched=example(.91,mode);matched["star"]["mass_msun"]=.91
        ratios[mode]=dict(fixed_luminosity_max_ratio_error=float(np.max(abs(np.asarray(step(fixed)["beta"])/beta-1/.91))),
                         fixed_luminosity_over_mass_max_ratio_error=float(np.max(abs(np.asarray(step(matched)["beta"])/beta-1))))
    r=.001;factor=.91**(1/3);peri=.5*(r+r*factor);e=1.7
    checks={}
    for coefficient in (1.,.91):
        records={}
        for method in ("ias15","bs"):
            sim=rebound.Simulation();sim.G=1.;sim.add(m=1e-4*coefficient)
            sim.add(primary=sim.particles[0],m=1e-5*coefficient,a=peri/(1-e),e=e,f=-1.1)
            sim.integrator=method
            if method=="bs":sim.ri_bs.eps_rel=1e-13;sim.ri_bs.eps_abs=1e-15
            sim.dt=1e-5
            tperi=sim.particles[1].orbit(primary=sim.particles[0]).T
            sim.integrate(tperi)
            distance=np.linalg.norm(np.subtract(sim.particles[1].xyz,sim.particles[0].xyz))
            records[method]=dict(numerical_periapse=distance,surface_sum=r*coefficient**(1/3),
                would_contact=bool(distance<r*coefficient**(1/3)))
        checks[str(coefficient)]=records
    if not all(v["would_contact"] for v in checks["1.0"].values()) or any(v["would_contact"] for v in checks["0.91"].values()):
        raise ArithmeticError("physical-radius crossing test failed")
    return dict(native_grain_beta=ratios,actual_two_body_encounters=checks,nominal_periapse=peri)


def restar(cfg,mass,physical_radii=False):
    new=copy.deepcopy(cfg)
    factor=mass/cfg["star"]["mass_msun"]
    new["star"]["mass_msun"]=mass
    for b in new["bodies"]+new.get("disk_members",[]):
        b["mass_msun"]*=factor
        if physical_radii:b["radius_au"]*=factor**(1/3)
    return new


def direct(cfg):
    sim=rebound.Simulation();sim.G=MU_SUN
    sim.add(m=cfg["star"]["mass_msun"])
    bodies=sorted(cfg["bodies"],key=lambda b:b["a_au"])
    for b in bodies:
        sim.add(primary=sim.particles[0],m=b["mass_msun"],a=b["a_au"],e=b["e"],inc=b["inc_rad"],
                Omega=b["node_rad"],omega=b["omega_rad"],M=b["M_rad"])
    sim.move_to_com();sim.integrator="ias15";sim.ri_ias15.epsilon=1e-13
    primary=sim.particles[0];period=sim.particles[1].orbit(primary=primary).P;a=bodies[0]["a_au"]
    sample=[]
    for days in (0,1,4,16):
        sim.integrate(days*period)
        cart=np.array([[*p.xyz,*p.vxyz] for p in sim.particles]);cart-=cart[0].copy()
        cart[:,:3]/=a;cart[:,3:]*=period/(2*np.pi*a);sample.append(cart)
    return period,np.stack(sample)


def solar_config(exam):
    sim,_=build(exam,"ias15")
    cfg=config(sim,range(1,9),[exam["names"][str(i)] for i in IDS[1:]])
    cfg["star"]=dict(mass_msun=1.,radius_au=695700./exam["au_km"])
    del cfg["star_mass_msun"]
    radii=[2439.4,6051.8,6371.,3389.5,69911.,58232.,25362.,24622.]
    for j,(b,r) in enumerate(zip(cfg["bodies"],radii)):
        b.update(kind="rock" if j<4 else "gas_giant",radius_au=r/exam["au_km"])
    cfg["disk_members"]=[];return cfg


def evaluate_scaling(bundle,exam):
    recipe=json.loads(RECIPE.read_text());base=recipe["seed_sets"]["test"]["start"]
    configs=[("modern_solar",solar_config(exam))]
    for i in range(32):
        configs.append((base+i,to_request(birth(recipe,base+i,recipe["variants"][i%3]))))
    data=[];ml=None
    if "system_clock" in json.loads(bundle.read_text())["components"]:
        ml=load_system_model(weight(bundle,"system_clock"))
    for name,cfg in configs:
        one,small=[restar(cfg,m) for m in (1.,.91)]
        t,x=direct(one);u,y=direct(small)
        records=[forecast_loaded(*ml,c) for c in (one,small)] if ml else [dict(status="absent")]*2
        learned=None
        if all("cumulative_first_event_probability" in r for r in records):
            learned=float(np.max(abs(np.subtract(*[r["cumulative_first_event_probability"] for r in records]))))
        data.append(dict(seed=name,dimensionless_max_abs=float(np.max(abs(x-y))),period_ratio=u/t,
                predicted_period_scale_relative_error=abs((u/t)*np.sqrt(.91)-1),
                statuses=[r["status"] for r in records],model_probability_error=learned))
    ratio=.91**(1/3)
    # Sizes at fixed bulk density change even when gravity is dynamically similar.
    # At fixed Qpr, density and fixed grain size beta is proportional to Lstar/Mstar.
    return dict(point_mass=data,constant_density_radius_ratio=ratio,
        geometric_contact_cross_section_ratio=ratio**2,
        fixed_luminosity_same_grain_beta_ratio=1/.91,
        equal_l_over_m_same_grain_beta_ratio=1.,dust_assumption="fixed grain optical efficiency, two specified luminosity controls",
        independent_dimensional_controls=dimensional_controls())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();exam=json.loads((ROOT/"results/solar-benchmark-v1/de440s.json").read_text())
    r=evaluate_scaling(a.bundle,exam);r["bundle_sha256"]=hashlib.sha256(a.bundle.read_bytes()).hexdigest()
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
