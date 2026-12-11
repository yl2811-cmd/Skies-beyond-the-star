"""Forward reference trajectories for training and testing between-event propagation on synthetic systems."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import rebound
from orbit_pilot import new_sim,state
from solar_siblings import RECIPE,birth


def orbital_vectors(sim):
    rows=[]
    for p in list(sim.particles)[1:]:
        o=p.orbit(primary=sim.particles[0])
        rows.append([o.a,o.e*np.cos(o.pomega),o.e*np.sin(o.pomega),np.sin(o.inc/2)*np.cos(o.Omega),
                     np.sin(o.inc/2)*np.sin(o.Omega),o.l])
    return rows


def one(job):
    out,role,seed,steps,until=job
    cfg=json.loads(RECIPE.read_text())
    r=birth(cfg,seed,"wide_control");period=r["period"]
    years_per_inner=math.sqrt(r["inner_axis_au"]**3/(r["stellar_mass_msun"]*(1+r["mass"][1])))
    sim=new_sim(r["mass"],r["cartesian"]);sim.integrator="whfast";sim.dt=period/steps
    sim.ri_whfast.safe_mode=0;sim.ri_whfast.corrector=11
    sim.collision="direct";sim.collision_resolve="halt"
    for i,rad in enumerate(r["birth_hill"],1):sim.particles[i].r=rad
    E0=sim.energy();L0=np.array(list(sim.angular_momentum()))
    tic=time.monotonic();tlist=[0.];orbits=[orbital_vectors(sim)];err=[[0.,0.]];event=None
    metadata=dict(role=role,seed=seed,steps_per_inner_orbit=steps,layout="wide_control",
                  recipe_sha256=hashlib.sha256(RECIPE.read_bytes()).hexdigest(),
                  period_years=years_per_inner,reference="WHFast Jacobi point masses; stop on first Hill overlap",
                  vectors="heliocentric osculating a, e*cos(varpi), e*sin(varpi), sin(i/2)*cos(Omega), sin(i/2)*sin(Omega), mean longitude")
    for end,cadence in ((10000,25),(100000,100),(1000000,250)):
        if end>until:break
        file=out/f"{role}-{seed}-{steps}-{end}.npz"
        step_count=sim.steps_done
        start=0 if end==10000 else end//10
        for year in range(start+cadence,end+1,cadence):
            goal=round(year*steps/years_per_inner)
            try:sim.steps(goal-step_count)
            except rebound.Collision:
                event=sim.t/period*years_per_inner
            sim.synchronize();step_count=sim.steps_done
            tlist.append(sim.t/period*years_per_inner);orbits.append(orbital_vectors(sim))
            err.append([sim.energy()/E0-1,np.linalg.norm(np.array(list(sim.angular_momentum()))-L0)/np.linalg.norm(L0)])
            if event is not None:break
        tmp=file.with_suffix(".pending")
        with tmp.open("wb") as f:
            np.savez_compressed(f,metadata=json.dumps(metadata),time_years=tlist,orbits=orbits,
                relative_drift=err,initial_cart=r["cartesian"],mass=r["mass"],initial_a_unit_au=r["inner_axis_au"],
                first_overlap_year=np.nan if event is None else event,wall_seconds=time.monotonic()-tic)
        tmp.replace(file)
        if event is not None:break
    return seed


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    p.add_argument("--role",choices=("train","validation","secular_test"),required=True)
    p.add_argument("--count",type=int,required=True);p.add_argument("--offset",type=int,default=0)
    p.add_argument("--steps",type=int,required=True);p.add_argument("--until",choices=(10000,100000,1000000),type=int,required=True)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    recipe=json.loads(RECIPE.read_text());rule=recipe["secular_test_seeds"] if a.role=="secular_test" else recipe["seed_sets"][a.role]
    if a.offset<0 or a.offset+a.count>rule["count"]:raise ValueError("outside the preregistered seed split")
    a.output.mkdir(exist_ok=True,parents=True)
    jobs=[(a.output,a.role,rule["start"]+i,a.steps,a.until) for i in range(a.offset,a.offset+a.count)]
    with ProcessPoolExecutor(a.workers) as pool:
        for seed in pool.map(one,jobs):print(seed,flush=True)
