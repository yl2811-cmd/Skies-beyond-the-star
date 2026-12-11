"""Generate independent eight-planet architectures and direct labels from the frozen sibling recipe."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import rebound
from orbit_pilot import state
from system_reference import generate_record


DIRECTORY=Path(__file__).parent/"benchmark_v1"
RECIPE=DIRECTORY/"siblings.json"
AU=149597870700.


def birth(recipe,seed,variant):
    rng=np.random.default_rng(seed)
    stellar=rng.uniform(*recipe["star_training_range"]);unit=rng.uniform(*recipe["inner_axis_au_range"])
    mass=np.array(recipe["q_centres"])*np.exp(rng.normal(0,recipe["mass_log_sigma"],8))
    ratio=np.array(recipe["axis_ratio_centres"])*np.exp(rng.normal(0,recipe["ratio_log_sigma"],7))
    ratio[3]=rng.uniform(*recipe["mars_jupiter_ratio_range"])
    e=rng.uniform(.005,.11,8);e[0]=rng.uniform(.06,.23);inc=rng.uniform(.001,.075,8)
    inc[0]=rng.uniform(.02,.14)
    node,w,M=rng.uniform(0,2*np.pi,(3,8))
    j=seed%3
    if variant=="near_resonance":
        pr=recipe["resonant_period_ratios"][(seed//3)%2];ratio[j]=pr**(2/3)*np.exp(rng.uniform(-.002,.002))
        # For 3:2 and 2:1: set phi = p*lambda_out-(p-1)*lambda_in-varpi_in.
        order=3 if pr==1.5 else 2
        angle=np.deg2rad(recipe["resonant_angle_deg"][(seed//6)%2])
        M[j+1]=((angle+(order-1)*(M[j]+w[j]+node[j])+w[j]+node[j])/order-w[j+1]-node[j+1])%(2*np.pi)
    elif variant=="crossing":
        ratio[j]=rng.uniform(1.03,1.115)
        e[j:j+2]=rng.uniform(.10,.26,2);inc[j:j+2]=rng.uniform(.001,.012,2)
        w[j+1]=np.pi+w[j]+node[j]-node[j+1]+rng.uniform(-.12,.12)
    elif variant!="wide_control":
        raise ValueError("unknown variant")
    axes=np.cumprod(np.r_[1.,ratio])
    sim=rebound.Simulation();sim.G=1.
    radii=[695700000*stellar**.8/(AU*unit)]
    sim.add(m=1.,r=radii[0])
    for k,(a,q) in enumerate(zip(axes,mass)):
        m=q*stellar*1.98847e30
        density=rng.uniform(3400,6000) if k<4 else rng.uniform(650,1800)
        r=np.cbrt(3*m/(4*np.pi*density))/(AU*unit)
        sim.add(primary=sim.particles[0],m=q,r=r,a=a,e=e[k],inc=inc[k],Omega=node[k],omega=w[k],M=M[k])
        radii.append(r)
    sim.move_to_com()
    return dict(seed=seed,layout=variant,nrock=4,named=8,nfield=0,field_fraction=0.,
        stellar_mass_msun=float(stellar),inner_axis_au=float(unit),mass=np.r_[1.,mass].tolist(),
        radii=radii,cartesian=state(sim).tolist(),birth_hill=(axes*np.cbrt(mass/3)).tolist(),
        period=2*np.pi/np.sqrt(1+mass[0]),mars_jupiter_axis_ratio=float(ratio[3]))


def record(job):
    recipe,digest,role,seed,variant,horizon=job
    row=generate_record(birth(recipe,seed,variant),horizon)
    return dict(**row,exam_role=role,recipe_sha256=digest,source="synthetic_8body_direct")


def run(target,role,workers):
    recipe=json.loads(RECIPE.read_text());digest=hashlib.sha256(RECIPE.read_bytes()).hexdigest()
    rule=recipe["seed_sets"][role]
    jobs=[(recipe,digest,role,i,v,max(recipe["horizons_P"])) for i in range(rule["start"],rule["start"]+rule["count"])
          for v in recipe["variants"]]
    target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix(".partial")
    if target.exists():raise FileExistsError(target)
    with tmp.open("x") as f,ProcessPoolExecutor(workers) as pool:
        for row in pool.map(record,jobs):
            f.write(json.dumps(row,allow_nan=False)+"\n");f.flush()
    tmp.replace(target);print(role,len(jobs),digest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("target",type=Path)
    p.add_argument("--role",required=True,choices=("train","validation","test","confirm"))
    p.add_argument("--workers",type=int,default=3);a=p.parse_args();run(a.target,a.role,a.workers)
