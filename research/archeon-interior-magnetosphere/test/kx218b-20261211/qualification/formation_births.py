"""Freeze system recipes as actual AU, day, and solar-mass barycentric birth states."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rebound


HERE=Path(__file__).parent
RECIPES=HERE/"benchmark_v1"
AU_KM=149597870.7
MU_SUN=1.3271244004127942e11*86400**2/AU_KM**3
M_EARTH=3.0034896e-6
MSUN_KG=1.98847e30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axes(group,rng):
    low,high=group["limits_au"];r=np.linspace(low,high,16385)
    if group["profile"]=="wide":
        sigma=np.where(r>=.7,r**-1.5,.7**-1.5*(r-.3)/.4)
    elif group["profile"]=="a^-1":sigma=1/r
    else:raise ValueError("unknown solid surface density profile")
    weight=r*sigma;cdf=np.r_[0.,np.cumsum((weight[:-1]+weight[1:])*np.diff(r)/2)]
    n=group["count"];quantile=(np.arange(n)+rng.random(n))/n
    return np.interp(quantile,cdf/cdf[-1],r)


def make(recipe,seed):
    rng=np.random.default_rng(seed);s=rebound.Simulation();s.G=MU_SUN;labels=["star"]
    s.add(m=recipe["star_msun"],r=recipe["star_radius_au"])
    def add(m,r,a,e,i,label):
        O,w,M=rng.uniform(0,2*np.pi,3)
        s.add(primary=s.particles[0],m=m,r=r,a=a,e=e,inc=i,Omega=O,omega=w,M=M)
        labels.append(label)
    # Keep the massive bodies contiguous for integrations with reacting planetesimals.
    for giant in recipe["giants"]:
        add(giant["mass_earth"]*M_EARTH,giant["radius_km"]/AU_KM,giant["a_au"],giant["e"],
            np.deg2rad(giant["i_deg"]),giant["name"])
    for group in recipe["groups"]:
        m=group["mass_each_earth"]*M_EARTH
        rad=np.cbrt(3*m*MSUN_KG/(4*np.pi*recipe["density_kg_m3"]))/(AU_KM*1000)
        for a in axes(group,rng):
            add(m,rad,a,rng.uniform(*recipe["e_uniform"]),np.deg2rad(rng.uniform(*recipe["i_deg_uniform"])),group["name"])
    s.move_to_com()
    # Body identity is its stable index plus source group; no aggregation or remapping here.
    stock=np.array([[p.m,p.r,*p.xyz,*p.vxyz] for p in s.particles],dtype="<f8")
    return stock,np.asarray(labels,dtype="U24")


def seal(directory):
    directory.mkdir(parents=True,exist_ok=True)
    exam_dir=directory.parent/"solar-benchmark-v1"
    files=["gates.json","siblings.json","wide_cjs.json","ring_implant.json"]
    inputs={name:digest(RECIPES/name) for name in files}
    inputs.update({name:digest(HERE/name) for name in ("formation_births.py","solar_siblings.py")})
    inputs["solar_ephemeris"]=digest(exam_dir/"de440s.json")
    manifest=dict(schema="kx218b-sealed-solar-exam-1",inputs=inputs,recipes={})
    for name in ("wide_cjs","ring_implant"):
        recipe=json.loads((RECIPES/f"{name}.json").read_text())
        births=[]
        for seed in range(recipe["seed_start"],recipe["seed_start"]+recipe["seed_count"]):
            stock,groups=make(recipe,seed)
            row=dict(seed=seed,count=len(stock),cartesian_sha256=hashlib.sha256(stock.tobytes()).hexdigest(),
                     group_sha256=hashlib.sha256("\n".join(groups).encode()).hexdigest())
            births.append(row)
            if seed<recipe["seed_start"]+recipe["paired_main_first_n"]:
                file=directory/f"{name}-{seed}.npz"
                if file.exists():
                    with np.load(file) as f:
                        if not np.array_equal(f["state"],stock) or not np.array_equal(f["groups"],groups):
                            raise ValueError("previously sealed birth differs")
                else:np.savez_compressed(file,state=stock,groups=groups)
        manifest["recipes"][name]=births
    target=directory/"seal.json"
    content=json.dumps(manifest,indent=2,allow_nan=False)+"\n"
    if target.exists() and target.read_text()!=content:raise RuntimeError("exam changed; create a new revision")
    target.write_text(content)
    print(digest(target),{k:len(rows) for k,rows in manifest["recipes"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args();seal(a.output)
