"""Resolve independent compact 34-body siblings and their finite-size first-event labels without the statistical field."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import rebound
from orbit_pilot import state
from system_reference import generate_record,rock_radius,AU_M
SPEC=Path(__file__).parent/"benchmark_v2/compact-whole-system.json"


def opening(seed,spec,role):
    rng=np.random.default_rng(seed);star=rng.uniform(*spec["stellar_mass_solar"]);scale=rng.uniform(*spec["inner_axis_au"])
    s=rebound.Simulation();s.G=1.;s.add(m=1.,r=rng.uniform(.8,1.8)*695700000/(AU_M*scale));radii=[s.particles[0].r]
    logq=rng.uniform(*np.log10(spec["rock_q"]),32);q=10**logq
    lo,hi=spec["adjacent_rock_axis_ratio"];lo=(lo+hi)/2 if seed%4==1 else lo
    gaps=rng.uniform(lo,hi,31);a=np.cumprod(np.r_[1.,gaps]);which="excited_e" if seed%4==0 else "quiet_e"
    structured=role=="smooth_challenge"
    if structured:
        gap=rng.uniform(.029,.065);a=np.cumprod(np.r_[1.,1+gap*rng.uniform(.78,1.22,31)])
        centre=np.exp(np.log(a).mean())
        for _ in range(100):
            exponent=3-1.5*rng.uniform(1.25,2.3);normal=10**rng.uniform(-7.35,-6.80)
            q=normal*(a/centre)**exponent*np.exp(rng.normal(0,rng.uniform(.08,.20),32))
            if q.min()>=spec["rock_q"][0] and q.max()<=spec["rock_q"][1]:break
        else:raise ArithmeticError("could not sample a supported smooth chain")
        ed=10**rng.uniform(-2.85,-1.75);idisp=ed*rng.uniform(.4,.7)
        def draw_ray(scale,bounds):
            l,h=np.exp(-.5*(np.array(bounds)/scale)**2)
            return scale*np.sqrt(-2*np.log(l-rng.uniform()*(l-h)))
    def add(m,a,r,e,i):
        s.add(primary=s.particles[0],m=m,a=a,r=r,e=e,inc=i,Omega=rng.uniform(0,2*np.pi),omega=rng.uniform(0,2*np.pi),M=rng.uniform(0,2*np.pi));radii.append(r)
    for m,axis in zip(q,a):
        e=10**rng.uniform(*np.log10(spec[which])) if seed%4 in (1,2) else rng.uniform(*spec[which])
        inc=10**rng.uniform(*np.log10(spec["i_rad"])) if structured else None
        if structured:e=draw_ray(ed,[spec["quiet_e"][0],spec["excited_e"][1]]);inc=draw_ray(idisp,spec["i_rad"])
        # Keep the historical independent-suite RNG order: density is drawn before inclination.
        radius=rock_radius(m,star,scale,rng.uniform(2700,4600))
        if not structured:inc=10**rng.uniform(*np.log10(spec["i_rad"]))
        add(m,axis,radius,e,inc)
    g1=a[-1]*rng.uniform(*spec["rock_to_giant_axis_ratio"]);g2=g1*rng.uniform(*spec["giant_to_giant_axis_ratio"])
    for key,axis in (("inner_giant_q",g1),("outer_giant_q",g2)):
        add(10**rng.uniform(*np.log10(spec[key])),axis,rng.uniform(.65,1.2)*71492000/(AU_M*scale),rng.uniform(.002,.065),rng.uniform(.0001,.014))
    s.move_to_com();mass=np.array([v.m for v in s.particles]);axes=np.r_[a,g1,g2]
    return dict(seed=seed,layout="compact_whole_"+which,nrock=32,named=34,nfield=0,field_fraction=0.,stellar_mass_msun=star,inner_axis_au=scale,
            mass=mass.tolist(),radii=radii,cartesian=state(s).tolist(),birth_hill=(axes*np.cbrt(mass[1:]/3)).tolist(),period=2*np.pi/np.sqrt(1+q[0]),
            source="synthetic_34_body_no_field",role=role,spec_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest())


def run(job):
    seed,spec,role=job
    return generate_record(opening(seed,spec,role),256)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("role",choices=("train","validation","test"));p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args();spec=json.loads(SPEC.read_text());first=spec[a.role]["first_seed"]
    a.output.parent.mkdir(exist_ok=True,parents=True);part=a.output.with_suffix(".partial")
    if a.output.exists():raise FileExistsError(a.output)
    done=set()
    if part.exists():
        for line in part.read_text().splitlines():
            r=json.loads(line);assert r["spec_sha256"]==hashlib.sha256(SPEC.read_bytes()).hexdigest() and r["role"]==a.role;done.add(r["seed"])
    jobs=[(seed,spec,a.role) for seed in range(first,first+spec[a.role]["count"]) if seed not in done]
    with part.open("a") as f,ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(run,jobs,chunksize=2):f.write(json.dumps(r,allow_nan=False)+"\n");f.flush()
    part.replace(a.output)
