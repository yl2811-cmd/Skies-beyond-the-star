"""Censored Hill-entry labels at predeclared times from two native integrators.

These labels describe membership in time intervals. No endpoint state, material
outcome, or precise event time is certified by agreement at interval boundaries.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import rebound
from orbit_pilot import FAMILIES, PAIRS, distances, new_sim, opening


EDGES = (1,4,16,64,256,1024,4096,16384,65536,262144,1048576)
LAB_SCHEMA = "kx218b-dual-integrator-hill-intervals-v2"


def experiment(family, index):
    if family != "distant_giant":
        return opening(family,index)
    seed,mass,cart,radii,period = opening("giant_rock",index)
    rng = np.random.default_rng(seed+900000)
    sim = new_sim(mass,cart)
    old = sim.particles[3].orbit(primary=sim.particles[0])
    inner = sim.particles[2].orbit(primary=sim.particles[0])
    axis = inner.a*rng.uniform(1.7,3.4)
    sim.remove(index=3)
    sim.add(primary=sim.particles[0],m=mass[3],a=axis,e=old.e,inc=old.inc,Omega=old.Omega,
            omega=old.omega,M=old.M)
    sim.move_to_com()
    from orbit_pilot import state
    radii[2] = axis*np.cbrt(mass[3]/3)
    return seed+900000,mass,state(sim),radii,period


def track(method, mass, cart, radii, period, horizon):
    sim = new_sim(mass,cart)
    sim.integrator = method
    sim.dt = period/1024
    if method=="ias15":
        sim.ri_ias15.epsilon = 1e-11
        sim.collision = "direct"
    else:
        sim.ri_bs.eps_abs = 1e-13
        sim.ri_bs.eps_rel = 1e-13
        sim.ri_bs.max_dt = period/32
        sim.collision = "line"
    for p,r in zip(list(sim.particles)[1:],radii):
        p.r=r
    candidates=set()
    def callback(ptr,hit):
        if min(hit.p1,hit.p2)>0:
            candidates.add(tuple(sorted((hit.p1,hit.p2))))
            ptr.contents.stop()
        return 0
    sim.collision_resolve=callback
    energy=sim.energy()
    momentum=np.asarray(list(sim.angular_momentum()))
    sim.integrate(horizon*period)
    error=max(abs(sim.energy()/energy-1),np.linalg.norm(np.asarray(list(sim.angular_momentum()))-momentum)
              / np.linalg.norm(momentum))
    return dict(event=bool(candidates),pairs=sorted(candidates),periods=sim.t/period,
                step=abs(sim.dt_last_done)/period,conservation=float(error))


def classify(trace,time_edge):
    if not np.isfinite(trace["conservation"]) or trace["conservation"]>2e-8:
        return None
    if not trace["event"]:
        return 0 if trace["periods"]+1e-7 >= time_edge else None
    # The contact callback can sit at the end of a swept or discrete step.
    if trace["periods"]+2*trace["step"] <= time_edge:
        return 1
    if trace["periods"]-2*trace["step"] >= time_edge:
        return 0
    return None


def first_hill(args):
    family,index,horizon=args
    start=time.monotonic()
    seed,mass,cart,radii,period=experiment(family,index)
    left,right=PAIRS.T
    inside=bool(np.any(distances(cart)<=radii[left-1]+radii[right-1]))
    tracks=[] if inside else [track(m,mass,cart,radii,period,horizon) for m in ("ias15","bs")]
    edges=[v for v in EDGES if v<=horizon]
    labels=[]
    for edge in edges:
        values=[classify(t,edge) for t in tracks]
        labels.append(values[0] if values and values[0]==values[1] else None)
    matched_pair=None
    if tracks and all(t["conservation"]<=2e-8 and len(t["pairs"])==1 for t in tracks):
        if tracks[0]["pairs"]==tracks[1]["pairs"] and 1 in labels:
            matched_pair=tracks[0]["pairs"][0]
    return dict(id=seed,index=index,family=family,mass=mass.tolist(),cartesian=cart.tolist(),
                birth_hill=radii.tolist(),inner_period=period,horizon=horizon,
                split="test" if index%10 in (0,7) else "validation" if index%10==3 else "train",
                inside=inside,edges=edges,known_entry=labels,pair=matched_pair,tracks=tracks,
                schema=LAB_SCHEMA,seconds=time.monotonic()-start)


def run(args):
    if not (0<=args.start<args.start+args.count<=10000):
        raise ValueError("index outside non-overlapping family range")
    if args.output.exists():
        raise FileExistsError(args.output)
    cases=[(f,i,args.horizon) for i in range(args.start,args.start+args.count) for f in args.families]
    tmp=args.output.with_suffix(".partial")
    start=time.monotonic()
    with tmp.open("x") as f, ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(first_hill,cases,chunksize=1):
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
    tmp.replace(args.output)
    print(json.dumps(dict(rows=len(cases),seconds=time.monotonic()-start,
                          rebound=rebound.__version__,sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--horizon",type=int,choices=EDGES[1:],required=True)
    p.add_argument("--families",nargs="+",choices=(*FAMILIES,"distant_giant"),default=list(FAMILIES))
    p.add_argument("--workers",type=int,default=4)
    run(p.parse_args())
