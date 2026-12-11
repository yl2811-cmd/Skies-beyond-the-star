"""Whole-system first events with ordinary finite-mass disk members and matched no-feedback controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import rebound
from orbit_pilot import new_sim,state

M_EARTH_RATIO=3.0034146856628466e-6
AU_M=149597870700.
MSUN=1.98847e30
EDGES=(1,4,16,64,256,1024)


def rock_radius(q,star,au,rho):
    return (3*q*star*MSUN/(4*np.pi*rho))**(1/3)/(au*AU_M)


def birth(index,layout,member_count):
    seed=7100000+index
    rng=np.random.default_rng(seed)
    star=float(rng.uniform(.7,1.22));au=float(10**rng.uniform(-.35,.22))
    extended = layout in ("spaced", "excited")
    nrock=int(rng.choice([4,6,8,12])) if layout!="dense" else int(rng.choice([20,28,32]))
    q=10**rng.uniform(-7.45,-6.45,nrock)
    if layout=="dense":q=10**rng.uniform(-7.35,-6.7,nrock)
    if extended:
        nrock=int(rng.integers(3,7));q=10**rng.uniform(-7.7,-4.8,nrock)
    axes=[1.]
    for i in range(1,nrock):
        k=rng.uniform(3.8,11.)
        width=k*((q[i-1]+q[i])/3)**(1/3)/2
        ratio=rng.uniform(1.22,2.60) if extended else (1+width)/(1-width)
        if layout=="excited" and i==1+index%(nrock-1):
            ratio=rng.uniform(1.03,1.19)
        axes.append(axes[-1]*ratio)
    radii=[695700000*star**.8/(au*AU_M)]
    sim=rebound.Simulation();sim.G=1.;sim.add(m=1.,r=radii[0])
    def add(m,a,r,e,i):
        sim.add(primary=sim.particles[0],m=m,r=r,a=a,e=e,inc=i,Omega=rng.uniform(0,2*np.pi),
                omega=rng.uniform(0,2*np.pi),M=rng.uniform(0,2*np.pi))
    for m,a in zip(q,axes):
        r=rock_radius(m,star,au,rng.uniform(2600,4800))
        emax=.22 if extended else .06
        imax=.14 if extended else .025
        add(m,a,r,rng.uniform(.002,emax),rng.uniform(.001,imax));radii.append(r)
    giant_count=0 if layout=="rocky" else 2
    if extended:giant_count=int(rng.integers(2,5))
    for _ in range(giant_count):
        m=10**rng.uniform(-4.4,-2.3);a=axes[-1]*rng.uniform(1.35,2.7);r=71492000*rng.uniform(.65,1.25)/(au*AU_M)
        add(m,a,r,rng.uniform(.006,.085),rng.uniform(.001,.025))
        axes.append(a);radii.append(r)
    named=nrock+giant_count
    frac=[.12,.35,.54][index%3] if member_count else 0.
    stock=sum(q)*frac/(1-frac)
    for i in range(member_count):
        m=stock/member_count
        axis=np.exp(np.log(.96)+(np.log(1.04*axes[nrock-1])-np.log(.96))*(i+rng.random())/member_count)
        r=rock_radius(m,star,au,3000.)
        add(m,axis,r,rng.rayleigh(.018),rng.rayleigh(.009));radii.append(r)
    sim.move_to_com()
    mass=np.array([p.m for p in sim.particles])
    return dict(seed=seed,layout=layout,nrock=nrock,named=named,nfield=member_count,field_fraction=frac,
                stellar_mass_msun=star,inner_axis_au=au,mass=mass.tolist(),radii=radii,cartesian=state(sim).tolist(),
                birth_hill=(np.array(axes)*np.cbrt(mass[1:named+1]/3)).tolist(),period=2*np.pi/np.sqrt(1+mass[1]))


def terminal_trial(row,method,feedback,criterion,until):
    mass=np.array(row["mass"]);named=row["named"]
    if not feedback:mass[named+1:]=0.
    sim=new_sim(mass,row["cartesian"])
    if not feedback:sim.N_active=named+1
    ps=sim.particles
    for j,p in enumerate(ps):
        p.r=(row["birth_hill"][j-1] if criterion=="hill" and 0<j<=named else
             0. if criterion=="hill" else row["radii"][j])
    sim.dt=row["period"]/1024;sim.integrator=method
    if method=="ias15":
        sim.ri_ias15.epsilon=1e-11;sim.collision="direct"
    else:
        sim.ri_bs.eps_rel=1e-13;sim.ri_bs.eps_abs=1e-13;sim.ri_bs.max_dt=row["period"]/32
        sim.collision="line"
    e0=sim.energy();l0=np.asarray(list(sim.angular_momentum()))
    pairs=set()
    def stop(ptr,hit):
        j,k=sorted((hit.p1,hit.p2))
        if criterion=="physical" or 0<j<k<=named:
            pairs.add((j,k));ptr.contents.stop()
        return 0
    sim.collision_resolve=stop
    sim.integrate(until*row["period"])
    if not pairs and sim.t/row["period"]+1e-8 < until:
        raise ArithmeticError("reference solver returned before the requested censoring time")
    err=max(abs(sim.energy()/e0-1),np.linalg.norm(np.asarray(list(sim.angular_momentum()))-l0)/np.linalg.norm(l0))
    return dict(t=sim.t/row["period"],dt=abs(sim.dt_last_done)/row["period"],pairs=sorted(pairs),conservation=err)


def track(row,method,feedback,horizon):
    # Run the physical-surface search independently. A small-body collision terminates
    # the observation before any unknown material assumption could enter an orbital label.
    h=terminal_trial(row,method,feedback,"hill",horizon)
    p=terminal_trial(row,method,feedback,"physical",min(h["t"],horizon))
    physical=bool(p["pairs"])
    observation=p if physical else h
    cause=None
    if physical:
        a,b=observation["pairs"][0]
        cause=("star_contact" if a==0 else "field_member_collision" if a>row["named"] else
               "field_host_contact" if b>row["named"] else "body_contact")
    elif h["pairs"]:cause="named_hill"
    return dict(cause=cause,**observation,conservation_max=max(h["conservation"],p["conservation"]))


def generate(job):
    index,layout,num,horizon=job
    return generate_record(birth(index,layout,num),horizon)


def generate_record(row,horizon):
    start=time.monotonic();named=row["named"];num=row["nfield"]
    cart=np.asarray(row["cartesian"])[:,:3];hill=np.asarray(row["birth_hill"]);rad=np.asarray(row["radii"])
    j,k=np.triu_indices(named,1)
    inside=np.any(np.linalg.norm(cart[j+1]-cart[k+1],axis=1)<=hill[j]+hill[k])
    j,k=np.triu_indices(len(rad),1)
    physical=np.any(np.linalg.norm(cart[j]-cart[k],axis=1)<=rad[j]+rad[k])
    records={}
    if not inside and not physical:
        for label,feedback in ((("active",True),("passive",False)) if num else (("active",True),)):
            methods=[track(row,m,feedback,horizon) for m in ("ias15","bs")]
            risk=[];types=[]
            for edge in (e for e in EDGES if e<=horizon):
                labels=[]
                for t in methods:
                    if t["conservation_max"]>2e-8: labels.append(None)
                    elif t["cause"] is None: labels.append("survived" if t["t"]+1e-8>=edge else None)
                    elif t["t"]+2*t["dt"]<edge:labels.append(t["cause"])
                    elif t["t"]-2*t["dt"]>edge:labels.append("survived")
                    else:labels.append(None)
                valid=labels[0]==labels[1]
                types.append(labels[0] if valid else None)
                risk.append(None if any(v is None for v in labels) or ("survived" in labels and not valid)
                            else int(labels[0]!="survived"))
            same=(methods[0]["cause"] is not None and methods[0]["cause"]==methods[1]["cause"]
                  and len(methods[0]["pairs"])==1 and methods[0]["pairs"]==methods[1]["pairs"]
                  and max(t["conservation_max"] for t in methods)<=2e-8)
            records[label]=dict(tracks=methods,known_any=risk,known_cause=types,
                                consensus_pair=methods[0]["pairs"][0] if same else None)
    return dict(**row,birth_event=bool(inside or physical),edges=[e for e in EDGES if e<=horizon],
                records=records,seconds=time.monotonic()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path);p.add_argument("--start",type=int,required=True);p.add_argument("--count",type=int,required=True)
    p.add_argument("--layouts",nargs="+",choices=("rocky","outer_giants","dense","spaced","excited"),default=["rocky","outer_giants"])
    p.add_argument("--members",type=int,nargs="+",default=[0,16]);p.add_argument("--horizon",type=int,choices=EDGES,default=64)
    p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    cases=[(i,l,n,a.horizon) for i in range(a.start,a.start+a.count) for l in a.layouts for n in a.members]
    tmp=a.output.with_suffix(".partial")
    with tmp.open("x") as f,ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(generate,cases):
            f.write(json.dumps(r,allow_nan=False)+"\n");f.flush()
    tmp.replace(a.output)
