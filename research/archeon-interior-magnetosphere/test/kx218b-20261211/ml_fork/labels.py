"""Generate independent short direct N-body labels, including censored, close-pass and contact cases."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import rebound as rb
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from features import PAIRS, features, rows

G=4*math.pi**2
MSUN=1.98847e30
AU=149597870700.


def example(seed, horizon):
    rng=np.random.default_rng(seed)
    sim=rb.Simulation(); sim.G=G
    star=rng.uniform(.55,1.40)
    sim.add(m=star)
    regimes=("rock","small","giant")
    regime=regimes[seed%3]
    q=10**rng.uniform(-7.3,-4.8,3)
    if regime=="small":q[rng.integers(3)] = 10**rng.uniform(-19,-8)
    if regime=="giant":q[rng.integers(3)] = 10**rng.uniform(-4.7,-2.5)
    mass=star*q
    giant=q>2e-5
    rho=np.where(giant,rng.uniform(.45,1.7,3),rng.uniform(2.5,4.8,3))*1000
    radius=(3*mass*MSUN/(4*np.pi*rho))**(1/3)/AU
    a0=10**rng.uniform(-.45,.55)
    a=a0*np.cumprod([1.,rng.uniform(1.04,1.48),rng.uniform(1.04,1.48)])
    for k in range(3):
        sim.add(primary=sim.particles[0],m=mass[k],r=radius[k],a=a[k],e=rng.uniform(.003,.16),
                inc=rng.uniform(.001,.045),omega=rng.uniform(0,2*np.pi),Omega=rng.uniform(0,2*np.pi),
                M=rng.uniform(0,2*np.pi))
    # Stratified importance sample for rare events. Keep its metrics separate from ordinary starts.
    encounter = (seed//3)%2==0
    if encounter:
        j,k=rng.choice(3,2,replace=False)
        h,b=sim.particles[int(j)+1],sim.particles[int(k)+1]
        S=h.r+b.r
        scale=max(S,1.98*radius[k]*(mass[j]/mass[k])**(1/3)) if giant[j] and not giant[k] else S
        peri=rng.uniform(.18,2.0)*scale
        mu=G*(h.m+b.m); u=rng.uniform(.015,.24)*np.sqrt(G*star/a0)
        ecc=1+peri*u*u/mu
        start=max(8*scale,peri*4)
        l=peri*(1+ecc); f=-math.acos(np.clip((l/start-1)/ecc,-1,1))
        theta=rng.uniform(0.,2*np.pi); tilt=rng.uniform(-.18,.18)
        one=np.array([math.cos(theta),math.sin(theta),0.])
        two=np.array([-math.sin(theta)*math.cos(tilt),math.cos(theta)*math.cos(tilt),math.sin(tilt)])
        b.xyz=np.array(h.xyz)+start*(one*math.cos(f)+two*math.sin(f))
        b.vxyz=np.array(h.vxyz)+math.sqrt(mu/l)*(-one*math.sin(f)+two*(ecc+math.cos(f)))
    initial=rows(sim)
    if any(b["a"]<=0 or b["e"]>=1 for b in initial):
        return None
    order=sorted(range(3),key=lambda k:initial[k]["a"])
    damping=(seed//6)%2==0
    p0=2*np.pi*np.sqrt(initial[order[0]]["a"]**3/(G*(star+mass[order[0]])))
    tau=p0*10**rng.uniform(2.,4.) if damping else np.inf
    data,period=features([initial[k] for k in order],star,G,[tau]*3)
    result=[]
    # IAS15 resolves the actual relative passage with physical radii. Only the candidate
    # sphere is enlarged for giant/rock pairs; exterior pericentres are classified below.
    for j in range(3):
        if giant[j]:
            scale=[1.98*radius[k]*(mass[j]/mass[k])**(1/3) for k in range(3) if not giant[k]]
            sim.particles[j+1].r=max([radius[j],*scale])
    def collide(ptr,c):
        s=ptr.contents
        j,k=c.p1-1,c.p2-1
        if min(j,k)<0 or result:return 0
        p,b=s.particles[j+1],s.particles[k+1]
        r=np.array(b.xyz)-p.xyz;v=np.array(b.vxyz)-p.vxyz
        rv=r@v
        if rv>=0:return 0
        mu=s.G*(p.m+b.m); h2=np.dot(np.cross(r,v),np.cross(r,v)); eps=v@v/2-mu/np.linalg.norm(r)
        peri=h2/(mu*(1+math.sqrt(max(0.,1+2*eps*h2/mu**2))))
        surface=radius[j]+radius[k]
        if peri<=surface:typ=1
        elif giant[j]!=giant[k]:
            host,victim=(j,k) if giant[j] else (k,j)
            scale=1.98*radius[victim]*(mass[host]/mass[victim])**(1/3)
            if peri*(1+max(0.,eps)*peri/mu)**(1/3)>=scale:return 0
            typ=2
        else:return 0
        pair=PAIRS.index(tuple(sorted([order.index(j),order.index(k)])))
        result.append((pair,typ,peri/surface,math.sqrt(max(0.,2*eps)),s.t))
        s.stop();return 0
    sim.integrator="ias15"; sim.collision="direct"; sim.collision_resolve=collide
    sim.dt=period/100
    sim.exit_max_distance=50*a0
    escaped=False
    stop=horizon*period
    # Operator-split controlled e/i friction in the label generator (known analytic timescale).
    # Use dimensionless clocks in the sample; the registered field supplies its own damping.
    try:
        while sim.t<stop and not result:
            before=sim.t
            sim.integrate(min(stop,before+4*period) if damping else stop)
            if damping and not result:
                factor=math.exp(-(sim.t-before)/tau)
                for p in list(sim.particles)[1:]:
                    o=p.orbit(primary=sim.particles[0])
                    if o.a<=0 or o.e>=1:continue
                    modified=rb.Particle(simulation=sim,primary=sim.particles[0],m=p.m,a=o.a,e=o.e*factor,
                                         inc=o.inc*factor,Omega=o.Omega,omega=o.omega,M=o.M)
                    p.xyz=modified.xyz;p.vxyz=modified.vxyz
                sim.reset_integrator()
    except rb.Escape:
        escaped=True
    pair,typ,peri,vinf,t=result[0] if result else (-1,0,0.,0.,sim.t)
    return data, max(t/period,1e-10),pair,typ,np.min(q),np.max(q),regime,encounter,escaped,peri,vinf/(2*np.pi*initial[order[0]]["a"]/period)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path);parser.add_argument("--count",type=int,default=2400)
    parser.add_argument("--orbits",type=float,default=40.);parser.add_argument("--start",type=int,default=0)
    a=parser.parse_args(); all_rows=[]; seeds=[]; t=time.monotonic()
    for seed in range(a.start,a.start+a.count):
        row=example(seed,a.orbits)
        if row:
            all_rows.append(row);seeds.append(seed)
    columns=list(zip(*all_rows))
    print(json.dumps(dict(rows=len(seeds),events=int(np.count_nonzero(columns[3])),seconds=time.monotonic()-t)),flush=True)
    with a.output.open("xb") as f:
        np.savez_compressed(f,seed=seeds,x=np.stack(columns[0]),time=columns[1],pair=columns[2],kind=columns[3],
                            qmin=columns[4],qmax=columns[5],regime=columns[6],encounter=columns[7],escape=columns[8],
                            peri=columns[9],vinf=columns[10],horizon=a.orbits,rebound=rb.__version__)
if __name__=="__main__":main()
