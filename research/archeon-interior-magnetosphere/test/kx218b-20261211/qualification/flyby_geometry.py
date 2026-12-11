"""Follow natural Hill entries to first periapse or finite-radius contact in the full stellar system."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from orbit_pilot import at_time,relative_error

AU=149597870700.
MSUN=1.98847e30


def passage(row):
    mass=np.asarray(row["mass"])
    initial=np.asarray(row["final_state"])
    j,k=row["pair"]
    family=row["family"]
    giant={3} if family=="giant_rock" else {2,3} if family=="giant_giant" else set()
    rng=np.random.default_rng(row["id"]+804)
    # Absolute scales are physical inputs for this experiment. Record them; there
    # is no universal q->radius conversion for an unknown star or material.
    stellar=float(rng.uniform(.65,1.30));axis=float(10**rng.uniform(-.7,.4))
    radii=[695700000./(AU*axis)]+[(71492000.*rng.uniform(.75,1.3) if n in giant else
                (3*q*stellar*MSUN/(4*np.pi*rng.uniform(2400.,4800.)))**(1/3))/(AU*axis) for n,q in enumerate(mass[1:],1)]
    surface=radii[j]+radii[k]
    hill=row["birth_hill"][j-1]+row["birth_hill"][k-1]
    d=initial[k,:3]-initial[j,:3];v=initial[k,3:]-initial[j,3:]
    mu=mass[j]+mass[k]
    h=np.cross(d,v);energy=v@v/2-mu/np.linalg.norm(d)
    conic=float(h@h/(mu*(1+np.sqrt(max(0,1+2*energy*(h@h)/mu**2)))))
    frame=dict(id=row["id"],family=family,pair=[j,k],giant_rock=len({j,k}&giant)==1,
               stellar_mass_msun=stellar,stellar_radius_rsun=1.,inner_axis_au=axis,radii=radii,
               pair_mass_ratio=min(mass[j],mass[k])/max(mass[j],mass[k]),
               surface=surface,hill=hill,opening_distance=float(np.linalg.norm(d)),relative_position=d.tolist(),
               relative_velocity=v.tolist(),mu=float(mu),conic_peri=conic)
    if d@v>=0 or np.linalg.norm(d)<=surface:
        return dict(**frame,status="not_an_incoming_exterior_passage")
    def rhs(t,flat):
        s=flat.reshape(4,6)
        delta=s[None,:,:3]-s[:,None,:3]
        dsq=np.einsum("ijk,ijk->ij",delta,delta)
        np.fill_diagonal(dsq,np.inf)
        acc=np.einsum("ijk,ij,j->ik",delta,dsq**-1.5,mass)
        return np.column_stack((s[:,3:],acc)).ravel()
    def peri(t,y):
        s=y.reshape(4,6)
        return (s[k,:3]-s[j,:3])@(s[k,3:]-s[j,3:])
    def contact(t,y):
        s=y.reshape(4,6)
        return np.linalg.norm(s[k,:3]-s[j,:3])-surface
    others=[(a,b) for a in range(4) for b in range(a+1,4) if (a,b)!=(j,k)]
    def competing(t,y):
        s=y.reshape(4,6)
        return min(np.linalg.norm(s[b,:3]-s[a,:3])/(radii[a]+radii[b])-1 for a,b in others)
    if competing(0,initial.ravel())<=0:return dict(**frame,status="competing_contact_at_start")
    peri.terminal=True;peri.direction=1
    contact.terminal=True;contact.direction=-1
    competing.terminal=True;competing.direction=-1
    sol=solve_ivp(rhs,(0,2*row["inner_period"]),initial.ravel(),method="DOP853",events=(contact,peri,competing),
                  rtol=5e-13,atol=1e-14,max_step=row["inner_period"]/256)
    if not sol.success or not any(len(a) for a in sol.t_events):
        return dict(**frame,status="unresolved_within_two_periods")
    if len(sol.t_events[2]):return dict(**frame,status="competing_contact")
    t=float(sol.t[-1]);s=sol.y[:,-1].reshape(4,6)
    other,drift=at_time(mass,initial,t,1e-13)
    err=relative_error(s,other)
    r=s[k,:3]-s[j,:3];w=s[k,3:]-s[j,3:]
    rr=other[k,:3]-other[j,:3];ww=other[k,3:]-other[j,3:]
    hit=bool(len(sol.t_events[0]))
    residual=(abs(np.linalg.norm(rr)/surface-1) if hit else abs(rr@ww)/(np.linalg.norm(rr)*np.linalg.norm(ww)))
    qualified=err<2e-6 and drift<2e-8 and residual<2e-5
    return dict(**frame,status="qualified" if qualified else "numerical_disagreement",event="surface_contact" if hit else "exterior_periapse",
                event_distance=float(np.linalg.norm(r)),event_speed=float(np.linalg.norm(w)),event_time=t,
                event_position=r.tolist(),event_velocity=w.tolist(),state_error=err,root_error=float(residual),
                material_label=None,conservation_error=drift)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    p.add_argument("inputs",nargs="+",type=Path);p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    rows=[r for path in a.inputs for r in map(json.loads,path.read_text().splitlines()) if r["mask"]["pair"]]
    if len(set(r["id"] for r in rows))!=len(rows) or a.output.exists(): raise ValueError("repeated inputs or output")
    tmp=a.output.with_suffix(".partial")
    with tmp.open("x") as f,ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(passage,rows): f.write(json.dumps(r,allow_nan=False)+"\n")
    tmp.replace(a.output)
