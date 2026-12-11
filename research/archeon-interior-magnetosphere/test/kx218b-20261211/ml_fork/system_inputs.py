"""Causal one-inner-orbit features for a whole system, including gravitational feedback from finite disk members."""
import numpy as np
import rebound
from deep_clock import SCHEMA as PARENT_SCHEMA
from orbit_pilot import new_sim


def system_inputs(row,feedback):
    mass=np.asarray(row["mass"],float).copy()
    count=row["named"];members=row["nfield"]
    field_mass=mass[count+1:].copy()
    if not feedback:mass[count+1:]=0.
    sim=new_sim(mass,row["cartesian"])
    if not feedback:sim.N_active=count+1
    sim.rotate(rebound.Rotation.to_new_axes(newz=sim.angular_momentum()))
    nt=16;period=row["period"]
    series=np.empty((count,nt,9))
    for t,sample in enumerate(np.linspace(0,period,nt)):
        sim.integrate(sample)
        for i,p in enumerate(list(sim.particles)[1:count+1]):
            o=p.orbit(primary=sim.particles[0])
            if o.a<=0 or o.e>=1:raise ValueError("unbound named body during feature observation")
            series[i,t]=[o.a,o.e,o.inc,np.cos(o.Omega),np.sin(o.Omega),np.cos(o.pomega),
                         np.sin(o.pomega),np.cos(o.theta),np.sin(o.theta)]
    # Keep every named body's initial radial rank; do not pick the most unstable trio first.
    trios=np.zeros((count-2,nt,41),np.float32)
    local=np.zeros((count-2,8),np.float32)
    rh=np.asarray(row["birth_hill"])
    for j in range(count-2):
        a0=series[j,0,0]
        trios[j,:,0]=np.linspace(0,1,nt)/a0**1.5
        for k in range(3):
            z=8+9*k
            trios[j,:,z:z+9]=series[j+k]
            trios[j,:,z]/=a0
        trios[j,:,35:38]=mass[j+1:j+4]
        gap=(np.diff(series[j:j+3,-1,0])-series[j:j+2,-1,0]*series[j:j+2,-1,1]-
             series[j+1:j+3,-1,0]*series[j+1:j+3,-1,1])/(rh[j:j+2]+rh[j+1:j+3])
        local[j]=[*np.log10(mass[j+1:j+4]),*np.arcsinh(gap),np.log(a0),
                  np.log(series[j+2,-1,0]/a0),float(series[j:j+3,-1,2].mean())]
    coords=np.array([[*p.xyz,*p.vxyz] for p in sim.particles])
    j,k=np.triu_indices(count,k=1)
    dx=coords[j+1,:3]-coords[k+1,:3];dv=coords[j+1,3:]-coords[k+1,3:]
    dist=np.linalg.norm(dx,axis=1);speed=np.linalg.norm(dv,axis=1)
    hill=rh[j]+rh[k];a,e,inc=series[:,-1,:3].T
    physical=np.asarray(row["radii"])
    pair=np.column_stack([np.log10(mass[j+1]),np.log10(mass[k+1]),np.log(dist/hill),
        np.arcsinh((a[k]*(1-e[k])-a[j]*(1+e[j]))/hill),np.log(speed/np.sqrt((mass[j+1]+mass[k+1])/hill)),
        np.sum(dx*dv,axis=1)/np.maximum(dist*speed,1e-30),np.log(a[k]/a[j]),e[j],e[k],inc[j],inc[k],k-j,
        np.log((physical[j+1]+physical[k+1])/hill)])
    disk=[p.orbit(primary=sim.particles[0]) for p in list(sim.particles)[count+1:]]
    if members:
        rms_e=float(np.sqrt(np.average([p.e**2 for p in disk],weights=field_mass)))
        rms_i=float(np.sqrt(np.average([p.inc**2 for p in disk],weights=field_mass)))
    else:rms_e=rms_i=0.
    stock=field_mass.sum()
    field_to_rock=stock/mass[1:row["nrock"]+1].sum()
    system=np.array([np.log(count),count-row["nrock"],np.log1p(members),field_to_rock*feedback,
                     field_to_rock,rms_e,rms_i,np.log(a[-1]/a[0]),float(e.mean()),float(inc.mean()),
                     float(np.log(physical[0])),float(np.mean(physical[1:count+1]/rh)),
                     float(physical[count+1:].mean()) if members else 0.])
    return trios,local,pair.astype(np.float32),system.astype(np.float32)
