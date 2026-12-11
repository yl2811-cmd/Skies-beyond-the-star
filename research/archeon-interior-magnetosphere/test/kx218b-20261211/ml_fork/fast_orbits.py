"""Orbit-averaged heliocentric propagation for the learned path, without REBOUND integration."""
import math
import numpy as np
from scipy.linalg import expm

_nodes,_weights=np.polynomial.legendre.leggauss(40)
_psi=(_nodes+1)*math.pi/2


def secular(elements,mass,star,grav,dt):
    """First-order Laplace–Lagrange propagation. Hill softening regularizes overlapping guiding centres."""
    if len(mass)<2:return {}
    a,e,i,peri,node=np.asarray(elements).T
    n=np.sqrt(grav*(star+mass)/a**3)
    alpha=np.minimum.outer(a,a)/np.maximum.outer(a,a)
    soft=((mass[:,None]+mass)/(3*star))**(1/3)
    den=(1+alpha[:,:,None]**2-2*alpha[:,:,None]*np.cos(_psi)+soft[:,:,None]**2)**-1.5
    b1=den@(_weights*np.cos(_psi)); b2=den@(_weights*np.cos(2*_psi))
    coeff=.25*n[:,None]*(mass[None,:]/(star+mass)[:,None])*alpha*np.where(a[:,None]<a,alpha,1)
    np.fill_diagonal(coeff,0.)
    first=coeff*b1; A=-coeff*b2; B=first.copy()
    np.fill_diagonal(A,first.sum(1));np.fill_diagonal(B,-first.sum(1))
    ecc=expm(1j*dt*A)@(e*np.exp(1j*peri))
    inc=expm(1j*dt*B)@(i*np.exp(1j*node))
    return [(abs(z),abs(w),np.angle(z),np.angle(w)) for z,w in zip(ecc,inc)]


def drift(sim,end,solid_names):
    """Advance mean anomalies, with a secular kick for coherent bodies. Preserve inertial centre and momentum."""
    dt=end-sim.t
    if dt<=0:return
    import rebound
    star=sim.particles[0]
    mass=np.array([p.m for p in sim.particles])
    x=np.array([p.xyz for p in sim.particles]);v=np.array([p.vxyz for p in sim.particles])
    cm=mass@x/mass.sum(); cv=mass@v/mass.sum()
    el=[p.orbit(primary=star) for p in list(sim.particles)[1:]]
    ids=[k for k,o in enumerate(el,1) if k in solid_names and o.a>0 and o.e<1]
    new=secular([[el[k-1].a,el[k-1].e,el[k-1].inc,el[k-1].pomega,el[k-1].Omega] for k in ids],
                mass[ids],star.m,sim.G,dt)
    secular_by_id=dict(zip(ids,new))
    for k,o in enumerate(el,1):
        p=sim.particles[k]
        if o.a<=0 or o.e>=1:
            # Use the hyperbolic Kepler anomaly when the osculating orbit is unbound.
            n=math.sqrt(sim.G*(star.m+p.m)/abs(o.a)**3)
            e,inc,peri,node=o.e,o.inc,o.pomega,o.Omega
        else:
            n=math.sqrt(sim.G*(star.m+p.m)/o.a**3)
            e,inc,peri,node=secular_by_id.get(k,(o.e,o.inc,o.pomega,o.Omega))
            if e>=1 or inc>=math.pi:
                raise ValueError("secular update outside bound orbit regime")
        placed=rebound.Particle(simulation=sim,primary=star,m=p.m,a=o.a,e=e,inc=inc,Omega=node,
            omega=peri-node,M=o.M+n*dt+o.pomega-peri)
        p.xyz=placed.xyz;p.vxyz=placed.vxyz
    dx=cm+cv*dt-mass@np.array([p.xyz for p in sim.particles])/mass.sum()
    dv=cv-mass@np.array([p.vxyz for p in sim.particles])/mass.sum()
    for p in sim.particles:
        p.xyz=np.array(p.xyz)+dx;p.vxyz=np.array(p.vxyz)+dv
    sim.t=end
