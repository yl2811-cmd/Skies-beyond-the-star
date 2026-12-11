"""Elliptic Kepler flow for dimensionless heliocentric states and signed time intervals."""
import numpy as np


def kepler(state,mu,dt):
    """Elliptic f,g flow of any broadcastable collection of six-vectors and signed times."""
    r0=state[...,:3];v0=state[...,3:];r=np.linalg.norm(r0,axis=-1)
    a=1/(2/r-np.sum(v0*v0,axis=-1)/mu)
    if np.any(a<=0):raise ValueError("unbound orbit in the analytic step")
    n=np.sqrt(mu/a**3);c0=1-r/a;s0=np.sum(r0*v0,axis=-1)/np.sqrt(mu*a)
    M=(n*dt+np.pi)%(2*np.pi)-np.pi
    E=M.copy()
    for _ in range(10):
        s=np.sin(E);c=np.cos(E)
        residual=E-c0*s+s0*(1-c)-M
        change=residual/(1-c0*c+s0*s)
        E-=change
        if np.max(np.abs(change))<2e-14:break
    s=np.sin(E);one_minus_c=2*np.sin(E/2)**2
    f=1-(a/r)*one_minus_c;g=((1-c0)*s+s0*one_minus_c)/n
    p=f[...,None]*r0+g[...,None]*v0;radius=np.linalg.norm(p,axis=-1)
    fdot=-np.sqrt(mu*a)*s/(radius*r);gdot=1-a*one_minus_c/radius
    return np.concatenate((p,fdot[...,None]*r0+gdot[...,None]*v0),axis=-1)
