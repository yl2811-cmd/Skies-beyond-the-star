"""SPOCK pooled features from one inexpensive osculating state plus physical encounter context."""
import itertools
import numpy as np

PAIRS = ((0,1),(1,2),(0,2))
EXTRA = 3*4+3*4


def features(bodies, star, grav, tau_e=None):
    """Each input row contains heliocentric osculating elements and Cartesian vectors in AU and years."""
    m = np.array([b["m"] for b in bodies])
    if not np.isfinite(star) or star <= 0 or not np.all(np.isfinite(m) & (m > 0)):
        raise ValueError("features require a positive finite star and physical body masses")
    a,e,i,w,n,M,r = np.array([[b[k] for b in bodies] for k in ("a","e","inc","pomega","Omega","M","r")])
    log = lambda x: np.log10(np.maximum(x,1e-12))
    mean = np.r_[a/a[0], log(e), log(i), np.sin(w),np.cos(w),np.sin(n),np.cos(n)]
    period = 2*np.pi*np.sqrt(a[0]**3/(grav*(star+m[0])))
    tau = np.asarray(tau_e if tau_e is not None else [np.inf]*3)
    extra = list(np.r_[log(r/a),np.cos(M),np.sin(M), np.log10(1+1e5*period/tau)])
    for j,k in PAIRS:
        dx = np.array(bodies[j]["x"])-bodies[k]["x"]
        dv = np.array(bodies[j]["v"])-bodies[k]["v"]
        hill = .5*(a[j]+a[k])*((m[j]+m[k])/(3*star))**(1/3)
        gap = abs(a[j]-a[k])-a[j]*e[j]-a[k]*e[k]
        extra.extend([np.arcsinh(gap/hill), log(np.linalg.norm(dx)/hill),
                      log(np.linalg.norm(dv)/np.sqrt(grav*star/a[0])),
                      np.dot(dx,dv)/max(np.linalg.norm(dx)*np.linalg.norm(dv),1e-30)])
    return np.r_[np.log10(m/star),mean,np.zeros(21),extra].astype("float32"),period


def rows(sim, names=None, kinds=None):
    star=sim.particles[0]
    result=[]
    for idx,p in enumerate(list(sim.particles)[1:]):
        o=p.orbit(primary=star)
        name=names[idx] if names is not None else str(idx)
        result.append(dict(name=name,kind=kinds[idx] if kinds is not None else "rock",m=p.m,r=p.r,
            x=(np.asarray(p.xyz)-star.xyz).tolist(),v=(np.asarray(p.vxyz)-star.vxyz).tolist(),
            a=o.a,e=o.e,inc=o.inc,pomega=o.pomega,Omega=o.Omega,M=o.M))
    return result
