"""Propagate all named planets with canonical secular modes and optional learned frequency corrections."""
import numpy as np
from numpy.polynomial.legendre import leggauss


SCHEMA="kx218b-secular-modes-v1"
X,W=leggauss(128)
PHI=np.pi*(X+1)


def initial(cfg):
    b=sorted(cfg["bodies"],key=lambda x:x["a_au"])
    a,e,i,O,w,M,q=np.array([[r[k] for r in b] for k in
                        ("a_au","e","inc_rad","node_rad","omega_rad","M_rad","mass_msun")])
    star=cfg["star"]["mass_msun"]
    if not np.isfinite(np.r_[a,e,i,O,w,M,q,star]).all() or min(a)<=0 or not (star>0 and min(q)>0):
        raise ValueError("non-finite or non-positive orbit input")
    if np.any((e<0)|(e>=1)|(i<0)|(i>np.pi)) or np.any(np.diff(a)<=0):
        raise ValueError("secular theory needs bound radially distinct planets")
    return a,q/star,np.c_[a,e*np.cos(O+w),e*np.sin(O+w),np.sin(i/2)*np.cos(O),np.sin(i/2)*np.sin(O),O+w+M]


def canonical(orbit):
    ecc=orbit[...,1]+1j*orbit[...,2];inc=orbit[...,3]+1j*orbit[...,4]
    g=np.sqrt(np.maximum(0.,1-abs(ecc)**2))
    return np.stack((ecc*np.sqrt(2/(1+g)),2*inc*np.sqrt(g)),axis=-2)


def secular_basis(a,q,orb,relativity=0.):
    """First-order mass, second-order eccentricity/inclination disturbing function. Time unit is inner P."""
    x=a/a[0];n=len(a)
    mean_motion=2*np.pi*np.sqrt((1+q)/(1+q[0])/x**3)
    angular=q*np.sqrt(x/(1+q))
    root=np.sqrt(angular)
    mat=np.zeros((2,n,n));ratio=np.minimum(x[:,None],x[None,:])/np.maximum(x[:,None],x[None,:])
    for j,k in zip(*np.triu_indices(n,1)):
        alpha=ratio[j,k]
        kernel=W/(1+alpha**2-2*alpha*np.cos(PHI))**1.5
        first=kernel@np.cos(PHI);second=kernel@np.cos(2*PHI)
        # Symmetric pair weights preserve the orbital angular momentum deficit.
        lam=angular[j]*mean_motion[j]*q[k]/(4*(1+q[j]))*alpha**2
        for ix,other in ((j,k),(k,j)):
            mat[0,ix,ix]+=lam*first/angular[ix]
            mat[1,ix,ix]-=lam*first/angular[ix]
        mat[0,j,k]=mat[0,k,j]=-lam*second/(root[j]*root[k])
        mat[1,j,k]=mat[1,k,j]=lam*first/(root[j]*root[k])
    e=np.linalg.norm(orb[:,1:3],axis=1)
    mat[0,np.arange(n),np.arange(n)]+=3*mean_motion*relativity/(x*(1-e**2))
    freq,vec=np.linalg.eigh(mat)
    C=canonical(orb)*root
    modes=np.einsum("cbm,cb->cm",vec,C)
    return freq,vec,modes,root,mean_motion


def mode_features(a,q,orb,freq,vec,channel):
    n=len(a);p=(a/a[0])**1.5
    ecc=np.linalg.norm(orb[:,1:3],axis=1)
    inc=2*np.arcsin(np.clip(np.linalg.norm(orb[:,3:5],axis=1),0,1))
    gaps=np.diff(np.log(p))
    period=p[1:]/p[:-1]
    resonances=np.array([1.25,4/3,1.5,5/3,2.,2.5,3.])
    det=np.min(np.abs(np.log(period[:,None]/resonances)),axis=1)
    sep=np.r_[gaps[0],np.minimum(gaps[:-1],gaps[1:]),gaps[-1]]
    near=np.r_[det[0],np.minimum(det[:-1],det[1:]),det[-1]]
    sorted_f=np.sort(np.abs(freq));other=abs(freq[:,None]-freq[None,:]);np.fill_diagonal(other,np.inf)
    prop=vec*vec
    return np.stack([np.r_[channel,np.log10(max(abs(freq[j]),1.e-12)),np.log10(max(other[j].min(),1.e-12)),
                    np.sum(prop[:,j]**2),prop[:,j]@np.log10(q),prop[:,j]@np.log(p),prop[:,j]@ecc**2,
                    prop[:,j]@inc**2,prop[:,j]@sep,prop[:,j]@np.log10(near+.001),np.log10(q.max()),
                    np.log10(q.sum()),np.log(p[-1]),ecc.max(),inc.max(),np.log10(max(sorted_f[-1],1e-12))]
                    for j in range(n)])


def reconstruct(orb,mean_motion,root,vec,modes,freq,times,mean_correction=None):
    evolved=modes[None,:,:]*np.exp(1j*np.asarray(times)[:,None,None]*freq[None,:,:])
    z=np.einsum("cbm,tcm->tcb",vec,evolved)/root
    power=abs(z[:,0])**2
    if np.any(power>=2):raise ValueError("secular extrapolation outside elliptic domain")
    ecc=z[:,0]*np.sqrt(1-power/4)
    inc=z[:,1]/(2*np.sqrt(1-power/2))
    if np.any(abs(inc)>1):raise ValueError("secular extrapolation outside inclination domain")
    rate=mean_motion if mean_correction is None else mean_motion*(1+mean_correction)
    lon=orb[None,:,5]+np.asarray(times)[:,None]*rate
    a=np.broadcast_to(orb[:,0],lon.shape)
    return np.stack([a,ecc.real,ecc.imag,inc.real,inc.imag,lon],axis=-1)


def cartesian(orbits):
    a,h,k,u,v,lon=np.moveaxis(orbits,-1,0)
    ecc=np.hypot(h,k);inc=2*np.arcsin(np.hypot(u,v));node=np.arctan2(v,u);peri=np.arctan2(k,h)
    arg=peri-node;M=(lon-peri+np.pi)%(2*np.pi)-np.pi
    E=M.copy()
    for _ in range(10):E-=(E-ecc*np.sin(E)-M)/(1-ecc*np.cos(E))
    x=a*(np.cos(E)-ecc);y=a*np.sqrt(1-ecc**2)*np.sin(E)
    xx=x*np.cos(arg)-y*np.sin(arg);yy=x*np.sin(arg)+y*np.cos(arg)
    return np.stack([xx*np.cos(node)-yy*np.sin(node)*np.cos(inc),xx*np.sin(node)+yy*np.cos(node)*np.cos(inc),
                     yy*np.sin(inc)],axis=-1)


def run(cfg,years,predictor=None):
    a,q,orb=initial(cfg);mass=cfg["star"]["mass_msun"]
    solar_gm_day=1.3271244004127942e11*86400**2/149597870.7**3
    yr0=2*np.pi*np.sqrt(a[0]**3/(solar_gm_day*mass*(1+q[0])))/365.25
    gr=cfg.get("forces","newtonian")=="solar_1pn"
    gamma=1.3271244004127942e11*mass/(a[0]*149597870.7*299792.458**2) if gr else 0.
    freq,vec,modes,root,n=secular_basis(a,q,orb,gamma)
    if predictor is not None:
        for channel in range(2):
            f=mode_features(a,q,orb,freq[channel],vec[channel],channel)
            delta=predictor(f)
            freq[channel]*=np.exp(delta)
    values=reconstruct(orb,n,root,vec,modes,freq,np.asarray(years)/yr0)
    return values,cartesian(values),freq*206264.806247/yr0
