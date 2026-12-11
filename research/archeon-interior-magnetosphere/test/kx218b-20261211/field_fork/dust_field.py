"""Use the native KX218 statistical dust solver with an explicitly specified star and size inventory."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

DEFAULT_NATIVE=(Path.home()/"Library/Application Support/SKBS/KX218-supply-tilt-20261204/hybrid/"
                "sandbox-native-a7/KX218/model/test/solver")


def backend(folder):
    folder=folder.resolve()
    if not (folder/"soup_f216.py").is_file(): raise ValueError("native dust solver directory missing")
    sys.path[:0]=[str(folder),str(folder.parents[1])]
    import soup_f216 as sp
    import grow_f216 as gw
    import psim_genesis as genesis
    if Path(sp.__file__).resolve().parent!=folder:raise ValueError("another native dust backend is already imported")
    return sp,gw,genesis


def step(request,folder=DEFAULT_NATIVE):
    sp,gw,g=backend(folder)
    star=request["star"]
    stellar=np.asarray([star[k] for k in ("mass_msun","radius_rsun","luminosity_lsun","teff_k","wind_msun_per_yr")],float)
    if not np.isfinite(stellar).all() or min(stellar[:4])<=0 or stellar[-1]<0:
        raise ValueError("invalid stellar parameters")
    mstar,rs,lum,teff,wind=stellar
    par={**sp.DEFAULTS,**gw.DEFAULTS,"activity_wind":True,"mie_qpr":True}
    # The caller chooses the field collision branch and supplies its physical inputs.
    grow=request["collision_mode"]=="growth_and_fragmentation"
    if not grow and request["collision_mode"]!="fragmentation": raise ValueError("unknown collision branch")
    par["soup_grow"]=grow
    edges=np.asarray(request["diameter_edges_km"],float)
    q=np.asarray(request["number_slope"],float)
    rho=float(request["density_g_cm3"])
    dt=float(request["dt_years"])
    if not np.isfinite(np.r_[edges,q,rho,dt]).all() or min(rho,dt,edges.min())<=0 or len(edges)<2 or (
            np.diff(edges)<=0).any() or len(q)!=len(edges)-1: raise ValueError("invalid size grid or timestep")
    grid=sp.GridSFD(edges,q,rho*1000*math.pi/6*1e9/sp.MSUN_KG,sp.AU_M/1000)
    cells=request["populations"]
    mass=np.array([r["mass_by_bin_msun"] for r in cells],float)
    a=np.asarray([r["a_au"] for r in cells]);ecc=np.asarray([r["e"] for r in cells])
    volatile=np.asarray([r["volatile_mass_fraction"] for r in cells])
    carriers=np.asarray([r["rock_metal_ice_fractions"] for r in cells])
    p=np.asarray(request["collision_probability_au2yr_inverse"],float)
    v=np.asarray(request["relative_speed_au_per_yr"],float)
    if (not len(cells) or mass.shape!=(len(cells),grid.nb) or np.any(mass<0) or (a<=0).any() or
            np.any((ecc<0)|(ecc>=1)) or np.any((volatile<0)|(volatile>1)) or
            carriers.shape!=(len(cells),3) or np.any(carriers<0) or not np.allclose(carriers.sum(1),1) or
            p.shape!=(len(a),len(a)) or p.shape!=v.shape or np.any(p<0) or np.any(v<0) or
            not np.isfinite(np.concatenate([x.ravel() for x in (mass,a,ecc,volatile,carriers,p,v)])).all()):
        raise ValueError("invalid population inventory or supplied encounter rates")
    if not np.allclose(p,p.T) or not np.allclose(v,v.T): raise ValueError("encounter geometry must be symmetric")
    sk=sp.sinks(grid,a,ecc,dict(L=lum,R=rs,Teff=teff,radiation=dict(mdot_msun_yr=wind)),
                mstar,g.G,par,rho,mixture=(["SiO2","Fe_m","H2O_s"],carriers))
    lc=sp.law_consts(g,par["soup_cstar"],par,rho)
    if grow:
        k=gw.Kernel3(grid,lc,par,grow=True)
        final,lost,info=gw.cascade3(mass,grid.mmean,p,v,k,dt,sk,volatile,par)
    else:
        k=sp.Kernel2(grid,lc,par)
        final,lost,info=sp.cascade2(mass,grid.mmean,p,v,k,dt,sk,volatile,par)
    esc=np.asarray(info["blow_unbound"])
    halo=np.maximum(0.,lost["blow"]-esc)
    balance=float(final.sum()+sum(np.sum(x) for x in lost.values())-mass.sum())
    if not np.isfinite(final).all() or (final<0).any() or abs(balance)>1e-10*max(mass.sum(),1e-300):
        raise ArithmeticError("dust step failed its inventory check")
    return dict(mass_by_bin_msun=final.tolist(),unbound_mass_msun=esc.tolist(),bound_halo_mass_msun=halo.tolist(),
                drag_mass_msun=lost["drag"].tolist(),gas_loss_msun=lost["gas"].tolist(),mass_residual_msun=balance,
                beta=sk["beta"].tolist(),unbound_arrival_share=sk["ub_unbound"].tolist(),
                per_year_drag=sk["ldrag"].tolist(),collision_mode=request["collision_mode"],
                native_sha256={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                               for m in (sp,gw,g,sp.SB)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("request",type=Path)
    p.add_argument("--native",type=Path,default=DEFAULT_NATIVE)
    a=p.parse_args();print(json.dumps(step(json.loads(a.request.read_text()),a.native),allow_nan=False))
