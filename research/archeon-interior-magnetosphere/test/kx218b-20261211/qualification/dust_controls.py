"""Check both native cascade branches and distinguish dynamical escape from a bound halo."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"field_fork"))
from dust_field import DEFAULT_NATIVE,backend,step


def example(lum,mode):
    return dict(star=dict(mass_msun=1.,radius_rsun=1.,luminosity_lsun=lum,teff_k=5772.,wind_msun_per_yr=0.),
        diameter_edges_km=np.geomspace(1e-10,1e-4,15).tolist(),number_slope=[3.5]*14,density_g_cm3=3.,
        collision_mode=mode,dt_years=5.,populations=[
        dict(a_au=1.,e=.1,volatile_mass_fraction=.05,rock_metal_ice_fractions=[.9,.05,.05],mass_by_bin_msun=[1e-16]*14)],
        collision_probability_au2yr_inverse=[[3.2]],relative_speed_au_per_yr=[[.4]])


def audit(native):
    sp,_,_=backend(native)
    eccentric_anomaly=(np.arange(262144)+.5)*2*np.pi/262144
    max_native=0.;max_analytic=0.;cases=0
    for e in (0,.02,.4,.8,.995,.9999):
        radius=1-e*np.cos(eccentric_anomaly)
        for beta in (0.,.09,.24,.41,.49,.5,.513,.8,1.1):
            # Release with parent's velocity, then change only the central attraction.
            # Eccentric-anomaly samples have dt/dE proportional to r/a.
            energy=(1./radius-.5)-(1-beta)/radius
            reference=float(np.sum(radius[energy>=0])/np.sum(radius))
            measured=float(sp.leave_share(np.array(beta),np.array(e),False))
            exact=float(sp.unbound_share(beta,e))
            max_native=max(max_native,abs(measured-reference));max_analytic=max(max_analytic,abs(exact-reference))
            cases+=1
    if max_analytic>2e-5 or max_native>1/48+2e-5: raise ValueError("escape geometry outside integration error")
    out={}
    for mode in ("fragmentation","growth_and_fragmentation"):
        start=example(1.,mode);base=step(start,native)
        brighter=step(example(2.,mode),native)
        expected=2*np.asarray(base["beta"])
        luminosity_delta=np.max(abs(np.asarray(brighter["beta"])/expected-1))
        drag_delta=np.max(abs(np.asarray(brighter["per_year_drag"])/np.asarray(base["per_year_drag"])-2))
        esc=sum(base["unbound_mass_msun"])
        halo=sum(base["bound_halo_mass_msun"])
        # Intrinsic rate P=0 and absent wind isolate the PR sink. Native dust is
        # already bound at the start; the pressure loss is applied to new arrivals.
        quiet=example(1.,mode)
        quiet["collision_probability_au2yr_inverse"]=[[0.]]
        q=step(quiet,native)
        exact=np.array(quiet["populations"][0]["mass_by_bin_msun"])*np.exp(
                 -quiet["dt_years"]*np.array(q["per_year_drag"])[0])
        pr_delta=float(np.max(abs(exact-np.array(q["mass_by_bin_msun"])[0]))/exact.max())
        if luminosity_delta>1e-12 or drag_delta>1e-12 or pr_delta>2e-9 or min(esc,halo)<=0:
            raise ValueError(f"{mode}: invalid radiation/drag or no resolved pressure channels")
        split=example(1.,mode);split["dt_years"]/=2
        q1=step(split,native);split["populations"][0]["mass_by_bin_msun"]=q1["mass_by_bin_msun"][0]
        q2=step(split,native)
        split_l1=float(np.sum(abs(np.array(base["mass_by_bin_msun"])-q2["mass_by_bin_msun"]))/(14e-16))
        out[mode]=dict(unbound_msun=esc,bound_halo_msun=halo,pr_exponential_relative_error=pr_delta,
            two_half_step_bin_l1_over_start=split_l1,beta_luminosity_relative_error=float(luminosity_delta),
            drag_luminosity_scaling_error=float(drag_delta),mass_residual_msun=base["mass_residual_msun"],
            backend_sha256=base["native_sha256"])
    return dict(phase_samples=len(eccentric_anomaly),escape_cases=cases,
                energy_vs_native_max_probability_error=max_native,energy_vs_analytic_max_error=max_analytic,
                pressure_channels="unbound, bound halo, drag, gas",operators=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    p.add_argument("--native",type=Path,default=DEFAULT_NATIVE)
    a=p.parse_args();out=audit(a.native);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["energy_vs_native_max_probability_error"])
