"""Table-I conditional rubble-pile response and its explicitly approximate similarity mapping."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit,softmax

EARTH_RADIUS_KM=6371.
EARTH_MASS_KG=5.9722e24
G_KM=6.67430e-20
DOI="10.1006/icar.1998.5954"


def design(q,v,theta):
    q,v,theta=np.broadcast_arrays(q,v,theta)
    # Dimensionless perigee in Earth radii and v_infinity^2 / v_escape(perigee)^2.
    excess=v*v*q*EARTH_RADIUS_KM/(2*G_KM*EARTH_MASS_KG)
    return np.stack((np.ones_like(q),np.log(q),np.log1p(excess),np.cos(2*np.radians(theta))**2),axis=-1)


def fractions(coeff,x):
    coeff=np.asarray(coeff,dtype=float)
    rem=expit(x@coeff[:4])
    zeros=np.zeros_like(rem)
    allocation=softmax(np.stack((x@coeff[4:8],x@coeff[8:12],zeros),axis=-1),axis=-1)
    return np.concatenate([rem[...,None],(1-rem[...,None])*allocation],axis=-1)


def fit(x,y):
    lower=np.full(12,-30.);upper=np.full(12,30.)
    lower[1:3]=0.  # More distant and faster flybys reduce the fitted disruption.
    def residual(c):
        return np.r_[(fractions(c,x)-y).ravel(),.004*c]
    initial=np.zeros(12)
    initial[1:3]=1.
    result=least_squares(residual,initial,bounds=(lower,upper),max_nfev=1500)
    if not result.success:raise RuntimeError(result.message)
    if np.mean((fractions(result.x,x)[:,0]-y[:,0])**2)>=np.var(y[:,0]):
        raise ValueError("tidal remnant fit fails the constant baseline")
    return result.x


def calibrate(table):
    rows=table["rows"]
    q,v,t=np.array([[r[k] for r in rows] for k in ("q_earth_radii","vinf_kms","orientation_deg")])
    x=design(q,v,t)
    y=np.array([[r[k] for k in ("mrem","macc","morb","mesc")] for r in rows])
    y/=y.sum(1,keepdims=True)
    validation={}
    for name,axis in (("perigee",q),("speed",v)):
        pred=np.empty_like(y)
        for value in np.unique(axis):
            train=axis!=value
            pred[~train]=fractions(fit(x[train],y[train]),x[~train])
        err=np.abs(pred-y)
        validation[name]=dict(mae=err.mean(0).tolist(),p90=np.quantile(err,.9,axis=0).tolist(),
                              max_error=err.max(0).tolist())
    return dict(source_doi=DOI,table="I",source_pdf_sha256=table["source_sha256"],n=len(rows),
                channels=["largest_remnant","reaccreting_to_victim","orbiting_victim","escaping_victim"],
                coefficients=fit(x,y).tolist(),held_gridlines=validation,spin_period_h=6.,
                q_earth_range=[float(q.min()),float(q.max())],vinf_kms_range=[float(v.min()),float(v.max())],
                orientation_range_deg=[float(t.min()),float(t.max())])


def apply(cal,host,victim,peri_km,vinf_kms):
    mh=host["mass_kg"];mv=victim["mass_kg"]
    rh=host["radius_km"];rv=victim["radius_km"]
    if not np.isfinite([mh,mv,rh,rv,peri_km]).all() or min(mh,mv,rh,rv,peri_km)<=0:
        raise ValueError("invalid tidal encounter")
    strength_ratio=(mh/mv)*(rv/peri_km)**3
    result=dict(peri_km=peri_km,tidal_to_self_gravity_scale=strength_ratio,source_doi=DOI)
    if peri_km<=rh+rv:return dict(**result,status="contact_preempts_exterior_table")
    if not (host.get("gravity_model")=="spherical" and victim.get("material")=="cohesionless_rubble"
            and victim.get("shape_family")=="Richardson_elongated" and victim.get("spin_alignment")=="prograde_aligned"
            and rv/peri_km<.01 and mv/mh<1e-3):
        return dict(**result,status="unvalidated_material_or_structure")
    if vinf_kms is None or not np.isfinite(vinf_kms) or vinf_kms<=0:
        return dict(**result,status="no_calibrated_hyperbolic_excess")
    rho=mv/(4*np.pi/3*(rv*1000)**3)
    if not math.isclose(victim["spin_period_hours"]*math.sqrt(rho/2000),6.,rel_tol=.025):
        return dict(**result,status="unvalidated_scaled_spin")
    qeq=peri_km*(EARTH_MASS_KG*rho/(mh*2000))**(1/3)
    veq=vinf_kms*math.sqrt(EARTH_MASS_KG*peri_km/(mh*qeq))
    theta=victim["perigee_body_orientation_deg"]
    q=qeq/EARTH_RADIUS_KM
    for z,interval in ((q,cal["q_earth_range"]),(veq,cal["vinf_kms_range"]),(theta,cal["orientation_range_deg"])):
        if not np.isfinite(z) or not interval[0]<=z<=interval[1]:
            return dict(**result,status="outside_reference_grid")
    y=fractions(cal["coefficients"],design(q,veq,theta))
    return dict(**result,status="conditional_rubble_estimate",earth_equivalent_perigee_radii=q,
                earth_equivalent_vinf_kms=veq,mass_by_fate_kg={k:float(mv*v) for k,v in zip(cal["channels"],y)},
                interpretation="empirical Earth table; giant-host use assumes Newtonian linear-tide similarity and matched spin/shape",
                remnant_mae_fraction_by_held_gridline={k:v["mae"][0] for k,v in cal["held_gridlines"].items()})


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("table",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(calibrate(json.loads(a.table.read_text())),indent=2,allow_nan=False)+"\n")
