"""Controlled local two-body contacts and flybys, checked against the hyperbolic solution."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import rebound
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from orbit_pilot import ATLAS, PIVOT


def encounter(q1, q2, peri_over_surface, u):
    tic = time.perf_counter()
    # G=Mstar=AU=1. Radii here define geometry only; the 1 Rj giant is an input assumption.
    def radius(q):
        if q > 1e-4:
            return 71492000/149597870700
        return (3*q*1.98847e30/(4*np.pi*3000))**(1/3)/149597870700
    surface = radius(q1)+radius(q2)
    mu = q1+q2
    vinf = u*np.sqrt(mu/surface)
    axis = mu/vinf**2
    peri = surface*peri_over_surface
    ecc = 1+peri/axis
    scale = np.sqrt(axis**3/mu)
    def flight(r):
        h = np.arccosh(max(1.,(1+r/axis)/ecc))
        return scale*(ecc*np.sinh(h)-h)
    start = 8*surface
    p = peri*(1+ecc)
    f = -np.arccos((p/start-1)/ecc)
    x = start*np.array([np.cos(f),np.sin(f),0])
    v = np.sqrt(mu/p)*np.array([-np.sin(f),ecc+np.cos(f),0])
    t_peri = flight(start)
    hit = peri < surface
    t_exact = t_peri - flight(surface) if hit else t_peri
    def detector(r,w):
        return np.linalg.norm(r)/surface-1 if hit else np.dot(r,w)/(surface*vinf)
    def event(t,y):
        return detector(y[:3],y[3:])
    event.direction = -1 if hit else 1
    event.terminal = True
    def acceleration(t,y):
        return np.r_[y[3:],-mu*y[:3]/np.linalg.norm(y[:3])**3]
    end = 1.4*t_peri
    sol = solve_ivp(acceleration,(0,end),np.r_[x,v],events=event,method="DOP853",
                    rtol=5e-13,atol=1e-14*np.r_[[surface]*3,[vinf]*3],max_step=t_peri/40)
    assert sol.success and len(sol.t_events[0])==1
    base = rebound.Simulation()
    base.G = 1
    base.add(m=q1)
    base.add(m=q2,x=x[0],y=x[1],vx=v[0],vy=v[1])
    base.move_to_com()
    base.integrator = "ias15"
    base.ri_ias15.epsilon = 1e-12
    def relative(t):
        s = base.copy()
        s.integrate(t)
        a,b = s.particles
        return np.asarray(b.xyz)-a.xyz, np.asarray(b.vxyz)-a.vxyz
    # Bracket on the incoming branch or across periapse for a flyby.
    upper = t_peri if hit else end
    ti = brentq(lambda t:detector(*relative(t)),0,upper,xtol=1e-14*t_peri)
    r,w = relative(ti)
    td = float(sol.t_events[0][0])
    true_speed = np.sqrt(vinf**2+2*mu/(surface if hit else peri))
    time_err = max(abs(td-t_exact),abs(ti-t_exact))/t_peri
    speed_err = abs(np.linalg.norm(w)/true_speed-1)
    radial_err = abs(np.linalg.norm(r)/(surface if hit else peri)-1)
    passed = max(time_err,speed_err,radial_err)<1e-8
    return dict(q=[q1,q2],input_peri_over_surface=peri_over_surface,vinf_over_sqrt_mu_R=u,
                physical_surface_au=surface,event="contact" if hit else "exterior_periapse",
                time_error_over_flight=time_err,relative_speed_error=speed_err,
                relative_radius_error=radial_err,observed_speed=float(np.linalg.norm(w)),
                observed_peri_or_contact_time=ti,seconds=time.perf_counter()-tic,
                mask=dict(conditional_geometry=bool(passed),incidence=False,material=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    pairs = [(1e-6,3e-6),(ATLAS,.8*PIVOT),(ATLAS,1.2*PIVOT),(.01,1e-3),(ATLAS,1e-20)]
    rows = [encounter(a,b,k,u) for a,b in pairs for k in (.8,1.2) for u in (.4,1.7)]
    args.output.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    assert all(r["mask"]["conditional_geometry"] for r in rows)
