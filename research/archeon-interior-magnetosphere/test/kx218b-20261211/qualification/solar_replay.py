"""Compare an eight-planet integration with geometric DE440s state vectors."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import rebound
import reboundx


IDS = (10, 1, 2, 3, 4, 5, 6, 7, 8)


def build(exam, method, split_moon=False, relativistic=False):
    ids = list(IDS) if not split_moon else [10, 1, 2, 399, 4, 5, 6, 7, 8, 301]
    unit = exam["au_km"]
    gm = exam["gm_km3_s2"]
    sim = rebound.Simulation()
    sim.G = gm["10"] * 86400**2 / unit**3
    for i in ids:
        x, y, z, vx, vy, vz = np.array(exam["states"]["0"][str(i)]) / unit
        sim.add(m=gm[str(i)]/gm["10"], x=x, y=y, z=z, vx=vx, vy=vy, vz=vz, hash=str(i))
    sim.integrator = method
    sim.dt = 0.5
    if method == "ias15":
        sim.ri_ias15.epsilon = 1e-12
    if method == "bs":
        sim.ri_bs.eps_abs = 5e-15
        sim.ri_bs.eps_rel = 5e-14
    extras = None
    if relativistic:
        extras = reboundx.Extras(sim)
        force = extras.load_force("gr")
        force.params["c"] = 299792.458*86400/unit
        extras.add_force(force)
    return sim, extras


def get_state(sim, i):
    p = sim.particles[str(i)]
    return np.array([*p.xyz, *p.vxyz])


def states(sim, split_moon):
    ps = []
    for i in IDS:
        if i == 3 and split_moon:
            mass = [sim.particles[str(n)].m for n in (399, 301)]
            ps.append(np.average([get_state(sim,n) for n in (399,301)],axis=0,weights=mass))
        else:
            ps.append(get_state(sim,i))
    return np.asarray(ps)


def elements(cart, solar_mu, mass_ratio):
    p, v = cart[:3], cart[3:]
    distance = np.linalg.norm(p)
    mu = solar_mu*(1+mass_ratio)
    h = np.cross(p,v)
    evec = np.cross(v,h)/mu - p/distance
    pole = h/np.linalg.norm(h)
    return 1/(2/distance-v@v/mu), evec, pole


def replay(exam, method, split_moon, gr):
    started = time.monotonic()
    unit = exam["au_km"]
    basis = exam["names"]
    output = {}
    for sign in (-1,1):
        sim, extras = build(exam, method, split_moon, gr)
        sim.dt *= sign
        for year in sorted((y for y in exam["years"] if y*sign>0), key=abs):
            sim.integrate(year*exam["days_per_year"])
            calc = states(sim,split_moon)
            target = np.array([exam["states"][str(year)][str(i)] for i in IDS])/unit
            calc -= calc[0].copy()
            target -= target[0].copy()
            diff = calc-target
            values = {}
            for j,i in enumerate(IDS[1:],1):
                ratio = exam["gm_km3_s2"][str(i)]/exam["gm_km3_s2"]["10"]
                a1,e1,h1 = elements(calc[j], sim.G, ratio)
                a2,e2,h2 = elements(target[j], sim.G, ratio)
                values[basis[str(i)]] = dict(position_error_km=float(np.linalg.norm(diff[j,:3])*unit),
                    velocity_error_m_s=float(np.linalg.norm(diff[j,3:])*unit*1000/86400), da_au=a1-a2,
                    eccentricity_vector_error=float(np.linalg.norm(e1-e2)),
                    pole_separation_arcsec=float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(h1,h2)),h1@h2))*3600),
                    position_residual_km=(diff[j,:3]*unit).tolist())
            output[str(year)] = values
    return dict(samples=output,seconds=time.monotonic()-started)


def main(snapshot,output):
    exam = json.loads(snapshot.read_text())
    runs = {}
    for method,moon,gr in [("ias15",False,False),("bs",False,False),("ias15",False,True),
                           ("ias15",True,False),("ias15",True,True)]:
        key = f"{method}-{'moon' if moon else 'emb'}-{'gr' if gr else 'newton'}"
        runs[key] = replay(exam,method,moon,gr)
    differences = {}
    for year,objects in runs["ias15-emb-newton"]["samples"].items():
        other = runs["bs-emb-newton"]["samples"][year]
        differences[year] = {name:float(np.linalg.norm(np.subtract(r["position_residual_km"],
                             other[name]["position_residual_km"]))) for name,r in objects.items()}
    report = dict(scope="independent numerical references versus DE440s; Sun-relative state of eight systems",
                  exam_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(), runs=runs,
                  same_physics_solver_distance_km=differences, rebound=rebound.__version__, reboundx=reboundx.__version__)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for name,data in runs.items():
        print(name, data["seconds"], "Mercury +25yr km",data["samples"]["25"]["Mercury"]["position_error_km"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    main(a.snapshot,a.output)
