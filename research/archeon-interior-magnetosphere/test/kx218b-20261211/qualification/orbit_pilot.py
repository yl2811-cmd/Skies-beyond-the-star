"""Two independent integrations of the first planet-pair encounter in a natural trio.

Cartesian states use G=Mstar=a1=1. Hill radii are fixed from the input Kepler
elements. The event ends the observation; no material outcome is assigned.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import rebound
from scipy.integrate import solve_ivp


FAMILIES = ("original", "giant_rock", "giant_giant", "asteroid_planet")
PAIRS = np.array([(1, 2), (2, 3), (1, 3)])
PIVOT = .01 * 3.0034146856628466e-6 / .91
ATLAS = .0003146927752780494
HORIZON = 16
TOL = dict(state=2e-6, surface=2e-6, invariant=2e-8, tracer=2e-6)
PRECISION = {"standard":(2e-11,2e-13,32,1e-12,1e-9),
             "tight":(2e-13,2e-15,64,1e-13,1e-12)}


def state(sim):
    return np.array([[*p.xyz, *p.vxyz] for p in sim.particles])


def new_sim(mass, cart):
    sim = rebound.Simulation()
    sim.G = 1
    for m, (x, y, z, vx, vy, vz) in zip(mass, cart):
        sim.add(m=m, x=x, y=y, z=z, vx=vx, vy=vy, vz=vz)
    return sim


def opening(family, index):
    seed = 2180000 + FAMILIES.index(family)*10000 + index
    rng = np.random.default_rng(seed)
    q = 10**rng.uniform(-7, -4, 3)
    if family == "giant_rock":
        q[:2] = 10**rng.uniform(-7.6, -5.4, 2)
        q[2] = ATLAS if index % 4 == 0 else 10**rng.uniform(-4, -2)
        if index % 4 in (0, 1):
            q[0] = PIVOT * (.8 if index % 4 == 0 else 1.2)
    if family == "giant_giant":
        q[1:] = 10**rng.uniform(-4, -2, 2)
        if index % 4 == 0:
            q[-1] = .01
    if family == "asteroid_planet":
        q[0] = 1e-20 if index % 4 == 0 else 10**rng.uniform(-20, -8)
    sim = rebound.Simulation()
    sim.G = 1
    sim.add(m=1)
    a = np.cumprod([1, *rng.uniform(1.055, 1.46, 2)])
    for m, axis in zip(q, a):
        sim.add(primary=sim.particles[0], m=m, a=axis, e=rng.uniform(.001, .12),
                inc=rng.uniform(.001, .04), omega=rng.uniform(0, 2*np.pi),
                Omega=rng.uniform(0, 2*np.pi), M=rng.uniform(0, 2*np.pi))
    sim.move_to_com()
    return seed, np.r_[1, q], state(sim), a*np.cbrt(q/3), 2*np.pi/np.sqrt(1+q[0])


def distances(cart):
    diff = cart[PAIRS[:, 0], :3] - cart[PAIRS[:, 1], :3]
    return np.linalg.norm(diff, axis=1)


def dop_reference(mass, cart, radius, period, periods=HORIZON, precision="standard"):
    idx, jdx = PAIRS.T
    limits = radius[idx-1] + radius[jdx-1]
    def event(t, y):
        return np.min(distances(y.reshape(4, 6)) / limits) - 1.
    event.terminal = True
    event.direction = -1
    def rhs(t, y):
        s = y.reshape(4, 6)
        dx = s[None, :, :3] - s[:, None, :3]
        dsq = np.einsum("ijk,ijk->ij", dx, dx)
        np.fill_diagonal(dsq, np.inf)
        acc = np.einsum("ijk,ij,j->ik", dx, dsq**-1.5, mass)
        return np.column_stack((s[:, 3:], acc)).ravel()
    if event(0, cart.ravel()) <= 0:
        return "inside_at_birth", 0., cart
    rtol,atol,steps,_,_ = PRECISION[precision]
    sol = solve_ivp(rhs, (0, periods*period), cart.ravel(), method="DOP853",
                    rtol=rtol, atol=atol, events=event, max_step=period/steps)
    if not sol.success:
        raise RuntimeError(sol.message)
    return ("hill_entry" if sol.status == 1 else "right_censored",
            sol.t[-1], sol.y[:, -1].reshape(4, 6))


def ias_reference(mass, cart, radius, period, periods=HORIZON, epsilon=1e-12):
    """Independent swept detector. Keep the accepted-step width as timing uncertainty."""
    sim = new_sim(mass, cart)
    sim.integrator = "ias15"
    sim.ri_ias15.epsilon = epsilon
    sim.dt = period/1024
    for p, r in zip(list(sim.particles)[1:], radius):
        p.r = r
    sim.collision = "line"
    pairs = []
    def stop(ptr, collision):
        if collision.p1 and collision.p2:
            pairs.append(sorted((collision.p1, collision.p2)))
            ptr.contents.stop()
        return 0
    sim.collision_resolve = stop
    sim.integrate(periods*period)
    return pairs, sim.t, abs(sim.dt_last_done)


def at_time(mass, cart, t, epsilon):
    sim = new_sim(mass, cart)
    sim.ri_ias15.epsilon = epsilon
    sim.integrator = "ias15"
    e0 = sim.energy()
    l0 = np.asarray(list(sim.angular_momentum()))
    if t:
        sim.integrate(t)
    drift = max(abs(sim.energy()/e0-1),
                np.linalg.norm(np.asarray(list(sim.angular_momentum()))-l0)/np.linalg.norm(l0))
    return state(sim), drift


def relative_error(first, other):
    return float(np.abs((first[1:] - first[0]) - (other[1:] - other[0])).max())


def integrate_case(args):
    family, index, periods, precision = args
    tic = time.perf_counter()
    seed, mass, cart, radius, period = opening(family, index)
    event, t, final = dop_reference(mass, cart, radius, period, periods, precision)
    i, j = PAIRS.T
    scales = radius[i-1]+radius[j-1]
    gap = distances(final)/scales-1
    closest = int(np.argmin(gap))
    pair = PAIRS[closest].tolist() if event == "hill_entry" else None
    _,_,_,epsilon,looser_epsilon = PRECISION[precision]
    other, drift = at_time(mass, cart, t, epsilon)
    relaxed, _ = at_time(mass, cart, t, looser_epsilon)
    err = relative_error(final, other)
    eps_err = relative_error(relaxed, other)
    if event == "inside_at_birth":
        native_pairs, native_t, dt = [], 0., 0.
        agree = False
    else:
        native_pairs, native_t, dt = ias_reference(mass, cart, radius, period, periods, epsilon)
        agree = (pair in native_pairs and abs(native_t-t) <= 2*dt) if pair else not native_pairs
    gap_error = abs(distances(other)[closest]/scales[closest]-1) if pair else None
    accepted = (agree and max(err,eps_err) <= TOL["state"] and drift <= TOL["invariant"]
                and (gap_error is None or gap_error <= TOL["surface"]))
    tracer_err = None
    if family == "asteroid_planet":
        zero = mass.copy()
        zero[1] = 0
        passive, _ = at_time(zero, cart, t, epsilon)
        tracer_err = relative_error(passive, other)
    split = "test" if index % 10 in (0, 7) else "validation" if index % 10 == 3 else "train"
    return dict(family=family, id=seed, split=split, mass=mass.tolist(), cartesian=cart.tolist(),
                birth_hill=radius.tolist(), inner_period=period, horizon_periods=periods,precision=precision,
                event=event, observed_periods=t/period,
                pair=pair, final_state=final.tolist(), ias_pair_candidates=native_pairs,
                ias_time=native_t/period, ias_step=dt/period, state_error=err,
                ias_tolerance_delta=eps_err, ias_invariant_error=drift, refined_surface_error=gap_error,
                massless_delta=tracer_err, massless_within_tolerance=(
                    tracer_err <= TOL["tracer"] if tracer_err is not None else None),
                mask=dict(first_hill=bool(accepted), pair=bool(accepted and pair), contact=False,
                          escape=False, disruption=False, fragments=False, damping=False),
                seconds=time.perf_counter()-tic)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--per-family", type=int, default=100)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--periods",type=int,default=HORIZON)
    p.add_argument("--precision",choices=tuple(PRECISION),default="standard")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if not 0 <= args.start < args.start + args.per_family <= 10000:
        p.error("indices must fit in the unique family seed range")
    if args.periods < 1:
        p.error("horizon must be at least one orbit")
    cases = [(f, i, args.periods,args.precision) for i in range(args.start, args.start+args.per_family) for f in FAMILIES]
    start = time.perf_counter()
    pending = args.output.with_suffix(".partial")
    with pending.open("x") as f, ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(integrate_case, cases, chunksize=1):
            f.write(json.dumps(row, allow_nan=False)+"\n")
    pending.replace(args.output)
    print(json.dumps(dict(rows=len(cases), elapsed=time.perf_counter()-start, workers=args.workers,
                          sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
