# KX218B speed path (Claude 12-11): SPOCK 2.1.1 giant-impact loop with ONE change: a monotonic clock.
# Upstream GiantImpactPhaseEmulator.step() sets sim.t = t_inst, but t_inst comes from DeepRegressor on sim_subset copies
# made with copy_time=False (t = 0), i.e. it is a time measured from the current state. Chained steps therefore move the
# clock backwards (results/clock-check.json: 4-5 of 9-12 steps per KG10 system). Here: t_event = sim.t + t_inst, and the
# stop test is t_event > tmax. Everything else (trio selection, classifier, regressor, 2-planet rule) is upstream code.
# Snapshots are taken at fixed ages from the state in force at that age (SPOCK holds orbits fixed between events).
# Usage: spock_loop.py CASE SEED0 NSEEDS OUTFILE [--noclockfix]
import os, sys, json, time, random
import numpy as np, torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kx218b_ic import build, ME
from spock import GiantImpactPhaseEmulator

AGES = [1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8]


def bodies(sim):
    star = sim.particles[0]
    out = []
    for p in sim.particles[1:]:
        o = p.orbit(primary=star)
        out.append(dict(name='rock', m_me=p.m / ME, a=o.a, e=o.e, inc=o.inc))
    return out


def run(em, sim, tmax, clockfix=True, kw={'samples': 100, 'max_model_samples': 10}):
    """Event loop. Returns list of (age, bodies) at AGES <= tmax and the event log."""
    snaps, events, ages = [], [], [a for a in AGES if a <= tmax]
    k = 0
    while True:
        sims, _ = em._make_lists([sim], [tmax]); sim = sims[0]
        if sim.N < 3:  # 0 or 1 planet left
            t_next = np.inf
        else:
            t_insts, trio_inds = em._get_unstable_trios([sim], deepregressor_kwargs=kw)
            dt = float(t_insts[0])
            t_next = (sim.t + dt) if clockfix else dt
        # record snapshots for every age reached before the next event
        while k < len(ages) and ages[k] <= min(t_next, tmax):
            snaps.append((ages[k], bodies(sim))); k += 1
        if not (t_next <= tmax):  # also catches inf / nan
            break
        sim.t = t_next
        n0 = sim.N - 1
        if sim.N == 3:
            sim = em._handle_2p_mergers([sim], [sim])[0]
        else:
            sim = em._handle_mergers([sim], [sim], [trio_inds[0]])[0]
        events.append(dict(t=float(sim.t), n_before=n0, n_after=sim.N - 1))
        if len(events) > 200:
            raise RuntimeError('runaway event loop')
    return snaps, events


if __name__ == '__main__':
    case, seed0, nseeds, outfile = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    clockfix = '--noclockfix' not in sys.argv
    rows = []
    for seed in range(seed0, seed0 + nseeds):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        em = GiantImpactPhaseEmulator(seed=seed)
        sim, meta = build(case, seed, giants=False)
        for p in sim.particles:
            p.r = 0.0
        t0 = time.time()
        snaps, events = run(em, sim, AGES[-1], clockfix)
        wall = time.time() - t0
        for j, (age, b) in enumerate(snaps):
            rows.append(dict(case=case, variant='clockfix' if clockfix else 'upstream_clock', seed=seed, meta=meta,
                             age_yr=age, N=len(b), bodies=b, wall_s=wall if j == len(snaps) - 1 else 0.0,
                             events=events if j == len(snaps) - 1 else None))
        with open(outfile + '.tmp', 'w') as f:
            json.dump(rows, f)
        os.replace(outfile + '.tmp', outfile)
        print(case, seed, 'N', len(snaps[-1][1]) if snaps else None, 'events', len(events),
              'last event t %.3g' % (events[-1]['t'] if events else 0), 'wall', round(wall, 1), flush=True)
