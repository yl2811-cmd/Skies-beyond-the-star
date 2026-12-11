# KX218B speed path, step 1 (Claude 12-11): verbatim copy of kx218b-20261211/scripts/emu_run.py (sha in COPIED-FROM.sha256).
# KX218B emulator driver: unmodified SPOCK 2.1.1 GiantImpactPhaseEmulator (Lammers et al. 2024) on
#   lammers  : the paper's own Sec. 3.2 test start (10 planets, 1 Msun) -- self-check of the install
#   kg10     : Kokubo & Genda 2010 standard disk (A-style anchor: paper in its own settings)
#   archeon09: KG10 recipe on the KX218 root-09 head (0.91 Msun); variant v0 = giants kept as planets,
#              v1 = giants removed (bracket only; the emulator has no notion of an external perturber)
# The state at each age is chained from the previous age (the emulator's step only reads the current state and tmax).
# Usage: emu_run.py CASE VARIANT SEED0 NSEEDS OUTFILE
import os, sys, json, time, random, warnings
import numpy as np, rebound as rb, torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kx218b_ic import build, ME
from spock import GiantImpactPhaseEmulator

case, variant, seed0, nseeds, outfile = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
AGES = {'lammers': [None], 'kg10': [1e6, 1e7, 1e8, 3e8],
        'archeon09': [1e5, 3e5, 1e6, 3e6, 1e7, 2e7, 3e7, 5e7, 7e7, 1e8]}[case]


def lammers_ic(seed):
    rng = np.random.default_rng(seed)
    sim = rb.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.add(m=1.0)
    P = 1.0
    for k in range(10):
        m = -1
        while m <= 0:
            m = rng.normal(3, 3)
        if k:
            P *= rng.uniform(1.10, 1.75)
        sim.add(m=m * ME, P=P, e=rng.rayleigh(0.01), inc=rng.rayleigh(np.radians(0.5)),
                pomega=rng.uniform(0, 2 * np.pi), l=rng.uniform(0, 2 * np.pi), Omega=rng.uniform(0, 2 * np.pi))
    sim.move_to_com()
    return sim, dict(case='lammers', seed=seed)


def bodies(sim):
    star = sim.particles[0]
    out = []
    for p in sim.particles[1:]:
        o = p.orbit(primary=star)
        out.append(dict(name='giant' if p.m > 1e-5 else 'rock', m_me=p.m / ME, a=o.a, e=o.e, inc=o.inc))
    return out


em = GiantImpactPhaseEmulator(seed=seed0)
rows = []
for seed in range(seed0, seed0 + nseeds):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if case == 'lammers':
        sim, meta = lammers_ic(seed)
    else:
        sim, meta = build(case, seed, giants=(variant == 'v0'))
    for p in sim.particles:
        p.r = 0.0                      # the emulator sets its own radii; keep the start identical to the paper's use
    L0, E0 = sim.angular_momentum()[2], sim.energy()
    cur = sim.copy()
    t_start = time.time()
    for age in AGES:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter('always')
            t1 = time.time()
            cur = em.predict(cur, tmaxs=age)
            wall = time.time() - t1
        msgs = sorted({str(w.message)[:90] for w in wlist})
        rows.append(dict(case=case, variant=variant, seed=seed, meta=meta, age_yr=age, t=cur.t,
                         N=cur.N - 1, bodies=bodies(cur), wall_s=wall,
                         dLz=(cur.angular_momentum()[2] - L0) / L0, dE=(cur.energy() - E0) / abs(E0),
                         warnings=msgs))
    with open(outfile + '.tmp', 'w') as f:
        json.dump(rows, f)
    os.replace(outfile + '.tmp', outfile)
    print(case, variant, seed, 'N', cur.N - 1, 'wall', round(time.time() - t_start, 1), flush=True)
