# KX218B speed path (Claude 12-11): grid-tune the crossing-phase knobs on REWARD data only.
# Reward: (1) our 13 direct KG10 runs (seeds 1001-1013, TRACE 4 d, stopped by the author at 3-10 Myr): mean N and mean e
#         at 3e5, 1e6, 3e6 yr, paired by seed; (2) Codex's two direct KG10 runs to 200-300 Myr (seeds 761, 762, 4 d):
#         N at 3e7, 1e8, 2e8 yr, each seed with 6 model draws.
# Held-out exam (NOT used here): KG10 Table 1 at 3e8 yr (score_kg10.py).
# Usage: calib.py OUT_JSON [NPROC]
import os, sys, json, itertools, glob
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RUNS = os.path.expanduser('~/Library/Application Support/SKBS/KX218B-speed-20261211/runs/direct')
CODEX_LONG = {761: {3e7: 5, 1e8: 4, 2e8: 3}, 762: {3e7: 5, 1e8: 5, 2e8: 4}}  # results/kg10-continued/matched-endpoints.json, direct_4days
GRID = dict(K_STIR=[0.15, 0.2, 0.25, 0.3], K_RELAX=[0.03, 0.1, 0.3], K_A=[0.5, 1.0])


def direct_reward():
    ref = {}
    for f in sorted(glob.glob(os.path.join(RUNS, 'kg10-g0-s*.json'))):
        d = json.load(open(f)); seed = int(f.split('-s')[-1].split('.')[0])
        for s in d['snaps']:
            ref[(seed, s['age_yr'])] = (s['N'], float(np.mean([b['e'] for b in s['bodies']])))
    return ref


def one(args):
    knobs, seed, draw = args
    import random, torch
    torch.set_num_threads(1)
    from crossing import kg10_system, evolve
    from spock import GiantImpactPhaseEmulator
    import warnings; warnings.filterwarnings('ignore')
    random.seed(seed * 100 + draw); np.random.seed(seed * 100 + draw); torch.manual_seed(seed * 100 + draw)
    em = GiantImpactPhaseEmulator(seed=seed * 100 + draw)
    s, _ = kg10_system(seed)
    s.rng = np.random.default_rng(seed * 100 + draw + 7)
    snaps, info = evolve(s, 2e8, knobs, em, ages=[3e5, 1e6, 3e6, 3e7, 1e8, 2e8])
    return dict(knobs=knobs, seed=seed, draw=draw,
                snaps={str(age): (len(b), float(np.mean([x['e'] for x in b])) if b else 0.0) for age, b in snaps})


def loss(results, ref):
    out = {}
    by = {}
    for r in results:
        by.setdefault(json.dumps(r['knobs'], sort_keys=True), []).append(r)
    for key, rs in by.items():
        terms = {}
        for age in (3e5, 1e6, 3e6):
            seeds = [r['seed'] for r in rs if (r['seed'], age) in ref]
            mN = np.array([r['snaps'][str(age)][0] for r in rs if (r['seed'], age) in ref])
            me = np.array([r['snaps'][str(age)][1] for r in rs if (r['seed'], age) in ref])
            dN = np.array([ref[(sd, age)][0] for sd in seeds]); de = np.array([ref[(sd, age)][1] for sd in seeds])
            seN = np.sqrt((dN.var(ddof=1) + mN.var(ddof=1)) / len(seeds)) + 1e-9
            see = np.sqrt((de.var(ddof=1) + me.var(ddof=1)) / len(seeds)) + 1e-9
            terms['N_%g' % age] = float((mN.mean() - dN.mean()) / seN)
            terms['e_%g' % age] = float((me.mean() - de.mean()) / see)
        for age in (3e7, 1e8, 2e8):
            for sd, d in CODEX_LONG.items():
                v = np.array([r['snaps'][str(age)][0] for r in rs if r['seed'] == sd])
                terms['N%d_%g' % (sd, age)] = float((v.mean() - d[age]) / max(v.std(ddof=1) / np.sqrt(len(v)), 0.5))
        out[key] = dict(knobs=json.loads(key), terms=terms, loss=float(sum(x ** 2 for x in terms.values())))
    return out


if __name__ == '__main__':
    out_json = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    ref = direct_reward()
    seeds13 = sorted({sd for sd, a in ref})
    tasks = []
    for vals in itertools.product(*GRID.values()):
        knobs = dict(zip(GRID.keys(), vals))
        tasks += [(knobs, sd, 0) for sd in seeds13]
        tasks += [(knobs, sd, d) for sd in (761, 762) for d in range(6)]
    with Pool(nproc) as pool:
        results = pool.map(one, tasks, chunksize=4)
    L = loss(results, ref)
    best = sorted(L.values(), key=lambda x: x['loss'])
    json.dump(dict(grid=GRID, reward='13 direct KG10 seeds to 3 Myr + Codex 761/762 to 200 Myr', ranking=best, raw=results),
              open(out_json, 'w'), indent=1)
    for b in best[:6]:
        print(round(b['loss'], 1), b['knobs'], {k: round(v, 1) for k, v in b['terms'].items()})
