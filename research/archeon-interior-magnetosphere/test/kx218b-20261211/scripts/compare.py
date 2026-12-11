# KX218B comparison: emulator vs KG10 Table 1 (perfect accretion) and vs our own N-body on the Archeon root-09 start.
# Usage: compare.py EMU_DIR NB_DIR OUT_JSON
import sys, json, glob, os
import numpy as np

emu_dir, nb_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
CLEAN = dict(dLz=0.02, dE=0.05)     # my reject thresholds for "hallucinated" systems (paper: medians 0.8 % / 1.8 %)
KG10_PERFECT = dict(n=(3.1, 0.6), nM=(2.0, 0.6), na=(1.7, 0.6), fa=(0.77, 0.2), M1=(1.26, 0.25), a1=(0.77, 0.24),
                    e1=(0.12, 0.06), i1=(0.06, 0.04), M2=(0.72, 0.23), a2=(0.97, 0.52))


def stats(bodies, rin, rout, mtot):
    rock = sorted([b for b in bodies if b['name'] == 'rock' and b['a'] > 0], key=lambda b: -b['m_me'])
    giants = [b for b in bodies if b['name'] != 'rock']
    d = dict(n=len(rock), nM=sum(b['m_me'] > 0.5 for b in rock), na=sum(rin <= b['a'] <= rout for b in rock),
             fa=sum(b['m_me'] for b in rock if rin <= b['a'] <= rout) / mtot,
             M_rock=sum(b['m_me'] for b in rock))
    for k, b in enumerate(rock[:2], 1):
        d['M%d' % k], d['a%d' % k] = b['m_me'], b['a']
        if k == 1:
            d['e1'], d['i1'] = b['e'], b['inc']
    for g in giants:
        key = 'atlas' if g['m_me'] > 50 else 'ice'
        d[key + '_a'], d[key + '_e'] = g['a'], g['e']
    return d


def summarize(rows, keys):
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], float)
        if len(v):
            out[k] = [round(float(v.mean()), 3), round(float(v.std()), 3), len(v)]
    return out


res = {}
# --- self-check: Lammers start
f = os.path.join(emu_dir, 'lammers.json')
if os.path.exists(f):
    rows = json.load(open(f))
    dl = np.abs([r['dLz'] for r in rows]); de = np.abs([r['dE'] for r in rows])
    res['lammers'] = dict(n=len(rows), median_abs_dLz=float(np.median(dl)), median_abs_dE=float(np.median(de)),
                          paper_median_dLz=0.008, paper_median_dE=0.018,
                          frac_clean=float(np.mean((dl < CLEAN['dLz']) & (de < CLEAN['dE']))),
                          N_final_mean=float(np.mean([r['N'] for r in rows])),
                          wall_s_per_system=float(np.mean([r['wall_s'] for r in rows])))
# --- KG10 anchor
f = os.path.join(emu_dir, 'kg10.json')
if os.path.exists(f):
    rows = [r for r in json.load(open(f)) if r['age_yr'] == 3e8]
    mtot = rows[0]['meta']['mtot_pp_me']
    st = [stats(r['bodies'], 0.5, 1.5, mtot) for r in rows]
    clean = [s for s, r in zip(st, rows) if abs(r['dLz']) < CLEAN['dLz'] and abs(r['dE']) < CLEAN['dE']]
    res['kg10'] = dict(paper_perfect=KG10_PERFECT, emu_all=summarize(st, KG10_PERFECT), emu_clean=summarize(clean, KG10_PERFECT),
                       n_runs=len(rows), n_clean=len(clean),
                       wall_s_per_run=float(np.mean([sum(x['wall_s'] for x in json.load(open(f)) if x['seed'] == r['seed']) for r in rows])))
# --- Archeon: emulator variants vs N-body, by age
KEYS = ['n', 'nM', 'na', 'fa', 'M_rock', 'M1', 'a1', 'e1', 'M2', 'a2', 'atlas_a', 'atlas_e']
arch = {}
nb = {}
for fn in glob.glob(os.path.join(nb_dir, 'archeon09-g*-s*.json')):
    j = json.load(open(fn))
    g = 'g1' if '-g1-' in fn else 'g0'
    for s in j['snaps']:
        mt = s['meta']['mtot_pp_me']
        nb.setdefault((g, s['age_yr']), []).append(stats(s['bodies'], 0.7713, 1.5, mt))
for (g, age), st in sorted(nb.items(), key=lambda x: (x[0][0], x[0][1])):
    arch.setdefault(str(int(age)), {})['nbody_' + g] = summarize(st, KEYS)
for var in ('v0', 'v1'):
    f = os.path.join(emu_dir, 'a09-%s.json' % var)
    if not os.path.exists(f):
        continue
    rows = json.load(open(f))
    for age in sorted({r['age_yr'] for r in rows}):
        rr = [r for r in rows if r['age_yr'] == age]
        st = [stats(r['bodies'], 0.7713, 1.5, r['meta']['mtot_pp_me']) for r in rr]
        ok = [s for s, r in zip(st, rr) if abs(r['dLz']) < CLEAN['dLz'] and abs(r['dE']) < CLEAN['dE']]
        arch.setdefault(str(int(age)), {})['emu_' + var] = summarize(st, KEYS)
        arch[str(int(age))]['emu_' + var + '_clean_frac'] = round(len(ok) / len(rr), 3)
    res['emu_' + var + '_wall_s_per_run'] = float(np.mean([sum(x['wall_s'] for x in rows if x['seed'] == s)
                                                           for s in {r['seed'] for r in rows}]))
res['archeon09'] = arch
res['nbody_wall'] = {os.path.basename(fn): (lambda j: dict(t_end=j.get('t_end'), wall_s=j.get('wall_s'),
                                                           last_age=j['snaps'][-1]['age_yr'] if j['snaps'] else None,
                                                           dE=j['snaps'][-1]['dE_rel'] if j['snaps'] else None,
                                                           n_merge=sum(e['kind'] == 'merge' for e in j['log']),
                                                           n_eject=sum(e['kind'] == 'eject' for e in j['log'])))(json.load(open(fn)))
                     for fn in sorted(glob.glob(os.path.join(nb_dir, '*.json')))}
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1)[:6000])
