# KX218B speed path step 1 (Claude 12-11): score the SPOCK and direct KG10 arms against Kokubo & Genda 2010 Table 1
# (perfect accretion row, 50 runs, final state at 3e8 yr; local PDF literature-stages-20261111/M/kokubo2010-spin-giant-impact,
# Table 1 p. 18 of the arXiv copy) and against each other; also report wall time per system to 3e8 yr.
# Usage: score_kg10.py SPOCK_JSON DIRECT_DIR OUT_JSON [AGE_YR]
import sys, os, json, glob
import numpy as np

KG10_PERFECT = {  # mean, standard deviation over 50 runs (KG10 Table 1, "perfect")
    'n': (3.1, 0.6), 'nM': (2.0, 0.6), 'na': (1.7, 0.6), 'fa': (0.77, 0.2), 'nacc': (12.9, 0.6),
    'M1': (1.26, 0.25), 'a1': (0.77, 0.24), 'e1': (0.12, 0.06), 'i1': (0.06, 0.04),
    'M2': (0.72, 0.23), 'a2': (0.97, 0.52), 'e2': (0.14, 0.08), 'i2': (0.09, 0.06)}
N_KG10 = 50
RIN, ROUT, N0 = 0.5, 1.5, 16


def metrics(bodies, mtot0):
    b = sorted(bodies, key=lambda r: -r['m_me'])
    m = np.array([r['m_me'] for r in b]); a = np.array([r['a'] for r in b])
    e = np.array([r['e'] for r in b]); inc = np.array([r['inc'] for r in b])
    ina = (a >= RIN) & (a <= ROUT)
    lam = m * np.sqrt(np.abs(a))
    out = dict(n=len(b), nM=int((m > 0.5).sum()), na=int(ina.sum()), fa=float(m[ina].sum() / mtot0),
               nacc=N0 - len(b), amd=float((lam * (1 - np.sqrt(np.clip(1 - e ** 2, 0, 1)) * np.cos(inc))).sum() / lam.sum()))
    for k, tag in ((0, '1'), (1, '2')):
        if len(b) > k:
            out.update({'M' + tag: m[k], 'a' + tag: a[k], 'e' + tag: e[k], 'i' + tag: inc[k]})
    return {k: float(v) for k, v in out.items()}


def summarize(rows):
    keys = sorted({k for r in rows for k in r})
    s = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], float)
        s[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, n=int(len(v)))
    return s


def vs_paper(s):
    out = {}
    for k, (mu, sd) in KG10_PERFECT.items():
        if k not in s or s[k]['sd'] is None:
            continue
        se = np.sqrt(s[k]['sd'] ** 2 / s[k]['n'] + sd ** 2 / N_KG10)
        out[k] = dict(model=round(s[k]['mean'], 4), paper=mu, diff=round(s[k]['mean'] - mu, 4),
                      z=round(float((s[k]['mean'] - mu) / se), 2), pass_abs_z_lt_2=bool(abs((s[k]['mean'] - mu) / se) < 2))
    return out


spock_json, direct_dir, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
AGE = float(sys.argv[4]) if len(sys.argv) > 4 else 3e8
res = dict(age_yr=AGE, reference='Kokubo & Genda 2010 Table 1, perfect accretion, 50 runs')

# SPOCK arm
sp_rows, sp_wall, sp_seeds = [], [], []
if os.path.exists(spock_json):
    rows = json.load(open(spock_json))
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r['seed'], []).append(r)
    for seed, rs in sorted(by_seed.items()):
        fin = [r for r in rs if abs(r['age_yr'] - AGE) < 1]
        if not fin:
            continue
        mtot0 = rs[0]['meta']['mtot_pp_me']
        sp_rows.append(metrics(fin[0]['bodies'], mtot0)); sp_wall.append(sum(r['wall_s'] for r in rs if r['age_yr'] <= AGE + 1))
        sp_seeds.append(seed)
res['spock'] = dict(seeds=sp_seeds, summary=summarize(sp_rows) if sp_rows else None,
                    vs_paper=vs_paper(summarize(sp_rows)) if len(sp_rows) > 1 else None,
                    wall_s_per_system=dict(median=float(np.median(sp_wall)), max=float(np.max(sp_wall))) if sp_wall else None)

# direct arm
dr_rows, dr_wall, dr_seeds, dr_pending = [], [], [], []
for f in sorted(glob.glob(os.path.join(direct_dir, 'kg10-g0-s*.json'))):
    d = json.load(open(f))
    fin = [s for s in d['snaps'] if abs(s['age_yr'] - AGE) < 1]
    seed = int(f.split('-s')[-1].split('.')[0])
    if not fin:
        last = d['snaps'][-1] if d['snaps'] else None
        dr_pending.append(dict(seed=seed, last_age=last['age_yr'] if last else 0, N=last['N'] if last else 16,
                               wall_s=last['wall_s'] if last else 0))
        continue
    dr_rows.append(metrics(fin[0]['bodies'], fin[0]['meta']['mtot_pp_me'])); dr_wall.append(fin[0]['wall_s'])
    dr_seeds.append(seed)
res['direct'] = dict(seeds=dr_seeds, pending=dr_pending, summary=summarize(dr_rows) if dr_rows else None,
                     vs_paper=vs_paper(summarize(dr_rows)) if len(dr_rows) > 1 else None,
                     wall_s_per_system=dict(median=float(np.median(dr_wall)), max=float(np.max(dr_wall))) if dr_wall else None)
if sp_wall and dr_wall:
    res['speedup_direct_over_spock_median'] = float(np.median(dr_wall) / np.median(sp_wall))
os.makedirs(os.path.dirname(out_json), exist_ok=True)
with open(out_json + '.tmp', 'w') as f:
    json.dump(res, f, indent=1)
os.replace(out_json + '.tmp', out_json)
for arm in ('spock', 'direct'):
    vp = res[arm]['vs_paper']
    print(arm, 'systems', len(res[arm]['seeds']), 'wall', res[arm]['wall_s_per_system'])
    if vp:
        for k, v in vp.items():
            print('   %-4s model %-8.4g paper %-6.4g z %6.2f %s' % (k, v['model'], v['paper'], v['z'], 'ok' if v['pass_abs_z_lt_2'] else 'FAIL'))
    if res[arm]['summary'] and 'amd' in res[arm]['summary']:
        print('   amd mean %.5f sd %s' % (res[arm]['summary']['amd']['mean'], res[arm]['summary']['amd']['sd']))
print('speedup', res.get('speedup_direct_over_spock_median'))
