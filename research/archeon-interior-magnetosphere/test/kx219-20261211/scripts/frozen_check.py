# KX218B speed path step 1 (Claude 12-11): are SPOCK's final KG10 systems cold because bodies that never merged keep
# their birth orbits? For each final body whose mass equals a birth protoplanet's mass (never merged), compare its final
# e, i and a with the birth values of that protoplanet. Usage: frozen_check.py SPOCK_JSON OUT_JSON [AGE_YR]
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kx218b_ic import build, ME

rows = json.load(open(sys.argv[1])); out_json = sys.argv[2]
AGE = float(sys.argv[3]) if len(sys.argv) > 3 else 3e8
untouched, merged = [], []
for r in rows:
    if abs(r['age_yr'] - AGE) > 1:
        continue
    sim, _ = build('kg10', r['seed'], giants=False)
    star = sim.particles[0]
    birth = [(p.m / ME, p.orbit(primary=star)) for p in sim.particles[1:]]
    for b in r['bodies']:
        hit = [o for m, o in birth if abs(m - b['m_me']) < 1e-9 * max(m, 1e-12)]
        if hit:
            o = hit[0]
            untouched.append(dict(seed=r['seed'], m=b['m_me'], a0=o.a, a=b['a'], e0=o.e, e=b['e'], i0=o.inc, i=b['inc']))
        else:
            merged.append(dict(seed=r['seed'], m=b['m_me'], a=b['a'], e=b['e'], i=b['inc']))
res = dict(age_yr=AGE, n_untouched=len(untouched), n_merged=len(merged))
if untouched:
    u = {k: np.array([x[k] for x in untouched]) for k in untouched[0] if k != 'seed'}
    res['untouched'] = dict(max_abs_da_over_a=float(np.max(np.abs(u['a'] - u['a0']) / u['a0'])),
                            max_abs_de=float(np.max(np.abs(u['e'] - u['e0']))),
                            max_abs_di=float(np.max(np.abs(u['i'] - u['i0']))),
                            mean_e=float(u['e'].mean()), mean_i=float(u['i'].mean()),
                            n_exactly_birth_orbit=int(((np.abs(u['e'] - u['e0']) < 1e-6) & (np.abs(u['a'] - u['a0']) / u['a0'] < 1e-6)).sum()),
                            mean_e0=float(u['e0'].mean()))
if merged:
    res['merged'] = dict(mean_e=float(np.mean([x['e'] for x in merged])), mean_i=float(np.mean([x['i'] for x in merged])))
with open(out_json, 'w') as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
