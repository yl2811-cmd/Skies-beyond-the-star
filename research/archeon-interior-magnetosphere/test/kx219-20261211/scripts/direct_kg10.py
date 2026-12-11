# KX218B speed path, step 1 (Claude 12-11): verbatim copy of kx218b-20261211/scripts/nbody_ref.py (sha in COPIED-FROM.sha256).
# KX218B N-body reference: REBOUND TRACE, perfect merging (every contact merges, momentum conserved), on the same
# KG10-recipe start the emulator gets. Integrator settings follow KX218 head-09 (trace, r_crit_hill 3, PARTIAL_BS);
# dt is an argument. Writes a JSON snapshot at each age (elapsed years since the start) and a merge/ejection log.
# Usage: nbody_ref.py CASE GIANTS(0/1) SEED DT_DAYS WALL_CAP_S OUTDIR
import sys, os, json, time
import numpy as np
import rebound as rb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kx218b_ic import build, radius_au, ME

case, giants, seed, dt_days, wall_cap, outdir = sys.argv[1], sys.argv[2] == '1', int(sys.argv[3]), \
    float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
AGES = [1e5, 3e5, 1e6, 3e6, 1e7, 2e7, 3e7, 5e7, 7e7, 1e8, 1.5e8, 2e8, 3e8]
R_EJECT = 150.0            # head-09 r_eject_au
os.makedirs(outdir, exist_ok=True)
tag = '%s-g%d-s%03d' % (case, giants, seed)

sim, meta = build(case, seed, giants=giants)
sim.rand_seed = seed                       # REBOUND lesson: set rand_seed per head
log = []
GIANT_HASH = {rb.hash('atlas').value: 'atlas', rb.hash('ice').value: 'ice'}
RHO_ROCK = 3.0


def merge(sim_pointer, collision):
    s = sim_pointer.contents
    ps = s.particles
    i, j = collision.p1, collision.p2
    pi, pj = ps[i], ps[j]
    # keep the more massive body; the lighter one is removed
    keep, gone, rm = (i, j, 2) if pi.m >= pj.m else (j, i, 1)
    pk, pg = ps[keep], ps[gone]
    dv = np.sqrt((pk.vx - pg.vx) ** 2 + (pk.vy - pg.vy) ** 2 + (pk.vz - pg.vz) ** 2)
    m = pk.m + pg.m
    vesc = np.sqrt(2 * s.G * m / max(pk.r + pg.r, 1e-12))
    log.append(dict(t=s.t, kind='merge', keep=GIANT_HASH.get(pk.hash.value, 'star' if keep == 0 else 'rock'),
                    m_keep_me=pk.m / ME, m_gone_me=pg.m / ME, v_over_vesc=dv / vesc))
    for c in ('x', 'y', 'z', 'vx', 'vy', 'vz'):
        setattr(pk, c, (getattr(pk, c) * pk.m + getattr(pg, c) * pg.m) / m)
    is_giant = pk.hash.value in GIANT_HASH
    if keep != 0 and not is_giant:
        pk.r = radius_au(m, RHO_ROCK)
    elif is_giant:
        pk.r = (pk.r ** 3 * m / pk.m) ** (1.0 / 3.0)
    pk.m = m
    return rm


BIN = os.path.join(outdir, tag + '.bin')
JSN = os.path.join(outdir, tag + '.json')
snaps = []
if os.environ.get('RESUME') == '1' and os.path.exists(BIN):
    # resume: reload in a fresh process (REBOUND lesson), restore log / E0 / snaps, reattach the merge callback
    sim = rb.Simulation(BIN)
    old = json.load(open(JSN))
    log.extend(old['log']); snaps = old['snaps']; E0 = old['E0']
    sim.collision_resolve = merge
else:
    sim.integrator = 'trace'
    sim.ri_trace.r_crit_hill = 3.0
    sim.ri_trace.peri_mode = 0   # PARTIAL_BS (TRACE_PERI_MODES; the 4.6 string setter fails)
    sim.dt = dt_days / 365.25
    sim.collision = 'line'
    sim.collision_resolve = merge
    sim.exit_max_distance = R_EJECT
    sim.move_to_com()
    E0 = sim.energy()
t0 = time.time()


def snapshot(age):
    star = sim.particles[0]
    rows = []
    for p in sim.particles[1:]:
        o = p.orbit(primary=star)
        rows.append(dict(name=GIANT_HASH.get(p.hash.value, 'rock'), m_me=p.m / ME, a=o.a, e=o.e, inc=o.inc))
    return dict(tag=tag, meta=meta, age_yr=age, t=sim.t, wall_s=time.time() - t0, N=sim.N - 1,
                dE_rel=(sim.energy() - E0) / abs(E0), bodies=rows, n_events=len(log))


done_ages = {s['age_yr'] for s in snaps}
for age in AGES:
    if age in done_ages:
        continue
    while sim.t < age:
        if time.time() - t0 > wall_cap:
            break
        try:
            sim.integrate(min(age, sim.t + 2e5), exact_finish_time=0)
        except rb.Escape:
            star = sim.particles[0]
            for k in range(sim.N - 1, 0, -1):
                p = sim.particles[k]
                d = np.sqrt((p.x - star.x) ** 2 + (p.y - star.y) ** 2 + (p.z - star.z) ** 2)
                if d > R_EJECT:
                    log.append(dict(t=sim.t, kind='eject', name=GIANT_HASH.get(p.hash.value, 'rock'),
                                    m_me=p.m / ME))
                    sim.remove(index=k)
            sim.move_to_com()                  # REBOUND lesson: move_to_com after removals
    if sim.t + 1e-9 < age:
        break
    snaps.append(snapshot(age))
    sim.save_to_file(BIN + '.tmp'); os.replace(BIN + '.tmp', BIN)
    with open(JSN + '.tmp', 'w') as f:
        json.dump(dict(snaps=snaps, log=log, E0=E0, done=False), f)
    os.replace(JSN + '.tmp', JSN)

sim.save_to_file(BIN + '.tmp'); os.replace(BIN + '.tmp', BIN)
with open(JSN + '.tmp', 'w') as f:
    json.dump(dict(snaps=snaps, log=log, E0=E0, done=True, complete=sim.t >= AGES[-1], t_end=sim.t,
                   wall_s=time.time() - t0), f)
os.replace(JSN + '.tmp', JSN)
print(tag, 'reached', sim.t, 'yr in', round(time.time() - t0), 's; N =', sim.N - 1)
