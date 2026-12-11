# KX218B speed path (Claude 12-11): cost probe for the Hansen (2009) annulus start, before anything long is launched.
# Hansen 2009 Sec. 2: 400 equal bodies of 0.005 ME (2 ME total), a uniform in surface density over 0.7-1.0 AU
# (random), circular, small (0.5 deg) inclination dispersion; Jupiter at 5.2 AU, e = 0.05; Mercury6, dt 4 d.
# Assumptions here (not stated in the paper): density 3 g/cm^3, inclinations Rayleigh with sigma 0.5 deg, random angles.
# REBOUND TRACE (r_crit_hill 3), perfect merging, dt 4 d. Runs for WALL_S seconds and reports N(t) and years per minute.
# Usage: hansen_probe.py SEED WALL_S OUT_JSON
import sys, os, json, time
import numpy as np, rebound as rb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kx218b_ic import radius_au, ME, MJ

seed, wall_cap, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(seed)
sim = rb.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.rand_seed = seed
sim.add(m=1.0, r=0.005, hash='star')
sim.add(m=MJ, a=5.2, e=0.05, inc=0.0, M=rng.uniform(0, 2 * np.pi), r=radius_au(MJ, 1.33), hash='jupiter')
m = 0.005 * ME
# uniform surface density between 0.7 and 1.0 AU: p(a) ~ a
a = np.sqrt(rng.uniform(0.7 ** 2, 1.0 ** 2, 400))
for k in range(400):
    sim.add(m=m, a=a[k], e=0.0, inc=abs(rng.rayleigh(np.radians(0.5))), Omega=rng.uniform(0, 2 * np.pi),
            omega=rng.uniform(0, 2 * np.pi), M=rng.uniform(0, 2 * np.pi), r=radius_au(m, 3.0))
sim.move_to_com()
sim.integrator = 'trace'; sim.ri_trace.r_crit_hill = 3.0; sim.ri_trace.peri_mode = 0
sim.dt = 4.0 / 365.25
sim.collision = 'line'; sim.collision_resolve = 'merge'
sim.exit_max_distance = 150.0
rows = []; t0 = time.time()
while time.time() - t0 < wall_cap:
    try:
        sim.integrate(sim.t + 100.0, exact_finish_time=0)
    except rb.Escape:
        for k in range(sim.N - 1, 1, -1):
            p = sim.particles[k]
            if p.x * p.x + p.y * p.y + p.z * p.z > 150.0 ** 2: sim.remove(index=k)
        sim.move_to_com()
    rows.append(dict(t_yr=sim.t, N_rock=sim.N - 2, wall_s=time.time() - t0))
res = dict(seed=seed, assumptions='density 3 g/cc; i Rayleigh sigma 0.5 deg; Jupiter fixed mass 1 MJ a 5.2 e 0.05; TRACE 4 d',
           rows=rows, yr_per_wall_min=sim.t / ((time.time() - t0) / 60.0), N_start=400, N_end=sim.N - 2)
json.dump(res, open(out, 'w'), indent=1)
print('reached %.0f yr in %.0f s: %.0f yr per wall minute; rocky bodies 400 -> %d' % (sim.t, time.time() - t0, res['yr_per_wall_min'], sim.N - 2))
