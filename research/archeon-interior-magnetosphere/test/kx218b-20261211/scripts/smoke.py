# KX218B smoke test: Lammers 2024 Fig. 6 initial conditions (10 planets, 1 Msun), emulator only.
import os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, rebound as rb, torch
torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
from spock import GiantImpactPhaseEmulator

def lammers_ic(rng):
    # Lammers 2024 Sec. 3.2: masses N(3,3) Mearth (positive), P ratio U[1.10,1.75], e Rayleigh 0.01, i Rayleigh 0.5 deg
    sim = rb.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.add(m=1.0)
    ME = 3.0034896e-6; P = 1.0
    for k in range(10):
        m = -1
        while m <= 0: m = rng.normal(3, 3)
        if k: P *= rng.uniform(1.10, 1.75)
        sim.add(m=m*ME, P=P, e=rng.rayleigh(0.01), inc=rng.rayleigh(np.radians(0.5)),
                pomega=rng.uniform(0, 2*np.pi), l=rng.uniform(0, 2*np.pi), Omega=rng.uniform(0, 2*np.pi))
    sim.move_to_com()
    return sim

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rng = np.random.default_rng(20261211)
sims = [lammers_ic(rng) for _ in range(n)]
em = GiantImpactPhaseEmulator(seed=20261211)
t0 = time.time()
out = em.predict([s.copy() for s in sims])
dt = time.time() - t0
if not isinstance(out, list): out = [out]
rows = []
for s0, s in zip(sims, out):
    Lz0 = s0.angular_momentum()[2]; Lz = s.angular_momentum()[2]
    E0 = s0.energy(); E = s.energy()
    rows.append(dict(N_final=s.N-1, m=[p.m/3.0034896e-6 for p in s.particles[1:]], a=[p.a for p in s.particles[1:]],
                     dLz=(Lz-Lz0)/Lz0, dE=(E-E0)/E0, t_end=s.t))
print(json.dumps(dict(n=n, wall_s=dt, s_per_system=dt/n, rows=rows), indent=1)[:3000])
