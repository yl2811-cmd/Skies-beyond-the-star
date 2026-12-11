# KX218B speed path (Claude 12-11): does SPOCK 2.1.1 GiantImpactPhaseEmulator.step keep a monotonic clock?
# step() sets sim.t = t_inst, where t_inst comes from DeepRegressor on sim_subset(..., copy_time=False) copies (t=0),
# i.e. a time measured from the current state. Print sim.t and N after every step for a few KG10 seeds.
import os, sys, json, random
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kx218b_ic import build
from spock import GiantImpactPhaseEmulator
out = []
for seed in (1001, 1002, 1003):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    em = GiantImpactPhaseEmulator(seed=seed)
    sim, meta = build('kg10', seed, giants=False)
    for p in sim.particles: p.r = 0.0
    tmax = 3e8; trace = []
    while sim.t < tmax and sim.N > 2:
        t_before, n_before = sim.t, sim.N - 1
        sim = em.step(sim, tmax)
        trace.append((t_before, sim.t, n_before, sim.N - 1))
        if len(trace) > 40: break
    back = [x for x in trace if x[1] < x[0]]
    out.append(dict(seed=seed, steps=len(trace), backwards=len(back), trace=trace))
    print('seed', seed, 'steps', len(trace), 'time went backwards', len(back))
    for x in trace[:16]: print('   t %.3e -> %.3e   N %d -> %d' % x)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
