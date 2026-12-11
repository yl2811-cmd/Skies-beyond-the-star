"""Drive the installed SPOCK clock and classifier after a controlled friction update."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import LAUNCHER, TREE, HYBRID
from predictor import Predictor, snapshot
sys.path[:0] = [str(TREE),str(TREE.parent/"kx218-global-field-20261203i"),
                str(HYBRID/"sandbox-native-a7/KX218/model/test/solver")]
import paper_physics as physics
import paper_switches as sw
import rebound


def build(e,i):
    sim = rebound.Simulation(); sim.G=4*math.pi**2
    sim.add(m=1,name="star")
    for n,a,m in [("asteroid",.6,1e-15),("r1",1.,3e-6),("r2",1.105,4e-6),
                  ("r3",1.2,2e-6),("jovian",4.,.002)]:
        sim.add(m=m,a=a,e=e,inc=i,omega=.5*a,Omega=.1*a,M=2*a,primary=sim.particles[0],name=n,r=1e-5)
    return SimpleNamespace(direct_sim=sim,bodies={p.name:{"kind":"giant" if p.name=="jovian" else "e"}
        for p in list(sim.particles)[1:]},radii={p.name:p.r for p in sim.particles},
        g=SimpleNamespace(info={p.name:{} for p in sim.particles}),elapsed=0,age=3.26,
        observer=SimpleNamespace(root=9,origin={"root":9},seed=1))


def main():
    from contextlib import closing
    e,i=.04,.006
    sw.A6_BODY_DFD=True; sw.A6_BODY_KICK=False; sw.A6_BODY_OU=True
    system=SimpleNamespace(calls={})
    k=.02
    ev,iv=physics._vec_step(system,np.array([e,0.]),np.array([i,0.]),
                            [0.,0.,0.,0.,k,k,0.,0.,0.,0.,0.],100.)
    assert 0<ev[0]<e and 0<iv[0]<i
    before,after=build(e,i),build(ev[0],iv[0])
    after.elapsed=100.
    assert snapshot(before)[1] == [["r1","r2","r3"]]
    with closing(Predictor(LAUNCHER)) as model:
        f=model.forecast(before,1e10); h=model.forecast(after,1e10)
        repeat=model.forecast(before,1e10)
        assert f==repeat and f["input_sha256"]!=h["input_sha256"]
        a,b = f["predictions"][0], h["predictions"][0]
        assert a["pair"] and b["pair"] and a["median_years"]!=b["median_years"]
        print(json.dumps(dict(model=model.identity, input_e=[e,ev[0]], input_i_rad=[i,iv[0]],
                            clock_before=a, clock_after=b, same_input_reproducible=True)))
if __name__=="__main__":
    main()
