"""Exercise the actual TRACE detector and the conditional-contact reservation."""
import math
import json
from types import SimpleNamespace
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import TREE, HYBRID
sys.path[:0] = [str(TREE),str(TREE.parent/"kx218-global-field-20261203i"),
                str(HYBRID/"sandbox-native-a7/KX218/model/test/solver")]
import rebound
import field_contact
from passages import install_detector


def flyby(peri, giant=True):
    sim = rebound.Simulation()
    sim.G = 4*math.pi**2
    sim.add(m=.91,name="star",r=.001)
    mass, small = .0003, 1e-7
    sim.add(m=mass,r=.0003,x=4.,vy=3.,name="host")
    mu, speed = sim.G*(mass+small), 1.
    e = 1 + peri*speed**2/mu
    p = peri*(1+e)
    angle = -math.acos((p/.0018-1)/e)
    c,s=math.cos(angle), math.sin(angle)
    sim.add(m=small,r=.000035,x=4.+.0018*c,y=.0018*s,
            vx=-math.sqrt(mu/p)*s,vy=3.+math.sqrt(mu/p)*(e+c),name="rock")
    sim.integrator="trace"
    sim.dt=1e-6
    kinds = {"host":{"kind":"giant" if giant else "e"}, "rock":{"kind":"e"}}
    system=SimpleNamespace(bodies=kinds, masses=dict(host=mass, rock=small),
                           g=SimpleNamespace(info={"host":{},"rock":{}}))
    undo=install_detector(system)
    try:
        result=field_contact.trace_to(sim,.01,3.26,dict(star=.001, host=.0003,rock=.000035))
        assert sim.particles["host"].r==.0003
        return result
    finally:
        undo()


def conditional():
    sim = rebound.Simulation()
    sim.G=4*math.pi**2
    sim.add(m=.91,name="star",r=.001)
    for n,a,e,om in [("r1",1,.12,0.),("r2",1.07,.13,2.8)]:
        sim.add(m=1e-6,r=3e-5,primary=sim.particles[0],a=a,e=e,inc=.002,omega=om,name=n)
    sim.integrator="trace"; sim.dt=.001
    system=SimpleNamespace(bodies={n:{"kind":"e"} for n in ("r1","r2")},
        masses={"r1":1e-6,"r2":1e-6},g=SimpleNamespace(info={"r1":{},"r2":{}}),
        emulator_event=(.01,["r1","r2"],7),refine_orbit=True)
    undo=install_detector(system)
    try:
        hit,=field_contact.trace_to(sim,.02,3.26,dict(star=.001,r1=3e-5,r2=3e-5))
        assert sim.t==.01 and sim.dt==.001 and system.emulator_event is None
        assert hit["geometry"]=="kx218b-conditional-contact" and hit["pair"]==["r1","r2"]
        assert math.isclose(np.linalg.norm(hit["relative_position_au"]),6e-5,rel_tol=1e-10)
        return hit["geometry"]
    finally:
        undo()

if __name__=="__main__":
    hit,=flyby(.00060)
    assert hit["kx218b_tide"] and abs(hit["peri_au"]/.00060-1)<.001
    inside,=flyby(.00028)
    assert not inside.get("kx218b_tide") and inside["geometry"]=="permanent-TRACE"
    assert not flyby(.0015)
    print(json.dumps(dict(reconstructed_peri_au=hit["peri_au"], specified_peri_au=.00060,
                         penetrating=inside["geometry"],exterior_events=0,proposal=conditional())))
