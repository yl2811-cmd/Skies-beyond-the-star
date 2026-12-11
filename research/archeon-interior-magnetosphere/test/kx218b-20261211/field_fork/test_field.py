"""Exercise one native supply and cascade call on an unsplit registered disk at held orbital coordinates."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import TREE


def main(work):
    sys.path.insert(0,str(TREE))
    import opening
    from system import construct
    setup = opening.configure(work)
    g, _, _ = construct(work,work/"node",9,3.26,setup=setup)
    from field_material import SharedMaterial, material_state
    from batch import settlement
    from material import bind_observer
    obs = SharedMaterial(g,dict(root=9, age=3.26),float("inf"),0,500,12)
    bind_observer(obs)
    obs.serve = settlement()
    dt = obs.period
    start = material_state(g)
    g.sim.t = dt
    obs.remember(dt)
    obs.serve(g,dt,3.26+dt/1e6,1)
    g._f216_chem()
    paid = material_state(g)
    def stock(s,key):
        return math.fsum(r["m"] for r in s[key].values())
    given = stock(start,"sources")-stock(paid,"sources")
    got = math.fsum(paid["bodies"][k]["m"]-v["m"] for k,v in start["bodies"].items())
    assert given > 0 and math.isclose(got,given,rel_tol=1e-7), (given,got)
    # Same physical functions as the coupled step. Held orbits deliberately isolate the field operator.
    g.sim.t = obs.grind_period
    g._f216_soup(1,3.26+g.sim.t/1e6,1,0.)
    close = material_state(g)
    losses = {k:sum(v)-sum(paid["lost"].get(k,[])) for k,v in close["lost"].items()}
    delta = stock(paid,"sources")-stock(close,"sources")
    assert losses.get("blowout",0.)>0 and math.isclose(delta,sum(losses.values()),rel_tol=1e-7), (delta,losses)
    me = g._f216["G"].MEARTH
    print(json.dumps(dict(test="registered unsplit field, held orbital positions",
        supply_years=dt, cascade_years=obs.grind_period, source_debit_earth=given/me,
        host_gain_earth=got/me, dust_loss_earth={k:v/me for k,v in losses.items()},
        cascade_mass_residual_earth=(delta-sum(losses.values()))/me),allow_nan=False))

if __name__=="__main__":
    main(Path(sys.argv[1]))
