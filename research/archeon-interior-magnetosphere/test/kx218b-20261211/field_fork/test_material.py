"""Native physics fixtures. Controlled events exercise transfers that are rare at registered birth."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import TREE
from material import bind_observer, promote, settle_tide
from passages import install_detector
from proposals import contact


def inventories(g):
    from field_material import material_state
    s = material_state(g)
    rows = list(s["sources"].values()) + [r for r in s["bodies"].values() if "comp" in r]
    import chem210
    carriers = np.sum([r["comp"] for r in rows] + list(s["lost"].values()), axis=0)
    return (sum(r["m"] for r in rows) + sum(sum(v) for v in s["lost"].values()),
            np.array([chem210.element(carriers, el) for el in chem210.ELEMENTS]))


def check_stock(g, before):
    after = inventories(g)
    delta = abs(after[0]-before[0])/before[0]
    delta_elements = np.abs(after[1]-before[1]).sum()/before[0]
    if max(delta, delta_elements) > 1e-11:
        raise AssertionError((delta, delta_elements))
    g._kx8_check("kx218b physics fixture")
    return dict(mass_error=delta, element_L1=delta_elements)


def main(work):
    sys.path.insert(0, str(TREE))
    import system
    import opening
    import paper_switches as sw
    setup = opening.configure(work)
    g, desc, _ = system.construct(work, work/"node", 9, 3.26, setup=setup)
    import field_material as fm
    from core_f216 import conic
    from stellar_field import physical_radius
    obs = fm.SharedMaterial(g, dict(root=9,age=3.26), float("inf"), 0, 500, 12)
    bind_observer(obs)
    report = {}
    initial = inventories(g)
    line = g._f216_pb_line()
    report["line_earth"] = line/g._f216["G"].MEARTH
    rock = g.sim.particles["e0"]
    host = g.sim.particles["atlas"]
    # A denser synthetic host exposes both Roche & surface branches outside the gas envelope.
    host.r *= .35
    r = physical_radius(g,rock)
    scale = r*(host.m/rock.m)**(1/3)
    surf = host.r+r
    peri = max(1.1*surf, .90*scale)
    assert surf < peri < 1.98*scale
    event = dict(pair=["atlas","e0"], t_myr=3.26, kx218b_tide=True, peri_au=peri, vinf_auyr=.75,
                 geometry_model="controlled noncontact periapse")
    # A favourable orientation must materialize in the field; unfavourable draws debit nothing.
    for serial in range(60):
        g.sim.t = serial*.01
        settle_tide(g, event)
        rows = [r for r in g._f216["rec"] if r["k"]=="kx218b_tide"]
        if rows[-1]["outcome"]=="stripped":
            break
        assert rows[-1]["outcome"]=="unfavourable_orientation"
        check_stock(g,initial)
    else:
        raise AssertionError("no funded stripping")
    tide = rows[-1]
    assert tide["field_msun"] > 0 and tide["source"] in fm.material_state(g)["sources"]
    report["tide"] = dict(**tide, **check_stock(g,initial))
    # Controlled high-speed impact with real material receivers.
    p,q = (g.sim.particles[n] for n in ("e1","e2"))
    R = sum(physical_radius(g,k) for k in (p,q))
    speed = 2.8*math.sqrt(2*g.sim.G*(p.m+q.m)/R)
    star = g.sim.particles[0]
    hit = dict(pair=[p.name,q.name], geometry="kx218b-conditional-contact",
               t_myr=3.260001, host_position_au=(np.asarray(p.xyz)-star.xyz).tolist(),
               host_velocity_auyr=(np.asarray(p.vxyz)-star.vxyz).tolist(),
               relative_position_au=[R,0.,0.], relative_velocity_auyr=[-speed,.2*speed,0.])
    s0 = set(fm.material_state(g)["sources"])
    obs.resolve(hit)
    debris = [r for r in g._f216["rec"] if r["k"]=="deb" and r["tr"] not in s0]
    assert obs.events and debris and all(r["m"]>0 for r in debris)
    report["impact"] = dict(sources=len(debris), debris_earth=sum(r["m"] for r in debris)/g._f216["G"].MEARTH,
                            **check_stock(g, initial))
    # Scale a second pair before recording a new fixture budget. A large LS12 tail
    # must promote its own funded members without editing their size bins in the test.
    p, q = (g.sim.particles[n] for n in ("e3","e4"))
    for body in (p,q):
        factor = 4*g._f216["G"].MEARTH/body.m
        body.m *= factor
        g._kx8_comp[body.name] *= factor
        body.r = g._kx8_r(body.name)
    g._f216_index()
    initial = inventories(g)
    R = sum(physical_radius(g,k) for k in (p,q))
    speed = 3*math.sqrt(2*g.sim.G*(p.m+q.m)/R)
    hit = dict(hit, pair=["e3","e4"], t_myr=3.260002,
               host_position_au=(np.asarray(p.xyz)-g.sim.particles[0].xyz).tolist(),
               host_velocity_auyr=(np.asarray(p.vxyz)-g.sim.particles[0].vxyz).tolist(),
               relative_position_au=[R,0.,0.],relative_velocity_auyr=[-speed,.2*speed,0.])
    idx = len(g._f216["rec"])
    obs.resolve(hit)
    rec = g._f216["rec"][idx:]
    born = {v["tr"] for v in rec if v["k"]=="deb"}
    promoted = [v for v in rec if v["k"]=="promotion" and v["tr"] in born]
    assert promoted and all(v["m"] >= line for v in promoted), (len(born),len(promoted))
    report["large_impact"] = dict(promoted=len(promoted), mass_earth=sum(v["m"] for v in promoted)/g._f216["G"].MEARTH,
                                  **check_stock(g,initial))
    # Move mass within one controlled source spectrum to fund exactly one member at the line.
    # Re-use a bound, sufficiently massive source; scalar mass and composition are untouched.
    grid = g._f216_ugrid()[0]
    j = np.flatnonzero(grid.mmean == line).item()
    sources = fm.material_state(g)["sources"]
    donor = next(p for p in g.sim.particles if p.name in sources
                 and p.m > 1.1*line and p.orbit(primary=g.sim.particles[0]).e < 1)
    donor_name = donor.name
    meta = g.info[donor_name]["f216"]
    shares = np.zeros(grid.nb)
    shares[j], shares[0] = line/donor.m, 1-line/donor.m
    meta.update(grid="u",gm=shares.tolist())
    promote(g,3.260001)
    rows = [r for r in g._f216["rec"] if r["k"]=="promotion"]
    assert any(r["tr"]==donor_name and r["m"]==line and r["b"] in fm.material_state(g)["bodies"] for r in rows)
    report["promotion"] = dict(body=rows[-1]["b"], mass_earth=rows[-1]["m"]/g._f216["G"].MEARTH,
                               **check_stock(g,initial))
    # On intersecting synthetic arcs, the conditional contact must be inbound and exactly at the surface.
    sim = g.rebound.Simulation()
    sim.G = g.sim.G
    sim.add(m=.91, name="star")
    for name,a,e,omega in [("r1",1,.12,0.),("r2",1.07,.13,2.8)]:
        sim.add(m=1e-6,r=3e-5,primary=sim.particles[0],a=a,e=e,inc=.002,omega=omega,name=name)
    rr = dict(r1=3e-5,r2=3e-5)
    event = contact(sim,["r1","r2"],rr,3.26,np.random.default_rng(7))
    assert event and math.isclose(np.linalg.norm(event["relative_position_au"]),6e-5,rel_tol=1e-12)
    assert np.dot(event["relative_position_au"],event["relative_velocity_auyr"]) < 0
    report["sampled_impact"] = event
    print(json.dumps(report, allow_nan=False))

if __name__ == "__main__":
    main(Path(sys.argv[1]))
