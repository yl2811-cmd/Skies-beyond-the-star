"""Detect giant/rock encounters from samples of the relative orbit inside a Roche search sphere."""
import inspect
import math
import textwrap

import numpy as np


def tide_at_sample(current, p, q, start, end, age, radii, kinds):
    import core_f216
    import roche_cal
    if kinds.get(q.name) == "giant":
        p, q = q, p
    if kinds.get(p.name) != "giant" or q.name not in kinds or kinds[q.name] == "giant":
        return None
    r = np.array(q.xyz) - p.xyz
    v = np.array(q.vxyz) - p.vxyz
    mu = current.G*(p.m+q.m)
    c = core_f216.conic(r, v, mu)
    surface = radii[p.name] + radii[q.name]
    vinf = math.sqrt(max(0., 2*c["eps"]))
    limit = roche_cal.C_ONSET*radii[q.name]*(p.m/q.m)**(1/3)
    if not surface < c["q"] or c["q"]*(1+vinf**2*c["q"]/(2*mu))**(1/3) >= limit:
        return None
    when = current.t + core_f216.t_peri(c, mu)
    if not start < when <= end:
        return None
    epoch = age*1e6 + when
    return when, dict(pair=[p.name, q.name], geometry="permanent-TRACE", kx218b_tide=True,
                      geometry_model="sampled TRACE relative state, local two-body periapse approximation",
                      peri_au=c["q"], vinf_auyr=vinf, relative_sample_au=r.tolist(),
                      relative_sample_auyr=v.tolist(), sample_elapsed_year=current.t,
                      t_myr=epoch/1e6, entry_year=epoch, flight_years=0.)


def install_detector(system):
    import field_contact
    import roche_cal
    original = field_contact.trace_to
    src = textwrap.dedent(inspect.getsource(original))
    site = "            if r@v>=0:return 0"
    insert = """            pair = tuple(sorted((p.name, q.name)))
            if not recent or pair not in recent or current.t-recent[pair] >= repeat:
                tide = tide_at_sample(current,p,q,start,end,age,radii,kinds)
                if tide is not None:
                    found.append(tide)
                    current.stop()
                    return 0
"""
    if src.count(site) != 1:
        raise RuntimeError("field contact detector interface changed")
    ns = dict(vars(field_contact), tide_at_sample=tide_at_sample)
    exec(compile(src.replace(site, insert+site), "<KX218B relative orbit sampling>", "exec"), ns)
    detector = ns["trace_to"]

    def trace(sim, end, age, radii, recent=None, repeat=0., sources=()):
        # The material engine owns swarm-giant encounters. The enlarged radii below only
        # control candidate detection. Its physical surface stays in the radii mapping.
        kinds = {n: b["kind"] for n, b in system.bodies.items() if "f216" not in system.g.info[n]}
        ns["kinds"] = kinds
        rocks = [radii[n] / system.masses[n]**(1/3) for n, k in kinds.items() if k != "giant"]
        original_r = {}
        old_dt = sim.dt
        if getattr(system, "refine_orbit", False):
            sim.dt *= 0.5
        try:
            for n, kind in kinds.items():
                if kind == "giant" and rocks:
                    p = sim.particles[n]
                    original_r[n] = p.r
                    p.r = max(p.r, roche_cal.C_ONSET * max(rocks)*p.m**(1/3))
            event = getattr(system, "emulator_event", None)
            due_here = event is not None and sim.t < event[0] <= end
            hits = detector(sim, event[0] if due_here else end, age, radii, recent, repeat, sources)
            if hits or not due_here:
                return hits
            # A prior direct encounter invalidates the forecast at the field boundary.
            # Proposal at the actual boundary can enter the material owner's event queue only once.
            system.emulator_event = None
            from proposals import contact
            if not recent or tuple(sorted(event[1])) not in recent:
                hit = contact(sim, event[1], radii, age, np.random.default_rng(event[2]))
                if hit:
                    return [hit]
            return [] if sim.t >= end else detector(sim, end, age, radii, recent, repeat, sources)
        finally:
            sim.dt = old_dt
            for n, radius in original_r.items():
                sim.particles[n].r = radius
    field_contact.trace_to = trace
    return lambda: setattr(field_contact, "trace_to", original)
