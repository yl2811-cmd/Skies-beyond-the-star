"""Adapters for the registered material owner. Masses use solar units, lengths AU and time years."""
import hashlib
import inspect
import math
import textwrap

import numpy as np


def key_rng(g, *labels):
    seed = repr((tuple(g.info["__f216__"]["key"]), g.sim.t, labels)).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(seed).digest()[:16], "big"))


def promote(g, age):
    import phase_b_f216
    line = g._f216_pb_line()
    if line is None:
        raise ValueError("missing registered promotion bin")
    state = g.info["__f216__"]
    # Before the first cascade the native promotion logger still needs its initial index.
    # Supply the initial index for the duration of the ledger write only.
    had_grind = "grind" in state
    old = state.get("grind")
    if old is None:
        state["grind"] = {"k": g._f216["g0"][0]}
    try:
        phase_b_f216.promote(g, int(state["grind"]["k"]), age, line_msun=line)
    finally:
        if old is None:
            if had_grind:
                state["grind"] = old
            else:
                state.pop("grind")


def impact_spectrum(g):
    """Allow the native ejecta spectrum to fund clumps above the body line before promotion."""
    import stellar_field
    original = g._f216_new_tracer
    def new_tracer(sim, k, kind_sfd, **kw):
        meta = original(sim, k, kind_sfd, **kw)
        if kind_sfd != "ls12_tail" or not kw.get("born_here") or not g._f216["par"]["debris"]:
            return meta
        p = sim.particles[k]
        rec = g._f216["rec"][-1]
        if rec["k"] != "deb" or rec["tr"] != p.name:
            raise RuntimeError("native debris birth receipt mismatch")
        par = g._f216["par"]
        cap = rec["mdeb"]*(3-par["soup_beta"])/(par["soup_nslr"]*par["soup_beta"])
        if min(cap, p.m) >= g._f216_pb_line():
            bins = stellar_field.fragment_spectrum(g, p.m, cap, meta["integer_from"],
                                                  key_rng(g, "impact tail", p.name))
            grid = g._f216_ugrid()[0]
            set_bins(g, p, meta, bins, grid)
            rec.update(gm=meta["gm"], dtop_km=meta["dmax_km"], physical_cap_msun=cap)
        return meta
    g._f216_new_tracer = new_tracer


def set_bins(g, p, meta, bins, grid):
    if not np.all(np.isfinite(bins)) or np.any(bins < 0) or not math.isclose(
            math.fsum(bins), p.m, rel_tol=5e-13):
        raise ArithmeticError("unfunded debris bins")
    meta.update(gm=(bins / p.m).tolist(), dmax_km=float(grid.dgeo[np.flatnonzero(bins)[-1]]))
    sfd = g._f216_sfd(meta)
    p.r = g._f216["G"].KX210_F_DET * 0.5 * sfd.d_eff / sfd.au_km


def settle_tide(g, hit, contact_resolver=None):
    import coherent_tide_source
    import inventory_f216
    import roche_cal
    host, victim = hit["pair"]
    if victim in g._f216["pool"]:
        g._f216_chem(names=(victim,))
    p = g.sim.particles[victim]
    line = g._f216_pb_line()
    rng = key_rng(g, "coherent tide", host, victim)
    # Adopt the project's encounter law as a rubble-pile approximation for rocky victims.
    row = coherent_tide_source.encounter(g, host, victim, hit["peri_au"], hit["vinf_auyr"], rng,
        embryo_me=line/g._f216["G"].MEARTH, onset=roche_cal.C_ONSET,
        full=roche_cal.C_ONSET*roche_cal.FULL_RATIO, cohesion_pa=100., piece_fraction=roche_cal.PIECE)
    record = dict(k="kx218b_tide", t=hit["t_myr"], pair=[host, victim], geometry=hit["geometry_model"],
                  peri_au=hit["peri_au"], vinf_auyr=hit["vinf_auyr"], outcome=row["outcome"])
    if row["outcome"] == "contact" and contact_resolver is not None:
        # Supply settled at this event can change the surface after TRACE sampled the pair.
        from core_f216 import state_at_radius
        from stellar_field import physical_radius
        h = g.sim.particles[host]
        R = physical_radius(g,h)+physical_radius(g,p)
        rr,vv = hit["relative_sample_au"], hit["relative_sample_auyr"]
        crossing = state_at_radius(rr,vv,g.sim.G*(h.m+p.m),R)
        if crossing is not None:
            star = g.sim.particles[0]
            contact_hit = dict(hit, geometry="kx218b-conditional-contact",
                geometry_model="reprojected TRACE relative sample after supply",
                host_position_au=(np.asarray(h.xyz)-star.xyz).tolist(),
                host_velocity_auyr=(np.asarray(h.vxyz)-star.vxyz).tolist(),
                relative_position_au=crossing[0].tolist(), relative_velocity_auyr=crossing[1].tolist())
            contact_hit.pop("kx218b_tide")
            contact_resolver(contact_hit)
            return
    if row["outcome"] not in ("partial", "full"):
        g._f216["rec"].append(record)
        return
    # 25% favourable orientations for this rubble-pile calibration. The draw is per passage.
    if rng.random() >= roche_cal.ENCOUNTER_FRACTION:
        g._f216["rec"].append(dict(record, outcome="unfavourable_orientation"))
        return
    # Roche calibration retains at least the empirical core; reconstruct native funded bins for this loss.
    from partial_tides import coherent_source
    from stellar_field import fragment_spectrum
    grid = g._f216_ugrid()[0]
    cut = inventory_f216.cut(grid, g._f216["par"].get("soup_whole_km") or inventory_f216.MIN_DIAMETER_KM)
    m = p.m
    debit = coherent_source(grid, cut, m, (1-roche_cal.REMNANT)*row["stripped"]/m, line,
                            roche_cal.PIECE, lambda lost, cap, j: fragment_spectrum(g, lost, cap, j, rng))
    bins = debit["core_bins"] + debit["chips"]
    lost = math.fsum(bins)
    if not lost:
        return
    x, v = np.asarray(p.xyz), np.asarray(p.vxyz)
    cf = np.asarray(g._kx8_comp[victim]).copy()
    prov = np.asarray(g._kx9_prov[victim]).copy()
    spin = np.asarray(g.spin.get(victim, np.zeros(3))).copy()
    keep = debit["kept"]
    # A tangential separation keeps the field centroid outside the donor without
    # a net change in barycentre, linear momentum or orbital angular momentum.
    if keep:
        h = g.sim.particles[host]
        axis = np.cross(np.asarray(p.xyz)-h.xyz, np.asarray(p.vxyz)-h.vxyz)
        axis /= np.linalg.norm(axis)
        from stellar_field import physical_radius
        separation = 3. * physical_radius(g, p) * axis
        p.xyz = x - separation*(lost/m)
        x = x + separation*(keep/m)
    if keep:
        p.m = keep
        g._kx8_comp[victim] = cf*(keep/m)
        g.spin[victim] = spin*(keep/m)
        p.r = g._kx8_r(victim)
    else:
        g.sim.remove(p.index)
        g._kx8_comp.pop(victim)
        g._kx9_prov.pop(victim)
        g.spin.pop(victim, None)
        g.removed.append(dict(name=victim, t=hit["t_myr"], m=m, why="kx218b_tide"))
    # One statistical population shares the parent's velocity. It begins phase mixed
    # in the material field; the unresolved ejecta energy distribution is not advanced individually.
    n = g._name("f")
    g.sim.add(name=n, m=lost, x=x[0], y=x[1], z=x[2], vx=v[0], vy=v[1], vz=v[2])
    g._kx8_comp[n] = cf - cf*(keep/m)
    g._kx9_prov[n] = prov
    g.spin[n] = spin - spin*(keep/m)
    loc = float(np.linalg.norm(x-g.sim.particles[0].xyz))
    meta = dict(grid="u", sfd="ls12_tail", m0=lost, born=hit["t_myr"], integer_from=cut,
                tsyn=2*math.pi*math.sqrt(loc**3/(g.sim.G*g.sim.particles[0].m)))
    g.info[n] = dict(kind="f", cls="swarm", r0=g.info[victim].get("r0"),
                     parent=victim, born=hit["t_myr"], f216=meta)
    set_bins(g, g.sim.particles[n], meta, bins, grid)
    state = g.info["__f216__"]
    g._f216["rec"].append(dict(k="deb", t=hit["t_myr"], tr=n, src=victim, m=lost,
        mdeb=lost, dtop_km=meta["dmax_km"], gm=meta["gm"],
        gk=(state.get("grind") or {"k":g._f216["g0"][0]})["k"]))
    record.update(core_msun=keep, field_msun=lost, source=n, parent_msun=m,
                  outcome="stripped", ejecta_orbits="phase-mixed field, parent velocity, barycentric position split")
    g._f216["rec"].append(record)
    g._f216["dirty"] = True
    g._f216_index()
    promote(g, hit["t_myr"])


def balance_sampled_contact(g, hit, resolver):
    """Place the sampled contact in the original barycentric frame and quantify the orbital approximation."""
    p, q = [g.sim.particles[name] for name in hit["pair"]]
    star = g.sim.particles[0]
    mass = p.m + q.m
    before_x = p.m*np.array(p.xyz) + q.m*np.array(q.xyz)
    before_p = p.m*np.array(p.vxyz) + q.m*np.array(q.vxyz)
    positions = np.array([hit["host_position_au"], np.array(hit["host_position_au"])+hit["relative_position_au"]])
    velocities = np.array([hit["host_velocity_auyr"], np.array(hit["host_velocity_auyr"])+hit["relative_velocity_auyr"]])
    weights = np.array([p.m,q.m])
    after_x = mass*np.array(star.xyz) + weights @ positions
    after_p = mass*np.array(star.vxyz) + weights @ velocities
    def orbital(x, v):
        angular = np.sum(weights[:,None]*np.cross(x,v), axis=0)
        energy = weights @ (np.sum(v*v,axis=1)/2 - g.sim.G*star.m/np.linalg.norm(x,axis=1))
        return angular, energy
    L0, E0 = orbital(np.array([p.xyz,q.xyz])-star.xyz, np.array([p.vxyz,q.vxyz])-star.vxyz)
    L1, E1 = orbital(positions,velocities)
    hit.update(projection_stellar_orbital_dL=(L1-L0).tolist(), projection_stellar_orbital_dE=float(E1-E0))
    resolver(hit)
    total = math.fsum(b.m for b in g.sim.particles)
    dx, dv = (after_x-before_x)/total, (after_p-before_p)/total
    for body in g.sim.particles:
        body.xyz = np.array(body.xyz)-dx
        body.vxyz = np.array(body.vxyz)-dv


def bind_observer(obs):
    """Tides share the native chronological queue, including any supply due before the event."""
    from field_material import SharedMaterial
    src = textwrap.dedent(inspect.getsource(SharedMaterial.observe))
    site = "                from core_f216 import state_at_radius"
    if src.count(site) != 1:
        raise RuntimeError("field event interface changed")
    src = src.replace(site, """                if hit.get('kx218b_tide'):
                    self.resolve(hit)
                    altered.update(hit['pair'])
                    continue
""" + site)
    kind = "h.get('geometry')=='permanent-TRACE'"
    if src.count(kind) != 1:
        raise RuntimeError("native contact queue dispatch changed")
    src = src.replace(kind, "h.get('geometry') in ('permanent-TRACE','kx218b-conditional-contact')")
    ns = dict(vars(inspect.getmodule(SharedMaterial)))
    exec(compile(src, "<KX218B material queue>", "exec"), ns)
    obs.observe = ns["observe"].__get__(obs)
    contact = obs.resolve
    def resolve(hit):
        if hit.get("kx218b_tide"):
            settle_tide(obs.g, hit, resolve)
        else:
            if hit["geometry"] == "kx218b-conditional-contact":
                balance_sampled_contact(obs.g, hit, contact)
            else:
                contact(hit)
            promote(obs.g, hit["t_myr"])
    obs.resolve = resolve
    impact_spectrum(obs.g)
