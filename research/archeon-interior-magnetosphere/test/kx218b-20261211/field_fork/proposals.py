"""Conditional contact geometry for an emulator-nominated rocky pair (experiment)."""
import math
import numpy as np
from scipy.optimize import least_squares


def arc(particle, star, grav):
    """A position and velocity on the current osculating ellipse, parameterized by eccentric anomaly."""
    o = particle.orbit(primary=star)
    if not 0 <= o.e < 1 or not o.a > 0:
        return None
    n = np.array([math.cos(o.Omega), math.sin(o.Omega), 0.])
    t = np.array([-n[1]*math.cos(o.inc), n[0]*math.cos(o.inc), math.sin(o.inc)])
    u = math.cos(o.omega)*n + math.sin(o.omega)*t
    v = -math.sin(o.omega)*n + math.cos(o.omega)*t
    s = math.sqrt(1-o.e**2)
    def state(angle):
        c, b = math.cos(angle), math.sin(angle)
        return (o.a*((c-o.e)*u + s*b*v),
                math.sqrt(grav*(star.m+particle.m)/o.a)*(-b*u+s*c*v)/(1-o.e*c))
    return state


def contact(sim, pair, radii, age, rng):
    """Sample incoming focused cross section conditional on two osculating arcs meeting within a mutual Hill radius."""
    p, q = [sim.particles[n] for n in pair]
    star = sim.particles[0]
    arcs = [arc(b, star, sim.G) for b in (p, q)]
    if None in arcs:
        return None
    def displacement(theta):
        return arcs[0](theta[0])[0] - arcs[1](theta[1])[0]
    # Multiple basins can contain the two mutual nodes. Choose among accessible
    # convergence basins by their random phase starts; this is not a measured phase distribution.
    solutions = []
    for angles in rng.uniform(-math.pi, math.pi, size=(8, 2)):
        sol = least_squares(displacement, angles, max_nfev=80)
        x, v = arcs[0](sol.x[0])
        y, w = arcs[1](sol.x[1])
        hill = .5*(np.linalg.norm(x)+np.linalg.norm(y))*((p.m+q.m)/(3*star.m))**(1/3)
        if sol.success and np.linalg.norm(x-y) < hill:
            solutions.append((x,v,y,w))
    if not solutions:
        return None
    x,v,y,w = solutions[rng.integers(len(solutions))]
    u = w-v
    speed = np.linalg.norm(u)
    if speed < 1e-12:
        return None
    axis = u/speed
    ref = np.eye(3)[np.argmin(np.abs(axis))]
    t = np.cross(axis, ref)
    t /= np.linalg.norm(t)
    az = rng.uniform(0., 2*math.pi)
    tangent = t*math.cos(az) + np.cross(axis,t)*math.sin(az)
    # Area-uniform b at infinity conditional on contact, deflected by the two-body hyperbola.
    radius = radii[pair[0]]+radii[pair[1]]
    mu = sim.G*(p.m+q.m)
    b = math.sqrt(rng.random())*radius*math.sqrt(1+2*mu/(radius*speed**2))
    from phase_b_f216 import focused_flyby
    # This helper uses the transverse approach offset and the asymptotic velocity.
    outer_r, outer_v, _ = focused_flyby(tangent*b, u, mu, radius)
    from core_f216 import conic, state_at_radius
    surface = state_at_radius(outer_r, outer_v, mu, radius)
    if surface is None:
        return None
    rr, vv = surface
    peri = conic(rr, vv, mu)["q"]
    frac = q.m/(p.m+q.m)
    centre = (1-frac)*x + frac*y
    vel = (1-frac)*v + frac*w
    epoch = age*1e6 + sim.t
    return dict(pair=pair, geometry="kx218b-conditional-contact",
                geometry_model="sampled osculating arcs and focused area; conditional on SPOCK rocky collision",
                entry_year=epoch, flight_years=0., t_myr=epoch/1e6,
                host_position_au=(centre-frac*rr).tolist(), host_velocity_auyr=(vel-frac*vv).tolist(),
                relative_position_au=rr.tolist(), relative_velocity_auyr=vv.tolist(),
                arc_separation_au=float(np.linalg.norm(x-y)), vinf_auyr=float(speed), peri_au=float(peri))
