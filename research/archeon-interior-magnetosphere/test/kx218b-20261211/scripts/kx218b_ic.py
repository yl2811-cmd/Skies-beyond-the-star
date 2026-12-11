# KX218B: initial conditions for the giant-impact stage, built by the Kokubo et al. (2006) / Kokubo & Genda (2010)
# recipe: all solid mass in isolation-mass protoplanets spaced by b~ = 10 Hill radii (KG10 Sec. 2.1, eq. 1-2).
# Units: AU, yr, Msun (G = 4 pi^2). Read-only with respect to every KX218 install; nothing here touches the chain.
import json
import os
from pathlib import Path
import numpy as np
import rebound as rb

ME = 3.0034896e-6            # Earth mass in Msun
MJ = 9.547919e-4             # Jupiter mass in Msun
GCM2 = (1.495978707e13 ** 2) / 1.98847e33   # 1 g/cm^2 in Msun/AU^2
AU_CM = 1.495978707e13
MSUN_G = 1.98847e33


def m_iso(a, sigma, mstar, btilde):
    """Isolation mass M = 2 pi a b Sigma with b = btilde * (2M/3M*)^(1/3) a  (KG10 eq. 2), solved for M."""
    return (2 * np.pi * a * a * btilde * sigma * (2.0 / (3.0 * mstar)) ** (1.0 / 3.0)) ** 1.5


def protoplanets(mstar, rin, rout, slope, btilde=10.0, sigma1_gcm2=None, mtot_me=None):
    """Place protoplanets from rin outward, each at isolation mass, adjacent separation b~ r_H (KG10).
    Give either sigma1_gcm2 (Sigma at 1 AU) or mtot_me (total solid mass in rin..rout, as in a KX218 head)."""
    if sigma1_gcm2 is None:
        # Sigma = S1 (a/AU)^slope ; integral 2 pi a Sigma da from rin to rout = mtot
        p = slope + 2.0
        integ = 2 * np.pi * ((rout ** p - rin ** p) / p if abs(p) > 1e-12 else np.log(rout / rin))
        s1 = mtot_me * ME / integ
    else:
        s1 = sigma1_gcm2 * GCM2
    out, a = [], rin
    while a <= rout:
        sig = s1 * a ** slope
        m = m_iso(a, sig, mstar, btilde)
        out.append((a, m))
        # next centre solves a' = a + b~ r_H(a'), r_H of the outer protoplanet. Checked 12-11 against KG10 Sec. 2.1:
        # gives n = 16, 2.29 ME, j/M 0.95 j_E for the standard disk (paper: 16, ~2.3 ME, 0.95 j_E);
        # inner-r_H spacing gives 18 / 2.63 ME and mean-r_H 17 / 2.45 ME.
        x = a + btilde * (2 * m / (3 * mstar)) ** (1.0 / 3.0) * a
        for _ in range(60):
            mx = m_iso(x, s1 * x ** slope, mstar, btilde)
            x = a + btilde * (2 * mx / (3 * mstar)) ** (1.0 / 3.0) * x
        a = x
    return out, s1


def radius_au(m_msun, rho_gcc):
    return ((3 * m_msun * MSUN_G) / (4 * np.pi * rho_gcc)) ** (1.0 / 3.0) / AU_CM


def build(case, seed, giants=True):
    """case: 'kg10' (KG10 standard disk, 1 Msun, no giants) or 'archeon09' (KX218 root 09 head: 0.91 Msun,
    rock 2.615 ME in 0.7713-3.0684 AU, slope -1.5, Atlas and the ice giant from head-09 scenarios)."""
    rng = np.random.default_rng(seed)
    if case == 'kg10':
        mstar, rin, rout, slope, rho = 1.0, 0.5, 1.5, -1.5, 3.0
        pps, s1 = protoplanets(mstar, rin, rout, slope, 10.0, sigma1_gcm2=10.0)
        gl = []
        rstar = 0.005
    elif case == 'archeon09':
        h = json.load(open(HEAD09))
        mstar = h['star_mass']; d = h['disk']
        rin, rout, slope, rho = d['rin'], d['rout'], d['slope'], d['rho_gcc']
        pps, s1 = protoplanets(mstar, rin, rout, slope, 10.0, mtot_me=d['m_total_mearth'])
        gl = h['scenarios']['atlas'] if giants else []
        rstar = 0.005  # contact radius of the star for merges in the N-body arm (head uses r_sun_au 0.1 as a removal radius)
    else:
        raise ValueError(case)
    sim = rb.Simulation()
    sim.units = ('yr', 'AU', 'Msun')
    sim.add(m=mstar, r=rstar, hash='star')
    # KG10: Rayleigh e, i with rms e = 2 rms i = 0.01 (i in radians); a Rayleigh with scale s has rms s*sqrt(2)
    se, si = 0.01 / np.sqrt(2), 0.005 / np.sqrt(2)
    bodies = [(a, m, 'pp%02d' % k, rho, rng.rayleigh(se), rng.rayleigh(si)) for k, (a, m) in enumerate(pps)]
    for g in gl:
        bodies.append((g['a'], g['m_mj'] * MJ, g['name'], g['rho_gcc'], g['e'], np.radians(g['i_deg'])))
    bodies.sort(key=lambda b: b[0])           # SPOCK needs bodies ordered by a (adjacent trios)
    for a, m, name, rh, e, inc in bodies:
        sim.add(m=m, a=a, e=e, inc=inc, Omega=rng.uniform(0, 2 * np.pi), omega=rng.uniform(0, 2 * np.pi),
                M=rng.uniform(0, 2 * np.pi), r=radius_au(m, rh), hash=name)
    sim.move_to_com()
    meta = dict(case=case, seed=seed, giants=bool(gl), mstar=mstar, rin=rin, rout=rout, slope=slope,
                sigma1_gcm2=s1 / GCM2, n_pp=len(pps), mtot_pp_me=sum(m for _, m in pps) / ME,
                m_pp_range_me=[min(m for _, m in pps) / ME, max(m for _, m in pps) / ME])
    return sim, meta


HEAD09 = Path(os.environ.get("KX218_HEAD09",
    Path.home() / "Library/Application Support/SKBS/KX218-native-f3-14-aeb511e719e0/KX218/inputs/head-09.json"))

if __name__ == '__main__':
    for case in ('kg10', 'archeon09'):
        sim, meta = build(case, 1)
        j = sum(p.m * np.sqrt(sim.G * sim.particles[0].m * p.a * (1 - p.e ** 2)) for p in sim.particles[1:]
                if p.hash != rb.hash('atlas') and p.hash != rb.hash('ice'))
        mpp = sum(p.m for p in sim.particles[1:] if p.m < 1e-4)
        print(json.dumps(meta), ' j/M =', j / mpp / np.sqrt(sim.G * sim.particles[0].m * 1.0) if mpp else None)
