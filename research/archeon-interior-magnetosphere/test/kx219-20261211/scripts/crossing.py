# KX218B speed path (Claude 12-11): fast giant-impact model = SPOCK for "when does a separated system break up"
# + a physical orbit-crossing phase (Opik/Wetherill style) instead of SPOCK's "merge at the first close encounter".
#
# Why: on KG10 (paper settings) SPOCK 2.1.1 merges too early (paired, 13 seeds: N 8.5 vs direct 11.3 at 1 Myr) and never
# heats the orbits (mean e 0.017 vs 0.071 at 1 Myr), then stalls at 5.9 bodies (KG10 Table 1: 3.1). Close encounters
# between embryos at ~1 AU are mostly scatterings, not collisions; the crossing phase lasts Myr and pumps e, i.
#
# Crossing phase physics (units AU, yr, Msun, G = 4 pi^2):
#  * pair (j,k) is crossing if apocentre of the inner >= pericentre of the outer, or |a_k-a_j| < 2 sqrt(3) mutual r_H
#  * collision rate (particle in a box): lambda = pi (R_j+R_k)^2 (1 + v_esc^2/v_rel^2) v_rel / V,
#    v_rel = v_K sqrt(e_j^2+e_k^2 + i_j^2+i_k^2) (floor: Hill velocity), V = 2 pi a (2 a max e) (2 a max i), Hill floors
#  * stirring: e^2, i^2 relax toward e_eq = K_STIR v_esc(largest crossing partner)/v_K, i_eq = e_eq/2 on the
#    strong-scattering time tau = K_RELAX * tau_col * 4 v_rel^2 / v_esc^2  (ratio of b_90^2 to the focused collision area)
#  * semi-major axes random-walk by pairwise, energy-conserving kicks of size ~ e a per relaxation time (K_A)
#  * collisions are perfect mergers computed exactly at a common radius inside the orbit overlap (momentum conserved)
# Knobs K_STIR, K_RELAX, K_A are tuned on direct runs / papers (rewards) and examined on KG10 Table 1 (held out).
import os, sys, json, time, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kx218b_ic import build, radius_au, ME

G = 4 * np.pi ** 2
AGES = [1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 2e8, 3e8]


class System:
    def __init__(self, m, a, e, inc, rho=3.0, mstar=1.0, rng=None):
        self.m = np.array(m, float); self.a = np.array(a, float); self.e = np.array(e, float)
        self.i = np.array(inc, float); self.rho = rho; self.M = mstar
        self.R = np.array([radius_au(x, rho) for x in self.m]); self.t = 0.0
        self.rng = rng or np.random.default_rng(0)
        self.events = []

    def sort(self):
        o = np.argsort(self.a)
        for k in ('m', 'a', 'e', 'i', 'R'):
            setattr(self, k, getattr(self, k)[o])

    def remove(self, idx, kind):
        self.events.append(dict(t=self.t, kind=kind, m_me=float(self.m[idx] / ME), a=float(self.a[idx])))
        keep = np.ones(len(self.m), bool); keep[idx] = False
        for k in ('m', 'a', 'e', 'i', 'R'):
            setattr(self, k, getattr(self, k)[keep])


def pair_quantities(s):
    n = len(s.m)
    J, K = np.triu_indices(n, 1)
    aj, ak = s.a[J], s.a[K]
    inner = aj <= ak
    ai_ = np.where(inner, aj, ak); ao = np.where(inner, ak, aj)
    ei_ = np.where(inner, s.e[J], s.e[K]); eo = np.where(inner, s.e[K], s.e[J])
    am = 0.5 * (aj + ak)
    mtot = s.m[J] + s.m[K]
    rh = am * (mtot / (3 * s.M)) ** (1 / 3)
    crossing = (ai_ * (1 + ei_) >= ao * (1 - eo)) | (np.abs(ak - aj) < 2 * np.sqrt(3) * rh)
    vk = np.sqrt(G * s.M / am)
    erel2 = s.e[J] ** 2 + s.e[K] ** 2; irel2 = s.i[J] ** 2 + s.i[K] ** 2
    vh = rh * np.sqrt(G * s.M / am ** 3)
    vrel = np.maximum(vk * np.sqrt(erel2 + irel2), vh)
    Rs = s.R[J] + s.R[K]
    vesc2 = 2 * G * mtot / Rs
    emax = np.maximum(np.maximum(s.e[J], s.e[K]), rh / am)
    imax = np.maximum(np.maximum(s.i[J], s.i[K]), 0.5 * rh / am)
    V = 2 * np.pi * am * (2 * am * emax) * (2 * am * imax)
    lam = np.pi * Rs ** 2 * (1 + vesc2 / vrel ** 2) * vrel / V
    lam = np.where(crossing, lam, 0.0)
    return J, K, crossing, lam, vrel, vesc2, am


def merge(s, j, k):
    """Perfect merger at a common radius in the orbit overlap; momentum conserved exactly."""
    rng = s.rng
    q = np.array([s.a[j] * (1 - s.e[j]), s.a[k] * (1 - s.e[k])]); Q = np.array([s.a[j] * (1 + s.e[j]), s.a[k] * (1 + s.e[k])])
    lo, hi = q.max(), Q.min()
    r = rng.uniform(lo, hi) if hi > lo else 0.5 * (s.a[j] + s.a[k])
    V = np.zeros(3); mt = s.m[j] + s.m[k]
    for x in (j, k):
        v2 = G * s.M * (2 / r - 1 / s.a[x]); h = np.sqrt(G * s.M * s.a[x] * (1 - s.e[x] ** 2))
        vt = min(h / r, np.sqrt(max(v2, 0)))
        vr = np.sqrt(max(v2 - vt ** 2, 0)) * rng.choice([-1, 1])
        u = rng.uniform(0, 2 * np.pi)
        vz = vt * np.sin(s.i[x]) * np.cos(u); vth = vt * np.sqrt(max(1 - (np.sin(s.i[x]) * np.cos(u)) ** 2, 0))
        V += s.m[x] * np.array([vr, vth, vz])
    V /= mt
    v2 = (V ** 2).sum(); a_new = 1 / (2 / r - v2 / (G * s.M))
    h = r * np.sqrt(V[1] ** 2 + V[2] ** 2)
    e_new = np.sqrt(max(0.0, 1 - h ** 2 / (G * s.M * a_new)))
    i_new = np.arctan2(abs(V[2]), V[1])
    big, small = (j, k) if s.m[j] >= s.m[k] else (k, j)
    s.events.append(dict(t=s.t, kind='merge', m1_me=float(s.m[big] / ME), m2_me=float(s.m[small] / ME), r=float(r)))
    s.m[big] = mt; s.a[big] = a_new; s.e[big] = e_new; s.i[big] = i_new; s.R[big] = radius_au(mt, s.rho)
    s.remove(small, 'merged_into_' + str(big))
    s.events.pop()  # the 'merged_into' bookkeeping row is redundant with the merge row


def stir(s, dt, J, K, crossing, lam, vrel, vesc2, am, knobs):
    n = len(s.m)
    if dt <= 0 or not crossing.any():
        return
    vk = np.sqrt(G * s.M / s.a)
    # largest crossing partner (including self) and partner collision rate per body
    mbig = s.m.copy(); rate = np.zeros(n); ratio = np.zeros(n); wsum = np.zeros(n)
    for jj, kk, c, l, vr_, ve2 in zip(J, K, crossing, lam, vrel, vesc2):
        if not c:
            continue
        for x, y in ((jj, kk), (kk, jj)):
            mbig[x] = max(mbig[x], s.m[y]); rate[x] += l
            ratio[x] += l * 4 * vr_ ** 2 / ve2; wsum[x] += l
    act = rate > 0
    Rbig = np.array([radius_au(x, s.rho) for x in mbig])
    vesc_big = np.sqrt(2 * G * mbig / Rbig)
    e_eq = knobs['K_STIR'] * vesc_big / vk; i_eq = 0.5 * e_eq
    tau = np.full(n, np.inf)
    tau[act] = knobs['K_RELAX'] * (ratio[act] / wsum[act]) / rate[act]
    f = np.exp(-dt / tau)
    s.e = np.where(act, np.sqrt(e_eq ** 2 + (s.e ** 2 - e_eq ** 2) * f), s.e)
    s.i = np.where(act, np.sqrt(i_eq ** 2 + (s.i ** 2 - i_eq ** 2) * f), s.i)
    s.e = np.clip(s.e, 0, 0.99)
    # energy-conserving pairwise a kicks
    for jj, kk, c, l, vr_, ve2, am_ in zip(J, K, crossing, lam, vrel, vesc2, am):
        if not c:
            continue
        tau_p = knobs['K_RELAX'] * 4 * vr_ ** 2 / ve2 / l
        mu = s.m[jj] * s.m[kk] / (s.m[jj] + s.m[kk])
        erel = np.sqrt(s.e[jj] ** 2 + s.e[kk] ** 2)
        d = s.rng.normal() * knobs['K_A'] * mu * erel / am_ * np.sqrt(min(dt / tau_p, 1.0))
        inv_j = s.m[jj] / s.a[jj] + d; inv_k = s.m[kk] / s.a[kk] - d
        if inv_j > 0 and inv_k > 0:
            s.a[jj] = s.m[jj] / inv_j; s.a[kk] = s.m[kk] / inv_k


def to_rebound(s):
    import rebound as rb
    sim = rb.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.add(m=s.M)
    for k in np.argsort(s.a):
        sim.add(m=s.m[k], a=s.a[k], e=min(s.e[k], 0.95), inc=s.i[k], Omega=s.rng.uniform(0, 2 * np.pi),
                omega=s.rng.uniform(0, 2 * np.pi), M=s.rng.uniform(0, 2 * np.pi), r=0.0)
    sim.move_to_com()
    return sim


def evolve(s, tmax, knobs, em=None, ages=AGES, max_steps=2_000_000):
    snaps, k_age, steps, spock_calls = [], 0, 0, 0
    ages = [x for x in ages if x <= tmax]
    while s.t < tmax and steps < max_steps:
        steps += 1
        s.sort()
        # removals: ejection / star
        bad = np.where((s.e >= 0.99) | (s.a * (1 - s.e) < 0.01) | (s.a > 100))[0]
        for b in bad[::-1]:
            s.remove(b, 'ejected_or_star')
        if len(s.m) == 0:
            break
        J, K, crossing, lam, vrel, vesc2, am = pair_quantities(s)
        if crossing.any():
            Lam = lam.sum()
            t_col = s.rng.exponential(1 / Lam) if Lam > 0 else np.inf
            # stirring time step: a fraction of the fastest relaxation time among crossing pairs
            tau_p = knobs['K_RELAX'] * 4 * vrel[crossing] ** 2 / vesc2[crossing] / np.maximum(lam[crossing], 1e-300)
            dt_s = max(0.2 * tau_p.min(), 1.0)
            dt = min(t_col, dt_s, tmax - s.t)
            while k_age < len(ages) and ages[k_age] <= s.t + dt:
                snaps.append((ages[k_age], state(s))); k_age += 1
            stir(s, dt, J, K, crossing, lam, vrel, vesc2, am, knobs)
            s.t += dt
            if t_col <= dt_s and s.t < tmax:
                p = lam / Lam
                idx = s.rng.choice(len(p), p=p)
                merge(s, J[idx], K[idx])
            continue
        # no crossing pair: SPOCK predicts when the separated system breaks up (or Hill test for 2 bodies)
        n = len(s.m)
        if n < 2:
            dt_inst = np.inf
        elif n == 2:
            dt_inst = np.inf  # not crossing and not Hill-close: Hill stable (Gladman 1993) for two planets
        else:
            sim = to_rebound(s); spock_calls += 1
            t_insts, trio_inds = em._get_unstable_trios([sim], deepregressor_kwargs={'samples': 100, 'max_model_samples': 10})
            dt_inst = float(t_insts[0])
        t_next = s.t + dt_inst
        while k_age < len(ages) and ages[k_age] <= min(t_next, tmax):
            snaps.append((ages[k_age], state(s))); k_age += 1
        if not (t_next < tmax):
            s.t = tmax
            break
        s.t = t_next
        # the least stable trio starts crossing: raise e just enough for neighbouring orbits to touch
        tri = sorted(np.array(trio_inds[0]) - 1)
        for x, y in ((tri[0], tri[1]), (tri[1], tri[2])):
            ec = 1.02 * (s.a[y] - s.a[x]) / (s.a[y] + s.a[x])
            s.e[x] = max(s.e[x], ec); s.e[y] = max(s.e[y], ec)
    while k_age < len(ages):
        snaps.append((ages[k_age], state(s))); k_age += 1
    return snaps, dict(steps=steps, spock_calls=spock_calls)


def state(s):
    return [dict(name='rock', m_me=float(m / ME), a=float(a), e=float(e), inc=float(i)) for m, a, e, i in zip(s.m, s.a, s.e, s.i)]


def kg10_system(seed):
    sim, meta = build('kg10', seed, giants=False)
    star = sim.particles[0]
    el = [p.orbit(primary=star) for p in sim.particles[1:]]
    return System([p.m for p in sim.particles[1:]], [o.a for o in el], [o.e for o in el], [o.inc for o in el],
                  rho=3.0, rng=np.random.default_rng(seed)), meta


def hansen_system(seed):
    rng = np.random.default_rng(seed)
    m = 0.005 * ME
    a = np.sqrt(rng.uniform(0.7 ** 2, 1.0 ** 2, 400))
    inc = np.abs(rng.rayleigh(np.radians(0.5), 400))
    s = System(np.full(400, m), a, np.zeros(400) + 1e-4, inc, rho=3.0, rng=np.random.default_rng(seed + 10_000))
    return s, dict(case='hansen2009', seed=seed, mtot_pp_me=2.0, note='Jupiter not yet included (approximate)')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('case'); p.add_argument('seed0', type=int); p.add_argument('nseeds', type=int); p.add_argument('out')
    p.add_argument('--K_STIR', type=float, default=0.4); p.add_argument('--K_RELAX', type=float, default=0.3)
    p.add_argument('--K_A', type=float, default=1.0); p.add_argument('--tmax', type=float, default=3e8)
    a = p.parse_args()
    knobs = dict(K_STIR=a.K_STIR, K_RELAX=a.K_RELAX, K_A=a.K_A)
    import torch
    torch.set_num_threads(1)
    from spock import GiantImpactPhaseEmulator
    rows = []
    for seed in range(a.seed0, a.seed0 + a.nseeds):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        em = GiantImpactPhaseEmulator(seed=seed)
        s, meta = kg10_system(seed) if a.case == 'kg10' else hansen_system(seed)
        t0 = time.time()
        snaps, info = evolve(s, a.tmax, knobs, em)
        wall = time.time() - t0
        for j, (age, b) in enumerate(snaps):
            rows.append(dict(case=a.case, variant='crossing-v1', knobs=knobs, seed=seed, meta=meta, age_yr=age, N=len(b),
                             bodies=b, wall_s=wall if j == len(snaps) - 1 else 0.0,
                             info=info if j == len(snaps) - 1 else None,
                             events=s.events if j == len(snaps) - 1 else None))
        with open(a.out + '.tmp', 'w') as f:
            json.dump(rows, f)
        os.replace(a.out + '.tmp', a.out)
        print(a.case, seed, 'N', len(snaps[-1][1]), 'merges', sum(1 for e in s.events if e['kind'] == 'merge'),
              'steps', info['steps'], 'spock', info['spock_calls'], 'wall', round(wall, 1), flush=True)
