# KX218B speed path (Claude 12-11): Chambers (2001, Icarus 152, 205) system statistics, as used by Hansen 2009 Table 1
# and Raymond et al. 2009:
#   S_d (normalised AMD) = sum m sqrt(a) (1 - sqrt(1-e^2) cos i) / sum m sqrt(a)      (i from the invariable plane)
#   S_s (spacing)        = 6/(N-1) * (a_max - a_min)/(a_max + a_min) * (3 M_star / (2 m_mean))^(1/4)
#   S_c (mass concentr.) = max over x of  sum m / sum m (log10(a/x))^2
# Self-test: the observed Mercury-Venus-Earth-Mars system against Hansen's row (N 4, S_d 0.0018, S_s 37.7, S_c 90).
import numpy as np

ME_MSUN = 3.0034896e-6


def stats(m_me, a, e, inc, mstar_msun=1.0):
    m = np.asarray(m_me, float); a = np.asarray(a, float); e = np.asarray(e, float); inc = np.asarray(inc, float)
    lam = m * np.sqrt(a)
    sd = float((lam * (1 - np.sqrt(1 - e ** 2) * np.cos(inc))).sum() / lam.sum())
    n = len(m)
    if n > 1:
        ss = float(6.0 / (n - 1) * (a.max() - a.min()) / (a.max() + a.min())
                   * (3 * mstar_msun / (2 * m.mean() * ME_MSUN)) ** 0.25)
    else:
        ss = None
    xs = np.exp(np.linspace(np.log(a.min() * 0.5), np.log(a.max() * 2), 4001))
    sc = float(max(m.sum() / (m * np.log10(a / x) ** 2).sum() for x in xs))
    return dict(N=n, Sd=sd, Ss=ss, Sc=sc)


SOLAR_TERRESTRIAL = dict(  # J2000 masses, a, e; inclination to the invariable plane (deg)
    m_me=[0.0553, 0.815, 1.0, 0.107], a=[0.3871, 0.7233, 1.0000, 1.5237],
    e=[0.2056, 0.0068, 0.0167, 0.0934], inc_deg=[6.34, 2.19, 1.57, 1.67])

if __name__ == '__main__':
    s = SOLAR_TERRESTRIAL
    out = stats(s['m_me'], s['a'], s['e'], np.radians(s['inc_deg']))
    print('J2000 instantaneous:', {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()},
          '| Hansen 2009 row: N 4, Sd 0.0018, Ss 37.7, Sc 90')
