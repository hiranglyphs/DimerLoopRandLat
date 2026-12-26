"""Per-graph analysis of a time series: autocorrelation time, histogram
reweighting in ln w, Q~2 = (<S2^2> - <S4>)/<S2>^2 and its root."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

NGRID = 65
WINDOW = 1.5          # |delta| * sd(n_d) <= WINDOW


def tau_int(x, c=6.0):
    """Integrated autocorrelation time (in units of the sample spacing),
    Sokal automatic windowing."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = 0.5 + np.cumsum(acf[1:])
    tau = np.concatenate([[0.5], tau])
    for M in range(1, n):
        if M >= c * tau[M]:
            return float(tau[M])
    return float(tau[-1])


def _grid(series, window=WINDOW):
    nd = series[:, 0]
    sd = nd.std()
    nbar = nd.mean()
    half = window / sd
    return np.linspace(-half, half, NGRID), nbar, sd


def block_sums(series, delta, nbar, nb):
    """B[b, d, q] = sum over block b of e^{delta_d (n_d - nbar)} * Q_q with
    Q = (1, S2, S2^2, S4, steps, lmax)."""
    n = len(series)
    m = n // nb
    s = series[:nb * m]
    Q = np.stack([np.ones(nb * m), s[:, 1], s[:, 1] ** 2, s[:, 2], s[:, 4], s[:, 3]], axis=1)
    E = np.exp(delta[None, :] * (s[:, 0] - nbar)[:, None])
    B = np.einsum('bmd,bmq->bdq', E.reshape(nb, m, -1), Q.reshape(nb, m, -1))
    return B


def curves(T):
    """T[d, q] -> Q~2(d), chi(d)=<steps>, <lmax>."""
    Z = T[:, 0]
    S2 = T[:, 1] / Z
    Q2 = (T[:, 2] / Z - T[:, 3] / Z) / S2 ** 2
    return Q2, T[:, 4] / Z, T[:, 5] / Z


def _root(delta, y, target):
    f = y - target
    idx = np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) <= 0)[0]
    if len(idx) == 0:
        return np.nan
    cs = CubicSpline(delta, f)
    roots = []
    for i in idx:
        try:
            roots.append(brentq(cs, delta[i], delta[i + 1]))
        except ValueError:
            pass
    if not roots:
        return np.nan
    roots = np.array(roots)
    return float(roots[np.argmin(np.abs(roots))])      # closest to window centre


def _argmax(delta, y):
    cs = CubicSpline(delta, y)
    fine = np.linspace(delta[0], delta[-1], 4001)
    v = cs(fine)
    i = int(np.argmax(v))
    if i == 0 or i == len(fine) - 1:
        return np.nan
    return float(fine[i])


def locate(delta, Q2, chi, defn, Qstar):
    if defn == 'Q':
        return _root(delta, Q2, Qstar)
    if defn == 'chi':
        return _argmax(delta, chi)
    if defn == 'dQ':
        return _argmax(delta, np.gradient(Q2, delta))
    raise ValueError(defn)


def analyse_series(series, lnw0, Qstars, defns=('Q', 'dQ'), nb=40, window=WINDOW):
    """Returns dict of ln w_c (point estimate and jackknife thermal error) for
    every definition (Q with each Qstar, chi, dQ).  Missing root -> nan and
    ok=False (never silently dropped)."""
    delta, nbar, sd = _grid(series, window)
    B = block_sums(series, delta, nbar, nb)
    T = B.sum(axis=0)
    Q2, chi, lm = curves(T)
    out = dict(sd_nd=sd, nbar=nbar, delta=delta, Q2=Q2, chi=chi)
    keys = [('Q', q) for q in Qstars] + [(d, None) for d in defns if d != 'Q']
    for d, q in keys:
        name = f'Q{q:.3f}' if d == 'Q' else d
        x = locate(delta, Q2, chi, d, q)
        jk = []
        if np.isfinite(x):
            for b in range(nb):
                Qj, cj, _ = curves(T - B[b])
                xj = locate(delta, Qj, cj, d, q)
                if np.isfinite(xj):
                    jk.append(xj)
        jk = np.array(jk)
        if len(jk) == nb:
            eps = float(np.sqrt((nb - 1) / nb * ((jk - jk.mean()) ** 2).sum()))
        else:
            eps = np.nan
        out[name] = dict(x=(lnw0 + x) if np.isfinite(x) else np.nan, ok=bool(np.isfinite(x)),
                         eps=eps, jk_missing=int(nb - len(jk)))
    return out
