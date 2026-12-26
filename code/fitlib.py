"""Small fitting helpers (weighted least squares)."""
import numpy as np
from scipy import stats


def wls(X, y, sig):
    """Weighted LSQ y = X b, returns b, cov(b), chi2, dof, p."""
    W = 1.0 / np.asarray(sig) ** 2
    A = X.T @ (X * W[:, None])
    cov = np.linalg.inv(A)
    b = cov @ (X.T @ (W * y))
    r = (y - X @ b) / sig
    chi2 = float((r ** 2).sum()); dof = len(y) - X.shape[1]
    return b, cov, chi2, dof, (stats.chi2.sf(chi2, dof) if dof > 0 else np.nan)


def powerlaw_fit(x, y, err):
    """y = A x^(-a): fit in log-log.  Returns dict(a, a_err, lnA, chi2, dof, p)."""
    lx, ly, s = np.log(x), np.log(y), np.asarray(err) / np.asarray(y)
    X = np.stack([np.ones_like(lx), -lx], axis=1)
    b, cov, chi2, dof, p = wls(X, ly, s)
    return dict(a=float(b[1]), a_err=float(np.sqrt(cov[1, 1])), lnA=float(b[0]),
                chi2=chi2, dof=dof, chi2_dof=chi2 / dof if dof > 0 else np.nan, p=float(p))


def const_fit(y, err):
    W = 1.0 / np.asarray(err) ** 2
    c = (W * y).sum() / W.sum()
    chi2 = float((((y - c) / err) ** 2).sum()); dof = len(y) - 1
    return dict(c=float(c), c_err=float(W.sum() ** -0.5), chi2=chi2, dof=dof,
                p=float(stats.chi2.sf(chi2, dof)) if dof > 0 else np.nan)


def fixed_power_fit(x, y, err, a):
    """y = A x^(-a) with a fixed: one parameter A."""
    f = x ** (-a)
    W = 1.0 / np.asarray(err) ** 2
    A = (W * y * f).sum() / (W * f * f).sum()
    chi2 = float((((y - A * f) / err) ** 2).sum()); dof = len(y) - 1
    return dict(A=float(A), A_err=float((W * f * f).sum() ** -0.5), chi2=chi2, dof=dof,
                p=float(stats.chi2.sf(chi2, dof)) if dof > 0 else np.nan)
