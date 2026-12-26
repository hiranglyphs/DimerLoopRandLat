"""mode "lattice_fluctuations": fluctuations of the coordination number k of random Delaunay triangulations (no Monte Carlo).
Blocks of side lambda in a large triangulation: standard deviation of the block means of k-6 and (k-6)^2.
Whole samples of linear size L: standard deviation of the variance of k."""
import os
import numpy as np, pandas as pd
from matplotlib.ticker import NullLocator
import geom, lattices, settings, style
from settings import need, pick
from style import plt
QUANTITIES = {'k-6': ('#1f5fa8', 'o', r'$k-6$, blocks'), '(k-6)^2': ('#c4572a', 's', r'$(k-6)^2$, blocks'), 'var_k': ('#555555', '^', r'$\mathrm{Var}\,k$, samples')}


def blocks(a):
    """number, sum and sum of squares of the block means for every block side, one triangulation"""
    box, sides, i, seed = a; p = lattices.stream(seed, 'blocks', 'none', box, i, 0).random((box * box, 2)) * box; d = geom.delaunay_geometry(p, float(box))['k'] - 6.0; cell = np.floor(p).astype(np.int64); out = []
    for s in sides:
        nb = box // s; b = (cell[:, 0] // s) * nb + cell[:, 1] // s; n = np.bincount(b, minlength=nb * nb); ok = n > 0
        for v in (d, d * d): m = np.bincount(b, weights=v, minlength=nb * nb)[ok] / n[ok]; out.append((len(m), m.sum(), (m * m).sum()))
    return np.array(out)


def variances(a):
    L, i, n, seed = a; return L, [geom.delaunay_geometry(lattices.stream(seed, 'variance', 'none', L, j, 0).random((L * L, 2)) * L, float(L))['k'].var() for j in range(i, i + n)]


def job_list(c):
    B = need(c, 'blocks'); S = need(c, 'samples'); box, sides = int(B['box']), [int(x) for x in B['sides']]
    if any(box % s for s in sides) or int(B['triangulations']) < 2: raise settings.InputError('the box must be a multiple of every block side, with at least 2 triangulations')
    return [(blocks, (box, sides, i, c['seed'])) for i in range(int(B['triangulations']))] + [(variances, (int(L), i, 10, c['seed'])) for L in S['sizes'] for i in range(0, int(pick(S['number'], L)), 10)]


def _call(a): return a[0].__name__, a[0](a[1])


def run(c, folder, processes, simulate=True):
    q = settings.check_names(c.get('quantities', QUANTITIES), QUANTITIES, 'quantity'); path = os.path.join(folder, 'lattice_fluctuations.csv')
    if simulate:
        B, V = [], {}
        for name, r in settings.parallel(_call, job_list(c), processes, 'triangulations'):
            if name == 'blocks': B.append(r)
            else: V.setdefault(r[0], []).extend(r[1])
        B = np.array(B); M = len(B); sd = lambda s: np.sqrt((s[..., 2] - s[..., 1] ** 2 / s[..., 0]) / (s[..., 0] - 1)); full = sd(B.sum(0)); jk = np.array([sd(B.sum(0) - b) for b in B]); err = np.sqrt((M - 1) / M * ((jk - jk.mean(0)) ** 2).sum(0))
        rows = [(n, s, full[2 * j + i], err[2 * j + i]) for i, n in enumerate(('k-6', '(k-6)^2')) for j, s in enumerate(c['blocks']['sides'])]
        rows += [('var_k', L, np.std(v, ddof=1), np.std(v, ddof=1) / np.sqrt(2 * (len(v) - 1))) for L, v in sorted(V.items())]
        pd.DataFrame(rows, columns=['quantity', 'scale', 'standard_deviation', 'error']).to_csv(path, index=False)
    d = pd.read_csv(path); say = settings.Report(folder); style.use(style.FONT12); fig, ax = plt.subplots()
    for n in q:
        r = d[d.quantity == n]; col, m, lab = QUANTITIES[n]; ax.errorbar(r.scale, r.standard_deviation, r.error, color=col, marker=m, ms=4.5, lw=1.5, label=lab); f = r[r.scale >= 16]
        if len(f) > 1: b = np.polyfit(np.log(f.scale), np.log(f.standard_deviation), 1, w=f.standard_deviation / f.error)[0]; say(f'standard deviation of {n}: decreases as the power {b:.3f} of the scale (scales >= 16)')
    x = np.array([d.scale.min(), d.scale.max()], float); ax.plot(x, 0.35 * (x / 4) ** -1, '--', color='0.6', lw=1); ax.plot(x, 0.068 * (x / 4) ** -1.5, '--', color='0.6', lw=1)
    ax.set_xscale('log'); ax.set_yscale('log'); t = sorted(d.scale.unique()); t = [s for s in t if np.log2(s) % 1 == 0]; ax.set_xticks(t); ax.set_xticklabels(map(str, t)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r'$\lambda$ or $L$'); ax.set_ylabel('Standard Deviation'); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(folder, 'lattice_fluctuations.pdf')); plt.close(fig)
