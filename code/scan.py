"""mode "scan": observables as functions of the fugacity w for several sizes, averaged over graphs (random lattices) or over
independent runs (regular lattices). Crossings of the curves of neighbouring sizes and collapse of the data."""
import os, time
import numpy as np, pandas as pd
from scipy import optimize
import lattices, settings, style
from settings import need, pick
from style import plt
from wormlib import Worm

QUANTITIES = {                                        # column of the results: axis label
    'Q2': r'$Q_2$', 'Q2_tilde': r'$\tilde Q_2$', 'dimer_fraction': r'$2n_d/N$', 'S2_per_N': r'$S_2/N$',
    'l_max': r'$\ell_{\max}$', 'chi': r'$\chi$', 'C': r'$C$'}
ANALYSES = ('crossings', 'collapse')
W_C = {'delaunay': 2.867, 'voronoi': 1.5015, 'square': 2.0, 'honeycomb': 1.5321, 'triangular': 3.0015, 'kagome': 1.9315, 'snub_square': 2.4935,
       'elongated_triangular': 2.4266, 'rhombitrihexagonal': 1.9030, 'snub_hexagonal': 2.2949, 'truncated_hexagonal': 1.3144, 'truncated_square': 0.56}
KEY = ['lattice', 'L', 'sample', 'w', 'measurements', 'equilibration_worms', 'worms_between_measurements', 'seed']
ERROR_FLOOR = 0.003                                   # smallest error of Q2 used as a weight in the collapse


def job(a):
    """one run at one fugacity; returns a row of runs.csv"""
    lattice, L, g, w, n, burn, between, seed = a; N = lattices.sites(lattice, L)
    G, state, _ = lattices.draw(lattice, N, g, 0, seed)
    W = Worm(G, state, lattices.integer_seed(seed, 'scan', lattice, L, g, round(w * 1e6), n)); W.run(burn, w, 1, record=False)
    nd, S2, S4, lmax, steps = W.run(n, w, between).T
    if not W.packed(): raise RuntimeError('the final configuration is not fully packed')
    return dict(zip(KEY, (lattice, L, g, w, n, burn, between, seed)), N=N, Q2=np.mean(1 - S4 / S2 ** 2), Q2_tilde=(np.mean(S2 ** 2) - S4.mean()) / S2.mean() ** 2,
                dimer_fraction=2 * nd.mean() / N, S2_per_N=S2.mean() / N, l_max=lmax.mean(), chi=steps.mean() / between, C=nd.var() / N)


def job_list(c):
    jobs = []
    for r in c.get('runs', [{}]):
        s = {**c, **r}
        for lattice in settings.check_names(need(s, 'lattices'), lattices.NAMES, 'lattice'):
            sizes = pick(need(s, 'sizes'), lattice)
            for L in np.atleast_1d(sizes):
                L = int(L); v = lambda key: int(pick(need(s, key), lattice, L))
                for g in range(v('samples')):
                    for w in settings.w_list(pick(need(s, 'w'), lattice, L)):
                        jobs.append((lattice, L, g, round(w, 6), v('measurements'), v('equilibration_worms'), v('worms_between_measurements'), c['seed']))
    if not jobs: raise settings.InputError('the input file contains no runs')
    return list(dict.fromkeys(jobs))


def _time(a):
    lattice, L, w = a; G, state, _ = lattices.draw(lattice, lattices.sites(lattice, L), 0); W = Worm(G, state, 1); W.run(2000, w, 1, record=False)
    t = time.time(); W.run(1000, w, 1, record=False); return a, (time.time() - t) / 1000


def estimate(c, processes):
    """rough computing time in core hours, from short runs"""
    jobs = job_list(c); mid = {}
    for j in jobs: mid.setdefault(j[:2], []).append(j[3])
    t = {a[:2]: x for a, x in settings.parallel(_time, [(*k, float(np.median(v))) for k, v in mid.items()], processes, 'short runs')}
    return len(jobs), sum(t[j[:2]] * (j[5] + j[4] * j[6]) for j in jobs) / 3600


def average(d):
    """mean and standard error over the graphs or runs; if a point was simulated with two run lengths, the more precise one is kept"""
    q = list(QUANTITIES); g = d.groupby(KEY[:2] + ['N', 'w'] + KEY[4:7]); m = g[q].mean(); e = (g[q].std(ddof=1).div(g.size() ** 0.5, axis=0)).add_suffix('_err')
    a = pd.concat([m, e, g.size().rename('samples')], axis=1).reset_index()
    return a.sort_values(['lattice', 'L', 'w', 'Q2_err']).drop_duplicates(['lattice', 'L', 'w']).reset_index(drop=True)


def crossing(a, b, ya, yb, near):
    """crossing of two curves interpolated linearly, the one closest to near"""
    lo, hi = max(a.w.min(), b.w.min()), min(a.w.max(), b.w.max())
    if lo >= hi: return np.nan
    w = np.linspace(lo, hi, 4001); d = np.interp(w, a.w, ya) - np.interp(w, b.w, yb); c = w[np.nonzero(np.diff(np.sign(d)))[0]]
    return c[np.argmin(abs(c - near))] if len(c) else np.nan


def crossings(D, q, near, rng, nboot=200):
    rows = []
    for L1, L2 in zip(sorted(D), sorted(D)[1:]):
        a, b = D[L1], D[L2]; noise = lambda d: d[q] + rng.normal(size=len(d)) * d[q + '_err'].fillna(0)
        z = np.array([crossing(a, b, noise(a), noise(b), near) for _ in range(nboot)])
        rows.append(dict(quantity=q, L1=L1, L2=L2, w=crossing(a, b, a[q], b[q], near), w_err=np.nanstd(z) if np.isfinite(z).sum() > 1 else np.nan))
    return rows


def _rescaled(p, D, window):
    out = []
    for L, d in D.items():
        m = abs(d.w - p[0]) <= window
        if m.sum() >= 4: out.append((L, (d.w[m].values - p[0]) * L ** p[1], d.Q2[m].values, np.maximum(d.Q2_err[m].fillna(0).values, ERROR_FLOOR)))
    return out


def collapse_cost(p, D, window):
    if not 0.05 < p[1] <= 5: return 1e6
    s = _rescaled(p, D, window); total = count = 0
    if len(s) < 3: return 1e6
    for i, (_, x, y, e) in enumerate(s):
        for j, (_, X, Y, E) in enumerate(s):
            ok = (x >= X.min()) & (x <= X.max())
            if i == j or ok.sum() < 2: continue
            total += ((y[ok] - np.interp(x[ok], X, Y)) ** 2 / (e[ok] ** 2 + np.interp(x[ok], X, E) ** 2)).sum(); count += ok.sum()
    return total / count if count >= 10 else 1e6


def collapse(D, window, w_c):
    """(w_c, nu, cost per point) of the best collapse"""
    f = [optimize.minimize(collapse_cost, [w_c, 1 / nu], args=(D, window), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=3000)) for nu in (0.6, 1.0, 1.6)]
    f = min(f, key=lambda r: r.fun); return f.x[0], 1 / f.x[1], f.fun


# ------------------------------------------------------------------ figures
def colors(sizes):
    return dict(zip(sorted(sizes), plt.get_cmap('turbo')(np.linspace(0.05, 0.95, len(sizes)))))


def figure_quantity(lattice, D, q, w_c, out):
    style.use(style.FONT12); fig, ax = plt.subplots(); col = colors(D)
    for L, d in D.items(): ax.errorbar(d.w, d[q], d[q + '_err'], color=col[L], marker='o', ms=3, lw=1, label=str(L))
    if np.isfinite(w_c): ax.axvline(w_c, color='0.4', ls='--', lw=0.8)
    if q in ('S2_per_N', 'l_max', 'chi'): ax.set_yscale('log')
    ax.set_xlabel('$w$'); ax.set_ylabel(QUANTITIES[q]); ax.set_title(lattice.replace('_', ' ').capitalize(), fontsize=12); ax.legend(title='$L$', ncol=2, fontsize=10)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def figure_collapse(lattice, D, w_c, nu, window, out):
    style.use(style.FONT12); fig, ax = plt.subplots(); col = colors(D)
    for L, x, y, e in _rescaled((w_c, 1 / nu), D, window): ax.errorbar(x, y, e, color=col[L], marker='o', ms=4, ls='none', label=str(L))
    ax.set_xlabel(r'$(w-w_c)\,L^{1/\nu}$'); ax.set_ylabel(r'$Q_2$'); ax.set_title(rf'{lattice.replace("_", " ").capitalize()}: $w_c={w_c:.4f}$, $\nu={nu:.2f}$', fontsize=12)
    ax.legend(title='$L$', ncol=2, fontsize=10); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def run(c, folder, processes, simulate=True):
    quantities = settings.check_names(c.get('quantities', ['Q2']), QUANTITIES, 'quantity'); todo = settings.check_names(c.get('analysis', ANALYSES), ANALYSES, 'analysis')
    jobs = job_list(c); path = os.path.join(folder, 'runs.csv'); done = pd.read_csv(path, float_precision='round_trip') if os.path.exists(path) else pd.DataFrame(columns=KEY)
    finished = set(done[KEY].itertuples(index=False, name=None)); new = [j for j in jobs if j not in finished]
    if simulate:
        for r in settings.parallel(job, sorted(new, key=lambda j: -j[1]), processes, 'simulation'): pd.DataFrame([r]).to_csv(path, mode='a', header=not os.path.exists(path), index=False)
        done = pd.read_csv(path, float_precision='round_trip')
    done = done[[k in set(jobs) for k in done[KEY].itertuples(index=False, name=None)]]
    if not len(done): raise settings.InputError('no finished runs in ' + folder)
    d = average(done); d.to_csv(os.path.join(folder, 'averages.csv'), index=False)
    say = settings.Report(folder); rng = np.random.default_rng(c['seed']); table = []; o = c.get('collapse', {})
    for lattice in d.lattice.unique():
        D = {int(L): x.reset_index(drop=True) for L, x in d[d.lattice == lattice].groupby('L')}; say(f'\n{lattice}: sizes {", ".join(map(str, D))}')
        near = pick(c['w_c_guess'], lattice) if 'w_c_guess' in c else W_C.get(lattice, np.nan); w_c = np.nan
        if 'crossings' in todo and len(D) > 1:
            if not np.isfinite(near): say('  no crossing is looked for (give "w_c_guess" to look for one)')
            else:
                for q in ('Q2', 'Q2_tilde'):
                    if q not in quantities: continue
                    rows = crossings(D, q, near, rng); table += [dict(lattice=lattice, **r) for r in rows]
                    for r in rows: say(f"  crossing of {q} for L = {r['L1']} and {r['L2']}: " + (f"w = {r['w']:.4f} +- {r['w_err']:.4f}" if np.isfinite(r['w']) else 'none in the range of w'))
                    last = [r['w'] for r in rows if np.isfinite(r['w'])][-3:]
                    if q == 'Q2' and last: w_c = float(np.mean(last))
        if 'collapse' in todo:
            E = {L: x for L, x in D.items() if L >= o.get('min_size', 0)}; start = w_c if np.isfinite(w_c) else near; window = o.get('window', 0.021) * start
            f = collapse(E, window, start) if np.isfinite(start) else (0, 0, 1e6)
            if f[2] >= 1e6: say('  no collapse: at least three sizes with four values of w close to the crossing are needed')
            else:
                say(f'  collapse for L >= {min(E)}: w_c = {f[0]:.4f}, nu = {f[1]:.3f}, cost per point = {f[2]:.2f}'); figure_collapse(lattice, E, f[0], f[1], window, os.path.join(folder, f'{lattice}_collapse.pdf'))
        for q in quantities: figure_quantity(lattice, D, q, w_c if q == 'Q2' else np.nan, os.path.join(folder, f'{lattice}_{q}.pdf'))
    if table: pd.DataFrame(table).to_csv(os.path.join(folder, 'crossings.csv'), index=False)
