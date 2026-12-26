"""mode "graphs": many graphs of every size and two independent runs per graph at one fugacity w0 close to w_c. Histogram
reweighting gives the curves close to w0 and the critical fugacity w_c,g of every single graph, the value of w at which
Q2_tilde equals Qstar. From these follow the exponents and the spread of the critical fugacity (random lattices only)."""
import hashlib, os, time
import numpy as np, pandas as pd
from matplotlib.ticker import NullLocator
from scipy.interpolate import CubicSpline
import analysis_graph as ag
import geom, lattices, settings, style
from fitlib import wls, const_fit, powerlaw_fit, fixed_power_fit
from settings import need, pick
from style import plt
from wormlib import Worm

QUANTITIES = ('crossings', 'inverse_nu', 'l_max', 'chi', 'C', 'spread', 'correlation', 'slope', 'ratio')
W_C = {'delaunay': (2.867, 0.003), 'voronoi': (1.5015, 0.0005)}
QSTAR = {'delaunay': 0.40, 'voronoi': 0.37}
LOOK = {'delaunay': ('Delaunay', '#2a7f62', 'o'), 'voronoi': ('Voronoi', '#7a3e9d', 'D')}
RANGE = ag.WINDOW                                     # reweighting range of ln(w/w0) in units of 1/sd(n_d)
BOOT = 1000


# ------------------------------------------------------------------ simulation
def job(a):
    """one run on one graph; stores the reweighted curves and the critical fugacity of the graph"""
    lattice, N, g, run, w0, n, burn, K, Qstar, seed, path = a; name, r = lattices.size_label(lattice, N)
    G, state, k = lattices.draw(lattice, N, g, run, seed); W = Worm(G, state, lattices.integer_seed(seed, 'monte_carlo', name, r, g, run))
    W.run(burn, w0, K, record=False); s = W.run(n, w0, K)
    if not W.packed(): raise RuntimeError('the final configuration is not fully packed')
    delta, nbar, sd = ag._grid(s); T = 0
    for i in range(0, n, 40000):
        nd, S2, S4, lm, steps = s[i:i + 40000].T; E = np.exp(delta[None, :] * (nd - nbar)[:, None])
        T = T + E.T @ np.stack([np.ones(len(nd)), S2, S2 ** 2, S4, steps, lm, nd, nd ** 2], 1)
    M = T[:, 1:] / T[:, :1]; x = ag.analyse_series(s, np.log(w0), [Qstar], defns=('Q',))[f'Q{Qstar:.3f}']; st = geom.geometry_stats(k); tmp = f'{path}.{os.getpid()}.npz'
    np.savez_compressed(tmp, g=g, run=run, var_k=st['var_k'], third_moment_k=st['m3'], sd_nd=sd, Q2_tilde=(M[:, 1] - M[:, 2]) / M[:, 0] ** 2, S2_per_N=M[:, 0] / N, l_max=M[:, 4], chi=M[:, 3] / K,
                        C=(M[:, 6] - M[:, 5] ** 2) / N, ln_wc=x['x'], ln_wc_err=x['eps'], tau_nd=ag.tau_int(s[:, 0]) * K, tau_S2=ag.tau_int(s[:, 1]) * K)
    os.replace(tmp, path); return path


def job_list(c, folder):
    """{(lattice, N): (settings, [jobs])}"""
    out = {}
    for lattice in settings.check_names(need(c, 'lattices'), lattices.RANDOM, 'random lattice'):
        for N in np.atleast_1d(pick(need(c, 'sites'), lattice)):
            N = int(N); lattices.size_label(lattice, N); K = int(pick(c.get('worms_between_measurements', max(1, round(N ** 0.125))), lattice, N)); w0 = float(pick(c.get('w0', W_C[lattice][0]), lattice, N))
            n, burn, R = (int(pick(need(c, k), lattice, N)) for k in ('measurements', 'equilibration_worms', 'graphs')); Q = float(pick(c.get('Qstar', QSTAR[lattice]), lattice))
            tag = hashlib.md5(repr((w0, n, burn, K, Q, c['seed'])).encode()).hexdigest()[:8]; d = os.path.join(folder, 'jobs', f'{lattice}_N{N}_{tag}')      # one folder per choice of the settings
            out[lattice, N] = (dict(w0=w0, measurements=n, K=K, Qstar=Q), [(lattice, N, g, r, w0, n, max(1, burn // K), K, Q, c['seed'], os.path.join(d, f'g{g:05d}_r{r}.npz')) for g in range(R) for r in (0, 1)])
    return out


def _time(a):
    lattice, N, w = a; G, state, _ = lattices.draw(lattice, N, 0); W = Worm(G, state, 1); W.run(2000, w, 1, record=False); K = 200; t = time.time(); W.run(5, w, K); return a[:2], (time.time() - t) / 5 / K


def estimate(c, processes):
    J = job_list(c, ''); t = dict(settings.parallel(_time, [(*k, s['w0']) for k, (s, _) in J.items()], processes, 'short runs'))
    return sum(len(j) for _, j in J.values()), sum(t[k] * s['K'] * sum(a[5] + a[6] for a in j) for k, (s, j) in J.items()) / 3600


def collect(lattice, N, s, jobs):
    """arrays (graph, run, ...) of the graphs with two finished runs"""
    D = {(j[2], j[3]): np.load(j[-1]) for j in jobs if os.path.exists(j[-1])}; gs = sorted(g for g, r in D if r == 0 and (g, 1) in D)
    if not gs: return None
    o = dict(N=N, L=lattices.linear_size(lattice, N), graph=np.array(gs), **s)
    for k in ('var_k', 'third_moment_k'): o[k] = np.array([float(D[g, 0][k]) for g in gs])
    for k in ('sd_nd', 'ln_wc', 'ln_wc_err', 'tau_nd', 'tau_S2', 'Q2_tilde', 'S2_per_N', 'l_max', 'chi', 'C'): o[k] = np.array([[D[g, r][k] for r in (0, 1)] for g in gs])
    return o


# ------------------------------------------------------------------ analysis
def evaluate(d, key, x):
    """reweighted curve of every graph (mean of its two runs) at the values x = ln(w/w0): array (graph, x)"""
    Y = d[key]; n, r, m = Y.shape; u = np.linspace(-RANGE, RANGE, m); f = CubicSpline(u, Y.reshape(n * r, m), axis=1); X = np.asarray(x, float)[None, :] * d['sd_nd'].reshape(-1, 1)
    if abs(X).max() > RANGE + 1e-9: raise settings.InputError(f'N = {d["N"]}: w_c is too far from w0 for the reweighting')
    return np.array([_cubic(f.c[:, :, i], u, z) for i, z in enumerate(X)]).reshape(n, r, -1).mean(1)


def _cubic(c, u, z):
    i = np.clip(np.searchsorted(u, z, side='right') - 1, 0, len(u) - 2); t = z - u[i]; return ((c[0, i] * t + c[1, i]) * t + c[2, i]) * t + c[3, i]


def curves(d):
    """(ln w, Q2_tilde of every graph) inside the common range of all graphs"""
    h = 0.9 * RANGE / d['sd_nd'].max(); x = np.linspace(-h, h, 257); return np.log(d['w0']) + x, evaluate(d, 'Q2_tilde', x)


def crossing(xa, ya, xb, yb):
    lo, hi = max(xa[0], xb[0]), min(xa[-1], xb[-1])
    if lo >= hi: return np.nan
    x = np.linspace(lo, hi, 400); d = np.interp(x, xa, ya) - np.interp(x, xb, yb); i = np.nonzero(d[:-1] * d[1:] <= 0)[0]
    if not len(i): return np.nan
    i = i[np.argmin(abs(i - 200))]; return x[i] - d[i] * (x[i + 1] - x[i]) / (d[i + 1] - d[i])


def inverse_nu(xa, ya, xb, yb, x, b):
    """from the ratio of the slopes of two sizes that differ by the factor b"""
    return np.log(np.interp(x, xb, np.gradient(yb, xb)) / np.interp(x, xa, np.gradient(ya, xa))) / np.log(b)


def pairs(D, cv, rng):
    """crossing and 1/nu for all pairs of sizes L and 2L"""
    rows = []; sample = lambda n: rng.multinomial(n, np.full(n, 1 / n), size=BOOT) / n
    for N in sorted(D):
        if 4 * N not in D: continue
        (xa, A), (xb, B) = cv[N], cv[4 * N]; a, b = A.mean(0), B.mean(0); x = crossing(xa, a, xb, b)
        if not np.isfinite(x): continue
        z = np.array([(q := crossing(xa, u, xb, v), inverse_nu(xa, u, xb, v, q, 2)) for u, v in zip(sample(len(A)) @ A, sample(len(B)) @ B)]); e = np.nanstd(z, axis=0)
        rows.append(dict(N1=N, N2=4 * N, L=D[N]['L'], w=np.exp(x), w_err=np.exp(x) * e[0], inverse_nu=inverse_nu(xa, a, xb, b, x, 2), inverse_nu_err=e[1]))
    return pd.DataFrame(rows)


def at_w_c(D, key, w_c, dw, fitted):
    """mean over the graphs at w_c - dw, w_c, w_c + dw, and the power of L (for C the coefficient of ln L) fitted from the sizes in fitted"""
    Ns = sorted(D); L = np.array([D[N]['L'] for N in Ns]); m = np.isin(Ns, fitted); v = [evaluate(D[N], key, np.log(np.array([w_c - dw, w_c, w_c + dw]) / D[N]['w0'])) for N in Ns]
    y = np.array([q.mean(0) for q in v]); e = np.array([q.std(0, ddof=1) / len(q) ** 0.5 for q in v]); fit = []
    if m.sum() >= 2:
        for j in range(3):
            if key == 'C': b, cov, *_ = wls(np.stack([np.log(L[m]), np.ones(m.sum())], 1), y[m, j], e[m, j]); fit.append((b[0], cov[0, 0] ** 0.5))
            else: f = powerlaw_fit(L[m], y[m, j], e[m, j]); fit.append((-f['a'], f['a_err']))
    return dict(L=L, mean=y, err=e, fit=np.array(fit))


def spread(D, cv, rng):
    """spread of ln w_c,g, its slope b and correlation rho with Var k, and the width of the critical region"""
    rows = []
    for N in sorted(D):
        d = D[N]; x1, x2 = d['ln_wc'].T; ok = np.isfinite(x1 + x2); x1, x2, v = x1[ok], x2[ok], d['var_k'][ok]; n = len(v)
        def stat(i):
            q = np.cov((x1[i] + x2[i]) / 2, v[i]); return max(np.cov(x1[i], x2[i])[0, 1], 0) ** 0.5, q[0, 1] / q[1, 1], q[0, 1] / (q[0, 0] * q[1, 1]) ** 0.5, abs(q[0, 1]) / q[1, 1] ** 0.5
        if n < 8: continue
        s = stat(np.arange(n)); e = np.std([stat(rng.integers(0, n, n)) for _ in range(BOOT)], axis=0); x, y = cv[N][0], cv[N][1].mean(0); width = 1 / np.interp(d['Qstar'], y, np.gradient(y, x))
        rows.append(dict(N=N, L=d['L'], graphs=n, without_root=int((~ok).sum()), sigma=s[0], sigma_err=e[0], b=s[1], b_err=e[1], rho=s[2], rho_err=e[2], from_var_k=s[3], from_var_k_err=e[3], width=width, ratio_percent=100 * s[0] / width))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def _figure(R, out, draw, ylabel, xlabel=r'System Size $L$', line=None, log=True, zero=False):
    style.use(style.FONT12); fig, ax = plt.subplots()
    for lattice in R: draw(ax, R[lattice], *LOOK[lattice])
    if zero: ax.set_ylim(bottom=0)
    if line is not None: ax.axhline(line, color='0.6', ls='--', lw=1, zorder=0)
    if log:
        ax.set_xscale('log'); t = [L for L in (8, 16, 32, 64, 128, 256, 512) if ax.get_xlim()[0] <= L <= ax.get_xlim()[1]]
        if t: ax.set_xticks(t); ax.set_xticklabels(map(str, t)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.legend(fontsize=10); fig.tight_layout(); fig.savefig(out); plt.close(fig)


def figures(R, quantities, folder):
    f = lambda name: os.path.join(folder, name + '.pdf'); pair = r'Larger Size $2L$ of the Pair'; dots = dict(ls='none', ms=6)
    P = {k: r for k, r in R.items() if len(r['pairs'])}; T = {k: r for k, r in R.items() if len(r['spread'])}
    if 'crossings' in quantities:
        for k in P: _figure({k: P[k]}, f(f'{k}_crossings'), lambda ax, r, n, c, m: (ax.errorbar(2 * r['pairs'].L, r['pairs'].w, r['pairs'].w_err, color=c, marker=m, label=n, **dots), ax.axhspan(r['w_c'][0] - r['w_c'][1], r['w_c'][0] + r['w_c'][1], color='0.85', lw=0)), r'$w_\times$', pair)
    if 'inverse_nu' in quantities and P: _figure(P, f('inverse_nu'), lambda ax, r, n, c, m: ax.errorbar(2 * r['pairs'].L, r['pairs'].inverse_nu, r['pairs'].inverse_nu_err, color=c, marker=m, label=n, **dots), r'$1/\nu$', pair, 1)
    for q, p, lab in (('l_max', 11 / 8, r'$\ell_{\max}/L^{11/8}$'), ('chi', 7 / 4, r'$\chi/L^{7/4}$'), ('C', 0, '$C$')):
        def draw(ax, r, n, c, m):
            v = r[q]; L = v['L']; s = L[:, None] ** p; y = v['mean'] / s; ax.fill_between(L, y[:, 0], y[:, 2], color=c, alpha=0.2, lw=0); ax.errorbar(L, y[:, 1], (v['err'] / s)[:, 1], color=c, marker=m, label=n, **dots)
        if q in quantities: _figure(R, f(q), draw, lab)
    if 'spread' in quantities and T:
        def draw(ax, r, n, c, m):
            t = r['spread']; ax.errorbar(t.L * 0.97, t.L * t.sigma, t.L * t.sigma_err, color=c, marker=m, label=rf'{n}, $\sigma_{{\rm dis}}$', **dots)
            ax.errorbar(t.L * 1.03, t.L * t.from_var_k, t.L * t.from_var_k_err, color=c, marker=m, mfc='white', label=rf'{n}, $|b|\,\sigma_{{\mathrm{{Var}}\,k}}$', **dots); ax.plot(t.L, t.L[0] * t.sigma[0] * (t.L / t.L[0]) ** -0.5, '--', color='0.6', lw=1)
        _figure(T, f('spread'), draw, r'Rescaled Spread $L\,\sigma$', zero=True)
    if 'slope' in quantities and T: _figure(T, f('slope'), lambda ax, r, n, c, m: ax.errorbar(r['spread'].L, r['spread'].b, r['spread'].b_err, color=c, marker=m, label=n, **dots), r'Slope $b$')
    if 'ratio' in quantities and T: _figure(T, f('ratio'), lambda ax, r, n, c, m: ax.errorbar(r['spread'].L, r['spread'].ratio_percent, 100 * r['spread'].sigma_err / r['spread'].width, color=c, marker=m, label=n, **dots), r'$\sigma_{\rm dis}/\mathrm{Width}\ (\%)$', zero=True)
    if 'correlation' in quantities:
        def draw(ax, r, n, c, m):
            Ns = sorted(r['data']); Ns = Ns if len(Ns) < 4 else [Ns[0], Ns[len(Ns) // 2], Ns[-1]]
            for N, col in zip(Ns, plt.get_cmap('viridis')(np.linspace(0.05, 0.85, len(Ns)))):
                d = r['data'][N]; y = d['ln_wc'].mean(1); ok = np.isfinite(y); L = d['L']; x, y = L * (d['var_k'][ok] - d['var_k'][ok].mean()), L * (y[ok] - y[ok].mean()); b = np.polyfit(x, y, 1)[0]
                ax.scatter(x, y, s=8, color=col, alpha=0.45, lw=0, marker=m); X = np.array([x.min(), x.max()]); ax.plot(X, b * X, color=col, ls='--', lw=1.5, label=rf'$L={L:.3g}$, $b={b:.4f}$')
        for k in T: _figure({k: T[k]}, f(f'{k}_correlation'), draw, r'$L\,\delta\ln w_{c,g}$', r'$L\,\delta(\mathrm{Var}\,k)$', log=False)


def run(c, folder, processes, simulate=True):
    quantities = settings.check_names(c.get('quantities', QUANTITIES), QUANTITIES, 'quantity'); J = job_list(c, folder)
    if simulate:
        todo = [a for _, jobs in J.values() for a in jobs if not os.path.exists(a[-1])]
        for a in todo: os.makedirs(os.path.dirname(a[-1]), exist_ok=True)
        for _ in settings.parallel(job, sorted(todo, key=lambda a: -a[1] * a[5]), processes, 'simulation'): pass
    say = settings.Report(folder); rng = np.random.default_rng(1); R = {}
    for (lattice, N), (s, jobs) in J.items():
        d = collect(lattice, N, s, jobs)
        if d is not None: R.setdefault(lattice, dict(data={}))['data'][N] = d; np.savez_compressed(os.path.join(folder, f'{lattice}_N{N:06d}.npz'), **d)
    if not R: raise settings.InputError('no finished runs in ' + folder)
    for lattice, r in R.items():
        D = r['data']; w_c, dw = r['w_c'] = pick(c.get('w_c', W_C), lattice); cv = {N: curves(d) for N, d in D.items()}; r['pairs'] = pairs(D, cv, rng); r['spread'] = t = spread(D, cv, rng)
        fitted = [N for N in D if N >= c.get('fit_from_sites', 1024)]; say(f'\n{lattice}: {", ".join(f"N = {N} ({len(d["graph"])} graphs)" for N, d in sorted(D.items()))}')
        for p in r['pairs'].itertuples(): say(f'  N = {p.N1} and {p.N2}: crossing of Q2_tilde at w = {p.w:.5f} +- {p.w_err:.5f}, 1/nu = {p.inverse_nu:.4f} +- {p.inverse_nu_err:.4f}')
        for q, name in (('l_max', 'theta_c'), ('chi', '2 - eta'), ('C', 'C_1')):
            if q in quantities:
                r[q] = v = at_w_c(D, q, w_c, dw, fitted)
                if len(v['fit']): say(f'  {name} = {v["fit"][1, 0]:.3f} +- {v["fit"][1, 1]:.3f} at w_c = {w_c}, between {v["fit"][:, 0].min():.3f} and {v["fit"][:, 0].max():.3f} for w_c +- {dw}')
        for x in t.itertuples(): say(f'  N = {x.N}: L sigma_dis = {x.L * x.sigma:.4f} +- {x.L * x.sigma_err:.4f}, b = {x.b:.4f} +- {x.b_err:.4f}, rho = {x.rho:.2f}, {x.ratio_percent:.2f} % of the width' + (f' ({x.without_root} graphs without w_c,g)' if x.without_root else ''))
        m = t.N.isin(fitted) if len(t) else []
        if sum(m) >= 2:
            L, s, e = (t[k][m].values for k in ('L', 'sigma', 'sigma_err')); p = powerlaw_fit(L, s, e); f1, f2 = const_fit(L * s, L * e), fixed_power_fit(L, s, e, 1.5)
            say(f'  spread ~ L^-y: y = {p["a"]:.3f} +- {p["a_err"]:.3f}; chi^2 for y = 1: {f1["chi2"]:.1f}, for y = 3/2: {f2["chi2"]:.1f} ({f1["dof"]} degrees of freedom)')
        for k in ('pairs', 'spread'): r[k].to_csv(os.path.join(folder, f'{lattice}_{k}.csv'), index=False)
    figures(R, quantities, folder)
