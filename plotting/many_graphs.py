"""1024 graphs per size, two runs per graph: crossings of Q2_tilde and 1/nu for pairs (L, 2L), exponents at w_c, critical fugacity of
every graph and its spread (Tables I, S4, S5, S6, Figs. 5, 6, S2, S3). Data: graphs/*.npz, lattice_fluctuations.csv"""
import glob, os
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
from matplotlib.ticker import NullLocator, MaxNLocator
import style
from style import plt
from fitlib import wls, const_fit, powerlaw_fit, fixed_power_fit
WC = {'delaunay': (2.867, 0.003), 'voronoi': (1.5015, 0.0005)}        # final w_c and its error (Table I)
QSTAR = {'delaunay': 0.40, 'voronoi': 0.37}
NBOOT = 1000


def load(folder):
    """{lattice: {N: dict of arrays}}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, 'graphs', '*.npz'))):
        z = np.load(f); out.setdefault(os.path.basename(f).split('_')[0], {})[int(z['N'])] = {k: z[k].astype(float) if z[k].dtype == 'f4' else z[k] for k in z.files}
    return out


def curves(d):
    """(ln w, Q2_tilde of every graph) on 257 points inside the common range of all graphs"""
    x = np.linspace(d['ln_w'][0], d['ln_w'][-1], 257); return x, CubicSpline(d['ln_w'], d['Q2_tilde'], axis=1)(x)


def crossing(xa, ya, xb, yb):
    x = np.linspace(max(xa[0], xb[0]), min(xa[-1], xb[-1]), 400); d = np.interp(x, xa, ya) - np.interp(x, xb, yb); i = np.nonzero(d[:-1] * d[1:] <= 0)[0]
    if x[0] >= x[-1] or len(i) == 0: return np.nan
    i = i[np.argmin(np.abs(i - 200))]; return x[i] - d[i] * (x[i + 1] - x[i]) / (d[i + 1] - d[i])


def inverse_nu(xa, ya, xb, yb, x):
    return np.log(np.interp(x, xb, np.gradient(yb, xb)) / np.interp(x, xa, np.gradient(ya, xa))) / np.log(2)


def resample(n, rng):
    """weights of NBOOT bootstrap samples of n graphs"""
    return rng.multinomial(n, np.full(n, 1 / n), size=NBOOT) / n


def pairs(D, rng):
    """crossing and 1/nu for every pair of sizes N, 4N (Table S5)"""
    cv = {N: curves(d) for N, d in D.items()}; rows = []
    for N in sorted(D):
        if 4 * N not in D: continue
        (xa, A), (xb, B) = cv[N], cv[4 * N]; a, b = A.mean(0), B.mean(0); x = crossing(xa, a, xb, b)
        bs = [(q := crossing(xa, u, xb, v), inverse_nu(xa, u, xb, v, q)) for u, v in zip(resample(len(A), rng) @ A, resample(len(B), rng) @ B)]; ex, en = np.nanstd(bs, axis=0)
        rows.append(dict(N1=N, N2=4 * N, L=float(D[N]['L']), w=float(np.exp(x)), w_err=float(np.exp(x) * ex), inv_nu=float(inverse_nu(xa, a, xb, b, x)), inv_nu_err=float(en)))
    return pd.DataFrame(rows), cv


def exponents(lat, D):
    """observables at w_c - dw, w_c, w_c + dw against L, and power laws fitted from N >= 1024; C is fitted with b_C ln L + const"""
    Ns = sorted(D); L = np.array([D[N]['L'] for N in Ns]); m = np.array(Ns) >= 1024; out = {}
    for key in ('S2_per_N', 'l_max', 'chi', 'C'):
        v = [D[N][key + '_at_wc'] for N in Ns]; y = np.array([q.mean(0) for q in v]); e = np.array([q.std(0, ddof=1) / len(q) ** 0.5 for q in v]); f = []
        for j in range(3):
            if key == 'C': b, c, chi2, dof, _ = wls(np.stack([np.log(L[m]), np.ones(m.sum())], 1), y[m, j], e[m, j]); f.append((b[0], c[0, 0] ** 0.5, chi2, dof))
            else: q = powerlaw_fit(L[m], y[m, j], e[m, j]); f.append((-q['a'], q['a_err'], q['chi2'], q['dof']))
        out[key] = dict(L=L, mean=y, err=e, fit=np.array(f))
    return out


def spread(lat, D, cv, rng, shift=0, nboot=NBOOT):
    """critical fugacity of the graphs: spread, slope and correlation with Var k, width of the critical region (Table S6)"""
    rows = []
    for N in sorted(D):
        d = D[N]; j = int(np.argmin(abs(d['Qstar'] - QSTAR[lat] - shift))); x1, x2 = d['ln_wc'][:, 0, j], d['ln_wc'][:, 1, j]; v = d['var_k']; n = len(v); xb = (x1 + x2) / 2; L = float(d['L'])
        def stat(i):
            c = np.cov(x1[i], x2[i])[0, 1]; q = np.cov(xb[i], v[i]); return max(c, 0) ** 0.5, q[0, 1] / q[1, 1], q[0, 1] / (q[0, 0] * q[1, 1]) ** 0.5, abs(q[0, 1]) / q[1, 1] ** 0.5
        s, b, r, ex = stat(np.arange(n)); err = np.std([stat(rng.integers(0, n, n)) for _ in range(nboot)], axis=0)
        x, C = cv[N]; y = C.mean(0); i = np.nonzero((y[:-1] - QSTAR[lat]) * (y[1:] - QSTAR[lat]) <= 0)[0]; i = i[np.argmin(abs(i - 128))]; width = (x[i + 1] - x[i]) / (y[i + 1] - y[i])
        rows.append(dict(N=N, L=L, sigma=s, sigma_err=err[0], b=b, b_err=err[1], r=r, r_err=err[2], explained=ex, explained_err=err[3], width=width,
                         ratio_percent=100 * s / width, run_error_over_sigma=float(np.sqrt((d['ln_wc_err'] ** 2).mean()) / s)))
    return pd.DataFrame(rows)


def spread_fits(T):
    """fits quoted in the text: L sigma constant, sigma ~ L^-y, sigma ~ L^-3/2, b = b_inf + c/L and b constant"""
    L, s, e, b, eb = (T[k].values for k in ('L', 'sigma', 'sigma_err', 'b', 'b_err')); m = T.N.values >= 1024
    q, c, chi2, dof, _ = wls(np.stack([np.ones(len(L)), 1 / L], 1), b, eb)
    return dict(const=const_fit((L * s)[m], (L * e)[m]), power=powerlaw_fit(L[m], s[m], e[m]), power32=fixed_power_fit(L[m], s[m], e[m], 1.5), b_const=const_fit(b, eb),
                b_line=dict(b_inf=q[0], c=q[1], chi2=chi2, dof=dof), explained_fraction=(T.explained / T.sigma).values ** 2)


def analyse(folder, seed=1):
    S = load(folder); rng = np.random.default_rng(seed); R = {}
    for lat in ('delaunay', 'voronoi'):
        if lat not in S: continue
        p, cv = pairs(S[lat], rng); t = spread(lat, S[lat], cv, rng); fit = sum(N >= 1024 for N in S[lat]) >= 3      # enough sizes for the fits
        R[lat] = dict(data=S[lat], curves=cv, pairs=p, exponents=exponents(lat, S[lat]) if fit else None, spread=t, fits=spread_fits(t) if fit else None)
    return R


def scatter_of_observables(d):
    """standard deviation over the graphs of l_max and chi at w0, in units of the mean, from the covariance of the two runs"""
    return [float(np.cov(d[k + '_at_w0'].T)[0, 1] ** 0.5 / d[k + '_at_w0'].mean()) for k in ('l_max', 'chi')]


# ------------------------------------------------------------------ figures
LAT = [('Delaunay', 'delaunay', '#2a7f62', 'o'), ('Voronoi', 'voronoi', '#7a3e9d', 'D')]


def _axis(ax, label=r'System Size $L$', lim=(9.5, 310)):
    ax.set_xscale('log'); ax.set_xticks([16, 32, 64, 128, 256]); ax.set_xticklabels(['16', '32', '64', '128', '256']); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlabel(label); ax.set_xlim(*lim)


def _save(fig, name): fig.tight_layout(); fig.savefig(name); plt.close(fig)


def figure_lattice(folder, out):
    """Fig. 5, left"""
    style.use(style.FONT12); d = pd.read_csv(os.path.join(folder, 'lattice_fluctuations.csv')); fig, ax = plt.subplots()
    for q, c, m, lab in (('k-6', '#1f5fa8', 'o', r'$k-6$, blocks'), ('(k-6)^2', '#c4572a', 's', r'$(k-6)^2$, blocks'), ('var_k', '#555555', '^', r'$\mathrm{Var}\,k$, samples')):
        r = d[d.quantity == q]; ax.errorbar(r.scale, r.standard_deviation, r.error, color=c, marker=m, ms=4.5, lw=1.5, label=lab)
    x = np.array([4., 512.]); ax.plot(x, 0.35 * (x / 4) ** -1, '--', color='0.6', lw=1); ax.plot(x, 0.068 * (x / 4) ** -1.5, '--', color='0.6', lw=1)
    ax.text(6.3, 2.5e-3, r'$\propto \lambda^{-3/2}$', color='0.45'); ax.text(150, 2.8e-3, r'$\propto \lambda^{-1}$', color='0.45'); ax.set_xscale('log'); ax.set_yscale('log')
    t = [4, 8, 16, 32, 64, 128, 256, 512]; ax.set_xticks(t); ax.set_xticklabels(map(str, t)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(3.4, 650); ax.set_ylim(1.2e-4, 4); ax.set_xlabel(r'$\lambda$ or $L$'); ax.set_ylabel('Standard Deviation'); ax.legend(loc='upper right'); _save(fig, out)


def figure_spread(R, out):
    """Fig. 5, right"""
    style.use(style.FONT12); fig, ax = plt.subplots()
    for n, k, c, m in LAT:
        T = R[k]['spread']; L = T.L.values; y = L * T.sigma.values; ax.errorbar(L * 0.97, y, L * T.sigma_err, color=c, marker=m, ms=6, ls='none', label=rf'{n}, $\sigma_{{\rm dis}}$')
        ax.errorbar(L * 1.03, L * T.explained, L * T.explained_err, color=c, marker=m, ms=6, ls='none', mfc='white', label=rf'{n}, $|b|\,\sigma_{{\mathrm{{Var}}\,k}}$')
        c0 = R[k]['fits']['const']['c']; x = np.geomspace(L[0], L[-1] * 1.1, 100); ax.plot([L[T.N >= 1024][0] * 0.94, L[-1] * 1.1], [c0, c0], color='0.6', lw=1, zorder=0)
        ax.plot(x, y[0] * (x / L[0]) ** -0.5, '--', color='0.6', lw=1.2, zorder=0)
        if n == 'Delaunay': ax.text(300, c0, r'$\propto L^{-1}$', color='0.45', va='center'); ax.text(300, y[0] * (x[-1] / L[0]) ** -0.5, r'$\propto L^{-3/2}$', color='0.45', va='center')
    _axis(ax, lim=(10, 520)); ax.set_ylim(0, 0.115); ax.set_yticks([0, 0.03, 0.06, 0.09]); ax.set_ylabel(r'Rescaled Spread $L\,\sigma$'); ax.legend(loc='upper center', ncol=2, columnspacing=1, handletextpad=0.3); _save(fig, out)


def figure_correlation(R, k, out):
    """Fig. 6: ln w_c of the graphs against Var k for N = 256, 4096, 65536"""
    style.use(style.FONT12); cm = plt.get_cmap('viridis'); fig, ax = plt.subplots(); h = []; mk = dict(delaunay='o', voronoi='D')[k]; j = 1
    for N, c in ((256, cm(0.05)), (4096, cm(0.5)), (65536, cm(0.85))):
        if N not in R[k]['data']: continue
        d = R[k]['data'][N]; L = float(d['L']); y = d['ln_wc'][:, :, j].mean(1); x = L * (d['var_k'] - d['var_k'].mean()); y = L * (y - y.mean()); b = np.polyfit(x, y, 1)[0]
        ax.scatter(x, y, s=8, color=c, alpha=0.45, lw=0, marker=mk); xx = np.array([x.min(), x.max()]); ax.plot(xx, b * xx, color=c, ls='--', lw=1.5, zorder=3)
        h.append(plt.Line2D([], [], color=c, ls='--', marker=mk, ms=5, label=rf'${L:.3g}$, $b={b:.4f}$'))
    ax.set_xlabel(r'$L\,\delta(\mathrm{Var}\,k)$'); ax.set_ylabel(r'$L\,\delta\ln w_{c,g}$'); lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.32 * (hi - lo) * (0.7 if k == 'delaunay' else 1))
    ax.text(0.03, 0.05, k.capitalize(), transform=ax.transAxes); ax.legend(handles=h, title='$L$', loc='upper right'); _save(fig, out)


def figures_supplement(R, out):
    """Figs. S2 and S3, one file per panel"""
    style.use(style.FONT14); P = r'Larger Size $2L$ of the Pair'; fig, axs = plt.subplots(2, 1, sharex=True, figsize=(5.62, 3.9))
    for ax, (n, k, c, m) in zip(axs, LAT):
        q = R[k]['pairs']; ax.errorbar(2 * q.L, q.w, q.w_err, color=c, marker=m, ms=6, ls='none', label=n); wc, dw = WC[k]; ax.axhspan(wc - dw, wc + dw, color='0.85', lw=0)
        ax.set_ylabel(r'$w_\times$'); ax.legend(loc='upper right'); ax.yaxis.set_major_locator(MaxNLocator(4)); _axis(ax)
    axs[0].set_xlabel(''); axs[1].set_xlabel(P); _save(fig, f'{out}/app_crossings.pdf')
    fig, ax = plt.subplots(); ax.axhline(1, color='0.6', ls='--')
    for n, k, c, m in LAT: q = R[k]['pairs']; ax.errorbar(2 * q.L, q.inv_nu, q.inv_nu_err, color=c, marker=m, ms=6, ls='none', label=n)
    _axis(ax, P); ax.set_ylabel(r'$1/\nu$'); ax.legend(loc='lower right'); _save(fig, f'{out}/app_invnu.pdf')
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(5.62, 3.9))
    for ax, o, p, lab in ((axs[0], 'l_max', 11 / 8, r'$\ell_{\max}/L^{11/8}$'), (axs[1], 'chi', 7 / 4, r'$\chi/L^{7/4}$')):
        for n, k, c, m in LAT:
            q = R[k]['exponents'][o]; L = q['L']; f = L[:, None] ** p; y = q['mean'] / f; ref = y[2, 1]
            ax.fill_between(L, y[:, 0] / ref, y[:, 2] / ref, color=c, alpha=0.2, lw=0); ax.errorbar(L, y[:, 1] / ref, (q['err'] / f)[:, 1] / ref, color=c, marker=m, ms=5, ls='none', label=n)
        ax.axhline(1, color='0.6', ls='--', zorder=0); ax.set_ylabel(lab); _axis(ax)
    axs[0].set_xlabel(''); axs[0].legend(loc='lower left'); _save(fig, f'{out}/app_loops_chi.pdf')
    fig, ax = plt.subplots()
    for n, k, c, m in LAT:
        q = R[k]['exponents']['C']; L = q['L']; y, e = q['mean'][:, 1], q['err'][:, 1]; g = np.array(sorted(R[k]['data'])) >= 1024; a, b = np.polyfit(np.log(L[g]), y[g], 1, w=1 / e[g]); x = np.geomspace(L[0], L[-1], 50)
        ax.plot(x, a * np.log(x) + b, color='0.6', lw=1.3); ax.errorbar(L, y, e, color=c, marker=m, ms=6, ls='none', label=n)
    _axis(ax); ax.set_ylabel(r'$C$'); ax.legend(loc='upper left'); _save(fig, f'{out}/app_C.pdf')
    fig, ax = plt.subplots(); fig2, ax2 = plt.subplots()
    for n, k, c, m in LAT:
        T, f = R[k]['spread'], R[k]['fits']; L = T.L.values; x = np.geomspace(L[0], L[-1], 60); y = f['b_line']['b_inf'] + f['b_line']['c'] / x if k == 'delaunay' else 0 * x + f['b_const']['c']
        ax.plot(x, y, color='0.6', lw=1.3); ax.errorbar(L, T.b, T.b_err, color=c, marker=m, ms=6, ls='none', label=n); ax2.errorbar(L, T.ratio_percent, 100 * T.sigma_err / T.width, color=c, marker=m, ms=6, ls='none', label=n)
    _axis(ax); ax.set_ylabel(r'Slope $b$'); ax.set_ylim(-0.034, -0.012); ax.legend(loc='lower right'); _save(fig, f'{out}/app_slope.pdf')
    _axis(ax2); ax2.set_ylabel(r'$\sigma_{\rm dis}/\mathrm{Width}\ (\%)$'); ax2.set_ylim(0, 1.3); ax2.legend(loc='lower right'); _save(fig2, f'{out}/app_window.pdf')
