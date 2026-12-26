"""Scans of Q2(w) on the random lattices: crossings and data collapse (Figs. 3 and 4, w_c and nu). Data: scans/delaunay.csv, scans/voronoi.csv"""
import numpy as np, pandas as pd
from scipy import optimize
import style
from style import plt
F = 1.502 / 2.868                                    # the w values of the two lattices differ by this factor
MAIN_L, CLOSE_L = [16, 24, 32, 48, 64, 96, 128], [48, 64, 96, 128, 192, 256, 384, 512]
LMIN, WINDOW = 64, 0.06                              # sizes and range |w - w_c| of the collapse (times F for Voronoi)
SIG_FLOOR = 0.003                                    # lower bound of the Q2 error used as weight in the collapse
FACTOR = {'delaunay': 1.0, 'voronoi': F}


def load(name, folder):
    """({L: wide scan}, {L: close scan}); for L >= 192 the wide scan covers only the range outside the close scan"""
    d = pd.read_csv(f'{folder}/scans/{name}.csv')
    part = lambda q: {int(L): x.sort_values('w').reset_index(drop=True) for L, x in q.groupby('L')}
    return part(d[d.scan != 'close']), part(d[d.scan == 'close'])


def crossings(a, b, lo, hi, near):
    w = np.linspace(lo, hi, 4001); d = np.interp(w, a.w, a.Q2) - np.interp(w, b.w, b.Q2); c = w[np.where(np.diff(np.sign(d)) != 0)[0]]
    return c[np.argmin(np.abs(c - near))] if len(c) else np.nan


def crossing_summary(close, near):
    """crossings (L1, L2, w) of neighbouring sizes"""
    Ls = sorted(close)
    return [(a, b, crossings(close[a], close[b], max(close[a].w.min(), close[b].w.min()), min(close[a].w.max(), close[b].w.max()), near)) for a, b in zip(Ls, Ls[1:])]


# --------------------------------------------------------------------------
# data collapse
# --------------------------------------------------------------------------
def merged_curves(dense, close, L_min):
    """one (w, Q2, sigma) table per L: dense and close points together."""
    out = {}
    for L in sorted(set(dense) | set(close)):
        if L < L_min:
            continue
        parts = [t for t in (dense.get(L), close.get(L)) if t is not None]
        d = pd.concat(parts).sort_values("w").drop_duplicates("w")
        out[L] = d.reset_index(drop=True)
    return out


def _curves(params, curves, win):
    wc, inv_nu = params
    res = []
    for L, d in curves.items():
        m = np.abs(d.w.values - wc) <= win
        if m.sum() < 4:
            continue
        x = (d.w.values[m] - wc) * L ** inv_nu
        o = np.argsort(x)
        s = np.maximum(d.Q2_err.values[m], SIG_FLOOR)[o]
        res.append((L, x[o], d.Q2.values[m][o], s))
    return res


def collapse_cost(params, curves, win):
    if params[1] <= 0.05 or params[1] > 5:
        return 1e6
    cs = _curves(params, curves, win)
    if len(cs) < 3:
        return 1e6
    tot, cnt = 0.0, 0
    for i, (_, xi, yi, si) in enumerate(cs):
        for j, (_, xj, yj, sj) in enumerate(cs):
            if i == j:
                continue
            ok = (xi >= xj.min()) & (xi <= xj.max())
            if ok.sum() < 2:
                continue
            yy = np.interp(xi[ok], xj, yj)
            ss = np.interp(xi[ok], xj, sj)
            tot += np.sum((yi[ok] - yy) ** 2 / (si[ok] ** 2 + ss ** 2))
            cnt += ok.sum()
    return tot / cnt if cnt >= 10 else 1e6


def fit_collapse(curves, win, wc0, nu0=1.0):
    best = None
    for nu_start in (0.6, 1.0, 1.6, 2.5):
        r = optimize.minimize(collapse_cost, [wc0, 1.0 / nu_start],
                              args=(curves, win), method="Nelder-Mead",
                              options=dict(xatol=1e-6, fatol=1e-9, maxiter=3000))
        if best is None or r.fun < best.fun:
            best = r
    return best.x[0], 1.0 / best.x[1], best.fun


def analyse(name, folder):
    """crossings of the close scan and collapse of all points with L >= 64"""
    f = FACTOR[name]; wide, close = load(name, folder); wc0 = 2.865 * f
    cs = crossing_summary(close, wc0); curves = merged_curves(wide, close, LMIN); wc, nu, cost = fit_collapse(curves, WINDOW * f, wc0)
    return dict(name=name, wide=wide, close=close, crossings=cs, mean_crossing=float(np.mean([x[2] for x in cs[-3:]])), curves=curves, wc=wc, nu=nu, cost=cost)


# ------------------------------------------------------------------ figures
COLOR = {L: f'C{i}' for i, L in enumerate([16, 24, 32, 48, 64, 96, 128, 192, 256, 384])}; COLOR[512] = 'k'


def _data_points(ax):
    """all plotted points of ax in display coords (line vertices densified)"""
    pts = []
    for ln in ax.lines:
        xy = np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) == 0:
            continue
        if len(xy) > 1 and ln.get_linestyle() not in ("None", "none", ""):
            t = np.linspace(0, 1, 25)
            xy = np.vstack([a + (b - a) * t[:, None] for a, b in zip(xy[:-1], xy[1:])])
        pts.append(ax.transData.transform(xy))
    for col in ax.collections:
        for seg in col.get_segments():
            pts.append(ax.transData.transform(np.asarray(seg)))
    return np.vstack(pts) if pts else np.empty((0, 2))


def _clear(ax, leg, others):
    fig = ax.figure
    bb = leg.get_window_extent(fig.canvas.get_renderer())
    pad = 4.0
    pts = _data_points(ax)
    if len(pts) and np.any((pts[:, 0] > bb.x0 - pad) & (pts[:, 0] < bb.x1 + pad) &
                           (pts[:, 1] > bb.y0 - pad) & (pts[:, 1] < bb.y1 + pad)):
        return False
    for o in others:
        ob = o.get_window_extent(fig.canvas.get_renderer())
        if not (bb.x1 < ob.x0 or bb.x0 > ob.x1 or bb.y1 < ob.y0 or bb.y0 > ob.y1):
            return False
    return True


def place_legend(ax, locs, others=(), grow_both=False, grow=True, **kw):
    """boxed legend at the first of `locs` where the box covers no data point and
    no object of `others` (legends / inset axes); if none fits, the upper y-limit
    is raised to make room."""
    fig = ax.figure
    fig.canvas.draw()
    for _ in range(10 if grow else 1):
        for loc in locs:
            leg = ax.legend(loc=loc, frameon=True, **kw)
            fig.canvas.draw()
            if _clear(ax, leg, others):
                return leg
            leg.remove()
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.10 * (hi - lo) * grow_both, hi + 0.10 * (hi - lo))
        if grow_both:
            x0, x1 = ax.get_xlim()
            ax.set_xlim(x0 - 0.06 * (x1 - x0), x1 + 0.06 * (x1 - x0))
        fig.canvas.draw()
    raise RuntimeError("no free legend position")


def figure_crossing(r, out):
    """Fig. 3: Q2(w) for L = 16-128, inset: close scan for L = 48-512"""
    style.use(); f = FACTOR[r['name']]; close = r['close']; wc = r['mean_crossing']
    for fs in (13, 12, 11, 10):                      # largest legend that fits
        with plt.rc_context({'legend.fontsize': fs, 'legend.title_fontsize': fs, 'legend.borderpad': 0.3}):
            fig, ax = plt.subplots(layout='none')
            for L in [x for x in MAIN_L if x in r['wide']]:
                d = r['wide'][L]; ax.errorbar(d.w, d.Q2, d.Q2_err, color=COLOR[L], marker='o', ms=3, lw=1, capsize=0)
            ax.set_xlim(2.3 * f, 3.3 * f); ax.set_ylim(0.2, 1.02); ax.set_xlabel('$w$'); ax.set_ylabel(r'$\langle\!\langle Q_2\rangle\!\rangle$')
            ins = ax.inset_axes([0.12, 0.50, 0.40, 0.44])
            for L in sorted(close):
                d = close[L]; ins.errorbar(d.w, d.Q2, d.Q2_err, color=COLOR[L], marker='o', ms=2, lw=0.8, capsize=0)
            ins.set_xlim(2.84 * f, 2.89 * f); lo = min(d.Q2.min() for d in close.values()); hi = max(d.Q2.max() for d in close.values()); ins.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
            ins.axvline(wc, color='k', lw=0.8, ls='--'); ins.locator_params(axis='y', nbins=4); ins.set_xticks([2.84, 2.86, 2.88] if f == 1 else [1.49, 1.50, 1.51])
            ins.annotate(rf'$w_c\approx{wc:.{3 if wc > 2 else 4}f}$', xy=(wc, 1.0), xycoords=('data', 'axes fraction'), xytext=(-3, -3), textcoords='offset points', ha='right', va='top', fontsize=14)
            h = [plt.Line2D([], [], color=COLOR[L], marker='o', ms=3, lw=1, label=f'{L}') for L in sorted(set(MAIN_L) | set(close))]
            fig.tight_layout()
            try:
                place_legend(ax, ['lower right', 'upper left', 'upper right', 'lower left', 'center left', 'center right'], [ins], grow=False, handles=h, title='$L$', ncol=2, handlelength=1.0, labelspacing=0.12, columnspacing=0.8)
                break
            except RuntimeError:
                if fs == 10: ax.legend(handles=h, title='$L$', ncol=2, loc='lower right', handlelength=1.0, labelspacing=0.12, columnspacing=0.8)
                else: plt.close(fig)
    fig.savefig(out); plt.close(fig)


MARK = {'voronoi': dict(marker='1', ms=5, mew=0.8), 'delaunay': dict(marker='^', ms=4, mew=0.6, mfc='none')}


def figure_collapse(rs, out):
    """Fig. 4: collapse of both lattices; color = size, marker = lattice"""
    style.use(); fig, ax = plt.subplots(layout='none'); hl = []
    for r in rs:
        st = MARK[r['name']]; wc, nu = r['wc'], r['nu']
        for L, x, y, _ in _curves((wc, 1 / nu), r['curves'], WINDOW * FACTOR[r['name']]): ax.plot(x, y, ls='none', color=COLOR[L], **{**st, **({'mec': COLOR[L]} if 'mfc' in st else {})})
        hl.append(plt.Line2D([], [], ls='none', color='k', label=r['name'].capitalize() + '\n' + rf'$w_c={wc:.{3 if wc > 2 else 4}f},\ \nu={nu:.2f}$', **st))
    hs = [plt.Line2D([], [], ls='none', marker='o', ms=6, color=COLOR[L], label=f'{L}') for L in sorted(rs[0]['curves'])]
    ax.set_xlabel(r'$(w-w_c)\,L^{1/\nu}$'); ax.set_ylabel(r'$\langle\!\langle Q_2\rangle\!\rangle$'); fig.tight_layout()
    a = ax.legend(handles=hl, loc='lower right', handletextpad=0.3, labelspacing=0.6); ax.add_artist(a)
    ax.legend(handles=hs, loc='upper left', ncol=2, title='$L$', handletextpad=0.2, columnspacing=0.8, labelspacing=0.3); fig.savefig(out); plt.close(fig)
