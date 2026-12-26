"""Archimedean lattices: crossings of Q2(w) for neighbouring sizes, w_c (Tables II and S8) and Figs. S4 and S5. Data: the other files in scans/"""
import numpy as np, pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator
from scipy.optimize import least_squares
import regular_lattices as A
import style
from style import plt
FACE_COLOR = {3: 'C0', 4: 'C1', 6: 'C2', 8: 'C3', 12: 'C4'}
SIZES = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
COL = dict(zip(SIZES, ['#8c6d1f', '#1b2a6b', 'C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8']))
# lattice, title, vertices, w_c (Table II), label, half-width of the drawn part of the lattice
ROWS = [('snub_square', 'Snub square', '$3^2.4.3.4$', 2.4935, '2.494', 3.1), ('elongated_triangular', 'Elongated triangular', '$3^3.4^2$', 2.4266, '2.427', 3.1),
        ('rhombitrihexagonal', 'Rhombitrihexagonal', '$3.4.6.4$', 1.9030, '1.903', 3.3), ('snub_hexagonal', 'Snub hexagonal', '$3^4.6$', 2.2949, '2.295', 3.3),
        ('truncated_hexagonal', 'Truncated hexagonal', '$3.12^2$', 1.3144, '1.314', 4.0), ('truncated_square', 'Truncated square', '$4.8^2$', 0.58, '0.58', 3.9),
        ('truncated_trihexagonal', 'Truncated trihexagonal', '$4.6.12$', None, None, 4.6)]


def load(name, folder, scan=None):
    d = pd.read_csv(f'{folder}/scans/{name}.csv'); d = d[d.scan == scan] if scan else d; return {int(L): q[['w', 'Q2', 'Q2_err']].values for L, q in d.groupby('L')}


def cross_linear(a, b, near):
    """crossing of two curves interpolated linearly, the one closest to near"""
    w = np.linspace(max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0]), 4001); d = np.interp(w, a[:, 0], a[:, 1]) - np.interp(w, b[:, 0], b[:, 1]); c = w[np.nonzero(np.diff(np.sign(d)))[0]]
    return c[np.argmin(abs(c - near))] if len(c) else np.nan


def cross_quadratic(a, b, near):
    """zero of a parabola fitted to the difference of two curves (the curves of the truncated square lattice are almost parallel)"""
    x = a[:, 0] - near; p = np.polyfit(x, b[:, 1] - a[:, 1], 2, w=1 / np.hypot(a[:, 2], b[:, 2])); r = np.roots(p); r = [q for q in r[abs(r.imag) < 1e-9].real if np.polyval(np.polyder(p), q) > 0]
    return min(r, key=abs) + near if r else np.nan


def analyse(name, wc, rng, folder, nboot=400):
    """crossings of all pairs of neighbouring sizes with errors, [(L1, L2, w, error)]"""
    tsq = name == 'truncated_square'; D = load(name, folder, scan='close' if tsq else None); f = cross_quadratic if tsq else cross_linear; near = 0.56 if tsq else wc      # truncated square: long runs only
    Ls = sorted(D); noisy = [{L: np.c_[D[L][:, 0], D[L][:, 1] + rng.normal(0, D[L][:, 2]), D[L][:, 2]] for L in Ls} for _ in range(nboot)]
    prs = list(zip(Ls, Ls[1:])); r = [(a, b, f(D[a], D[b], near), np.nanstd([f(q[a], q[b], near) for q in noisy])) for a, b in prs]
    return r, extrapolate(D, noisy) if tsq else None


def extrapolate(D, noisy):
    """w_c of the truncated square lattice: (a) fits of the crossings of L and 2L with w_c + a L^-omega, (b) fits of all curves near
    the crossing with a common scaling form. Returns the w_c of every fit, for different smallest sizes."""
    P = [(a, 2 * a) for a in sorted(D) if a >= 32 and 2 * a in D]; x = np.array([cross_quadratic(D[a], D[b], 0.56) for a, b in P])
    bs = np.array([[cross_quadratic(q[a], q[b], 0.56) for a, b in P] for q in noisy]); C = np.cov(bs[np.isfinite(bs).all(1)].T); L = np.array([a for a, _ in P], float); pair_fits = {}
    for k in range(3):
        W = np.linalg.inv(C[k:, k:]); best = (np.inf, 0, 0)
        for om in np.arange(0.2, 4, 0.02):
            X = np.c_[np.ones(len(P) - k), L[k:] ** -om]; b = np.linalg.solve(X.T @ W @ X, X.T @ W @ x[k:]); e = x[k:] - X @ b; best = min(best, (float(e @ W @ e), float(om), float(b[0])))
        pair_fits[P[k][0]] = best[2]
    curve_fits = {}
    for Lm in (32, 48, 64, 96):
        d = np.concatenate([np.c_[np.full(len(D[l]), l), D[l]] for l in sorted(D) if l >= Lm])
        def res(p):
            u = (d[:, 1] - p[0]) * (d[:, 0] / 100) ** p[1]; X = np.c_[[u ** i for i in range(5)] + [(d[:, 0] / 32) ** -p[2] * u ** i for i in range(2)]].T; c = np.linalg.lstsq(X / d[:, 3:4], d[:, 2] / d[:, 3], rcond=None)[0]; return (X @ c - d[:, 2]) / d[:, 3]
        curve_fits[Lm] = float(min((least_squares(res, [0.572, y, 1.0], x_scale=[0.01, 0.1, 0.3], bounds=([0.5, 0.2, 0.2], [0.66, 2, 6])) for y in (1.0, 0.55)), key=lambda r: r.cost).x[0])
    return dict(pairs=[(a, b, float(q)) for (a, b), q in zip(P, x)], pair_fits=pair_fits, curve_fits=curve_fits)


# ------------------------------------------------------------------ figures
def patch(name, R=9):
    a1, a2, basis, bonds = A.unit_cell(name)
    pos, nbrs = {}, {}
    for cx in range(-R, R + 1):
        for cy in range(-R, R + 1):
            for i, p in enumerate(basis):
                pos[(cx, cy, i)] = p + cx * a1 + cy * a2
    for i, j, dx, dy in bonds:
        for cx in range(-R, R + 1):
            for cy in range(-R, R + 1):
                u, v = (cx, cy, i), (cx + dx, cy + dy, j)
                if v in pos:
                    nbrs.setdefault(u, []).append(v)
                    nbrs.setdefault(v, []).append(u)
    return a1, a2, basis, pos, nbrs


def faces(pos, nbrs, deg):
    """faces of the patch by walking directed edges (interior sites only)"""
    order = {}
    for u, ns in nbrs.items():
        if len(ns) != deg:
            continue
        ang = [np.arctan2(*(pos[v] - pos[u])[::-1]) for v in ns]
        order[u] = [ns[k] for k in np.argsort(ang)]
    seen, out = set(), []
    for u in order:
        for v in nbrs[u]:
            if (u, v) in seen:
                continue
            loop, a, b, ok = [], u, v, True
            while True:
                if (a, b) in seen:
                    ok = False
                    break
                seen.add((a, b))
                loop.append(a)
                if b not in order:
                    ok = False
                    break
                ns = order[b]
                k = ns.index(a)
                a, b = b, ns[(k - 1) % len(ns)]
                if a == u and b == v:
                    break
                if len(loop) > 14:
                    ok = False
                    break
            if ok and len(loop) in FACE_COLOR:
                P = np.array([pos[x] for x in loop])
                area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
                if area > 0:
                    out.append(P)
    return out


def lattice(ax, name, h):
    a1, a2, basis, pos, nbrs = patch(name)
    for P in faces(pos, nbrs, A.COORDINATION[name]):
        ax.add_patch(Polygon(P, closed=True, fc=FACE_COLOR[len(P)], ec='none', alpha=0.35))
    ax.add_collection(LineCollection([(pos[u], pos[v]) for u, ns in nbrs.items() for v in ns if u < v], colors='k', linewidths=0.8))
    xy = np.array(list(pos.values())); c = basis.mean(axis=0)
    ax.plot(xy[:, 0], xy[:, 1], 'o', color='k', ms=2.4)
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])


def figure(rows, out, folder, H=1.93):
    style.use(style.ARCH); n = len(rows); W, T = 6.6, H * n; fig = plt.figure(figsize=(W, T))
    for i, (name, title, vert, wc, wl, h) in enumerate(rows):
        y0 = T - (i + 1) * H + 0.37; s = H - 0.60     # inches; s = side of the square lattice panel
        axl = fig.add_axes([0.05 / W, y0 / T, s / W, s / T]); lattice(axl, name, h); axl.set_title(f'{title} ({vert})', fontsize=9, pad=4, loc='left')
        ax = fig.add_axes([2.35 / W, y0 / T, 3.45 / W, (s + 0.12) / T])
        for L, d in load(name, folder).items(): ax.errorbar(d[:, 0], d[:, 1], d[:, 2], color=COL[L], marker='o', ms=1.8, mew=0, lw=0.5, elinewidth=0.5, label=str(L))
        if wc: ax.axvline(wc, color='0.35', ls='--', lw=0.5, zorder=0); ax.text(0.03, 0.93, rf'$w_c={wl}$', transform=ax.transAxes, va='top')
        ax.xaxis.set_major_locator(MaxNLocator(6)); ax.yaxis.set_major_locator(MaxNLocator(5)); ax.set_xlabel('$w$', labelpad=1); ax.set_ylabel('$Q_2$'); hd, lb = ax.get_legend_handles_labels()
        ax.legend([q.lines[0] for q in hd[::-1]], lb[::-1], title='$L$', loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False, handlelength=1, labelspacing=0.15, borderpad=0)
    fig.savefig(out); plt.close(fig)
