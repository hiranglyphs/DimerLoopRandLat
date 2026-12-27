"""The two drawings: Fig. 1 (honeycomb and kagome lattice) and Fig. S1 (a worm update). Data: configurations/fig1_honeycomb.json, figS1_worm.json"""
import json
from itertools import combinations
import matplotlib
import numpy as np
from matplotlib.patches import FancyArrowPatch
import style
from style import plt
ORANGE, BLUE = '#e08a1e', '#3fb4f0'


def model(folder, out):
    """Fig. 1: every bond of the honeycomb lattice is a site of the kagome lattice, and bonds that share a site are neighbors"""
    d = json.load(open(f'{folder}/configurations/fig1_honeycomb.json')); x = np.array(d['sites']); B = d['bonds']; mid = np.array([(x[a] + x[b]) / 2 for a, b, _ in B]); state = np.array([s for *_, s in B])
    style.use(style.FONT12); W, H = 413.03952, 172.391256; l = 26.077872; fig = plt.figure(figsize=(W / 72, H / 72), layout='none')      # sizes in points, l = length of a honeycomb bond
    for i, left in enumerate((7.2, 209.52)):
        ax = fig.add_axes([left / W, 7.2 / H, 196.31952 / W, 146.036087 / H]); ax.set_xlim(-7.823362 / l, (196.31952 - 7.823362) / l); ax.set_ylim(-7.823362 / l, (146.036087 - 7.823362) / l); ax.axis('off')
        fig.text(left / W, 156.224879 / H, f"({'ab'[i]})", fontsize=12)
        if i == 0:
            for s, color, lw, cap in ((0, '0.72', 0.8, 'projecting'), (1, ORANGE, 2.6, 'round'), (2, BLUE, 4, 'round')):
                for a, b, q in B:
                    if q == s: ax.plot(*x[[a, b]].T, color=color, lw=lw, solid_capstyle=cap, zorder=1 + s)
            ax.scatter(*x.T, s=9, color='black', lw=0.6, zorder=5)
        else:
            for a, b, _ in B: ax.plot(*x[[a, b]].T, color='0.6', lw=0.75, ls=(0, (2.5, 2)), zorder=1)
            for p, q in combinations(range(len(B)), 2):
                if set(B[p][:2]) & set(B[q][:2]): ax.plot(*mid[[p, q]].T, color='0.3', lw=1.3, zorder=2)
            for s, color, edge in ((0, 'white', '0.3'), (1, ORANGE, 'black'), (2, BLUE, 'black')): ax.scatter(*mid[state == s].T, s=34, color=color, edgecolor=edge, lw=0.45, zorder=4)
    with plt.rc_context({'savefig.bbox': None}): fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------ worm update
TAIL, HEAD = '#1a7a3a', '#b0126f'


def bond(a, b): return (a, b) if a < b else (b, a)


class Lattice:
    """X x Y sites of the square lattice; a configuration is a dict bond -> number of segments (1 or 2)"""
    def __init__(self, X, Y): self.X, self.Y = X, Y; self.sites = [(x, y) for x in range(X) for y in range(Y)]
    def neighbors(self, v): return [n for n in ((v[0] + 1, v[1]), (v[0], v[1] + 1), (v[0] - 1, v[1]), (v[0], v[1] - 1)) if n in self.sites]
    def segments(self, c, v): return sum(c.get(bond(v, n), 0) for n in self.neighbors(v))

    def spectator(self, c, p, u):
        """the site at the other end of the segment of the pivot p that is not moved"""
        two = [n for n in self.neighbors(p) if c.get(bond(p, n), 0) == 2]; return two[0] if two else [n for n in self.neighbors(p) if c.get(bond(p, n), 0) == 1 and n != u][0]


def move(c, u, p, x):
    """moves one segment of the pivot p from the bond (u, p) to the bond (p, x)"""
    c = dict(c); c[bond(u, p)] -= 1; c[bond(p, x)] = c.get(bond(p, x), 0) + 1; return {b: n for b, n in c.items() if n}


def label_offset(v, avoid):
    """diagonal position in a neighboring square with the fewest marks around it"""
    avoid = [a if len(a) == 3 else (*a, 1) for a in avoid]; return min([(.33, .33), (-.33, .33), (.33, -.33), (-.33, -.33)], key=lambda d: sum(a[2] / (.05 + (v[0] + d[0] - a[0]) ** 2 + (v[1] + d[1] - a[1]) ** 2) for a in avoid))


def mark(ax, v, kind, text, off):
    color, shape, size = dict(tail=(TAIL, 's', 62), head=(HEAD, 'o', 62), pivot=('black', 'D', 46))[kind]; p = kind == 'pivot'
    ax.scatter(*v, s=size, marker=shape, facecolor='white' if p else color, edgecolor=color if p else 'white', linewidth=1.4 if p else 1, zorder=8); ax.text(v[0] + off[0], v[1] + off[1], text, color=color, ha='center', va='center', zorder=10, fontsize=11.5)


def tip(ax, a, b, lw): ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, lw=lw, color='black', zorder=9, shrinkA=0, shrinkB=0))


def turn(ax, a, p, x, R=.56):
    """arrow around the pivot p from the bond (a, p) to the bond (p, x)"""
    t0 = np.arctan2(a[1] - p[1], a[0] - p[0]); d = (np.arctan2(x[1] - p[1], x[0] - p[0]) - t0 + np.pi) % (2 * np.pi) - np.pi; f = lambda t: (p[0] + R * np.cos(t0 + t * d), p[1] + R * np.sin(t0 + t * d))
    ax.plot(*f(np.linspace(.22, .80, 30)), color='black', lw=1.3, zorder=9); tip(ax, f(.78), f(1.0), 0)


def worm(folder, out):
    """Fig. S1; the rules of the algorithm are checked for every move"""
    d = json.load(open(f'{folder}/configurations/figS1_worm.json')); G = Lattice(*d['size']); v0 = tuple(d['tail']); M = [tuple(map(tuple, m)) for m in d['moves']]; C = [{bond(tuple(a), tuple(b)): n for a, b, n in d['bonds']}]
    for u, p, x in M: assert C[-1].get(bond(u, p), 0) and x in G.neighbors(p); C.append(move(C[-1], u, p, x))
    for c, x in zip(C, [v0] + [m[2] for m in M]): assert all(G.segments(c, v) == 2 + (v == x) - (v == v0) for v in G.sites)
    assert M[-1][2] == v0; P = [m[1] for m in M]; U = [v0] + [m[2] for m in M]; tex = style.tex_works(); matplotlib.rcdefaults(); matplotlib.use('Agg'); plt.rcParams.update({'text.usetex': tex, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman', 'DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 11})
    fig, axs = plt.subplots(2, 3, figsize=(7.05, 4.2)); fig.subplots_adjust(0.005, .055, .995, .995, wspace=.07, hspace=.13)
    for i, (ax, k) in enumerate(zip(axs.ravel(), (0, 1, 2, 2, 3, 4))):
        for x in range(G.X): ax.plot([x, x], [-.45, G.Y - .55], color='0.72', lw=.8, zorder=1)
        for y in range(G.Y): ax.plot([-.45, G.X - .55], [y, y], color='0.72', lw=.8, zorder=1)
        for (a, b), n in C[k].items(): ax.plot([a[0], b[0]], [a[1], b[1]], color={1: 'tab:orange', 2: BLUE}[n], lw=5, solid_capstyle='round', zorder=2 + n)
        ax.scatter(*zip(*G.sites), s=13, c='0.25', zorder=6, lw=0); ax.set_xlim(-.5, G.X - .5); ax.set_ylim(-.5, G.Y - .5); ax.set_aspect('equal'); ax.axis('off'); ax.text(.5, -.045, f'({"abcdef"[i]})', transform=ax.transAxes, ha='center', va='center', fontsize=12)
        if k == 4: mark(ax, v0, 'tail', '$v_0$', label_offset(v0, [])); continue
        u, p, new = M[k]; marks = {v0, u, p} | (set() if i == 3 else {(p[0] + .4 * (u[0] + new[0] - 2 * p[0]), p[1] + .4 * (u[1] + new[1] - 2 * p[1]), 4)}); mark(ax, v0, 'tail', '$v_0$', label_offset(v0, marks - {v0}))
        if k: mark(ax, u, 'head', f'$u_{k}$', label_offset(u, marks - {u}))
        if i != 3: mark(ax, p, 'pivot', rf'$\pi_{k}$', label_offset(p, marks - {p})); turn(ax, u, p, new); continue
        mark(ax, p, 'pivot', rf'$\pi_{k}$', (.33, .33)); s = G.spectator(C[k], p, u)                       # panel (d): all possible exits and their weights
        for n in G.neighbors(p):
            e = (n[0] - p[0], n[1] - p[1]); tip(ax, (p[0] + .17 * e[0], p[1] + .17 * e[1]), (p[0] + .72 * e[0], p[1] + .72 * e[1]), 1.3)
            ax.text(p[0] + .55 * e[0] - (.3 if e[0] == 0 else 0), p[1] + .55 * e[1] - (0 if e[0] == 0 else .31), '$w$' if n == s else '$1$', ha='center', va='center', fontsize=11.5, zorder=10)
        ax.text(s[0] + .24, s[1] - .2, '$s$', ha='center', va='center', fontsize=11.5, zorder=10)
    fig.savefig(out); plt.close(fig)
