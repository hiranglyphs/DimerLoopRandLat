"""mode "configurations": drawings of dimer-loop configurations and of their line graphs. In the line graph every bond is a
point, and two points are joined when the bonds share a site. The color of the lines is the color of the shared site."""
import os
import numpy as np
from matplotlib.collections import LineCollection
import lattices, settings, style
from settings import need, pick
from style import plt
from wormlib import Worm
QUANTITIES = ('configuration', 'line_graph')
STATE = {0: ('grey', 1.1), 1: ('tab:orange', 6.5), 2: ('#3fb4f0', 6.5)}          # empty bond, loop segment, dimer
SITE = ['#1a9641', '#d01c8b', '#000000', '#7b3294', '#8c8c00', '#2bbbad', '#a50026', '#b8e186']


def site_colors(g):
    """neighbouring sites get different colors"""
    col = [-1] * g['N']
    for s in np.argsort(-g['degree']):
        used = {col[n] for n in g['nbr'][g['indptr'][s]:g['indptr'][s + 1]]}; col[s] = next((c for c in range(len(SITE)) if c not in used), s % len(SITE))
    return [SITE[c] for c in col]


def frame(ax, cell):
    """dotted line around the periodic cell; the periodic images outside are faded"""
    p = np.array([[0, 0], cell[0], cell[0] + cell[1], cell[1], [0, 0]]); lo, hi = p.min(0) - 0.4, p.max(0) + 0.4; b = 5 * (hi - lo).max(); m = (lo + hi) / 2
    ax.fill(*np.concatenate([m + b * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]), p[::-1]]).T, color='white', alpha=0.6, lw=0, zorder=8); ax.plot(*p.T, 'k:', marker='None', lw=1.8, zorder=9)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])


def draw(g, state, kind, out):
    style.use(); fig, ax = plt.subplots(figsize=(6.4, 6.4), layout='none'); x, cell, (u, v) = g['points'], g['cell'], g['edges'].T; bond = x[v] + g['shifts'] @ cell - x[u]; col = site_colors(g)
    images = [i * cell[0] + j * cell[1] for i in range(-2, 3) for j in range(-2, 3)]
    if kind == 'configuration':
        for s, (c, lw) in STATE.items():
            seg = [(x[u[e]] + t, x[u[e]] + bond[e] + t) for e in np.flatnonzero(state == s) for t in images]; ax.add_collection(LineCollection(seg, colors=c, linewidths=lw, capstyle='round', zorder=1 + s))
        for t in images: ax.scatter(*(x + t).T, s=130, c=col, zorder=5, edgecolors='white', linewidths=1.6)
    else:
        at = [[] for _ in range(g['N'])]
        for e in range(g['E']): at[u[e]].append(bond[e] / 2); at[v[e]].append(-bond[e] / 2)
        for t in images:
            for s in range(g['N']): ax.add_collection(LineCollection([(x[s] + a + t, x[s] + b + t) for i, a in enumerate(at[s]) for b in at[s][i + 1:]], colors=col[s], linewidths=1.4, zorder=1))
            for s, (c, _) in STATE.items(): m = state == s; ax.scatter(*(x[u] + bond / 2 + t)[m].T, s=90, c=c, zorder=3, edgecolors='white', linewidths=1.2)
    frame(ax, cell); fig.subplots_adjust(0.01, 0.01, 0.99, 0.99); fig.savefig(out); plt.close(fig)


def run(c, folder, processes, simulate=True):
    kinds = settings.check_names(c.get('quantities', QUANTITIES), QUANTITIES, 'quantity'); say = settings.Report(folder)
    for lattice in settings.check_names(need(c, 'lattices'), lattices.NAMES, 'lattice'):
        for L in np.atleast_1d(pick(need(c, 'sizes'), lattice)):
            N = lattices.sites(lattice, int(L))
            if N > 1000: raise settings.InputError('a configuration with more than 1000 sites cannot be drawn clearly')
            for number in np.atleast_1d(pick(c.get('graph_numbers', 0), lattice)):
                w = float(pick(need(c, 'w'), lattice)); G, state, _ = lattices.draw(lattice, N, int(number), 0, c['seed'], reorder=False); W = Worm(G, state, lattices.integer_seed(c['seed'], 'scan', lattice, L, number, round(w * 1e6)))
                W.run(int(c.get('equilibration_worms', 10000)), w, 1, record=False); nd = int((W.es == 2).sum()); say(f'{lattice}, L = {L}, graph {number}, w = {w}: {nd} dimers and {int((W.es == 1).sum())} loop segments on {N} sites')
                for k in kinds: draw(G, W.es, k, os.path.join(folder, f'{lattice}_L{L}_{number}_{k}.pdf'))
