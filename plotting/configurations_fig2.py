"""Fig. 2: two configurations and their line graphs. Data: configurations/delaunay.npz, voronoi.npz
In the line graph every bond is a point, and two points are joined when the bonds share a site, so a site with k
neighbours becomes a group of k points that are all joined. The color of the group is the color of the site."""
import numpy as np
from types import SimpleNamespace
from matplotlib.collections import LineCollection
import style
from style import plt
MS_CONFIG, MS_LINE = 16, 13
FIGSIZE = (9.93, 6.4)
DIMER_COLOR = '#3fb4f0'
STATE_COLOR = {0: 'grey', 1: 'tab:orange', 2: DIMER_COLOR}
KEYS = ('N', 'E', 'edges', 'shifts', 'points', 'box', 'indptr', 'nbr', 'eid', 'degree')


def setup_axes(ax, box, margin=0.2):
    """equal-aspect window of the shape of FIGSIZE, centred on the simulation
    cell (dotted square); the periodic images outside the cell are faded."""
    hy = 0.5 * box[1] + margin
    hx = hy * FIGSIZE[0] / FIGSIZE[1]
    cx, cy = 0.5 * box[0], 0.5 * box[1]
    big = 2 * hx
    ax.fill([cx - big, cx + big, cx + big, cx - big, cx - big, 0, 0, box[0], box[0], 0],
            [cy - big, cy - big, cy + big, cy + big, cy - big, 0, box[1], box[1], 0, 0],
            color="white", alpha=0.6, lw=0, zorder=8)
    ax.plot([0, box[0], box[0], 0, 0], [0, 0, box[1], box[1], 0], "k:", lw=4.0, zorder=9)
    ax.set_xlim(cx - hx, cx + hx)
    ax.set_ylim(cy - hy, cy + hy)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)
        sp.set_zorder(10)


# far from the dimer sky blue, the loop orange and the empty-bond grey
SITE_COLORS = ["#1a9641", "#d01c8b", "#000000", "#7b3294", "#8c8c00", "#2bbbad", "#a50026", "#b8e186"]


def site_colors(g):
    """greedy colouring of the sites so that neighbouring sites differ"""
    col = [-1] * g["N"]
    for s_ in np.argsort(-g["degree"]):
        used = {col[n] for n in g["nbr"][g["indptr"][s_]:g["indptr"][s_ + 1]]}
        col[s_] = next((c for c in range(len(SITE_COLORS)) if c not in used),
                       s_ % len(SITE_COLORS))
    return [SITE_COLORS[c] for c in col]


def draw_config(ax, cfg):
    g = cfg.g
    pts, box = g["points"], g["box"]
    u, v = g["edges"][:, 0], g["edges"][:, 1]
    d = pts[v] + g["shifts"] * box - pts[u]
    shifts = [np.array([i * box[0], j * box[1]]) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2)]
    for state, color, lw, z in ((0, "grey", 1.1, 1), (1, "tab:orange", 6.5, 2),
                                (2, DIMER_COLOR, 6.5, 3)):
        segs = [(pts[u[e]] + s, pts[u[e]] + d[e] + s)
                for e in np.flatnonzero(cfg.es == state) for s in shifts]
        ax.add_collection(LineCollection(segs, colors=color, linewidths=lw,
                                         capstyle="round", zorder=z))
    # every site of the dimer-loop graph gets the colour of its clique in the
    # line-graph picture
    sc = site_colors(g)
    for k in range(g["N"]):
        for sh_ in shifts:
            ax.plot(pts[k, 0] + sh_[0], pts[k, 1] + sh_[1], "o", color=sc[k],
                    ms=MS_CONFIG, zorder=5, mec="white", mew=2.2)
    setup_axes(ax, box)


def line_graph(g):
    """vertex positions (bond midpoints, folded into the box) and the list of
    line-graph edges as pairs of positions (local to the shared site, so that
    periodic wrapping is handled by drawing translated copies)."""
    pts, box = g["points"], g["box"]
    u, v = g["edges"][:, 0], g["edges"][:, 1]
    d = pts[v] + g["shifts"] * box - pts[u]
    mid = np.mod(pts[u] + 0.5 * d, box)
    # bonds at each site, as the vector from the site to the bond midpoint
    at = [[] for _ in range(g["N"])]
    for e in range(g["E"]):
        at[u[e]].append((e, 0.5 * d[e]))
        at[v[e]].append((e, -0.5 * d[e]))
    segs, owner = [], []
    for s in range(g["N"]):
        for i in range(len(at[s])):
            for j in range(i + 1, len(at[s])):
                segs.append((pts[s] + at[s][i][1], pts[s] + at[s][j][1]))
                owner.append(s)
    return mid, np.array(segs), np.array(owner)


def draw_line_graph(ax, cfg):
    g = cfg.g
    box = g["box"]
    mid, segs, owner = line_graph(g)
    sc = site_colors(g)
    shifts = [(i * box[0], j * box[1]) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    allsegs = np.concatenate([segs + np.array(s) for s in shifts])
    cols = [sc[o] for _ in shifts for o in owner]
    lw = 2.8 if g["degree"].max() == 3 else 1.4   # the sparse Voronoi line graph needs thicker lines
    ax.add_collection(LineCollection(allsegs, colors=cols, linewidths=lw, zorder=1))
    for state in (0, 1, 2):
        m = mid[cfg.es == state]
        for s in shifts:
            ax.plot(m[:, 0] + s[0], m[:, 1] + s[1], "o", color=STATE_COLOR[state],
                    ms=MS_LINE, zorder=3, mec="white", mew=1.6)
    setup_axes(ax, box)


def figures(folder, out):
    style.use()
    for name in ('delaunay', 'voronoi'):
        z = np.load(f'{folder}/configurations/{name}.npz'); g = {k: z[k] for k in KEYS}; g['N'], g['E'] = int(g['N']), int(g['E']); cfg = SimpleNamespace(g=g, es=z['state'])
        for panel, draw in (('config', draw_config), ('line', draw_line_graph)):
            fig, ax = plt.subplots(figsize=FIGSIZE, layout='none'); draw(ax, cfg); fig.subplots_adjust(0.004, 0.006, 0.996, 0.994)
            fig.savefig(f'{out}/{name}_{panel}.pdf'); plt.close(fig)
