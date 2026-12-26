"""The eleven Archimedean lattices (all bonds of length 1) on a torus.

Every lattice is given by two primitive vectors a1, a2 and the sites of one
primitive cell. A lattice of linear size L has L x L cells with periodic
boundary conditions, so N = sites_per_cell * L^2. Bonds are all pairs of sites
at distance exactly 1 (periodic images included).

    name                      vertices     z    sites/cell
    square                    4^4          4     1
    honeycomb                 6^3          3     2
    triangular                3^6          6     1
    kagome                    3.6.3.6      4     3
    truncated_hexagonal       3.12^2       3     6
    truncated_square          4.8^2        3     4
    truncated_trihexagonal    4.6.12       3    12
    rhombitrihexagonal        3.4.6.4      4     6
    snub_square               3^2.4.3.4    5     4
    elongated_triangular      3^3.4^2      5     2
    snub_hexagonal            3^4.6        5     6
"""
import numpy as np
import geom

S3 = np.sqrt(3.0)

# name -> coordination number
COORDINATION = {
    'square': 4, 'honeycomb': 3, 'triangular': 6, 'kagome': 4,
    'truncated_hexagonal': 3, 'truncated_square': 3, 'truncated_trihexagonal': 3,
    'rhombitrihexagonal': 4, 'snub_square': 5, 'elongated_triangular': 5, 'snub_hexagonal': 5,
}
NAMES = list(COORDINATION)


def _poly(center, n, R, ang0):
    k = np.arange(n)
    th = np.deg2rad(ang0) + 2 * np.pi * k / n
    return center + R * np.column_stack([np.cos(th), np.sin(th)])


def _rot(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


_SNH_ANGLE = float(np.rad2deg(np.arctan(S3 / 5.0)))   # gives 5 neighbours per site (checked)


def _spec(name):
    """a1, a2, basis (Cartesian sites of the primitive cell)"""
    tri = np.array([[1.0, 0.0], [0.5, S3 / 2]])        # primitive vectors of the triangular lattice
    if name == 'square':
        return np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((1, 2))
    if name == 'triangular':
        return tri[0], tri[1], np.zeros((1, 2))
    if name == 'honeycomb':
        return S3 * tri[0], S3 * tri[1], np.array([[0.0, 0.0], [0.0, 1.0]])
    if name == 'kagome':
        return 2 * tri[0], 2 * tri[1], np.array([[0.0, 0.0], [1.0, 0.0], [0.5, S3 / 2]])
    if name == 'truncated_hexagonal':
        s = 2 + S3
        a1, a2 = s * np.array([1, 0.0]), s * np.array([0.5, S3 / 2])
        polys = [(a1 * 0, 12, 1 / (2 * np.sin(np.pi / 12)), 15.0)]
    elif name == 'truncated_square':
        s = 1 + np.sqrt(2)
        a1, a2 = np.array([s, 0.0]), np.array([0.0, s])
        polys = [(a1 * 0, 8, 1 / (2 * np.sin(np.pi / 8)), 22.5)]
    elif name == 'truncated_trihexagonal':
        s = 3 + S3
        a1, a2 = s * np.array([1, 0.0]), s * np.array([0.5, S3 / 2])
        polys = [(a1 * 0, 12, 1 / (2 * np.sin(np.pi / 12)), 15.0)]
    elif name == 'rhombitrihexagonal':
        s = 1 + S3
        a1, a2 = s * np.array([1, 0.0]), s * np.array([0.5, S3 / 2])
        polys = [(a1 * 0, 6, 1.0, 30.0)]
    elif name == 'snub_square':
        a = (1 + S3) / np.sqrt(2)
        a1, a2 = np.array([a, 0.0]), np.array([0.0, a])
        R = 1 / np.sqrt(2)
        polys = [(a1 * 0, 4, R, 45.0 + 15.0), (0.5 * (a1 + a2), 4, R, 45.0 - 15.0)]
    elif name == 'elongated_triangular':
        a1, a2 = np.array([1.0, 0.0]), np.array([0.5, 1 + S3 / 2])
        return a1, a2, np.array([[0.0, 0.0], [0.0, 1.0]])
    elif name == 'snub_hexagonal':
        a1 = np.sqrt(7.0) * np.array([1.0, 0.0])
        a2 = np.sqrt(7.0) * np.array([0.5, S3 / 2])
        polys = [(a1 * 0, 6, 1.0, _SNH_ANGLE)]
    else:
        raise ValueError(f"unknown lattice {name}")
    A = np.column_stack([a1, a2])
    Ainv = np.linalg.inv(A)
    fr = []
    for c0, n, R, ang in polys:
        for i in range(-2, 3):
            for j in range(-2, 3):
                for p in _poly(c0 + i * a1 + j * a2, n, R, ang):
                    f = Ainv @ p
                    f = f - np.floor(f + 1e-7)
                    fr.append(f % 1.0)
    fr = np.array(fr)
    # unique modulo 1 (treat 0.999999 == 0)
    uniq = []
    for f in fr:
        if not any(np.allclose((f - u + 0.5) % 1.0 - 0.5, 0, atol=1e-4) for u in uniq):
            uniq.append(f)
    basis = np.array([A @ u for u in uniq])
    order = np.lexsort((basis[:, 0].round(6), basis[:, 1].round(6)))
    return a1, a2, basis[order]


def unit_cell(name):
    """a1, a2, basis sites, and the bonds of the infinite lattice as a list
    (i, j, dx, dy): site i of cell (0,0) -- site j of cell (dx,dy)"""
    a1, a2, basis = _spec(name)
    nb = len(basis)
    bonds = []
    for i in range(nb):
        for j in range(nb):
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    if i == j and (dx, dy) <= (0, 0):
                        continue
                    d = np.linalg.norm(basis[j] + dx * a1 + dy * a2 - basis[i])
                    if abs(d - 1.0) < 1e-5:
                        if (j, i, -dx, -dy) in bonds:
                            continue
                        bonds.append((i, j, dx, dy))
    return a1, a2, basis, bonds


def build(name, L):
    """graph of L x L cells on the torus, with positions and bond images for drawing"""
    a1, a2, basis, bonds = unit_cell(name)
    nb = len(basis)
    x, y = np.divmod(np.arange(L * L), L)
    edges, shifts = [], []
    for i, j, dx, dy in bonds:
        edges.append(np.stack([(x * L + y) * nb + i, ((x + dx) % L * L + (y + dy) % L) * nb + j], 1))
        shifts.append(np.stack([(x + dx) // L, (y + dy) // L], 1))
    edges, shifts = np.concatenate(edges), np.concatenate(shifts)
    shifts[edges[:, 0] > edges[:, 1]] *= -1           # graph_from_edges orders the ends of a bond
    g = geom.graph_from_edges(nb * L * L, edges)
    if not (g['degree'] == COORDINATION[name]).all():
        raise geom.GraphError(f'{name}: L={L} is too small')
    points = (x[:, None, None] * a1 + y[:, None, None] * a2 + basis).reshape(-1, 2)
    g.update(points=points, shifts=shifts, cell=L * np.stack([a1, a2]))
    return g
