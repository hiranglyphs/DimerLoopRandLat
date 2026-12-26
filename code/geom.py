"""Periodic Poisson-Delaunay triangulations, the Delaunay lattice and the
Voronoi lattice, with the Euler/consistency checks required for every graph.

Graph dict: N, E, edges (E,2) with u<v, indptr/nbr/eid (int32 CSR),
degree.  Geometry stats (k = Delaunay degree of the generating points) are
returned separately.
"""
import numpy as np
from scipy.spatial import Delaunay


class GraphError(Exception):
    pass


def periodic_triangulation(pts, side, margin=8.0):
    """Periodic Delaunay triangulation of pts in a side x side torus.
    Returns tri (F,3) point ids, off (F,3,2) integer image offsets (each
    triangle listed once, vertices sorted by id, first vertex at offset 0)."""
    n = len(pts)
    shifts = [(sx, sy) for sx in (-1, 0, 1) for sy in (-1, 0, 1)]
    P = [pts]
    ids = [np.arange(n)]
    offs = [np.zeros((n, 2), dtype=np.int64)]
    for sx, sy in shifts:
        if (sx, sy) == (0, 0):
            continue
        q = pts + np.array([sx * side, sy * side])
        m = ((q[:, 0] > -margin) & (q[:, 0] < side + margin) &
             (q[:, 1] > -margin) & (q[:, 1] < side + margin))
        P.append(q[m])
        ids.append(np.nonzero(m)[0])
        offs.append(np.tile([sx, sy], (int(m.sum()), 1)))
    P = np.concatenate(P)
    ids = np.concatenate(ids)
    offs = np.concatenate(offs)
    d = Delaunay(P)
    s = d.simplices
    home = (s < n).any(axis=1)          # triangle touches the home box
    s = s[home]
    tid = ids[s]                        # (F',3)
    toff = offs[s]                      # (F',3,2)
    order = np.argsort(tid, axis=1)
    tid = np.take_along_axis(tid, order, axis=1)
    toff = np.take_along_axis(toff, order[:, :, None], axis=1)
    toff = toff - toff[:, :1, :]        # first vertex at offset 0
    key = np.concatenate([tid, toff[:, 1, :], toff[:, 2, :]], axis=1)
    key = np.unique(key, axis=0)
    tri = key[:, :3]
    off = np.zeros((len(key), 3, 2), dtype=np.int64)
    off[:, 1, :] = key[:, 3:5]
    off[:, 2, :] = key[:, 5:7]
    return tri, off


def _edge_keys(tri, off):
    """Undirected torus edges of every triangle as canonical rows
    (i, j, dx, dy), i<j, d = offset(j)-offset(i).  Returns (F,3,4)."""
    pairs = [(0, 1), (1, 2), (0, 2)]
    out = np.empty((len(tri), 3, 4), dtype=np.int64)
    for c, (a, b) in enumerate(pairs):
        i, j = tri[:, a], tri[:, b]
        d = off[:, b, :] - off[:, a, :]
        sw = i > j
        ii = np.where(sw, j, i)
        jj = np.where(sw, i, j)
        d = np.where(sw[:, None], -d, d)
        out[:, c, 0], out[:, c, 1] = ii, jj
        out[:, c, 2:] = d
    return out


def delaunay_geometry(pts, side, margin=8.0):
    """Triangulate and run the Euler checks.  Returns dict with tri, off,
    edge rows (E,4), degree k (n,)."""
    n = len(pts)
    tri, off = periodic_triangulation(pts, side, margin)
    if len(np.unique(tri)) != n:
        raise GraphError("not every point appears")
    if len(tri) != 2 * n:
        raise GraphError(f"F={len(tri)} != 2N={2*n}")
    ek = _edge_keys(tri, off).reshape(-1, 4)
    edges4, counts = np.unique(ek, axis=0, return_counts=True)
    if len(edges4) != 3 * n:
        raise GraphError(f"E={len(edges4)} != 3N={3*n}")
    if not (counts == 2).all():
        raise GraphError("edge not shared by exactly two triangles")
    if (edges4[:, 0] == edges4[:, 1]).any():
        raise GraphError("self-loop edge")
    k = np.bincount(edges4[:, 0], minlength=n) + np.bincount(edges4[:, 1], minlength=n)
    if k.sum() != 6 * n:
        raise GraphError("mean degree != 6")
    return dict(tri=tri, off=off, edges4=edges4, k=k, ek=ek)


def build_csr(N, edges):
    E = len(edges)
    u, v = edges[:, 0], edges[:, 1]
    src = np.concatenate([u, v])
    dst = np.concatenate([v, u])
    eidx = np.concatenate([np.arange(E), np.arange(E)])
    order = np.lexsort((dst, src))
    src = src[order]
    deg = np.bincount(src, minlength=N)
    indptr = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(deg, out=indptr[1:])
    return dict(indptr=indptr.astype(np.int32), nbr=dst[order].astype(np.int32),
                eid=eidx[order].astype(np.int32), degree=deg.astype(np.int64))


def graph_from_edges(N, edges):
    """Graph dict from a list of bonds. Self-loops and double bonds are refused."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2).copy()
    if (edges[:, 0] == edges[:, 1]).any():
        raise GraphError("self-loop")
    sw = edges[:, 0] > edges[:, 1]
    edges[sw] = edges[sw][:, ::-1]
    if np.unique(edges[:, 0] * N + edges[:, 1]).size != len(edges):
        raise GraphError("duplicate edge")
    g = build_csr(N, edges)
    g.update(N=int(N), E=int(len(edges)), edges=edges)
    return g


def delaunay_lattice(L, rng):
    """Delaunay lattice: N = L^2 sites. Returns (graph, k)."""
    n = L * L
    pts = rng.random((n, 2)) * L
    geo = delaunay_geometry(pts, float(L))
    g = graph_from_edges(n, geo['edges4'][:, :2])     # raises on duplicates
    g.update(points=pts, shifts=geo['edges4'][:, 2:], cell=np.eye(2) * L)      # for drawing
    if g['E'] != 3 * n or (g['degree'] != geo['k']).any():
        raise GraphError("graph/geometry mismatch")
    return g, geo['k']


def voronoi_lattice(n, side, rng):
    """Voronoi lattice of n random points in a box side x side: the sites are
    the 2n Delaunay triangles.  Returns (graph, k of the n points)."""
    pts = rng.random((n, 2)) * side
    geo = delaunay_geometry(pts, side)
    F = len(geo['tri'])
    flat = geo['ek'].reshape(-1, 4)
    tid = np.repeat(np.arange(F), 3)
    order = np.lexsort(flat.T[::-1])
    flat, tid = flat[order], tid[order]
    # every undirected torus edge appears exactly twice, adjacently
    if not (flat[0::2] == flat[1::2]).all():
        raise GraphError("voronoi: edge pairing failed")
    g = graph_from_edges(F, np.stack([tid[0::2], tid[1::2]], axis=1))
    if g['N'] != 2 * n or g['E'] != 3 * n:
        raise GraphError("voronoi: wrong size")
    if not (g['degree'] == 3).all():
        raise GraphError("voronoi: not cubic")
    if n <= 2000:                                     # positions of the sites, for drawing
        g.update(_voronoi_positions(geo, pts, side, flat, tid, g['edges']))
    return g, geo['k']


def _voronoi_positions(geo, pts, side, flat, tid, edges):
    """Circumcentres of the triangles, moved into the box, and the image of every bond."""
    p = pts[geo['tri']] + side * geo['off']
    b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    b2, c2 = (b ** 2).sum(1), (c ** 2).sum(1)
    x = p[:, 0] + np.stack([c[:, 1] * b2 - b[:, 1] * c2, b[:, 0] * c2 - c[:, 0] * b2], 1) / d[:, None]
    image = np.floor(x / side).astype(np.int64)
    # offset of the first point of the shared Delaunay bond in each of its two triangles
    where = np.argmax(geo['tri'][tid] == flat[:, :1], axis=1)
    first = geo['off'][tid, where]
    shift = (first[0::2] - image[tid[0::2]]) - (first[1::2] - image[tid[1::2]])
    swap = tid[0::2] > tid[1::2]
    shift[swap] *= -1
    return dict(points=x - image * side, shifts=shift, cell=np.eye(2) * side)


def reorder_rcm(g):
    """Relabel sites (and hence edges) in reverse Cuthill-McKee order so that
    neighbouring sites are close in memory.  Pure relabelling: the graph is
    isomorphic; only memory layout (and the MC random stream) changes."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    N, e = g['N'], g['edges']
    A = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N))
    perm = reverse_cuthill_mckee((A + A.T).tocsr(), symmetric_mode=True)
    inv = np.empty(N, dtype=np.int64); inv[perm] = np.arange(N)
    e2 = inv[e]; e2.sort(axis=1)
    e2 = e2[np.lexsort((e2[:, 1], e2[:, 0]))]
    return graph_from_edges(N, e2)


def geometry_stats(k):
    k = np.asarray(k, dtype=np.float64)
    d = k - 6.0
    return dict(mean_k=float(k.mean()), mean_k2=float((k * k).mean()),
                var_k=float(k.var()), m3=float((d ** 3).mean()))
