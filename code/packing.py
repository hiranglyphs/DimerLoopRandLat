"""Initial states and exact enumeration of fully packed dimer-loop configs."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def _edge_id(g, u, v):
    for k in range(g['indptr'][u], g['indptr'][u + 1]):
        if g['nbr'][k] == v:
            return g['eid'][k]
    raise RuntimeError("non-adjacent pair")


def double_cover_state(g, rng=None):
    """Valid fully packed state from a perfect matching of the bipartite
    double cover (a fixed-point-free permutation sigma, sigma(u)~u; 2-cycles
    are dimers, longer cycles loops).  A random relabelling of the rows makes
    different calls give different starts.  Returns None if none exists."""
    N = g['N']
    A = csr_matrix((np.ones(g['nbr'].size, dtype=np.int8), g['nbr'], g['indptr']),
                   shape=(N, N))
    if rng is not None:
        p = rng.permutation(N)           # relabel rows u -> p[u]
        inv = np.argsort(p)
        A = A[inv][:, :]                 # row p[u] of new == row u of old
        sig = maximum_bipartite_matching(A, perm_type='column')
        if (sig < 0).any():
            return None
        sigma = sig[p]                   # sigma[u] = sig[p[u]]
    else:
        sigma = maximum_bipartite_matching(A, perm_type='column')
        if (sigma < 0).any():
            return None
    es = np.zeros(g['E'], dtype=np.int8)
    for u in range(N):
        v = int(sigma[u])
        e = _edge_id(g, u, v)
        es[e] = 2 if sigma[v] == u else 1
    return es


def enumerate_configs(g):
    """Yield every edge-state vector (values 0/1/2, vertex sums exactly 2)."""
    N, E = g['N'], g['E']
    edges = g['edges']
    # order edges by min endpoint so vertices complete early
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    inc = [[] for _ in range(N)]
    for pos, e in enumerate(order):
        inc[edges[e, 0]].append(pos)
        inc[edges[e, 1]].append(pos)
    last = np.array([max(p) for p in inc])      # position at which v completes
    es = np.zeros(E, dtype=np.int8)
    vsum = np.zeros(N, dtype=np.int64)
    ends = [(edges[e, 0], edges[e, 1]) for e in order]
    out = []

    def rec(pos):
        if pos == E:
            res = np.zeros(E, dtype=np.int8)
            res[order] = es
            out.append(res)
            return
        a, b = ends[pos]
        for s in (0, 1, 2):
            if vsum[a] + s > 2 or vsum[b] + s > 2:
                continue
            vsum[a] += s; vsum[b] += s; es[pos] = s
            ok = True
            for v in (a, b):
                if last[v] == pos and vsum[v] != 2:
                    ok = False
            if ok:
                rec(pos + 1)
            vsum[a] -= s; vsum[b] -= s
        es[pos] = 0

    rec(0)
    return out


def loop_lengths(g, es):
    """Object sizes of a configuration; a dimer is a loop of length 2."""
    N = g['N']
    indptr, nbr, eid = g['indptr'], g['nbr'], g['eid']
    seen = np.zeros(N, dtype=bool)
    sizes = []
    for v0 in range(N):
        if seen[v0]:
            continue
        dk = -1
        for k in range(indptr[v0], indptr[v0 + 1]):
            if es[eid[k]] == 2:
                dk = k
        if dk >= 0:
            seen[v0] = seen[nbr[dk]] = True
            sizes.append(2)
            continue
        prev, cur, ln = -1, v0, 0
        while True:
            seen[cur] = True
            nk = -1
            for k in range(indptr[cur], indptr[cur + 1]):
                if es[eid[k]] == 1 and (prev < 0 or nbr[k] != prev):
                    nk = k
                    break
            prev, cur, ln = cur, nbr[nk], ln + 1
            if cur == v0:
                break
        sizes.append(ln)
    return sizes


def exact_moments(g, w):
    """Exact <n_d>, <n_d^2>, <S2>, Z at fugacity w (S2 = sum l^2)."""
    cfgs = enumerate_configs(g)
    nd = np.array([(c == 2).sum() for c in cfgs], dtype=float)
    S2 = np.array([sum(l * l for l in loop_lengths(g, c)) for c in cfgs], dtype=float)
    wt = w ** nd
    Z = wt.sum()
    return dict(nconf=len(cfgs), Z=Z, nd=(wt * nd).sum() / Z,
                nd2=(wt * nd * nd).sum() / Z, S2=(wt * S2).sum() / Z)


def matching_state(g, rng):
    """All-dimer start from a random maximum matching (C blossom).  Returns
    (es or None, matching_size); None if the matching is not perfect."""
    from wormlib import max_matching
    size, match = max_matching(g, rng.permutation(g['N']))
    if 2 * size != g['N']:
        return None, size
    es = np.zeros(g['E'], dtype=np.int8)
    for u in range(g['N']):
        v = int(match[u])
        if u < v:
            es[_edge_id(g, u, v)] = 2
    return es, size
