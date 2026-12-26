"""Random and regular lattices by name, their sizes, their random streams and a start configuration.

Random lattices: 'delaunay' (N = L^2 sites) and 'voronoi' (N = 2 L^2 sites), built from random points in a periodic
square of side L with density 1. Regular lattices: the names in regular_lattices.py, with L x L cells.

Every random stream is SeedSequence(entropy=seed, spawn_key=(purpose, lattice, size, graph, replica)). The points of a
graph, its start configuration and every Monte Carlo run have their own stream, so graph number g of a given size is the
same in every calculation with the same seed."""
import numpy as np
import geom, packing, regular_lattices, settings

RANDOM = ('delaunay', 'voronoi')
NAMES = RANDOM + tuple(regular_lattices.NAMES)
SEED = 20261224
PURPOSE = dict(points=1, monte_carlo=2, start=3, blocks=4, variance=5, scan=6)
LATTICE_ID = {'none': 0, 'delaunay': 1, 'voronoi': 2, 'voronoi_2L2': 3, **{n: 10 + i for i, n in enumerate(regular_lattices.NAMES)}}


def sequence(seed, purpose, lattice, *numbers):
    return np.random.SeedSequence(entropy=seed, spawn_key=(PURPOSE[purpose], LATTICE_ID[lattice], *map(int, numbers)))


def stream(seed, purpose, lattice, *numbers):
    return np.random.default_rng(sequence(seed, purpose, lattice, *numbers))


def integer_seed(seed, purpose, lattice, *numbers):
    return int(sequence(seed, purpose, lattice, *numbers).generate_state(1, dtype=np.uint64)[0])


def sites(lattice, L):
    """number of sites of the lattice of linear size L"""
    if lattice == 'delaunay': return L * L
    if lattice == 'voronoi': return 2 * L * L
    return len(regular_lattices.unit_cell(lattice)[2]) * L * L


def linear_size(lattice, N):
    return float(np.sqrt(N / (2 if lattice == 'voronoi' else 1)))


def size_label(lattice, N):
    """(name of the random stream, size label) of a random lattice with N sites"""
    r = int(round(N ** 0.5))
    if lattice == 'delaunay':
        if r * r != N: raise settings.InputError(f'the Delaunay lattice needs N = L^2 sites, not {N}')
        return 'delaunay', r
    if r * r == N and N % 2 == 0: return 'voronoi', r
    r = int(round((N / 2) ** 0.5))
    if 2 * r * r != N: raise settings.InputError(f'the Voronoi lattice needs N = L^2 (L even) or N = 2 L^2 sites, not {N}')
    return 'voronoi_2L2', r


def random_graph(lattice, N, g, seed=SEED, attempt=0):
    """graph number g and the coordination numbers k of the underlying Delaunay triangulation"""
    name, r = size_label(lattice, N); rng = stream(seed, 'points', name, r, g, attempt)
    return geom.delaunay_lattice(r, rng) if lattice == 'delaunay' else geom.voronoi_lattice(N // 2, float(np.sqrt(N / 2)), rng)


def start_configuration(G, rng):
    """random dimer covering, or dimers and loops if the lattice has no dimer covering; None if neither exists"""
    state = packing.matching_state(G, rng)[0] if G['N'] % 2 == 0 else None
    return packing.double_cover_state(G, rng) if state is None else state


def draw(lattice, N, g, replica=0, seed=SEED, reorder=True):
    """(graph, start configuration, k) of graph number g; k is None for a regular lattice"""
    if lattice not in RANDOM:
        L = int(round((N / sites(lattice, 1)) ** 0.5)); G = regular_lattices.build(lattice, L)
        if reorder: G = geom.reorder_rcm(G)
        state = start_configuration(G, stream(seed, 'start', lattice, L, g, replica))
        if state is None: raise geom.GraphError(f'{lattice} with L={L} has no fully packed configuration')
        return G, state, None
    name, r = size_label(lattice, N)
    for attempt in range(1000):                       # a graph with a double bond or without a configuration is drawn again
        try: G, k = random_graph(lattice, N, g, seed, attempt)
        except geom.GraphError: continue
        if reorder: G = geom.reorder_rcm(G)
        state = start_configuration(G, stream(seed, 'start', name, r, g, replica))
        if state is not None: return G, state, k
    raise RuntimeError(f'{lattice} with N={N}: too many rejected graphs, the lattice is too small')
