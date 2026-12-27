"""The model at w = 0, where only loops remain (Supplementary Sec. S5).

  python code/pure_loops.py                                    truncated trihexagonal lattice, L = 12, 24, 48, 64
  python code/pure_loops.py honeycomb --sizes 24 48 96         also: truncated_square

On a bipartite lattice with three bonds per site, the bonds that are not visited by a loop form a dimer covering, and every dimer
covering has the same weight at w = 0. The coverings are sampled with a worm algorithm for dimers: a dimer is removed, one of its
two sites is moved by exchanging dimers with random neighbours, and the worm ends when it returns to the other site."""
import argparse, ctypes, hashlib, os, platform, shutil, subprocess
from multiprocessing import Pool
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_bipartite_matching
import regular_lattices
HERE = os.path.dirname(os.path.abspath(__file__)); LATTICES = ('truncated_trihexagonal', 'truncated_square', 'honeycomb')


def library():
    src = os.path.join(HERE, 'pure_loops.c'); d = os.environ.get('WORM_BUILD_DIR', os.path.join(HERE, 'build')); os.makedirs(d, exist_ok=True)
    so = os.path.join(d, 'libpure_' + hashlib.md5(open(src, 'rb').read() + platform.node().encode()).hexdigest()[:12] + '.so')
    if not os.path.exists(so):
        cc = os.environ.get('CC') or shutil.which('gcc') or shutil.which('cc') or shutil.which('clang')
        if not cc: raise RuntimeError('no C compiler found: install gcc or clang')
        tmp = f'{so}.{os.getpid()}'; subprocess.run([cc, '-O3', '-shared', '-fPIC', '-o', tmp, src], check=True); os.replace(tmp, so)
    f = ctypes.CDLL(so).pure_loops; p = ctypes.c_void_p; f.argtypes = [ctypes.c_int, p, p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, p]; return f


def sample(nn, seed, equilibration, measurements, moves_per_site=2):
    """nn: (N, 3) neighbours of every site. Returns 1 - S4/S2^2, S2/N and the longest loop of every measurement"""
    N = len(nn); nn = np.ascontiguousarray(nn, dtype=np.int32); A = csr_matrix((np.ones(3 * N), (np.repeat(np.arange(N), 3), nn.ravel())), (N, N))
    order, parent = breadth_first_order(A, 0); color = np.zeros(N, int)
    for i in order[1:]: color[i] = 1 - color[parent[i]]
    if len(order) < N or (color[nn] == color[:, None]).any(): raise ValueError('the lattice has to be connected and bipartite')
    a, b = np.flatnonzero(color == 0), np.flatnonzero(color == 1); m = np.empty(N, np.int32); q = b[maximum_bipartite_matching(A[a][:, b].tocsr(), perm_type='column')]; m[a] = q; m[q] = a
    out = np.empty((measurements, 3))
    if library()(N, nn.ctypes.data, m.ctypes.data, seed, equilibration, measurements, moves_per_site, out.ctypes.data): raise MemoryError
    return out


def job(a):
    lattice, L, run, equilibration, measurements = a; g = regular_lattices.build(lattice, L); g = g[0] if isinstance(g, tuple) else g
    return a[:2], g['N'], sample(np.reshape(g['nbr'], (-1, 3)), 1000 * L + run, equilibration, measurements).mean(0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('lattice', nargs='?', default=LATTICES[0], choices=LATTICES)
    ap.add_argument('--sizes', type=int, nargs='+', default=[12, 24, 48, 64]); ap.add_argument('--runs', type=int, default=8); ap.add_argument('--equilibration', type=int, default=500)
    ap.add_argument('--measurements', type=int, default=20000); ap.add_argument('--processes', type=int, default=os.cpu_count()); a = ap.parse_args(); R = {}; library()
    if a.runs < 2 or a.equilibration < 1: ap.error('at least two runs and one equilibration step are needed')
    with Pool(a.processes) as p:
        for (_, L), N, o in p.imap_unordered(job, [(a.lattice, L, r, a.equilibration, a.measurements) for L in sorted(a.sizes)[::-1] for r in range(a.runs)]): R.setdefault((L, N), []).append(o)
    print(f'{a.lattice}, w = 0, mean and standard error over {a.runs} runs\n{"L":>5}{"N":>8}{"Q2":>18}{"S2/N":>20}{"longest loop":>20}')
    for (L, N), o in sorted(R.items()): m, e = np.mean(o, 0), np.std(o, 0, ddof=1) / len(o) ** 0.5; print(f'{L:5d}{N:8d}   {m[0]:.4f} +- {e[0]:.4f}   {m[1]:9.2f} +- {e[1]:.2f}   {m[2]:9.1f} +- {e[2]:.1f}')
