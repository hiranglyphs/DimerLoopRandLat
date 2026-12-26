"""Tests:  python test.py                        all four parts, a few minutes on 8 cores
        python test.py 1 2 --processes 4      only some of them

1. The worm algorithm against exact enumeration of all configurations of two small graphs (Table S1).
2. The random graphs: the same graph numbers must give the graphs of the paper on every computer.
3. The critical fugacity of the four lattices studied before: square, honeycomb, triangular and kagome.
4. The critical fugacity of single random graphs, obtained from two independent pairs of runs."""
import argparse, os, sys, tempfile, time
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'code'))
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
import geom, graphs, lattices, packing, scan, settings
from wormlib import Worm
FAILED = []


def check(name, ok, text=''):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}{': ' + text if text else ''}", flush=True); FAILED.extend([] if ok else [name])


def petersen():
    return geom.graph_from_edges(10, [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)])


def small_triangulation():
    e = {tuple(sorted((int(t[a]), int(t[(a + 1) % 3])))) for t in Delaunay(np.random.default_rng(3).random((10, 2))).simplices for a in range(3)}
    return geom.graph_from_edges(10, sorted(e))


def exact(a):
    name, make, w = a; g = make(); x = packing.exact_moments(g, w); W = Worm(g, packing.double_cover_state(g), 1); W.run(20000, w, 1, record=False); s = W.run(4000000, w, 1); out = []
    for q, v, e in (('n_d', s[:, 0], x['nd']), ('n_d^2', s[:, 0] ** 2, x['nd2']), ('S_2', s[:, 1], x['S2'])):
        b = v.reshape(40, -1).mean(1); out.append((f'{name}, w = {w}, {q}', e, b.mean(), b.std(ddof=1) / 40 ** 0.5))
    return out


# variance of k of the graphs with number 0, 1 and 2 used in the paper
VAR_K = {('delaunay', 256): [1.8359375, 1.8984375, 1.96875], ('voronoi', 256): [1.765625, 2.1875, 2.046875], ('voronoi', 8192): [1.71142578125, 1.85693359375, 1.74169921875]}
KNOWN = {'square': (2.0000, 0.0003), 'honeycomb': (1.5321, 0.0003), 'triangular': (3.0015, 0.0003), 'kagome': (1.9315, 0.0002)}


def test_enumeration(procs):
    print('1. Exact enumeration')
    for r in settings.parallel(exact, [('Petersen graph', petersen, 2.0), ('ten-site triangulation', small_triangulation, 2.0), ('ten-site triangulation', small_triangulation, 3.0)], procs, '   runs'):
        for n, e, m, s in r: check(n, abs(m - e) < 4.5 * s, f'exact {e:.5f}, Monte Carlo {m:.5f} +- {s:.5f}')


def test_random_graphs(procs):
    print('2. Random graphs')
    for (lattice, N), v in VAR_K.items(): check(f'{lattice}, N = {N}', np.allclose([lattices.draw(lattice, N, g)[2].var() for g in range(3)], v, rtol=0, atol=1e-10))


def test_regular_lattices(procs):
    print('3. Regular lattices, crossings of Q2 for L = 24 and 48')
    c = settings.read(os.path.join(HERE, 'inputs', 'regular_lattices.json')); c.update(seed=lattices.SEED, sizes=[24, 48], samples=12, measurements=1500, w={k: dict(v, points=5) for k, v in c['w'].items()})
    d = scan.average(pd.DataFrame(list(settings.parallel(scan.job, sorted(scan.job_list(c), key=lambda j: -j[1]), procs, '   runs')))); rng = np.random.default_rng(1)
    for lattice, (w, e) in KNOWN.items():
        D = {int(L): x.reset_index(drop=True) for L, x in d[d.lattice == lattice].groupby('L')}; r = scan.crossings(D, 'Q2', w, rng)[0]
        check(lattice, abs(r['w'] - w) < 4.5 * r['w_err'] + 0.004 * w, f"{r['w']:.4f} +- {r['w_err']:.4f}, known w_c = {w}")      # 0.4 %: shift of the crossings at these sizes


def test_single_graphs(procs):
    print('4. Critical fugacity of single random graphs')
    with tempfile.TemporaryDirectory() as tmp:
        for lattice in lattices.RANDOM:
            K, Q = 2, graphs.QSTAR[lattice]; jobs = [(lattice, 256, g, r, graphs.W_C[lattice][0], 20000, 1000, K, Q, lattices.SEED, os.path.join(tmp, f'{lattice}_{g}_{r}.npz')) for g in range(32) for r in range(4)]
            for _ in settings.parallel(graphs.job, jobs, procs, '   runs'): pass
            z = {(j[2], j[3]): np.load(j[-1]) for j in jobs}; x = np.array([[z[g, r]['ln_wc'] for r in range(4)] for g in range(32)]); e = np.array([[z[g, r]['ln_wc_err'] for r in range(4)] for g in range(32)])
            q = (x[:, :2].mean(1) - x[:, 2:].mean(1)) / (np.sqrt((e ** 2).sum(1)) / 2); check(lattice, bool(np.isfinite(q).all() and abs(q).max() < 4.5 and 0.6 < q.std() < 1.5), f'32 graphs, difference / error: rms {np.sqrt((q ** 2).mean()):.2f}, largest {abs(q).max():.2f}')


TESTS = {1: test_enumeration, 2: test_random_graphs, 3: test_regular_lattices, 4: test_single_graphs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('parts', nargs='*', type=int, choices=list(TESTS), help='parts to run (default: all)'); ap.add_argument('--processes', type=int, default=os.cpu_count()); a = ap.parse_args(); t0 = time.time()
    for i in a.parts or TESTS: TESTS[i](a.processes)
    print(f"\n{'All tests passed' if not FAILED else 'FAILED: ' + '; '.join(FAILED)} ({time.time() - t0:.0f} s)"); return 1 if FAILED else 0


if __name__ == '__main__': sys.exit(main())
