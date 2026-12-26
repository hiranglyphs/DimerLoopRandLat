"""Puts the results of run.py into a copy of the folder data, so that make_figures.py can draw the figures of the paper from them.

  python plotting/data_from_runs.py output/paper_random_lattices_scan output/paper_random_lattices_graphs --out mydata
  python plotting/make_figures.py --data mydata --out output/my_figures

Give the output folders of any of the files in inputs/paper. What is not in these folders is taken from data."""
import argparse, glob, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
RANGE = 1.5                                           # reweighting range of ln(w/w0) in units of 1/sd(n_d)
W_C = {'delaunay': (2.867, 0.003), 'voronoi': (1.5015, 0.0005)}
QSTAR = {'delaunay': 0.40, 'voronoi': 0.37}
POINTS = 33                                           # values of w at which the curve of every graph is stored


def evaluate(d, key, x):
    """reweighted curves (graph, run, x) at x = ln(w/w0)"""
    Y = np.asarray(d[key], float); n, r, m = Y.shape; u = np.linspace(-RANGE, RANGE, m); c = CubicSpline(u, Y.reshape(n * r, m), axis=1).c; X = np.asarray(x, float)[None, :] * d['sd_nd'].reshape(-1, 1)
    if abs(X).max() > RANGE + 1e-9: raise SystemExit(f'N = {int(d["N"])}: w_c is too far from w0 for the reweighting')
    i = np.clip(np.searchsorted(u, X, side='right') - 1, 0, m - 2); t = X - u[i]; row = np.arange(n * r)[:, None]; v = 0
    for p in range(4): v = v * t + c[p][i, row]
    return v.reshape(n, r, -1)


def roots(d, Q):
    """ln w at which Q2_tilde of a run equals Q"""
    n, r, m = d['Q2_tilde'].shape; u = np.linspace(-RANGE, RANGE, m); f = CubicSpline(u, np.asarray(d['Q2_tilde'], float).reshape(n * r, m), axis=1); fine = np.linspace(-RANGE, RANGE, 2001); y = f(fine) - Q; out = np.full(n * r, np.nan)
    for i, v in enumerate(y):
        k = np.nonzero(v[:-1] * v[1:] <= 0)[0]
        if len(k): k = k[np.argmin(abs(k - 1000))]; out[i] = fine[k] - v[k] * (fine[k + 1] - fine[k]) / (v[k + 1] - v[k])
    return np.log(float(d['w0'])) + out.reshape(n, r) / d['sd_nd']


def reduce(lattice, d):
    """from the full curves of every run to the numbers needed for the figures and tables"""
    w_c, dw = W_C[lattice]; w = np.array([w_c - dw, w_c, w_c + dw]); x0 = np.log(w / float(d['w0'])); h = 0.9 * RANGE / d['sd_nd'].max(); x = np.linspace(-h, h, POINTS); Q = QSTAR[lattice] + np.array([-0.03, 0, 0.03])
    o = dict(N=d['N'], L=d['L'], w0=d['w0'], K=d['K'], measurements=d['measurements'], var_k=d['var_k'], ln_w=np.log(float(d['w0'])) + x, Q2_tilde=evaluate(d, 'Q2_tilde', x).mean(1).astype('f4'),
             w_at_wc=w, Qstar=Q, ln_wc=np.stack([d['ln_wc'] if abs(q - d['Qstar']) < 1e-9 else roots(d, q) for q in Q], 2).astype('f4') if np.ndim(d['Qstar']) == 0 else d['ln_wc'].astype('f4'),
             ln_wc_err=d['ln_wc_err'] if d['ln_wc_err'].ndim == 2 else d['ln_wc_err'][:, :, 1], tau_nd=d['tau_nd'])
    for k in ('S2_per_N', 'l_max', 'chi', 'C'): o[k + '_at_wc'] = evaluate(d, k, x0).mean(1).astype('f4')
    for k in ('l_max', 'chi'): o[k + '_at_w0'] = evaluate(d, k, [0.0])[:, :, 0].astype('f4')
    return {k: v.astype('f4') if k in ('ln_wc_err', 'tau_nd') else v for k, v in o.items()}


def scans(folder, c, out):
    """averages of a scan, with the label of the block of the input file that every point belongs to"""
    import scan
    label = {}
    for r in c.get('runs', [{}]):
        s = {**c, **r}; s.pop('runs', None)
        for j in scan.job_list(s): label.setdefault((j[0], j[1], *j[3:7]), r.get('scan', 'wide'))
    d = pd.read_csv(os.path.join(folder, 'runs.csv'), float_precision='round_trip'); keys = ['lattice', 'L', 'w', 'measurements', 'equilibration_worms', 'worms_between_measurements']
    d['scan'] = [label.get(k) for k in d[keys].itertuples(index=False, name=None)]; d = d.dropna(subset=['scan'])
    g = d.groupby(['lattice', 'scan', 'L', 'N', 'w', 'measurements']); a = pd.DataFrame(dict(Q2=g.Q2.mean(), Q2_err=g.Q2.std(ddof=1) / g.size() ** 0.5, runs=g.size(), n_d=g.dimer_fraction.mean(), S2=g.S2_per_N.mean())).reset_index()
    a['n_d'] *= a.N / 2; a['S2'] *= a.N; a = a.rename(columns=dict(measurements='measurements_per_run'))
    for lattice, q in a.groupby('lattice'): q[['scan', 'L', 'N', 'w', 'Q2', 'Q2_err', 'runs', 'measurements_per_run', 'n_d', 'S2']].to_csv(f'{out}/scans/{lattice}.csv', index=False); print(f'  scans/{lattice}.csv: {len(q)} points')


def graphs(folder, out):
    files = sorted(glob.glob(os.path.join(folder, '*_N??????.npz')))
    for lattice in {os.path.basename(f).split('_')[0] for f in files}:                   # sizes of another calculation are not mixed with the new ones
        for f in glob.glob(f'{out}/graphs/{lattice}_N*.npz'): os.remove(f)
    for f in files:
        d = dict(np.load(f)); d['tau_nd'] = d['tau_nd'] / d['K']; name = os.path.basename(f); np.savez_compressed(f'{out}/graphs/{name}', **reduce(name.split('_')[0], d)); print(f'  graphs/{name}: {len(d["var_k"])} graphs')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('folders', nargs='+'); ap.add_argument('--out', required=True, help='new folder'); a = ap.parse_args()
    if os.path.exists(a.out): sys.exit(f'{a.out} exists already, choose a new name')
    shutil.copytree(os.path.join(HERE, '..', 'data'), a.out)
    for folder in a.folders:
        c = json.load(open(os.path.join(folder, 'input.json'))); print(folder)
        if c['mode'] == 'scan': scans(folder, c, a.out)
        elif c['mode'] == 'graphs': graphs(folder, a.out)
        elif c['mode'] == 'lattice_fluctuations': shutil.copy(os.path.join(folder, 'lattice_fluctuations.csv'), a.out); print('  lattice_fluctuations.csv')
        else: print('  nothing to take from this mode')
