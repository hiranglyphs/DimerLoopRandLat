"""Makes every figure and every number of the tables of the paper from the folder data, and compares the numbers with the
paper. No simulation is run. Takes about one minute.

  python plotting/make_figures.py                   figures, tables and report.txt in output/paper_figures
  python plotting/make_figures.py --out FOLDER      another output folder
  python plotting/make_figures.py --no-figures      only the tables and the comparison
  python plotting/make_figures.py --no-tex          figures without LaTeX
  python plotting/make_figures.py --data FOLDER     other data in the same format (see data_from_runs.py)"""
import argparse, json, os, re, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(HERE, 'plotting'), os.path.join(HERE, 'code')]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--no-figures', action='store_true'); ap.add_argument('--no-tex', action='store_true'); ap.add_argument('--data', default=os.path.join(HERE, 'data')); ap.add_argument('--out', default=os.path.join(HERE, 'output', 'paper_figures')); a = ap.parse_args()
if a.no_tex: os.environ['NO_TEX'] = '1'
import numpy as np, pandas as pd
import archimedean, configurations_fig2, drawings, many_graphs, random_lattice_scans, style
PAPER = json.load(open(os.path.join(HERE, 'data', 'paper_values.json'))); TAB = os.path.join(a.out, 'tables'); os.makedirs(TAB, exist_ok=True)
LINES, COUNT = [], [0, 0]; T0 = time.time(); LATS = ('delaunay', 'voronoi')


def say(s=''): print(s, flush=True); LINES.append(s)


def number(s):
    """'2.8986(61)' -> value, error, unit of the last digit"""
    v, e = re.fullmatch(r'(-?[\d.]+)(?:\((\d+)\))?', s).groups(); u = 10.0 ** -len(v.partition('.')[2]); return float(v), int(e) * u if e else None, u


def check(what, paper, value, error=None, inside=False, resampled=0):
    """value must agree with the paper to its last digit (inside=True: within the error given in the paper). Errors come from
    random resampling and may differ from the paper by 20 % or one unit of the last digit. resampled: relative tolerance of a value
    that is calculated from such errors."""
    v, e, u = number(paper); lo, hi = np.min(value), np.max(value)
    ok = (max(hi - v, v - lo) <= 1.05 * e + 0.5 * u) if inside else abs(value - v) <= 0.6 * u + resampled * abs(v)
    if error is not None and e: ok = ok and abs(error - e) <= max(1.5 * u, 0.2 * e)
    COUNT[0] += 1; COUNT[1] += not ok; f = lambda x: f'{x:.{max(0, round(-np.log10(u))) + 1}f}'
    say(f"  {'ok  ' if ok else 'DIFF'}  {what:46s} paper {paper:14s} here {f(lo) if lo == hi else f(lo) + ' to ' + f(hi)}{'' if error is None else ' +- ' + f(error)}")


def check_range(what, paper, values):
    """values at (w_c - error, w_c, w_c + error): the middle one is the value in the paper and the larger deviation its error"""
    lo, mid, hi = values; check(what, paper, mid); v, e, u = number(paper); d = max(abs(lo - mid), abs(hi - mid)); COUNT[0] += 1; ok = abs(d - e) <= 0.6 * u; COUNT[1] += not ok
    say(f"  {'ok  ' if ok else 'DIFF'}  {'   error of ' + what:46s} paper {e:<14.3g} here {d:.2g}")


def equal(what, paper, value):
    COUNT[0] += 1; ok = str(paper) == str(value); COUNT[1] += not ok; say(f"  {'ok  ' if ok else 'DIFF'}  {what:46s} paper {paper}  here {value}")


# ------------------------------------------------------------------ scans of Q2(w)
say('Scans of Q2(w): crossings and data collapse (Figs. 3 and 4, w_c in Table I)')
F = {k: random_lattice_scans.analyse(k, a.data) for k in LATS}
for k in LATS:
    r = F[k]; say(f"  {k}: crossings " + ', '.join(f'({x},{y}) {w:.4f}' for x, y, w in r['crossings']))
    check(f'{k}: mean of the three largest crossings', PAPER['text']['mean_crossing'][k], r['mean_crossing']); check(f'{k}: w_c from the collapse', PAPER['text']['collapse_w_c'][k], r['wc'])
    check(f'{k}: nu from the collapse', PAPER['text']['collapse_nu'][k], r['nu'], inside=True); check(f'{k}: w_c of Table I contains the crossings L >= 96', PAPER['table1'][k]['w_c'], [w for x, _, w in r['crossings'] if x >= 96], inside=True)
say('Table S2: numbers of points, graphs and measurements'); bad = 0; ROWS = PAPER['tableS2']; n = 0
for i, (Ls, rng, pts, R, meas) in enumerate(ROWS):
    for L in map(int, Ls.split()):
        for j, k in enumerate(LATS):
            if L not in F[k]['close'] and L not in F[k]['wide']: continue
            q = R.split()[j if ' ' in R else 0]
            if q == '--': d = F[k]['wide'][L]; c = F[k]['close'][L]; bad += (d.w < c.w.min()).any(); n += 1; continue
            if i >= len(ROWS) - 6: d = F[k]['close'].get(L)
            elif L not in F[k]['wide']: d = None
            else:
                d = F[k]['wide'][L]; c = F[k]['close'].get(L)
                if L >= 192: d = d[d.w < c.w.min()] if rng.startswith('0.98') else d[d.w > c.w.max()]
            if d is None: continue
            n += 1; good = len(d) == int(pts) and set(d.runs) == {int(q)} and set(d.measurements_per_run) == {int(meas)}; bad += not good
            if not good: say(f'  DIFF  {k} L={L} {rng}: {len(d)} points, runs {set(d.runs)}, measurements {set(d.measurements_per_run)}')
equal('rows that differ from Table S2', 0, int(bad))

# ------------------------------------------------------------------ second set
say(); say('1024 graphs per size'); S = many_graphs.analyse(a.data)
for k in S:
    D, T, P, X, fit = (S[k][q] for q in ('data', 'spread', 'pairs', 'exponents', 'fits')); W = PAPER['table1'][k]; say(f'{k}, Table I')
    if X is None: say('  skipped, needs at least three sizes with N >= 1024')
    else:
        p = P[P.N1 >= 1024].inv_nu
        if len(p): lo, hi = W['inv_nu_range'].split('--'); check('1/nu, smallest', lo, p.min()); check('1/nu, largest', hi, p.max())
        check_range('theta_c from l_max', W['theta_c'], X['l_max']['fit'][:, 0]); check_range('theta_c from S2/N', PAPER['text']['theta_c_from_S2'][k], 1 + X['S2_per_N']['fit'][:, 0] / 2)
        check_range('2-eta', W['two_minus_eta'], X['chi']['fit'][:, 0]); check_range('C_1', W['b_C'], X['C']['fit'][:, 0])
    say(f'{k}, Table S4')
    for N, d in D.items():
        w = PAPER['tableS4'][k][str(N)]; equal(f'N={N}: K, measurements / 1000', (int(w['K']), int(w['measurements_in_thousands'])), (int(d['K']), int(d['measurements']) // 1000)); check(f'N={N}: w0', w['w0'], float(d['w0']))
        check(f'N={N}: autocorrelation time', w['tau'], float(d['tau_nd'].mean()))
    say(f'{k}, Table S5')
    for r in P.itertuples(): w = PAPER['tableS5'][k][f'{r.N1} {r.N2}']; check(f'N={r.N1}, {r.N2}: crossing', w['w'], r.w, r.w_err); check(f'N={r.N1}, {r.N2}: 1/nu', w['inv_nu'], r.inv_nu, r.inv_nu_err)
    say(f'{k}, Table S6')
    for r in T.itertuples(): w = PAPER['tableS6'][k][str(r.N)]; check(f'N={r.N}: L sigma_dis', w['L_sigma'], r.L * r.sigma, r.L * r.sigma_err); check(f'N={r.N}: slope b', w['b'], r.b, r.b_err); check(f'N={r.N}: correlation r', w['r'], r.r); check(f'N={r.N}: spread / width (%)', w['ratio'], r.ratio_percent)
    if fit:
        if k == 'voronoi': check('constant slope b', PAPER['text']['b_constant_voronoi'], fit['b_const']['c'], fit['b_const']['c_err'])
        else: check('slope b for large L', PAPER['text']['b_infinity_delaunay'], fit['b_line']['b_inf'])
        say(f"  fits for N >= 1024: L sigma constant chi2 {fit['const']['chi2']:.1f} / {fit['const']['dof']}, sigma ~ L^-y y = {fit['power']['a']:.3f}({1000 * fit['power']['a_err']:.0f}), sigma ~ L^-3/2 chi2 {fit['power32']['chi2']:.0f}; Var k explains {100 * fit['explained_fraction'].min():.0f} to {100 * fit['explained_fraction'].max():.0f} % of the variance")
    if fit and len(D) == len(PAPER['tableS4'][k]):
        W = PAPER['supplement_text'][k]; say(f'{k}, numbers in the text of Sections S3 and S4')
        for o in ('l_max', 'chi', 'C'): check(f'chi2 of the fit of {o}', W['chi2_' + o], X[o]['fit'][1, 2])
        check('chi2 for L sigma constant', W['chi2_constant'], fit['const']['chi2'], resampled=0.05); check('y, sizes N >= 1024', W['y'], fit['power']['a'], fit['power']['a_err'], resampled=0.001); say(f"        chi2 for y = 3/2: {fit['power32']['chi2']:.0f}, paper: about {W['chi2_three_halves']}")
        e = 100 * fit['explained_fraction']; check('Var k explains (%), smallest', W['explained'][0], e.min()); check('Var k explains (%), largest', W['explained'][1], e.max())
        for j, o in enumerate(('l_max', 'chi')): v = [100 * many_graphs.scatter_of_observables(d)[j] for d in D.values()]; say(f'        spread of {o} between graphs at w0: {min(v):.1f} to {max(v):.1f} % of the mean')
        for q in (-0.03, 0.03): z = many_graphs.spread_fits(many_graphs.spread(k, D, S[k]['curves'], np.random.default_rng(1), q, 200)); COUNT[0] += 1; ok = abs(z['power']['a'] - fit['power']['a']) < 0.01; COUNT[1] += not ok; say(f"  {'ok  ' if ok else 'DIFF'}  Qstar {q:+.2f}: y = {z['power']['a']:.3f}, change below 0.01")
    P.to_csv(f'{TAB}/tableS5_{k}.csv', index=False); T.to_csv(f'{TAB}/tableS6_{k}.csv', index=False)
    if X: pd.DataFrame([dict(quantity=o, at=t, exponent=v[0], fit_error=v[1], chi2=v[2], degrees_of_freedom=v[3]) for o, q in X.items() for t, v in zip(('w_c - error', 'w_c', 'w_c + error'), q['fit'])]).to_csv(f'{TAB}/exponents_{k}.csv', index=False)

# ------------------------------------------------------------------ Archimedean lattices, exact enumeration
say(); say('Archimedean lattices (Tables II and S8)'); rng = np.random.default_rng(1); rows = []
for name, title, _, wc, _, _ in archimedean.ROWS[:-1]:
    c, ex = archimedean.analyse(name, wc, rng, a.data); rows += [(name, *q) for q in c]
    for w, (x, y, v, e) in zip(PAPER['tableS8'][name], c[-3:]): check(f'{title}: crossing ({x},{y})', w, v, e)
    if ex is None: check(f'{title}: w_c', PAPER['table2'][name].split('(')[0], np.mean([q[2] for q in c[-3:]]))
    else:
        v = list(ex['pair_fits'].values()); u = list(ex['curve_fits'].values()); say(f'  extrapolated crossings of L and 2L: {min(v):.3f} to {max(v):.3f}, common fits of all curves: {min(u):.3f} to {max(u):.3f}'); check(f'{title}: w_c', PAPER['table2'][name], v + u, inside=True)
pd.DataFrame(rows, columns=['lattice', 'L1', 'L2', 'w_crossing', 'error']).to_csv(f'{TAB}/tableS8.csv', index=False)
D = archimedean.load('truncated_trihexagonal', a.data); Ls = sorted(D); z = []
for x, y in zip(Ls, Ls[1:]):
    p, q = ({round(w, 4): (v, e) for w, v, e in D[L]} for L in (x, y)); z += [(q[w][0] - p[w][0]) / np.hypot(p[w][1], q[w][1]) for w in p if w in q]
say(f'  Truncated trihexagonal: Q2 grows with L at every w (no crossing); smallest increase {min(z):.0f} times its error'); equal('increase above ten errors everywhere', True, bool(min(z) > 10))
say('Exact enumeration (Table S1)'); E = pd.read_csv(os.path.join(a.data, 'exact_enumeration.csv'))
for w, r in zip(PAPER['tableS1'], E.itertuples()): check(f'{r.graph}, w={r.w:g}, {r.observable}: exact', w[3], r.exact); check(f'{r.graph}, w={r.w:g}, {r.observable}: Monte Carlo', w[4], r.monte_carlo, r.error)

# ------------------------------------------------------------------ figures, with the file names used in the paper
if not a.no_figures:
    say(); say('Figures' + ('' if style.tex_works() else ' (LaTeX not used: the fonts differ from the paper)')); f = lambda name: os.path.join(a.out, name + '.pdf')
    drawings.model(a.data, f('model_honeycomb')); configurations_fig2.figures(a.data, a.out)                                        # Figs. 1, 2
    for k in LATS: random_lattice_scans.figure_crossing(F[k], f(k + '_Q2_crossing'))                                               # Fig. 3
    random_lattice_scans.figure_collapse([F['voronoi'], F['delaunay']], f('merged_Q2_collapse')); many_graphs.figure_lattice(a.data, f('disorder_lattice'))      # Fig. 4, Fig. 5 left
    if len(S) == 2 and all(S[k]['fits'] for k in S):
        many_graphs.figure_spread(S, f('disorder_spread')); many_graphs.figures_supplement(S, a.out)                               # Fig. 5 right, Figs. S2, S3
        for k in LATS: many_graphs.figure_correlation(S, k, f('corr_' + k))                                                        # Fig. 6
    else: say('  Figs. 5 (right), 6, S2 and S3 need at least three sizes with N >= 1024 on both lattices')
    drawings.worm(a.data, f('app_worm')); archimedean.figure(archimedean.ROWS[:4], f('app_arch_1'), a.data); archimedean.figure(archimedean.ROWS[4:], f('app_arch_2'), a.data)      # Figs. S1, S4, S5
    say(f'  {len([x for x in os.listdir(a.out) if x.endswith(".pdf")])} files in {os.path.relpath(a.out)}')
say(); say(f'{COUNT[0] - COUNT[1]} of {COUNT[0]} comparisons agree with the paper ({time.time() - T0:.0f} s)'); open(os.path.join(a.out, 'report.txt'), 'w').write('\n'.join(LINES) + '\n'); sys.exit(1 if COUNT[1] else 0)
