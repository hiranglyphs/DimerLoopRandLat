"""Dimer-loop model on random and regular lattices: runs the cases of an input file and writes tables and figures.

  python run.py inputs/quick_scan.json               run the simulations and make the figures
  python run.py inputs/quick_scan.json --estimate    number of runs and rough computing time, nothing is run
  python run.py inputs/quick_scan.json --plot        only analysis and figures, from the runs that are finished

An interrupted calculation continues where it stopped when the same command is given again. README.md explains the input files."""
import argparse, json, os, sys, time
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('input', help='input file (JSON)')
    ap.add_argument('--processes', type=int, help='number of parallel processes (default: the setting in the input file, or all cores)')
    ap.add_argument('--output', help='output folder (default: the setting in the input file)'); ap.add_argument('--estimate', action='store_true'); ap.add_argument('--plot', action='store_true'); a = ap.parse_args()
    import settings, lattices, scan, graphs, fluctuations, configurations
    modes = dict(scan=scan, graphs=graphs, lattice_fluctuations=fluctuations, configurations=configurations)
    try:
        c = settings.read(a.input); mode = settings.need(c, 'mode'); settings.check_names([mode], modes, 'mode'); c.setdefault('seed', lattices.SEED)
        processes = a.processes or c.get('processes') or os.cpu_count()
        if a.estimate:
            if not hasattr(modes[mode], 'estimate'): print('no estimate for this mode'); return 0
            n, h = modes[mode].estimate(c, processes); print(f'{n} runs, roughly {h:.2g} core hours, {h / processes:.2g} hours with {processes} processes'); return 0
        folder = a.output or settings.need(c, 'output_directory'); os.makedirs(folder, exist_ok=True); t = time.time()
        with open(os.path.join(folder, 'input.json'), 'w') as f: json.dump(c, f, indent=1)
        modes[mode].run(c, folder, processes, simulate=not a.plot); print(f'\nFinished in {time.time() - t:.0f} s. Tables and figures are in {folder}')
    except settings.InputError as e: print(f'Error: {e}', file=sys.stderr); return 1
    return 0


if __name__ == '__main__': sys.exit(main())
