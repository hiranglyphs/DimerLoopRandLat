"""Reading of the input files, output folder and a loop over parallel jobs with progress and remaining time."""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np


class InputError(Exception):
    pass


def read(path):
    try: c = json.load(open(path))
    except json.JSONDecodeError as e: raise InputError(f'{path} is not a valid JSON file: {e}')
    return {k: v for k, v in c.items() if not k.startswith('comment')}


def pick(value, *keys):
    """A setting is a single value, or a dict with one value per lattice and/or per size. {"min", "max", "points"} is a value."""
    for k in keys:
        if isinstance(value, dict) and 'min' not in value and str(k) in value: value = value[str(k)]
    if isinstance(value, dict) and 'min' not in value: raise InputError(f'no value for {" / ".join(map(str, keys))} in {value}')
    return value


def need(c, key):
    if key not in c: raise InputError(f'the setting "{key}" is missing')
    return c[key]


def check_names(names, allowed, what):
    names = [names] if isinstance(names, str) else names; bad = [n for n in names if n not in allowed]
    if bad: raise InputError(f'unknown {what} {", ".join(map(str, bad))}; possible: {", ".join(allowed)}')
    return list(names)


def w_list(value):
    if isinstance(value, dict): return [float(x) for x in np.linspace(value['min'], value['max'], int(value['points']))]
    return [float(x) for x in np.atleast_1d(value)]


def parallel(function, jobs, processes, title):
    """yields the results in the order in which they are finished"""
    if not jobs: return
    t = last = time.time(); live = sys.stdout.isatty()
    with Pool(min(processes, len(jobs))) as p:
        for i, r in enumerate(p.imap_unordered(function, jobs, chunksize=1), 1):
            yield r
            now = time.time()
            if live or now - last > 30 or i == len(jobs):
                last = now; s = now - t
                print(f'\r{title}: {i}/{len(jobs)} jobs, {s:.0f} s, about {s * (len(jobs) - i) / i:.0f} s left    ', end='' if live else '\n', flush=True)
    if live: print()


class Report:
    """prints the results and writes them to summary.txt"""
    def __init__(self, folder): self.path = os.path.join(folder, 'summary.txt'); open(self.path, 'w').close()
    def __call__(self, text=''):
        print(text, flush=True)
        with open(self.path, 'a') as f: f.write(text + '\n')
