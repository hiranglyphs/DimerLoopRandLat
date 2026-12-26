"""ctypes wrapper around worm.c (compiled on first import)."""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, 'worm.c')


def _lib_path():
    """one library per computer and per version of worm.c, in code/build or in $WORM_BUILD_DIR"""
    d = os.environ.get('WORM_BUILD_DIR', os.path.join(_HERE, 'build')); os.makedirs(d, exist_ok=True)
    tag = hashlib.md5(open(_SRC, 'rb').read() + platform.node().encode()).hexdigest()[:12]
    return os.path.join(d, f'libworm_{tag}.so')


def _build():
    so = _lib_path()
    if os.path.exists(so):
        return so
    cc = os.environ.get('CC') or shutil.which('gcc') or shutil.which('cc') or shutil.which('clang')
    if not cc:
        raise RuntimeError('no C compiler found: install gcc or clang')
    tmp = so + f'.{os.getpid()}'
    for opt in (['-O3', '-march=native'], ['-O3']):        # plain -O3 if the compiler does not know -march=native
        r = subprocess.run([cc, *opt, '-shared', '-fPIC', '-o', tmp, _SRC, '-lm'], capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(tmp, so)
            return so
    raise RuntimeError('worm.c could not be compiled:\n' + r.stderr)


_lib = ctypes.CDLL(_build())
_p = ctypes.c_void_p
_lib.rng_seed.argtypes = [_p, ctypes.c_uint64]
_lib.run_sweeps.argtypes = [_p, _p, _p, _p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                            ctypes.c_int, ctypes.c_int64, _p, _p, ctypes.c_int64]
_lib.run_sweeps.restype = ctypes.c_int
_lib.check_packing.argtypes = [_p, _p, _p, ctypes.c_int]
_lib.check_packing.restype = ctypes.c_int
_lib.measure_config.argtypes = [_p, _p, _p, _p, ctypes.c_int, ctypes.c_int, _p]
_lib.max_matching.argtypes = [ctypes.c_int, _p, _p, _p, _p]
_lib.max_matching.restype = ctypes.c_int


def max_matching(g, perm):
    """Maximum-cardinality matching (Edmonds blossom, C).  perm = random vertex
    order (int32) controlling the greedy start.  Returns (size, match)."""
    perm = np.ascontiguousarray(perm, dtype=np.int32)
    match = np.empty(g['N'], dtype=np.int32)
    size = _lib.max_matching(g['N'], g['indptr'].ctypes.data, g['nbr'].ctypes.data,
                             perm.ctypes.data, match.ctypes.data)
    return size, match



class Worm:
    """State of one MC chain on a graph dict g."""

    def __init__(self, g, es, seed):
        self.g = g
        self.es = np.ascontiguousarray(es, dtype=np.int8)
        self.rng = np.zeros(4, dtype=np.uint64)
        _lib.rng_seed(self.rng.ctypes.data, int(seed))

    def run(self, n_sweeps, w, K, record=True, max_steps_per_site=20000):
        g = self.g
        out = np.empty((n_sweeps, 5)) if record else None
        code = _lib.run_sweeps(g['indptr'].ctypes.data, g['nbr'].ctypes.data,
                               g['eid'].ctypes.data, self.es.ctypes.data,
                               g['N'], g['E'], float(w), int(K), int(n_sweeps),
                               self.rng.ctypes.data,
                               out.ctypes.data if record else None,
                               int(max_steps_per_site))
        if code:
            raise RuntimeError(f"worm kernel error code {code}")
        return out

    def packed(self):
        g = self.g
        return bool(_lib.check_packing(g['indptr'].ctypes.data, g['eid'].ctypes.data,
                                       self.es.ctypes.data, g['N']))

    def measure(self):
        g = self.g
        r = np.empty(4)
        _lib.measure_config(g['indptr'].ctypes.data, g['nbr'].ctypes.data,
                            g['eid'].ctypes.data, self.es.ctypes.data,
                            g['N'], g['E'], r.ctypes.data)
        return r   # n_d, S2, S4, lmax
