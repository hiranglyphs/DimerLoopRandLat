"""Matplotlib settings. LaTeX is used for the text if it works on this computer, otherwise matplotlib's own fonts."""
import os, shutil, tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE = {'font.family': 'serif', 'font.serif': ['Computer Modern Roman', 'DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 14, 'axes.labelsize': 14, 'axes.titlesize': 16,
        'figure.figsize': (6, 4), 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'figure.constrained_layout.use': True,
        'figure.constrained_layout.h_pad': 0.05, 'figure.constrained_layout.w_pad': 0.0, 'lines.linewidth': 1, 'lines.marker': 'o', 'lines.linestyle': '-',
        'lines.markersize': 3, 'lines.markeredgewidth': 0.8, 'errorbar.capsize': 2.0}
SMALL = {'lines.marker': 'None', 'errorbar.capsize': 0, 'figure.constrained_layout.use': False, 'legend.framealpha': 0.8, 'legend.edgecolor': '0.8', 'figure.figsize': (5.62, 3.62)}
FONT12 = {**SMALL, 'font.size': 12, 'axes.labelsize': 12, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12}
FONT14 = {**SMALL, 'legend.fontsize': 12}
ARCH = {**SMALL, 'font.size': 9, 'axes.labelsize': 10, 'legend.fontsize': 8.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'axes.linewidth': 0.7}
_tex = None


def tex_works():
    global _tex
    if _tex is None:
        _tex = False
        if shutil.which('latex') and not os.environ.get('NO_TEX'):
            try:
                with plt.rc_context({'text.usetex': True, 'font.family': 'serif'}):
                    f = plt.figure(figsize=(1, 1)); f.text(0.1, 0.5, r'$\langle\!\langle Q_2\rangle\!\rangle$')
                    f.savefig(os.path.join(tempfile.mkdtemp(), 'test.pdf')); f.canvas.draw(); plt.close(f); _tex = True
            except Exception:
                plt.close('all')
    return _tex


def use(extra=None):
    tex = tex_works(); matplotlib.rcdefaults(); matplotlib.use('Agg'); plt.rcParams.update({**BASE, **(extra or {}), 'text.usetex': tex})
