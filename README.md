# DimerLoopRandLat

Monte Carlo code and figures for the paper *Phase Transition in the Fully Packed Dimer-Loop Model on Random Lattices*.

Every site of a lattice is either covered by a dimer or visited by a loop, and a configuration with n_d dimers has the weight w^n_d. The code simulates this model with a worm algorithm on random Delaunay triangulations, on their dual Voronoi lattices and on the eleven Archimedean lattices. The lattices, their sizes and the quantities to calculate are chosen in an input file, and the figures are written to the folder named in that file.

## Start

Needed are Linux or macOS, Python 3.10 or newer, and a C compiler (gcc or clang). The C code is compiled automatically at the first run. LaTeX is used for the labels of the figures if it is installed, and it is not required.

```
pip install -r requirements.txt
python run.py inputs/quick_scan.json
```

The second command takes a few minutes on a laptop and writes tables, `summary.txt` and PDF figures to `output/quick_scan/`.

```
python run.py INPUT --estimate        number of runs and rough computing time, nothing is run
python run.py INPUT --processes 4     number of parallel processes (default: all cores)
python run.py INPUT --output FOLDER   another output folder
python run.py INPUT --plot            only analysis and figures, from the finished runs
python test.py                        tests
```

An interrupted calculation continues where it stopped when the same command is given again (except `lattice_fluctuations`, which starts again).

## Input files

| File | What it does | Cost |
|---|---|---|
| `inputs/quick_scan.json` | Q2 and other quantities as functions of w for both random lattices, crossings and collapse | 0.3 core hours |
| `inputs/quick_graphs.json` | critical fugacity of single random graphs, its spread, and the exponents | 0.6 core hours |
| `inputs/quick_lattice_fluctuations.json` | fluctuations of the coordination number, no Monte Carlo | 0.1 core hours |
| `inputs/configurations.json` | drawings of configurations and of their line graphs | seconds |
| `inputs/regular_lattices.json` | square, honeycomb, triangular and kagome lattices, where w_c is known | 3 core hours |

The files in `inputs/paper/` contain the sizes and run lengths of the paper. They need a large computer:

| File | Figures and tables of the paper | Cost in core hours |
|---|---|---|
| `random_lattices_scan.json` | Figs. 3 and 4, w_c in Table I | 600 |
| `random_lattices_graphs.json` | Fig. 5 (right), Fig. 6, Figs. S1 and S2, exponents in Table I | 6000 |
| `lattice_fluctuations.json` | Fig. 5 (left) | 10 |
| `archimedean_lattices.json` | Table II, Figs. S3 and S4 | 600 |
| `truncated_square.json` | Table II, Fig. S4 | 400 |
| `truncated_trihexagonal.json` | Fig. S4 | 10 |

To run your own case, copy a file, change it, and give the new file to `run.py`. Every setting is either a single value or a list of values by lattice and/or size, for example `"samples": {"16": 64, "32": 32}` or `"w": {"voronoi": {"min": 1.4, "max": 1.6, "points": 11}}`.

**Lattices.** `delaunay`, `voronoi`, `square`, `honeycomb`, `triangular`, `kagome`, `truncated_hexagonal`, `truncated_square`, `truncated_trihexagonal`, `rhombitrihexagonal`, `snub_square`, `elongated_triangular`, `snub_hexagonal`. A Delaunay lattice of size L has L^2 sites, a Voronoi lattice 2L^2 sites, and an Archimedean lattice L x L unit cells.

**Settings of all modes**

| Setting | Meaning |
|---|---|
| `mode` | `scan`, `graphs`, `lattice_fluctuations` or `configurations` |
| `lattices` | names from the list above (`graphs`: only the two random lattices) |
| `quantities` | what is calculated and drawn, see below |
| `output_directory` | folder for tables and figures |
| `processes`, `seed` | optional. The default seed gives the random graphs of the 1024-graph simulations of the paper |

**Mode `scan`**: averages at every w. For random lattices every sample is a new graph.

| Setting | Meaning |
|---|---|
| `sizes`, `samples`, `w` | linear sizes, number of graphs or independent runs, and fugacities (a list, or `min`, `max`, `points`) |
| `measurements`, `equilibration_worms`, `worms_between_measurements` | length of a run |
| `quantities` | `Q2`, `Q2_tilde`, `dimer_fraction`, `S2_per_N`, `l_max` (longest loop), `chi` (worm susceptibility), `C` (fluctuation of n_d) |
| `analysis` | `crossings`, `collapse` |
| `collapse` | `min_size`, and `window`, the largest distance from w_c relative to w_c |
| `w_c_guess` | optional, where a crossing is looked for |
| `runs` | optional list of blocks with their own settings, as in `inputs/paper/` |

`Q2` is the mean of the ratio defined in the main text. `Q2_tilde` is the ratio in which the numerator and the denominator are averaged separately.

**Mode `graphs`**: two independent runs per graph at one fugacity close to w_c, followed by histogram reweighting.

| Setting | Meaning |
|---|---|
| `sites` | numbers of sites N. Delaunay: N = L^2. Voronoi: N = 2L^2, or N = L^2 with L even. The crossings and 1/nu need pairs N and 4N |
| `graphs`, `measurements`, `equilibration_worms` | number of graphs and length of a run |
| `worms_between_measurements` | optional, default N^(1/8) rounded |
| `w0`, `w_c`, `Qstar` | optional: simulated fugacity, w_c with its error, and the value of Q2_tilde that defines w_c of a single graph |
| `fit_from_sites` | smallest N used in the fits |
| `quantities` | `crossings`, `inverse_nu`, `l_max`, `chi`, `C`, `spread`, `correlation`, `slope`, `ratio` |

**Mode `lattice_fluctuations`**: `blocks` (side `box` of the triangulation, block `sides`, number of `triangulations`), `samples` (`sizes`, `number`), and the quantities `k-6`, `(k-6)^2`, `var_k`.

**Mode `configurations`**: `sizes`, `w`, `graph_numbers`, optional `equilibration_worms`, and the quantities `configuration`, `line_graph`.

## What to expect

The quick inputs use small lattices, so their results are close to those of the paper but not equal to them.

| | quick input | paper |
|---|---|---|
| Delaunay, w_c | crossings between 2.89 and 2.96 | 2.867(3) |
| Voronoi, w_c | crossings between 1.500 and 1.514 | 1.5015(5) |
| theta_c (longest loop), Delaunay and Voronoi | 1.370(4), 1.368(5) | 1.37(3), 1.37(2) |
| 2 - eta, Delaunay and Voronoi | 1.746(4), 1.749(4) | 1.73(2), 1.74(1) |
| C_1, Delaunay and Voronoi | 0.131(2), 0.229(3) | 0.131(5), 0.230(4) |
| spread of w_c between graphs, relative to the width of the critical region | about 1 % | about 1 % |
| powers of the lattice fluctuations | -1.49 for k-6, -0.99 for (k-6)^2 | -3/2, -1 |

The errors of the quick exponents are statistical only and do not contain the uncertainty of w_c.

`test.py` compares the worm algorithm with exact enumeration on two small graphs, checks that the random graphs are the ones of the paper, finds the known critical fugacities of four regular lattices, and compares independent runs for the critical fugacity of single graphs. It takes a few minutes, and `python test.py 1 2 4` leaves out the slowest part.

## Differences from the simulations of the paper

- The scans of Q2(w) on random and Archimedean lattices in the paper were made with a separate program for the same algorithm. Here all modes use `code/worm.c`. The results agree within the errors, and not digit by digit.
- Some run lengths of the paper were set by measured autocorrelation times. The files in `inputs/paper/` contain fixed numbers of similar size instead.
- The figures made by `run.py` show the same quantities as the figures of the paper, in a simpler layout.

## Folders

`code/` program, `inputs/` input files, `figures/` figures of the paper, `output/` results of your runs.

| File in `figures/` | Figure |
|---|---|
| `model_honeycomb` | 1 |
| `delaunay_config`, `delaunay_line`, `voronoi_config`, `voronoi_line` | 2 |
| `delaunay_Q2_crossing`, `voronoi_Q2_crossing` | 3 |
| `merged_Q2_collapse` | 4 |
| `disorder_lattice`, `disorder_spread` | 5 |
| `corr_delaunay`, `corr_voronoi` | 6 |
| `app_crossings`, `app_invnu`, `app_loops_chi`, `app_C` | S1 |
| `app_slope`, `app_window` | S2 |
| `app_arch_1`, `app_arch_2` | S3, S4 |

## License

The code and the input files are under the MIT license (`LICENSE`). The figures and the numerical results are under the Creative Commons Attribution 4.0 license (`LICENSE-CC-BY-4.0`).
