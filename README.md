# Reproducibility package

This directory contains the code and data used for the numerical results in
*Optimal Routing of Mixed Autonomy Traffic Flow under Attentional Costs*.
It is self-contained: none of the scripts relies on the author's local file
paths or on files outside this directory.

## Contents

- `code/`: equilibrium, system-optimal, anonymous-toll, and relaxed-toll
  solvers.
- `Input/`: the Braess and Sioux Falls TNTP network and demand files.
- `reference_results/`: the final CSV files used by the manuscript, plus the
  validated Sioux Falls SO-flow cache.
- `Results/`: outputs generated on the user's machine; these are ignored by
  Git.
- `run_experiments.py`: one entry point for all reported experiments.
- `prepare_manuscript_data.py`: converts raw outputs into the CSV layouts read
  by the LaTeX figures.
- `verify_results.py`: compares plot-relevant generated values with the
  archived manuscript values.

The old notebooks, diagnostic scripts, binary extensions, virtual environment,
and superseded intermediate results from model development are intentionally
excluded.

## Environment

The archived results were produced with Python 3.9.6 and the package versions
listed in `requirements.txt`. Create a clean environment from this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The equilibrium and SO experiments use NumPy and SciPy. The minimal-revenue and
relaxed-toll experiments were computed with Gurobi 12.0.3 and require a valid
Gurobi license. The toll scripts also expose `--lp-solver highs`, but switching
the LP backend may produce numerically different solutions in this highly
degenerate problem.

The optional Cython extension substantially accelerates the Sioux Falls
experiments. Build it before a full run:

```bash
cd code
../.venv/bin/python setup_cython.py build_ext --inplace
cd ..
```

If compilation is unavailable, the scripts fall back to the pure-Python
implementation.

## Quick check

Run a small Braess case and a two-iteration Sioux Falls case to check the
installation and input paths:

```bash
python run_experiments.py smoke
```

This test verifies execution only; it does not reproduce the converged paper
values.

## Full experiments

The following commands correspond to the reported numerical results:

| Command | Output represented in the paper |
| --- | --- |
| `python run_experiments.py braess` | Braess equilibrium sensitivity, SO flows, and toll calculations |
| `python run_experiments.py siouxfalls-equilibrium` | Sioux Falls price of anarchy and equilibrium attentional cost across `lambda` and AV penetration |
| `python run_experiments.py siouxfalls-probability` | Sioux Falls disruption-probability sensitivity, with expected capacity loss fixed at 5% |
| `python run_experiments.py siouxfalls-minimal-toll --lp-solver gurobi` | Minimal-revenue anonymous tolls and the associated SO attentional cost |
| `python run_experiments.py siouxfalls-relaxed-toll --lp-solver gurobi` | Revenue-efficiency trade-off under a relaxed SO requirement |

To run every group sequentially and prepare all plot-ready CSV files:

```bash
python run_experiments.py all --lp-solver gurobi --prepare
```

The full Sioux Falls toll calculations are computationally intensive and may
take many hours. `reference_results/siouxfalls_so_bfw_tol1e-7.csv` stores the
SO link flow used in the manuscript (relative gap `1e-7`) so that the toll runs
do not need to repeat the longest SO calculation. To recompute it instead, run
`code/SiouxFallsMinRevToll.py` with `--force-solve-so` and a new cache path.

After running separate experiment groups, prepare any available plot data with:

```bash
python prepare_manuscript_data.py
```

The converted files appear under `Results/manuscript_data/`. They do not
overwrite the archived reference results or the manuscript's `Figures/`
directory.

## Verification

After a full run, compare generated plot values with the archived manuscript
values:

```bash
python verify_results.py
```

The default relative tolerance is `5e-3`, reflecting stopping tolerances and
solver-dependent selection among nearly degenerate optima. It can be changed,
for example with `python verify_results.py --rtol 1e-3`. To verify only the
experiment groups currently available in `Results/`, add `--allow-missing`.

The verification focuses on quantities plotted or reported in the paper:
total expected travel time, information amount, attentional cost, and toll
revenue. Link-level toll vectors can differ across alternative minimal-revenue
solutions even when these reported aggregates agree.

## Data source

The Braess and Sioux Falls inputs are taken from the Transportation Networks
for Research repository. The original source descriptions are retained under
`Input/TransportationNetworks-master/`. According to that repository, the data
are donated for academic research, users should acknowledge the source, and
users are responsible for conclusions drawn from the data.

Suggested acknowledgement:

> Transportation Networks for Research Core Team. *Transportation Networks
> for Research*. https://github.com/bstabler/TransportationNetworks.

## License

The original source code and supporting scripts are released under the MIT
License, Copyright (c) 2026 Zhenyu Yang. See `LICENSE` for the full terms.

The MIT License does not cover the included transportation-network data,
Gurobi, or separately installed Python dependencies. Their sources and
applicable terms are documented in `THIRD_PARTY_NOTICES.md`.
