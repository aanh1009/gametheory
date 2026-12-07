# Instructions for Claude: run the simulations

You are running the simulations for a CS 386 project on autobidding (repo root: this folder). The solver is
finished and tested; your job is to turn prepared input data into results. Do not modify anything in
`continuous/` or `tests/`, do not commit, and run every command from the repo root.

## 1. Check the setup

```
pip install numpy scipy pandas matplotlib pytest
python -m pytest tests -q
```

All tests must pass. If not, stop and report the failure.

## 2. Check the input data

The data files are in `continuous/data/` (made by `continuous/gendata.py`), one market per row:

| column | meaning |
|---|---|
| `widths` | interval lengths (JSON list, sums to 1) |
| `v1_mass`, `v2_mass` | each advertiser's value per interval: value MASS = density x width (JSON lists) |
| `B1`, `B2` | budgets |
| `T1`, `T2` | tCPA targets (only in `budget_tcpa_constraints.csv`; below 1, else they never bind) |
| `rho` | competition level (only in the competition data, when it exists) |

`run_sim.py` also accepts `.jsonl` with the same fields. If a new file uses other column names, map them to
these and show the user the mapping before running.

## 3. Run each simulation

`run_sim.py` (repo root) is the runner. Test on 5 markets first, then run everything:

```
python run_sim.py continuous/data/budget_constraints.csv results/sim1 --limit 5
python run_sim.py continuous/data/budget_constraints.csv results/sim1
python run_sim.py continuous/data/budget_tcpa_constraints.csv results/sim2
```

Add `--objective value` for the paper's value maximizers (default: utility). Uses all CPU cores; 100 markets
of 100 intervals take a few minutes. Lies tried: budget fractions 0.05 ... 0.95, or, when there is a target,
every (budget, target) pair from {0.2, 0.4, 0.6, 0.8, 1.0} except the honest one.

Each output folder gets `results.csv` (one row per market), `summary.md` / `summary.csv` (rates of `weak`,
`best_vs_best`, `worst_vs_worst`, `robust` with 95% confidence intervals and median gains), and figures:
rate vs budget (`budget_share` = budget / rival's total value), rate vs target and by binding regime (sim 2),
and the worst-case gain distribution.

## 4. Check before reporting

- `no_equilibrium` in the summary is about 0 (if not, report how many markets and which ids).
- Gains below 0.1% of the advertiser's total value are noise: look at the `*_gain_pct` columns.
- With `--objective value`, only `weak` violations should appear; anything else means a problem.

## 5. Report back

For each simulation: the summary table, the figure paths, how many markets ran, and anything that failed.
Do not interpret beyond the numbers; the project team writes the conclusions.
