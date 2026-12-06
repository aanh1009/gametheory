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

Each simulation is one JSON Lines file (one market per line), e.g. `data/sim1.jsonl`. Fields per line:

| field | required | meaning |
|---|---|---|
| `v1`, `v2` | yes | each advertiser's value on each interval: positive numbers, same length |
| `widths` | no | length of each interval (sums to 1); equal widths if missing |
| `budget_tightness` | yes* | `[b1, b2]`: budget = this × what the advertiser spends when both bid their full value |
| `budgets` | yes* | `[B1, B2]`: raw budgets, used instead of `budget_tightness` |
| `tcpa_tightness` | no | `[t1, t2]`: tCPA target = this × the advertiser's cost per value at full bids (sim 2) |
| `targets` | no | `[T1, T2]`: raw tCPA targets, used instead of `tcpa_tightness` |
| `lies` | no | list of `[budget_fraction, tcpa_fraction]` to try (1.0 = honest on that one); default: budget fractions 0.05 ... 0.95 |
| `rho` | no | label for the competition simulation (results are grouped by it) |
| `objective` | no | `"utility"` (default) or `"value"` |
| `id` | no | any label, copied to the results |

\* one of the two. If the data is in another format (CSV, spreadsheet, separate files), convert it to this
format first and show the user the mapping you chose before running.

## 3. Save this script as `run_sim.py` in the repo root

```python
"""Run one simulation: python run_sim.py <input .jsonl> <output folder>"""
import json
import sys
from pathlib import Path

from continuous import results_plots as plots
from continuous.experiment import *


def one_market(m):
    market = Market(m["v1"], m["v2"], m.get("widths"))
    spend, cost_per_value = full_bid_reference(market)
    budgets = m.get("budgets") or [t * s for t, s in zip(m["budget_tightness"], spend)]
    targets = m.get("targets") or ([t * c for t, c in zip(m["tcpa_tightness"], cost_per_value)]
                                   if "tcpa_tightness" in m else [INF, INF])
    game = Game(market, make_advertisers(budgets, targets), m.get("objective", "utility"))
    lies = m.get("lies")
    budget_fracs = sorted({a for a, _ in lies if a < 1}) if lies else FRACTIONS
    tcpa_fracs = sorted({b for _, b in lies if b < 1}) if lies else ()
    row = misreport_row(game, budget_fracs=budget_fracs, tcpa_fracs=tcpa_fracs)
    labels = {k: m[k] for k in ("id", "rho", "objective") if k in m}
    return {**labels, "budget_tightness": m.get("budget_tightness", [None])[0],
            "tcpa_tightness": m.get("tcpa_tightness", [None])[0], **row}


if __name__ == "__main__":
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    markets = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    df = run_parallel(one_market, markets)
    df.to_csv(out / "results.csv", index=False)
    by = ["rho"] if "rho" in df and df.rho.notna().any() else []
    summary = summarize(df, by=by)
    plots.save_table(summary, out / "summary.md")
    print(summary.to_string())
    if df.budget_tightness.notna().any():
        plots.rate_vs(df, "budget_tightness", out / "rate_vs_tightness.png", "Lying vs budget tightness", "")
    if by:
        plots.violation_rates(df, out / "rate_vs_rho.png", "Lying vs competition", "", by="rho")
    plots.gain_sizes(df, out / "worst_case_gain.png", "How much lying raises the worst case", "",
                     comparison="worst_vs_worst")
```

Note: when `lies` is given, the script tries every combination of the budget fractions and tCPA fractions
that appear in it (a superset of the listed pairs).

## 4. Run each simulation

```
python run_sim.py data/sim1.jsonl results/sim1
python run_sim.py data/sim2.jsonl results/sim2
python run_sim.py data/sim3.jsonl results/sim3
```

Uses all CPU cores. Rough time per 100 markets of 100 intervals: 1-3 min with budgets only, ~5 min with a tCPA
lie grid. Try the first 5 lines of a file first to catch format errors quickly.

Each output folder gets `results.csv` (one row per market), `summary.md` / `summary.csv` (rates of `weak`,
`best_vs_best`, `worst_vs_worst`, `robust` with 95% confidence intervals and median gains), and the figures.

## 5. Check before reporting

- `no_equilibrium` in the summary is about 0 (if not, report how many markets and which ids).
- Gains below 0.1% of the advertiser's total value are noise: look at the `*_gain_pct` columns.
- With `"objective": "value"`, only `weak` violations should appear; anything else means a problem.

## 6. Report back

For each simulation: the summary table, the figure paths, how many markets ran, and anything that failed.
Do not interpret beyond the numbers; the project team writes the conclusions.
