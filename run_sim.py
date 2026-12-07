"""Run one simulation on a prepared data file and write results, a summary table and figures.

    python run_sim.py continuous/data/budget_constraints.csv results/sim1
    python run_sim.py continuous/data/budget_tcpa_constraints.csv results/sim2
    python run_sim.py <file> <folder> --limit 5      # quick test on the first 5 markets

Input: one market per row (.csv) or per line (.jsonl). Values are value MASSES per interval.
  widths            interval lengths (optional, equal if missing)
  v1_mass, v2_mass  each advertiser's value per interval (also accepted: v1, v2)
  B1, B2            budgets (optional)
  T1, T2            tCPA targets (optional; below 1 for utility maximizers, or they never bind)
  rho               competition label (optional; results are grouped by it)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from continuous import results_plots as plots
from continuous.experiment import *

TCPA_GRID = (0.2, 0.4, 0.6, 0.8)   # lie fractions when there is a target (budget x target pairs)


def _list(x):
    return json.loads(x) if isinstance(x, str) else x


def load_markets(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        rows = pd.read_csv(path).to_dict("records")
    markets = []
    for i, r in enumerate(rows):
        markets.append(dict(
            id=r.get("id", i),
            v1=_list(r.get("v1_mass", r.get("v1"))),
            v2=_list(r.get("v2_mass", r.get("v2"))),
            widths=_list(r["widths"]) if "widths" in r else None,
            budgets=[r.get("B1", INF), r.get("B2", INF)],
            targets=[r.get("T1", INF), r.get("T2", INF)],
            rho=r.get("rho"),
        ))
    return markets


def one_market(m, objective):
    market = Market(m["v1"], m["v2"], m["widths"])
    game = Game(market, make_advertisers(m["budgets"], m["targets"]), objective)
    has_target = m["targets"][0] < INF
    if has_target:
        row = misreport_row(game, budget_fracs=TCPA_GRID, tcpa_fracs=TCPA_GRID)
    else:
        row = misreport_row(game)
    ## budget_share: adv 1's budget as a fraction of adv 2's total value (the most it could ever pay)
    return {"id": m["id"], "rho": m["rho"], "budget_share": m["budgets"][0] / market.total2,
            "target": m["targets"][0] if has_target else None, **row}


## top-level so parallel workers on Windows can import it
def _task(args):
    return one_market(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--objective", default="utility", choices=["utility", "value"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N markets")
    args = parser.parse_args()

    markets = load_markets(args.data)[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = run_parallel(_task, [(m, args.objective) for m in markets])
    df.to_csv(out / "results.csv", index=False)

    by = ["rho"] if df.rho.notna().any() else []
    summary = summarize(df, by=by)
    plots.save_table(summary, out / "summary.md")
    print(summary.T.to_string())

    if df.budget_share.nunique() > 1:
        plots.rate_vs(df, "budget_share", out / "rate_vs_budget.png", "Lying vs budget size", "",
                      xlabel="budget / rival's total value")
    if df.target.notna().any() and df.target.nunique() > 1:
        plots.rate_vs(df, "target", out / "rate_vs_target.png", "Lying vs tCPA target", "", xlabel="tCPA target")
        plots.rates_by_regime(df, out / "rate_by_regime.png", "Which constraint gives a reason to lie?", "")
    if by:
        plots.violation_rates(df, out / "rate_vs_rho.png", "Lying vs competition", "", by="rho")
    plots.gain_sizes(df, out / "worst_case_gain.png", "How much lying raises the worst case", "",
                     comparison="worst_vs_worst")
    print(f"\n{len(df)} markets -> {out}")


if __name__ == "__main__":
    main()
