# Autobidding: is it incentive compatible?

CS 386 project on Alimohammadi, Mehta, Perlroth, *Incentive Compatibility in the Auto-bidding World* (arXiv 2301.13414).
Question: can an advertiser gain by reporting a smaller budget (or target) to its autobidder?
What is left to do: see [NEXT_STEPS.md](NEXT_STEPS.md).

```
pip install numpy scipy pandas matplotlib pytest
python -m pytest tests -q          # check everything works (~20 s)
```

## How the files fit together

Two advertisers, continuous queries, second-price auction, each autobidder bids `mu * value` on every query.

1. **`continuous/model.py`**: a `Market` (each advertiser's value per piece of the query space, sorted so
   advertiser 1 wins a prefix `[0, r)`), `Advertiser` (budget and/or tCPA target), and `Game` (market,
   advertisers, objective `"utility"` = value - payment with `mu <= 1`, or `"value"` with no cap).
   `game.outcome(r, mu1, mu2)` gives values won and payments for a cut.
2. **`continuous/equilibrium.py`**: `find_equilibria(game)` returns every equilibrium exactly, by trying every
   cut inside a piece and at every boundary and keeping the ones `is_equilibrium` accepts.
3. **`continuous/aic.py`**: `misreport_study(game)` compares the advertiser's best and worst equilibrium payoff
   when truthful with the best lie on a grid of under-reports (`truth_best`, `truth_worst`, `lie_best`,
   `lie_worst`). `COMPARISONS` defines the four ways lying can pay (`weak`, `best_vs_best`,
   `worst_vs_worst`, `robust`).
4. **`continuous/experiment.py`**: what your scripts import. You write a function that builds and measures one
   market (`misreport_row`); `run_parallel` runs it over many seeds into a DataFrame; `summarize` gives rates
   with 95% confidence intervals.
5. **`continuous/results_plots.py`**: slide figures from that DataFrame (`rate_vs`, `violation_rates`,
   `gain_sizes`, `rates_by_regime`, `regime_map`) and `save_table`.

Explainer figures for the presentation, not used by the simulations:
- `continuous/explain.py` (`python -m continuous.explain`): one auction, the knob, equilibria, lying helps.
- `visualization.py` (`python visualization.py`): the paper's discrete counterexample as a GIF, using
  `discrete/autobidder_budget.py`.

`tests/` checks hand-computed equilibria, theory results, and every solver output against an independent
best-response check.

## Running an experiment

Save as a script in the repo root (parallel workers import it), then `python sim1.py`:

```python
import numpy as np
from continuous.experiment import *
from continuous import results_plots as plots

def one_market(seed):
    rng = np.random.default_rng(seed)
    market = random_market(rng, n_pieces=100, rho=0.5)
    spend, _ = full_bid_reference(market)              # spend if both bid their full value
    tightness = rng.uniform(0.1, 1.5, 2)               # your assumption, saved in the row
    game = Game(market, make_advertisers(budgets=tightness * spend), "utility")
    return {"seed": seed, "tightness": tightness[0], **misreport_row(game)}

if __name__ == "__main__":
    df = run_parallel(one_market, range(200))
    df.to_csv("sim1.csv", index=False)
    plots.save_table(summarize(df), "sim1_summary.md")
    plots.rate_vs(df, "tightness", "sim1_tightness.png", "Sim 1", "your takeaway")
```

For budget + tCPA, add `targets=` to `make_advertisers` and `tcpa_fracs=` to `misreport_row`.
