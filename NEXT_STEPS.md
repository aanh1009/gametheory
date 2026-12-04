# Next steps: generating the simulation results

The simulator is done and tested. What is left is choosing assumptions, running the scripts, and one small
piece of code for joint lying. Times assume a 12-core laptop.

1. **Check the setup (5 min).** `pip install numpy scipy pandas matplotlib pytest`, then `python -m pytest tests -q`.
   Everything must pass.

2. **Fix the assumptions and write them on a slide.** Defaults we suggest:
   - objective `"utility"`, with `"value"` (the paper's) as a comparison;
   - values: `random_market(rng, n_pieces=100, rho)`, rho in {0, 0.5, 0.9};
   - budget tightness = budget / full-bid spend (`full_bid_reference`), drawn from U(0.1, 1.5) and saved in
     every row. It drives the results for utility maximizers, so it must be swept, not fixed;
   - lie grid: the default budget fractions 0.05, 0.10, ..., 0.95;
   - 200 markets per rho value.

3. **Sim 1: budgets (about 5 min to run).** Copy the template in the README into `sim1.py` in the repo root
   and run `python sim1.py`. Keep `sim1.csv`, the summary table (`plots.save_table`), and three figures:
   `rate_vs` against tightness, `violation_rates` by rho, and `gain_sizes(comparison="worst_vs_worst")`.

4. **Sim 2: budget + tCPA, utility maximizers (about 10 min).** Same script, plus
   `targets = U(0.4, 1.2) × full-bid cost per value` (keeps T < 1, otherwise the tCPA never binds) and
   `tcpa_fracs=(0.2, 0.4, 0.6, 0.8)` in `misreport_row`. Add one `regime_map` over a 10 × 10 grid of true
   (budget, target) for a single market.

5. **Joint lying (needs about 1 hour of code, then 10 min to run).** Add a `joint_misreport_study` to
   `continuous/aic.py`: for each pair of budget fractions (f1, f2), use `misreported` twice and record both
   advertisers' best and worst payoffs and the platform's revenue (sum of payments). Run it on markets where
   both budgets bind; report the share where both worst cases improve, and the revenue lost.

6. **Check before quoting any number.**
   - `no_equilibrium` in the summary should be about 0.
   - Treat gains below 0.1% of total value as noise (`*_gain_pct` columns).
   - Re-run once with another seed range and another tightness range; the direction of every claim must hold.
   - Sanity check: the `"value"` objective should show only `weak` violations.

7. **Package.** One CSV and one summary table per simulation, one figure per question. State the caveats
   on the slide: under-reports only (rates are lower bounds), two advertisers, no reserve price, continuous
   queries, assumed value distribution.
