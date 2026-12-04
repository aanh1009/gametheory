"""The experiment toolkit wires the solver correctly."""
import numpy as np

from continuous.experiment import (Game, Market, full_bid_reference, make_advertisers, misreport_row,
                                   random_market, run_parallel, summarize)


def one_market(seed):
    rng = np.random.default_rng(seed)
    market = random_market(rng, n_pieces=20, rho=0.5)
    spend, _ = full_bid_reference(market)
    game = Game(market, make_advertisers(budgets=0.7 * spend), "value")
    return {"seed": seed, **misreport_row(game, budget_fracs=(0.5, 0.9))}


def test_run_parallel_serial_and_summary():
    df = run_parallel(one_market, range(4), workers=1)
    assert len(df) == 4 and df.has_eq.all()
    summary = summarize(df)
    assert summary.loc[0, "markets"] == 4 and "weak_%" in summary


def test_full_bid_reference_matches_bidding_values():
    market = Market([20, 1, 24, 30], [10, 8, 6, 30], [.25] * 4)
    spend, cost_per_value = full_bid_reference(market)
    out = Game(market, make_advertisers()).outcome(0.5, 1.0, 1.0)   # h = [.25, .5, 1, 8]: cut at the first h >= 1
    assert np.allclose(spend, out.pay) and np.allclose(cost_per_value, np.divide(out.pay, out.value))
