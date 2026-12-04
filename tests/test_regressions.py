"""Hand-checked equilibria and known theory results."""
import numpy as np
import pytest

from continuous.aic import misreport_study, violations
from continuous.equilibrium import find_equilibria
from continuous.model import Advertiser, Game, Market, random_market


def solve(v1, v2, widths, budgets, **kw):
    game = Game(Market(v1, v2, widths), tuple(Advertiser(b) for b in budgets), **kw)
    return [(round(e.r, 4), round(e.mu[0], 4), round(e.mu[1], 4)) for e in find_equilibria(game)]


def test_two_pieces_three_equilibria():
    assert solve([10, 1], [1, 10], [.5, .5], (0.5, 0.5)) == [
        (0.275, 0.0909, 0.9091), (0.5, 0.5, 0.5), (0.725, 0.9091, 0.0909)]


def test_four_pieces_three_equilibria():
    assert solve([20, 1, 24, 30], [10, 8, 6, 30], [.25] * 4, (4, 6)) == [
        (0.415, 0.1587, 0.3175), (0.5, 0.1935, 0.25), (0.5233, 0.2128, 0.2128)]


def test_slack_budgets_bid_value():
    assert solve([20, 1, 24, 30], [10, 8, 6, 30], [.25] * 4, (20, 40)) == [(0.5, 1.0, 1.0), (0.5333, 1.0, 1.0)]


@pytest.mark.parametrize("b1, mu", [(20, (0.75, 1.5)), (10, (0.6413, 1.2826))])
def test_paper_instance_value_maximizers(b1, mu):
    eqs = solve([2.1, 40, 30, 20], [1, 20, 25, 100], [.25] * 4, (b1, 49), objective="value")
    assert [e[1:] for e in eqs] == [mu]


def test_value_maximizers_only_violate_weakly():
    """Both budgets bind: an under-report moves every equilibrium the wrong way, so only weak violations exist.

    Liaw & Zhu (2025) prove the tCPA analogue (SPA is OAIC and RAIC: no best-vs-best or worst-vs-worst
    violations); this checks the same property for budgets, which their theorems do not cover.
    """
    rng = np.random.default_rng(3)
    for _ in range(15):
        market = random_market(rng, 30, rho=0.3)
        game = Game(market, tuple(Advertiser(b) for b in rng.uniform(0.05, 0.5, 2)), "value")
        row = misreport_study(game)
        assert row is not None
        broken = violations(row)
        assert not (broken["robust"] or broken["best_vs_best"] or broken["worst_vs_worst"]), broken
