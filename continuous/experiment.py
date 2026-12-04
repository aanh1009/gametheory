"""Building blocks for your own experiments. Nothing runs on import.

You decide how markets, budgets and targets are drawn; this module only helps you
measure each market and collect the results. Put your per-market function in a
script (parallel workers on Windows must be able to import it):

    import numpy as np
    from continuous.experiment import *

    def one_market(seed):
        rng = np.random.default_rng(seed)
        market = random_market(rng, n_pieces=100, rho=0.5)
        spend, _ = full_bid_reference(market)
        game = Game(market, make_advertisers(budgets=0.8 * spend), "utility")
        return {"seed": seed, **misreport_row(game)}

    if __name__ == "__main__":
        df = run_parallel(one_market, range(200))
        print(summarize(df))
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .aic import COMPARISONS, FRACTIONS, lying_pays, misreport_study
from .equilibrium import find_equilibria
from .model import INF, Advertiser, Game, Market, random_market

__all__ = ["INF", "Advertiser", "Game", "Market", "random_market", "find_equilibria", "full_bid_reference",
           "make_advertisers", "misreport_row", "run_parallel", "add_comparisons", "summarize", "wilson",
           "FRACTIONS", "COMPARISONS"]


def full_bid_reference(market):
    """Spend and cost per unit of value of each advertiser when both bid their full value (mu = 1) in SPA.

    A natural unit for budgets and targets. Returns two arrays of length 2.
    """
    r = market.starts[np.searchsorted(market.h, 1.0)]
    value1, spend1 = market.prefix(r)
    spend2, value2 = market.suffix(r)
    cost_per_value = (spend1 / value1 if value1 > 0 else np.nan, spend2 / value2 if value2 > 0 else np.nan)
    return np.array([spend1, spend2]), np.array(cost_per_value)


def make_advertisers(budgets=(INF, INF), targets=(INF, INF)):
    if np.isnan(np.asarray(budgets, float)).any() or np.isnan(np.asarray(targets, float)).any():
        raise ValueError("a budget or target is NaN (use INF for 'no constraint')")
    return tuple(Advertiser(float(b), float(t)) for b, t in zip(budgets, targets))


def misreport_row(game, player=0, budget_fracs=FRACTIONS, tcpa_fracs=()):
    """One result row: best/worst payoff when truthful and when lying, plus the value on offer (for gains in %)."""
    row = misreport_study(game, player, budget_fracs, tcpa_fracs)
    total_value = game.market.total1 if player == 0 else game.market.total2
    return {"has_eq": False} if row is None else {"has_eq": True, "total_value": total_value, **row}


def add_comparisons(df):
    """Add, for each comparison in aic.COMPARISONS, a True/False column and the gain as % of the value on offer.

    e.g. "weak" and "weak_gain_pct" = 100 * (lie_best - truth_worst) / total_value (negative = lying loses).
    """
    df = df.copy()
    for column in ("truth_best", "truth_worst", "lie_best", "lie_worst", "total_value"):
        if column not in df:
            df[column] = np.nan          # every market had no equilibrium
    has_eq = df.has_eq.astype(bool)
    for name, (lie, truth) in COMPARISONS.items():
        df[name] = has_eq & lying_pays(df[lie], df[truth])
        df[f"{name}_gain_pct"] = 100 * (df[lie] - df[truth]) / df.total_value
    return df


def run_parallel(task, items, workers=None):
    """Apply task(item) to every item in parallel; task returns a dict or a list of dicts.

    workers=1 runs in this process (use it in notebooks, or to debug).
    """
    if workers == 1:
        results = [task(item) for item in items]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(task, items))
    rows = [row for result in results for row in (result if isinstance(result, list) else [result])]
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion k / n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(df, by=()):
    """Rates (with 95% CIs) of each way lying can pay, and typical gains, one row per group."""
    df = add_comparisons(df)
    by = [by] if isinstance(by, str) else list(by)
    groups = df.groupby(by, sort=False, dropna=False) if by else [((), df)]
    rows = []
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        ok = g[g.has_eq]
        n = len(ok)
        row = dict(zip(by, key), markets=len(g), no_equilibrium=len(g) - n)
        if n:
            ## equilibrium selection only matters if the truthful equilibria pay differently
            row["selection_matters_%"] = 100 * lying_pays(ok.truth_best, ok.truth_worst).mean()
            row["constraint_binds_%"] = 100 * (ok.truth_regime != "unconstrained").mean()
            for name in COMPARISONS:
                k = int(ok[name].sum())
                lo, hi = wilson(k, n)
                row[f"{name}_%"] = 100 * k / n
                row[f"{name}_95ci"] = f"[{100 * lo:.0f}, {100 * hi:.0f}]"
                winners = ok[ok[name]]
                row[f"median_{name}_gain_%"] = winners[f"{name}_gain_pct"].median() if len(winners) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
