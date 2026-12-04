"""Does under-reporting a constraint pay off?

Payoffs are always measured with the advertiser's true objective. Under-reports
are always feasible for the true constraints, so no extra check is needed.

For one advertiser we keep four numbers: its best and worst equilibrium payoff when
truthful, and the best it can do by picking a lie, judged by the lie's best and by
its worst equilibrium. Every notion of "lying pays" is a comparison of two of them.
"""
from dataclasses import replace
from itertools import product

import numpy as np

from .equilibrium import find_equilibria, regime
from .model import INF

FRACTIONS = tuple(round(0.05 * k, 2) for k in range(1, 20))  # 0.05, 0.10, ..., 0.95

## terminologies, for convenience only
COMPARISONS = {
    "weak": ("lie_best", "truth_worst"),             
    "best_vs_best": ("lie_best", "truth_best"),      
    "worst_vs_worst": ("lie_worst", "truth_worst"),  
    "robust": ("lie_worst", "truth_best"),           
}


## lie > truth beyond rounding error; works on single numbers and on DataFrame columns
def lying_pays(lie, truth):
    return lie > truth + 1e-6 * np.maximum(1.0, np.abs(truth))


def violations(row):
    """The four comparisons for one row of misreport_study."""
    return {name: bool(lying_pays(row[lie], row[truth])) for name, (lie, truth) in COMPARISONS.items()}

## replace a player profile with a misreported budget/tcpa
## can specify both at once
def misreported(game, player, budget_frac=1.0, tcpa_frac=1.0):
    adv = game.advertisers[player]
    return game.with_report(player, replace(adv, budget=adv.budget * budget_frac, tcpa=adv.tcpa * tcpa_frac))

## determine the best and worst outcome that a bidder can get 
## across all the equilbria under a specified setting
def payoff_range(game, player):
    eqs = find_equilibria(game)
    if not eqs:
        return None
    pays = [e.payoff(player, game.objective) for e in eqs]
    return max(pays), min(pays), eqs

## so we should run 3 types of simulation:
## - spa with budget misreporting, utility maxxing: run 100 - 200 instances and showcase:
##   the rate of violation: how regularly are people incentivized to cheat: under what setup? competition, light cheating?; cheating efficiency:
##   how much does cheating improve the worst case scenario for them, what happens if both people cheat? 
#    does there exist a way that when both people cheat they both get a better worst case result?

## for visualization: how payoff of a bidder changes with underreports
def report_curve(game, player=0, budget_fracs=FRACTIONS + (1.0,)):
    """Every equilibrium payoff of `player` for each reported budget fraction."""
    return [(f, [e.payoff(player, game.objective) for e in find_equilibria(misreported(game, player, f))])
            for f in budget_fracs]

## we study these results for every underreport versus the truthful case:
##  - best vs best: does lying give a better best result?we consider the best best-case when lying
##  - worst vs worst: does lying give a better worst result? we consider the best worst-case when lying
##  - best (lying) vs worst (truthful): does lying give a best result
## that's better than the worst you get when being truthful?
##  - worst (lying) vs best (truthful): does lying win whatever equilibrium happens?

def misreport_study(game, player=0, budget_fracs=FRACTIONS, tcpa_fracs=()):
    """Best and worst payoff when truthful vs. when lying; None if there is no truthful equilibrium."""
    adv = game.advertisers[player]
    truth = payoff_range(game, player)
    if truth is None:
        return None
    truth_best, truth_worst, truth_eqs = truth

    b_grid = list(budget_fracs) + [1.0] if adv.budget < INF else [1.0]
    t_grid = list(tcpa_fracs) + [1.0] if adv.tcpa < INF else [1.0]
    reports = [(b, t) for b, t in product(b_grid, t_grid) if (b, t) != (1.0, 1.0)]

    lies = []   
    for b, t in reports:
        result = payoff_range(misreported(game, player, b, t), player)
        if result is not None:
            lies.append((result[0], result[1], (b, t)))
    no_lie = (np.nan, np.nan, None)
    optimist = max(lies, key=lambda lie: lie[0], default=no_lie)
    pessimist = max(lies, key=lambda lie: lie[1], default=no_lie)

    return dict(
        truth_best=truth_best, truth_worst=truth_worst,
        lie_best=optimist[0], lie_best_report=optimist[2],
        lie_worst=pessimist[1], lie_worst_report=pessimist[2],
        truth_regime="/".join(sorted({regime(game, e, player) for e in truth_eqs})),
    )
