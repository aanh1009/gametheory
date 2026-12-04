"""Independent checks of continuous.equilibrium.

Soundness: every returned outcome is consistent with the bids, feasible, follows the
pacing convention, and is a best response (an LP over all fractional allocations at the
opponent's second-price bids). Completeness: a brute-force search along every
cut/ratio path finds no equilibrium that find_equilibria misses.

Scale up with:  EQ_CHECK_INSTANCES=300 pytest tests/test_equilibrium_independent.py
"""
import os
from itertools import product

import numpy as np
import pytest
from scipy.optimize import brentq, linprog

from continuous.equilibrium import find_equilibria
from continuous.model import INF, Advertiser, Game, Market, random_market

N_INSTANCES = int(os.environ.get("EQ_CHECK_INSTANCES", 5))  # per setting; the full run used 150
FULL = N_INSTANCES >= 50
REL = 1e-6
OBJECTIVES = ["utility", "value"]
CONSTRAINTS = ["budget", "tcpa", "both"]


def close(a, b, rel=REL):
    return abs(a - b) <= rel * max(abs(a), abs(b)) + 1e-13


# ---------- soundness ----------

def adv1_share(market, r):
    """Fraction of each piece won by advertiser 1 when it wins [0, r); one row per cut if r is an array."""
    starts = np.concatenate([[0.0], np.cumsum(market.widths)])
    share = np.clip((np.asarray(r)[..., None] - starts[:-1]) / market.widths, 0.0, 1.0)
    return np.where(share > 1 - 1e-9, 1.0, np.where(share < 1e-9, 0.0, share))  # rounding in the cumsum


def player_view(game, out, i):
    """(share won, own values, price per piece if i outbids the opponent)."""
    m = game.market
    x = adv1_share(m, out.r)
    share = x if i == 0 else 1 - x
    own, opp = (m.v1, m.v2) if i == 0 else (m.v2, m.v1)
    return share, own, out.mu[1 - i] * opp


def value_and_pay(game, out, i):
    share, own, opp_price = player_view(game, out, i)
    value = share @ own
    pay = share @ opp_price
    return value, pay


def spa_best_response(own, price, adv, objective):
    """Best payoff over ALL fractional allocations at the opponent's prices."""
    gain = own - price if objective == "utility" else own
    rows, rhs = [], []
    if adv.budget < INF:
        rows.append(price)
        rhs.append(adv.budget)
    if adv.tcpa < INF:
        rows.append(price - adv.tcpa * own)
        rhs.append(0.0)
    res = linprog(-gain, A_ub=rows or None, b_ub=rhs or None, bounds=(0, 1), method="highs")
    assert res.status == 0, res.message
    return -res.fun


def blocked(game, out, i, value, pay):
    """The pacing convention: a bidder below the cap must have a binding constraint."""
    adv = game.advertisers[i]
    if adv.budget < INF and close(pay, adv.budget):
        return True
    if adv.tcpa == INF or not close(pay, adv.tcpa * value):
        return False
    # the next query must cost more than the target, else winning it keeps tCPA satisfied
    share, own, price = player_view(game, out, i)
    unwon = share < 1 - 1e-9
    marginal = (price[unwon] / own[unwon]).min() if unwon.any() else INF
    return marginal > adv.tcpa * (1 + REL)


def problems(game, out):
    """Reasons `out` is not an equilibrium; empty if it is one."""
    m, mu, errs = game.market, out.mu, []
    if min(mu) <= 0 or max(mu) > game.cap * (1 + REL):
        errs.append(f"mu out of range {mu}")

    bid1, bid2 = mu[0] * m.v1, mu[1] * m.v2
    lead = (bid1 - bid2) / np.maximum(bid1, bid2)
    x = adv1_share(m, out.r)
    if np.any((x > 1e-9) & (lead < -REL)) or np.any((x < 1 - 1e-9) & (lead > REL)):
        errs.append("allocation does not follow the bids")

    for i, adv in enumerate(game.advertisers):
        value, pay = value_and_pay(game, out, i)
        if not (close(value, out.value[i]) and close(pay, out.pay[i])):
            errs.append(f"adv {i}: reported value/pay {out.value[i]}/{out.pay[i]} != {value}/{pay}")
        if pay > adv.budget * (1 + REL) + 1e-13:
            errs.append(f"adv {i}: over budget")
        if adv.tcpa < INF and pay > adv.tcpa * value * (1 + REL) + 1e-13:
            errs.append(f"adv {i}: violates tCPA")
        if mu[i] < game.cap * (1 - REL) and not blocked(game, out, i, value, pay):
            errs.append(f"adv {i}: below cap but not blocked")
    if errs:
        return errs  # skip the best-response LPs

    for i, adv in enumerate(game.advertisers):
        value, pay = value_and_pay(game, out, i)
        share, own, price = player_view(game, out, i)
        payoff = value - pay if game.objective == "utility" else value
        best = spa_best_response(own, price, adv, game.objective)
        if best > payoff + REL * max(own.sum(), 1e-12):
            errs.append(f"adv {i}: payoff {payoff:.9g} < best response {best:.9g}")
    return errs


# ---------- completeness ----------

def tie_runs(m):
    """(h, r_lo, r_hi) for each run of consecutive pieces with the same ratio h."""
    starts = np.concatenate([[0.0], np.cumsum(m.widths)])
    runs, i = [], 0
    while i < m.n:
        j = i
        while j + 1 < m.n and np.isclose(m.h[j + 1], m.h[i], rtol=1e-12, atol=0):
            j += 1
        runs.append((m.h[i], starts[i], starts[j + 1]))
        i = j + 1
    return runs


def pins(game, r, rho):
    """For each player, the mu2 at which each of its stopping reasons is exactly tight.

    mu1 = rho * mu2. Each player needs one tight reason (cap, budget or tCPA).
    """
    m, cap, (a1, a2) = game.market, game.cap, game.advertisers
    r, rho = np.broadcast_arrays(np.atleast_1d(r).astype(float), np.atleast_1d(rho).astype(float))
    x = adv1_share(m, r)
    v1_won, v2_lost = x @ m.v1, x @ m.v2              # adv 1's value, adv 2's value in adv 1's region
    v1_lost, v2_won = m.v1.sum() - v1_won, m.v2.sum() - v2_lost
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = dict(cap=cap / rho, budget=a1.budget / v2_lost, tcpa=a1.tcpa * v1_won / v2_lost)
        p2 = dict(cap=cap + 0 * rho, budget=a2.budget / (rho * v1_lost), tcpa=a2.tcpa * v2_won / (rho * v1_lost))
    return p1, p2


def roots_along(f, grid):
    """Roots of f on a 1-D grid: sign changes refined by brentq, plus near-zero grid points."""
    vals = f(grid)
    found = [g for g, v in zip(grid, vals) if np.isfinite(v) and abs(v) < 1e-9]
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
            try:
                found.append(brentq(lambda t: f(np.array([t]))[0], a, b, xtol=1e-15, rtol=1e-13))
            except ValueError:  # the sign flipped only through rounding
                found.append(a if abs(fa) < abs(fb) else b)
    return found, np.sum(np.isfinite(vals) & (np.abs(vals) < 1e-9))


def unit_grid(n=300):
    edge = np.array([0, 1e-12, 1e-9, 1e-6, 1e-4, 1e-3])
    return np.unique(np.concatenate([edge, np.linspace(0, 1, n), 1 - edge]))


def search_paths(m):
    """Tie segments (rho fixed at a run's h, the cut r moves inside the run) and
    gaps between runs (r fixed at a boundary, rho moves between the two ratios)."""
    runs = tie_runs(m)
    paths = [("r", h, lo + (hi - lo) * unit_grid()) for h, lo, hi in runs]
    ratios = [h for h, _, _ in runs]
    cuts = [lo for _, lo, _ in runs] + [runs[-1][2]]
    for k in range(len(runs) + 1):
        lo = ratios[k - 1] if k > 0 else ratios[0] * 1e-9
        hi = ratios[k] if k < len(runs) else ratios[-1] * 1e9
        paths.append(("rho", cuts[k], np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * unit_grid())))
    return paths


def wins_nothing(game, r):
    """Players whose tCPA holds trivially (0 <= T * 0) because they win nothing at cut r."""
    end = game.market.widths.sum()
    return [r <= 0 and game.advertisers[0].tcpa < INF, r >= end and game.advertisers[1].tcpa < INF]


def brute_force_equilibria(game):
    """Every equilibrium found by root-finding, along every search path, the
    condition 'one tight reason per player'. Returns (outcomes, continuum_flag)."""
    candidates, free_samples, continuum = [], [], False
    for kind, fixed, grid in search_paths(game.market):
        def point(t):
            return (fixed, t) if kind == "rho" else (t, fixed)

        def gap(pa, ka, pb, kb):
            def f(t):
                p = pins(game, *point(t))
                with np.errstate(divide="ignore", invalid="ignore"):
                    return np.log(p[pa][ka]) - np.log(p[pb][kb])
            return f

        p = pins(game, *point(grid))
        pairs = [(0, a, 1, b) for a, b in product(p[0], p[1])]
        # a player that wins nothing is always tCPA-tight, so the other player needs two tight reasons
        free_players = wins_nothing(game, fixed) if kind == "rho" else [False, False]
        for free, other in zip(free_players, (1, 0)):
            if free:
                pairs += [(other, a, other, b) for a, b in product(p[other], p[other]) if a < b]
                # one tight reason for the other player leaves a whole curve of equilibria: sample it
                for k, t in product(p[other], grid[::40]):
                    r, rho = point(t)
                    mu2 = pins(game, r, rho)[other][k][0]
                    free_samples.append((r, rho * mu2, mu2))
        for pa, ka, pb, kb in pairs:
            if not (np.isfinite(p[pa][ka]).any() and np.isfinite(p[pb][kb]).any()):
                continue
            roots, n_zero = roots_along(gap(pa, ka, pb, kb), grid)
            continuum |= n_zero > 3
            for t in roots:
                r, rho = point(t)
                mu2 = pins(game, r, rho)[pa][ka][0]
                candidates.append((r, rho * mu2, mu2))

    eqs = verified(game, candidates)
    samples = verified(game, free_samples)
    return eqs + samples, continuum or bool(samples)


def verified(game, candidates):
    eqs = []
    for r, mu1, mu2 in candidates:
        if not (0 < mu1 < 1e12 and 0 < mu2 < 1e12):  # also drops nan; the LP solver rejects huge prices
            continue
        out = game.outcome(r, mu1, mu2)
        if not any(same(out, e) for e in eqs) and not problems(game, out):
            eqs.append(out)
    return eqs


def on_free_path(game, out):
    """Outcome where a player wins nothing: mu along that path is a continuum, so any sample is fine."""
    return any(wins_nothing(game, out.r))


def same(a, b, rel=1e-5):
    return abs(a.r - b.r) <= 1e-7 and all(abs(x - y) <= rel * max(abs(x), abs(y)) for x, y in zip(a.mu, b.mu))


# ---------- instances ----------

def make_advertisers(rng, market, objective, constraint):
    totals = market.v1.sum(), market.v2.sum()
    if objective == "utility":
        budgets = np.exp(rng.uniform(np.log(0.02), np.log(1.5), 2)) * totals
        targets = rng.uniform(0.1, 1.2, 2)
    else:
        budgets = np.exp(rng.uniform(np.log(0.05), np.log(5), 2)) * totals
        targets = rng.uniform(0.2, 4.0, 2)
    use_b, use_t = constraint in ("budget", "both"), constraint in ("tcpa", "both")
    return tuple(Advertiser(float(b) if use_b else INF, float(t) if use_t else INF)
                 for b, t in zip(budgets, targets))


def random_instance(seed, objective, constraint):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    if rng.random() < 0.5:
        market = random_market(rng, n, float(rng.choice([0.0, 0.3, 0.7, 0.95])))
    else:  # unequal widths
        v = np.exp(rng.standard_normal((2, n)))
        market = Market(v[0], v[1], rng.dirichlet(np.ones(n)))
    return Game(market, make_advertisers(rng, market, objective, constraint), objective)


def edge_instances():
    games = []
    v = np.array([1.0, 2.0, 0.5, 3.0])
    markets = {
        "all ratios equal": Market(v, 2 * v),
        "two equal ratios": Market([1, 2, 1, 4], [2, 4, 1, 1]),
        "h exactly 1": Market([1, 2, 1, 3], [0.5, 2, 3, 1]),
        "tiny piece": Market([1, 2, 3], [3, 1, 2], [1e-6, 0.5, 0.5 - 1e-6]),
        "unequal widths": Market([5, 1, 2, 2], [1, 5, 3, 1], [0.1, 0.6, 0.2, 0.1]),
    }
    budgets = [(1e-6, 1e-6), (1e6, 1e6), (1e-6, 1e6), (0.5, 0.8), (2.0, 3.0)] if FULL else [(1e-6, 1e6), (0.5, 0.8)]
    targets = [(INF, INF), (0.5, 0.8), (2.0, 1.5)] if FULL else [(INF, INF), (0.5, 0.8)]
    for (name, market), b, t, objective in product(markets.items(), budgets, targets, OBJECTIVES):
        advs = (Advertiser(b[0], t[0]), Advertiser(b[1], t[1]))
        games.append((name, Game(market, advs, objective)))
    return games


def describe(game):
    m = game.market
    return (f"{game.objective} v1={m.v1.round(6).tolist()} v2={m.v2.round(6).tolist()} "
            f"w={m.widths.round(6).tolist()} advs={game.advertisers}")


def payoff_outside_range(game, found, brute):
    """Brute-force equilibria whose payoff for some player lies outside the range find_equilibria reports."""
    outside = []
    for i in (0, 1):
        pays = [o.payoff(i, game.objective) for o in found]
        tol = REL * max(game.market.v1.sum(), game.market.v2.sum())
        for b in brute:
            p = b.payoff(i, game.objective)
            if not pays or not min(pays) - tol <= p <= max(pays) + tol:
                outside.append((i, p, (min(pays), max(pays)) if pays else None, b))
    return outside


def audit(game):
    """(unsound outputs, missed equilibria, unmatched outputs, payoffs outside the reported range, continuum)."""
    found = find_equilibria(game)
    unsound = [(o, problems(game, o)) for o in found if problems(game, o)]
    brute, continuum = brute_force_equilibria(game)
    missed = [b for b in brute if not any(same(b, o) for o in found)]
    unmatched = [o for o in found if not any(same(o, b) for b in brute) and not on_free_path(game, o)]
    # selection convention: a player who wins nothing bids up to the tie, so the other
    # points on its free path are valid but not selected, and are not compared on payoff
    selected = [b for b in brute if not on_free_path(game, b)]
    return unsound, missed, unmatched, payoff_outside_range(game, found, selected), continuum


# ---------- tests ----------

def outcomes(v1, v2, widths, budgets, objective="utility"):
    game = Game(Market(v1, v2, widths), tuple(Advertiser(b) for b in budgets), objective)
    return game, find_equilibria(game)


REGRESSIONS = [
    (([10, 1], [1, 10], [.5, .5], (0.5, 0.5), "utility"),
     [(0.275, 0.0909, 0.9091), (0.5, 0.5, 0.5), (0.725, 0.9091, 0.0909)]),
    (([20, 1, 24, 30], [10, 8, 6, 30], [.25] * 4, (4, 6), "utility"),
     [(0.415, 0.1587, 0.3175), (0.5, 0.1935, 0.25), (0.5233, 0.2128, 0.2128)]),
    (([2.1, 40, 30, 20], [1, 20, 25, 100], [.25] * 4, (20, 49), "value"), [(0.4042, 0.75, 1.5)]),
    (([2.1, 40, 30, 20], [1, 20, 25, 100], [.25] * 4, (10, 49), "value"), [(None, 0.6413, 1.2826)]),
]


@pytest.mark.parametrize("args, expected", REGRESSIONS)
def test_hand_checked_equilibria(args, expected):
    game, found = outcomes(*args)
    assert len(found) == len(expected)
    for out, (r, mu1, mu2) in zip(found, expected):
        assert r is None or out.r == pytest.approx(r, abs=1e-4)
        assert out.mu == pytest.approx((mu1, mu2), abs=1e-4)
        assert not problems(game, out)
    brute, _ = brute_force_equilibria(game)
    assert len(brute) == len(expected)


def assert_clean(game):
    unsound, missed, unmatched, outside, continuum = audit(game)
    assert not unsound, unsound
    assert not outside, outside
    # a continuum of equilibria is reported by its end points, so interior samples may be "missed"
    assert continuum or not missed, missed
    assert continuum or not unmatched, unmatched


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("constraint", CONSTRAINTS)
def test_random_instances(objective, constraint):
    failures = []
    for seed in range(N_INSTANCES):
        game = random_instance(seed, objective, constraint)
        try:
            assert_clean(game)
        except AssertionError as err:
            failures.append((seed, describe(game), str(err)[:500]))
    assert not failures, failures[:3]


@pytest.mark.parametrize("name, game", edge_instances(), ids=lambda x: x if isinstance(x, str) else "")
def test_edge_cases(name, game):
    assert_clean(game)
