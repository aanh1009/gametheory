"""Exact equilibria of the two-advertiser continuous game.

Equilibrium
  1. each query goes to the higher bid mu_i * v_i; a tied piece may be split;
  2. every constraint holds;
  3. a bidder below the cap is blocked: raising its bid would break a constraint.
     Among bids with the same outcome, each bidder paces only as much as needed
     (a losing bidder bids up to the tie). This pins the otherwise free bid of a loser.

At the place the cut is made, either one of these 2 cases:
    - It cuts right in a middle of an interval, it means we get the exact ratio mu1/mu2 = v2/v1
    - It cuts at the boundary of 2 intervals i and i+1, it means the multipliers need to be
    such that bidder 1 wins everything from i backwards and bidder 2 wins everything onward from i+1.

In case 1, we need to solve equations to find r that creates mu1 and mu2 such that it satisfies mu1/mu2 = v2/v1.
Meanwhile, in case 2, we just need to check which interval starts , if set to be the cut, would create mu1 and mu2
that constitute an equilibrium.
"""
from itertools import product

import numpy as np

from .model import INF

## tolerance for comparing floats: two numbers within 1e-7 (relative) of each other count as equal
TOL = 1e-7


## inside one interval, values won grow linearly as the cut moves through it,
## so we store each such quantity as a line: [value at the interval's start, change per unit of s]
## where s in [0, 1] is how far into the interval the cut is
def _line(constant, slope=0.0):
    return np.array([constant, slope], float)


## evaluate a line at position s
def _at(line, s):
    return line[0] + line[1] * s

# this is a helper that, when we get enough information (budget spent,
# a multiplier = 1, etc.), sets up a quadratic equation in s (where the cut is inside an interval)
# that can be solved by this
## only roots strictly between 0 and 1 are kept: s = 0 or 1 is a boundary, handled separately
def _roots_in_unit(coefs):
    """Real roots in (0, 1) of c0 + c1 s + c2 s^2."""
    c0, c1, c2 = coefs
    scale = max(abs(c0), abs(c1), abs(c2))
    if scale == 0:
        return []
    if abs(c2) <= 1e-12 * scale:
        roots = [-c0 / c1] if abs(c1) > 1e-12 * scale else []
    else:
        disc = c1 * c1 - 4 * c2 * c0
        if disc < 0:
            return []
        roots = [(-c1 + sign * np.sqrt(disc)) / (2 * c2) for sign in (1, -1)]
    return [s for s in roots if 1e-9 < s < 1 - 1e-9]


## a == b up to rounding error
def _close(a, b):
    return abs(a - b) <= TOL * max(abs(a), abs(b)) + 1e-12


## if bidder i raised its bid a little, which query would it win next, and what would
## that query cost per unit of value?
##  - bidder 1 expands rightwards: the next query is the interval at the cut, price mu2 * v2,
##    so price / value = mu2 * v2 / v1 = mu2 * h
##  - bidder 2 expands leftwards: price mu1 * v1, so price / value = mu1 / h
## if there is nothing left to win, the price is infinite
def _marginal_price_ratio(game, out, i):
    """Price / value of the next query player i would win by raising its bid."""
    m, (mu1, mu2), r = game.market, out.mu, out.r
    if i == 0:
        k = np.searchsorted(m.starts, r + 1e-12, side="right") - 1
        return mu2 * m.h[k] if k < m.n else INF
    k = np.searchsorted(m.starts, r - 1e-12, side="left") - 1
    return mu1 / m.h[k] if k >= 0 else INF


## the tcpa stops a bidder only if the next query costs MORE per unit of value than the target:
## buying it would push the average cost per value above the target.
## a next query at or below the target keeps the tcpa satisfied, so the bidder could still expand
def _tcpa_blocks(game, out, i):
    """Raising the bid would push spend above tcpa * value.

    Strict: extra queries priced at exactly the target keep the tCPA satisfied, so they don't block.
    """
    return _marginal_price_ratio(game, out, i) > game.advertisers[i].tcpa * (1 + TOL)


## the list of constraints that stop bidder i from winning more right now:
##  - budget: it has a budget and has spent all of it, so even a tiny extra query is unaffordable
##  - tcpa: its cost per value is exactly at the target AND the next query would push it over
## a constraint the bidder doesn't have (INF) is never listed
def binding(game, out, i):
    """Constraints of player i that stop it from winning more."""
    adv, pay, value = game.advertisers[i], out.pay[i], out.value[i]
    tags = []
    if adv.budget < INF and _close(pay, adv.budget):
        tags.append("budget")
    if adv.tcpa < INF and _close(pay, adv.tcpa * value) and _tcpa_blocks(game, out, i):
        tags.append("tcpa")
    return tags

## this returns what makes a bidder stop. it's one of these reasons:
##  - budget/tcpa: they exhausted their money/tcpa
##  - unconstrained: they reached mu = 1, so cannot bid higher even if they still have money
def regime(game, out, i):
    tags = binding(game, out, i)
    return "+".join(tags) if tags else "unconstrained"

## check if the outcome when applying a cut r is an equilbrium
def is_equilibrium(game, out):
    m, (mu1, mu2) = game.market, out.mu

    ## check 1: no multiplier goes <= 0 or above the cap (1 for utility, no cap for value)
    if min(mu1, mu2) <= 0 or max(mu1, mu2) > game.cap * (1 + TOL):
        return False

    ## bidder 1 outbids bidder 2 on an interval exactly when its ratio h = v2/v1 is below rho = mu1/mu2
    rho = mu1 / mu2
    left = m.starts[1:] <= out.r + 1e-12      # pieces won entirely by adv 1
    right = m.starts[:-1] >= out.r - 1e-12    # pieces won entirely by adv 2
    split = ~(left | right)

    ## check 2: every highest bidder of a query gets the query
    ##  - intervals given to bidder 1 need h <= rho, intervals given to bidder 2 need h >= rho
    ##  - an interval split by the cut must be an exact tie, h == rho
    if np.any(m.h[left] > rho * (1 + TOL)) or np.any(m.h[right] < rho * (1 - TOL)):
        return False
    if np.any(np.abs(m.h[split] - rho) > TOL * rho):
        return False


    for i, adv in enumerate(game.advertisers):
        pay, value = out.pay[i], out.value[i]

        ## check 3: no budget/tcpa is exceeded
        if pay > adv.budget * (1 + TOL) + 1e-12:
            return False
        if adv.tcpa < INF and pay > adv.tcpa * value + TOL * max(1.0, pay):
            return False

        ## check 4: no one can beneficially deviate: a bidder below its cap
        ## must be stopped by a binding constraint, otherwise it would raise its bid and win more
        if out.mu[i] < game.cap * (1 - TOL) and not binding(game, out, i):
            return False

    return True


## Regardless of which case the cut falls in (either inside a piece or
## at a boundary), when the cut is made that creates an equilibrium,
## it's either one of these cases for each
## bidder:
##  - the bidder has exhausted their budget (or is exactly at their tcpa)
##  - the bidder has reached the cap for their bidding multiplier

## if a bidder has some budget left and still has not reached their bidding cap yet
## they can always try to get a veryyy small piece with their money left, so
## it's not an equilbrium


## case 1: the cut is strictly inside interval i, so both bid the same there: mu1 = h * mu2.
## we look for the position s inside the interval (and the matching mu2) where each bidder
## has a reason to stop
def _interior_candidates(game, i):
    m, (adv1, adv2), cap = game.market, game.advertisers, game.cap
    h = m.h[i]

    ## values on bidder 1's side of the cut, [0, r): everything before interval i plus a share s of it
    ##  - own1: bidder 1's value of what it wins
    ##  - opp1: bidder 2's value of the same queries (bidder 1 pays mu2 times this)
    own1 = _line(m.cum1[i], m.v1[i])
    opp1 = _line(m.cum2[i], m.v2[i])

    ## values on bidder 2's side, [r, 1]: the total minus bidder 1's side
    ##  - opp2: bidder 1's value of what bidder 2 wins (bidder 2 pays mu1 times this)
    ##  - own2: bidder 2's value of what it wins
    opp2, own2 = _line(m.total1) - own1, _line(m.total2) - opp1

    spend1, spend2 = opp1, h * opp2

    ## as said above, when a bidder stops, it's because one of
    ## 3 reasons: they're out of money, they're at their tcpa, or they reached their mu cap

    ## each pair of reasons (one per bidder) allows an equation to be set up, which then allows
    ## s (the cut inside the interval) to be solved for. here, we build the set of reasons for that purpose.

    ## list of reason means: e.g. "bidder 1 out of money" and "bidder 2 bidding at mu2 = 1".
    ## each reason is stored as (a, c), meaning the equation mu2 * a(s) = c(s)

    reasons1, reasons2 = [], []
    if cap < INF:
        reasons1.append((_line(h), _line(cap)))          
        reasons2.append((_line(1.0), _line(cap)))
    if adv1.budget < INF:
        reasons1.append((spend1, _line(adv1.budget)))    # bidder 1 pays exactly its budget
    if adv2.budget < INF:
        reasons2.append((spend2, _line(adv2.budget)))
    if adv1.tcpa < INF:
        reasons1.append((spend1, adv1.tcpa * own1))      # bidder 1 pays exactly tcpa * its value
    if adv2.tcpa < INF:
        reasons2.append((spend2, adv2.tcpa * own2))

    ## here we solve for s based on the set up equations:
    ## both reasons give mu2, so c / a = d / b, i.e. c * b - d * a = 0, a quadratic in s.
    ## each root gives a candidate cut, and mu1, mu2 follow from it
    for (a, c), (b, d) in product(reasons1, reasons2):
        for s in _roots_in_unit(np.convolve(c, b) - np.convolve(d, a)):
            mu2 = _at(c, s) / _at(a, s) if _at(a, s) > 0 else _at(d, s) / _at(b, s)
            yield m.starts[i] + s * m.widths[i], h * mu2, mu2


## case 2: the cut is exactly at the start of interval k, so no interval is split.
## the position is known; we only need mu1 and mu2, and their ratio just has to sit
## between the ratios of the two neighbouring intervals (lo and hi)
def _boundary_candidates(game, k):
    """Cut exactly at the start of piece k: adv 1 wins pieces 0..k-1."""
    m, (adv1, adv2), cap = game.market, game.advertisers, game.cap

    r = m.starts[k]
    own1, opp1 = m.prefix(r)
    opp2, own2 = m.suffix(r)
    lo = m.h[k - 1] if k > 0 else 0.0
    hi = m.h[k] if k < m.n else INF

    # each player is at its cap, or its binding constraint pins the OTHER player's bid (it pays that bid)
    ## e.g. bidder 1's budget binding means mu2 * opp1 = budget1, so mu2 = budget1 / opp1
    mu1s, mu2s = [cap], [cap]
    if opp2 > 0:
        mu1s += [adv2.budget / opp2, adv2.tcpa * own2 / opp2]
    if opp1 > 0:
        mu2s += [adv1.budget / opp1, adv1.tcpa * own1 / opp1]
    # a player who wins nothing is blocked once the other bid prices it out of its tCPA
    if k == m.n:
        mu1s.append(adv2.tcpa * m.h[-1] * (1 + 1e-4))
    if k == 0:
        mu2s.append(adv1.tcpa / m.h[0] * (1 + 1e-4))

    ## drop candidates from constraints the bidders don't have (INF) or that make no sense (<= 0)
    mu1s = [x for x in mu1s if 0 < x < INF]
    mu2s = [x for x in mu2s if 0 < x < INF]

    ## try every combination of a mu1 candidate with a mu2 candidate
    pairs = list(product(mu1s, mu2s))

    pairs += [(ratio * mu2, mu2) for mu2 in mu2s for ratio in (lo, hi) if 0 < ratio < INF]
    pairs += [(mu1, mu1 / ratio) for mu1 in mu1s for ratio in (lo, hi) if 0 < ratio < INF]
    for mu1, mu2 in pairs:
        yield r, mu1, mu2


## we find all places to cut r that create an equilibrium:
##  - either a cut on any piece
##  - or a cut at the boundary of 2 pieces
## every candidate is checked by is_equilibrium; different candidates can land on the
## same equilibrium, so duplicates are removed (same r and same mu, up to rounding)
def find_equilibria(game):
    m = game.market
    candidates = [c for i in range(m.n) for c in _interior_candidates(game, i)]
    candidates += [c for k in range(m.n + 1) for c in _boundary_candidates(game, k)]

    found = {}
    for r, mu1, mu2 in candidates:
        out = game.outcome(r, mu1, mu2)
        if is_equilibrium(game, out):
            key = (round(r, 9), float(f"{mu1:.8g}"), float(f"{mu2:.8g}"))
            found.setdefault(key, out)
    return sorted(found.values(), key=lambda o: (o.r, o.mu))
