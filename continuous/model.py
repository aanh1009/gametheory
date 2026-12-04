from dataclasses import dataclass, replace

import numpy as np

INF = float("inf")


@dataclass(frozen=True)
class Advertiser:
    budget: float = INF
    tcpa: float = INF  # spend must stay <= tcpa * value won


class Market:

    # given 2 arrays of valuations of the bidders, e.g.
    ##  - v1 = [20, 30, 40, 50, 60], means that v1's valuation of the interval
    ##    [0, 0.2] is 20, [0.2, 0.4] is 30, [0.4, 0.6] is 40. 
    ##  per the paper, we are going to sort the intervals by ascending value of v2/v1
    ##  and thus the problem is reduced to finding a value r in [0,1] to "cut" the
    ##  cake, and everything before r belongs to bidder 1, 
    ##  while everything after belongs to bidder 2

    def __init__(self, v1, v2, widths=None):
        v1, v2 = np.asarray(v1, float), np.asarray(v2, float)
        widths = np.full(len(v1), 1 / len(v1)) if widths is None else np.asarray(widths, float)
        
        # sort the intervals
        order = np.argsort(v2 / v1, kind="stable")
        self.v1, self.v2, self.widths = v1[order], v2[order], widths[order]
        self.h = self.v2 / self.v1
        self.starts = np.concatenate([[0.0], np.cumsum(self.widths)])

        # cumulative valuations of each bidder over the intervals
        # e.g. [20, 30, 40, 50, 60] becomes [20, 50, 90, 140, 200]
        self.cum1 = np.concatenate([[0.0], np.cumsum(self.v1)])
        self.cum2 = np.concatenate([[0.0], np.cumsum(self.v2)])

        self.total1, self.total2 = self.cum1[-1], self.cum2[-1]

    @property
    def n(self):
        return len(self.v1)

    ## at a point r that you make the cut, calculate the value and cost 
    ## of all the queries of r, which become properties of the first bidder
    def prefix(self, r):
        """(adv 1 value, adv 2 value) of the queries in [0, r)."""
        return float(np.interp(r, self.starts, self.cum1)), float(np.interp(r, self.starts, self.cum2))

    ## same as above, calculate the value and prie the
    ## second bidder has to pay
    def suffix(self, r):
        """(adv 1 value, adv 2 value) of the queries in [r, end]."""
        a, b = self.prefix(r)
        return self.total1 - a, self.total2 - b

## calculate payoff based on objective - either value or utility, would be useful for comparison
@dataclass(frozen=True)
class Outcome:
    r: float
    mu: tuple
    value: tuple
    pay: tuple

    def payoff(self, i, objective):
        return self.value[i] - self.pay[i] if objective == "utility" else self.value[i]


@dataclass(frozen=True)
class Game:
    """Second-price auction on every query. objective: "utility" (value - payment) or "value"."""
    market: Market
    advertisers: tuple
    objective: str = "utility"

    ## this is the cap for mu. 
    ## bidding with a multiplier >1 might make you win queries you value
    ## less than your bid, and you pay them --> negative utility on the item
    ## so we assume utility-maxxing players do not let mu > 1

    ## the paper does not specify anything about mu for the budget constraint
    ## but theoretically, as long as it does not go beyond their budget, 
    ## mu > 1 should be fine
    @property
    def cap(self):
        # A utility maximizer never bids above value; a value maximizer has no such limit.
        return 1.0 if self.objective == "utility" else INF

    ## to swap out a bidder's report of their budget/tcpa
    ## to re-run the game when there's lying
    def with_report(self, player, advertiser):
        reports = list(self.advertisers)
        reports[player] = advertiser
        return replace(self, advertisers=tuple(reports))

    ## calculate payoff after the cut has been made
    def outcome(self, r, mu1, mu2):
        own1, opp1 = self.market.prefix(r)   # adv 1's region
        opp2, own2 = self.market.suffix(r)   # adv 2's region
        pay = (mu2 * opp1, mu1 * opp2)        # each pays the loser's bid
        return Outcome(float(r), (float(mu1), float(mu2)), (own1, own2), pay)


## used for tests only, to generate separate data when experimenting
def random_market(rng, n_pieces=100, rho=0.0, sigma=1.0):
    """Lognormal values; rho is the correlation of the two advertisers' log-values."""
    common = rng.standard_normal(n_pieces)
    own = rng.standard_normal((2, n_pieces))
    logs = sigma * (np.sqrt(rho) * common + np.sqrt(1 - rho) * own)
    v = np.exp(logs) / n_pieces
    return Market(v[0], v[1])
