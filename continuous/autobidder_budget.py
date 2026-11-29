
from collections import defaultdict
import numpy as np

class AutobiddingBudget:
    # a valuation should look like this:
    ## [20, 1, 24, 30]
    ## and intervals should be of the same length
    ## and represent the length of each interval, e.g
    ## [0.1, 0.2, 0.3, 0.4] --> sum to 1 (the stop points
    ## are 0.1, 0.3, 0.6, 1.0)

    def __init__(self, n_players, valuations, budgets, intervals, cap = 1.0):
        self.n_players = n_players
        self.valuations = valuations
        self.budgets = budgets
        v = np.array(valuations, dtype=float)

        ratios = v[1]/v[0]
        idx = np.argsort(ratios, kind="stable")
        self.ratios = ratios[idx]
        self.valuations = v[:, idx]
        self.intervals = np.array(intervals, dtype=float)[idx]
        self.cap = cap

    ## we define the rule as:
    # sort the intervals based on increasing value of h = v2/v1
    # the cut is made at where mu1/mu2 = v2/v1, anything before that
    # belongs to adv 1, and anything after that before to adv 2

    ## we compute the cost and value gained by player 1 given a
    ## value r
    def compute_prefix(self, r):
        cost = 0
        value = 0
        i = 0

        while r > 1e-12 and i < len(self.intervals):
            if r >= self.intervals[i]:
                cost += self.valuations[1][i]
                value += self.valuations[0][i]
                r -= self.intervals[i]
                i+=1
            else:
                cost += self.valuations[1][i]*r/self.intervals[i]
                value += self.valuations[0][i]*r/self.intervals[i]
                r = 0

        return value, cost


    def compute_suffix(self, r):
        i = len(self.intervals) - 1
        stop = r
        r = float(np.sum(self.intervals))

        cost, value = 0, 0

        while i >= 0 and r - self.intervals[i] >= stop:
            cost += self.valuations[0][i]
            value += self.valuations[1][i]
            r -= self.intervals[i]
            i -= 1

        if i >=0 and r > stop:
            cost += self.valuations[0][i]*(r - stop)/self.intervals[i]
            value += self.valuations[1][i]*(r - stop)/self.intervals[i]

        return value, cost

    def case_2(self):
        starts   = np.concatenate([[0], np.cumsum(self.intervals)])          # r at each boundary
        S_bounds = np.concatenate([np.cumsum(self.valuations[0][::-1])[::-1], [0]])  # S at each boundary

        if self.budgets[1] > S_bounds[0]:
            pass
        else:
            r = np.interp(self.budgets[1], S_bounds[::-1], starts[::-1])
            k = min(np.searchsorted(starts, r, side="right") - 1, len(self.ratios) - 1)
            mu2 = 1.0/self.ratios[k]
            if mu2 <= self.cap + 1e-12 and mu2*self.compute_prefix(r)[1] <= self.budgets[0] + 1e-9:
                return (r, 1.0, mu2)
            return None

    ## mu2 = 1, and adv 1 exhausts their budget
    ## so B1 = mu2*prefix(r) = prefix(r) --> we interpolate to
    ## find the point r where the piecewise-linear graph of valuation
    ## of adv 2 is exactly at B1
    ## this was the same for case 2

    def case_3(self):
        starts = np.concatenate([[0], np.cumsum(self.intervals)])
        P_bounds = np.concatenate([[0], np.cumsum(self.valuations[1])])

        if self.budgets[0] > P_bounds[-1]:
            pass
        else:
            r = np.interp(self.budgets[0], P_bounds, starts)
            k = min(np.searchsorted(starts, r, side="right") - 1, len(self.ratios) - 1)
            mu1 = self.ratios[k]
            if mu1 <= self.cap + 1e-12 and mu1*self.compute_suffix(r)[1] <= self.budgets[1] + 1e-9:
                return (r, mu1, 1.0)
            return None

    def case_4(self):
        cut = float(np.sum(self.intervals))
        for i, ratio in enumerate(self.ratios):
            if ratio >= 1:
                cut = float(np.sum(self.intervals[:i]))
                break

        if self.compute_prefix(cut)[1] <= self.budgets[0] + 1e-9 and self.compute_suffix(cut)[1] <= self.budgets[1] + 1e-9:
            return (cut, 1.0, 1.0)
        return None

    def case_1(self):
        ## we loop through values of r to check if it satisfies 3 conditions:
        ##  - budget 1 exhausted (b1 = mu2*prefix(r))
        ##  - budget 2 exhausted (b2 = mu1*suffix(r))
        ##  - r is actually where the cut happens (v2/v1 = mu1/mu2)
        valid_cuts = []
        starts = np.concatenate([[0], np.cumsum(self.intervals)])

        for i in range(len(self.ratios)):
            v1 = self.valuations[0][i]
            v2 = self.valuations[1][i]

            prefix_i = self.compute_prefix(starts[i])[1]
            suffix_i = self.compute_suffix(starts[i+1])[1]

            s = (self.ratios[i]*self.budgets[0]*(suffix_i + v1) - self.budgets[1]*prefix_i)/(self.budgets[1]*v2 + self.ratios[i]*self.budgets[0]*v1)

            if  0<s<1:
                cut = starts[i] + s*self.intervals[i]
                mu2 = self.budgets[0]/self.compute_prefix(cut)[1]
                mu1 = self.budgets[1]/self.compute_suffix(cut)[1]

                if mu1 <= self.cap + 1e-12 and mu2 <= self.cap + 1e-12:
                    valid_cuts.append((cut, mu1, mu2))

        ## to implement: check cuts at boundaries

        return valid_cuts

    def solve_equilibria(self):
        cuts = []
        cuts.extend(self.case_1())
        for c in (self.case_2(), self.case_3(), self.case_4()):
            if c is not None:
                cuts.append(c)

        if len(cuts) == 0:
            return None

        payoffs = [[0,float('inf')], [0,float('inf')]]

        for r, mu1, mu2 in cuts:
            adv_1_v, adv_1_c = self.compute_prefix(r)
            adv_2_v, adv_2_c = self.compute_suffix(r)
            payoffs[0][0] = max(payoffs[0][0], adv_1_v - mu2*adv_1_c)
            payoffs[1][0] = max(payoffs[1][0], adv_2_v - mu1*adv_2_c)
            payoffs[0][1] = min(payoffs[0][1], adv_1_v - mu2*adv_1_c)
            payoffs[1][1] = min(payoffs[1][1], adv_2_v - mu1*adv_2_c)

        return payoffs
