## input to take in: number of players, numer of queries, each person's valuation, type of constraint, constraint values
## steps to take:
##   - a function that runs tiny steps to check for: budget constraint and equilibrium using provided multipliers
##   - for each set of multipliers, calculate the bids, whoever wins each item, the price they need to pay (this fails if exceeded)
##   - return the first equilibrium/all equilibriums
from collections import defaultdict
from itertools import product
import copy

EPS = 1e-9

class AutobiddingTcpa:
    def __init__(self, n_players: int, n_queries: int, valuations: list[list], tcpas: list[int], mu_cap: float = 1.0):
        self.n_players = n_players
        self.n_queries = n_queries
        self.valuations = valuations
        self.tcpas = tcpas
        self.mu_cap = mu_cap

    ## given the multipliers, check who wins, and check if it exceeds budget constraint
    def bid_outcome(self, multipliers: list[float]):
        ## check budget first
        winning_bids= []

        for i in range(self.n_queries):
            highest_bid = 0
            second_highest = 0
            winner = None
            for j in range(self.n_players):
                bid = self.valuations[j][i]*multipliers[j]
                if bid > highest_bid:
                    second_highest = highest_bid
                    highest_bid = bid
                    winner = j
                elif bid > second_highest:
                    second_highest = bid

            winning_bids.append((i, highest_bid, second_highest, winner))

        values = [[0, 0] for _ in range(self.n_players)]
        for i, _, second_highest, winner in winning_bids:
            if winner is not None:
                values[winner][0] += self.valuations[winner][i]
                values[winner][1] += second_highest

        return winning_bids, values

    def check_equilibrium(self, multipliers: list[float]):
        ## need to check if changing the multipiers would improve without exceeding
        ## the budget

        ## for each person, loop through the items that they did not win,
        ## check if they change , would
        ## that excceed their budget?

        out, values = self.bid_outcome(multipliers=multipliers)
        for i in range(len(values)):
            if values[i][1] > self.tcpas[i]*values[i][0] + EPS:
                return False

        for i in range(self.n_players):
            losses = [win for win in out if win[3] != i]

            thresholds = {0.0, self.mu_cap}
            for j in range(len(losses)):
                if self.valuations[i][losses[j][0]] != 0:
                    threshold = losses[j][1] / self.valuations[i][losses[j][0]]
                    if 0 <= threshold <= self.mu_cap:
                        thresholds.add(threshold)

            points = sorted(thresholds)
            candidates = points + [
                (left + right) / 2
                for left, right in zip(points, points[1:])
            ]
            for new_mu in candidates:
                new_mus = list(multipliers)
                new_mus[i] = new_mu
                new_wins, new_values = self.bid_outcome(new_mus)
                if new_values[i][1] <= self.tcpas[i]*new_values[i][0] + EPS and new_values[i][0] - new_values[i][1] > values[i][0] - values[i][1] + EPS:
                    return False

        return True

    ## find multipliers that form equilibria with a step
    ## of 0.01 for all players
    def find_equilibria(self, step = 0.01, on_candidate=None):
        grid = [k*step for k in range(round(self.mu_cap/step) + 1)]
        for candidate in product(grid, repeat=self.n_players):
            multipliers = list(candidate)
            is_equilibrium = self.check_equilibrium(multipliers)
            if on_candidate is not None:
                on_candidate(multipliers.copy(), is_equilibrium)
            if is_equilibrium:
                yield multipliers

    ## check across all equilibria to see if there's an
    ## equilibria that improves any person's value

    ## this is the intuition behind the non-AICness of autobidding:
    ## a generous constraint (budget) allows for worse payoffs,
    ## so people are incentivized to cheat (under some conditions)
    def check_best_worst_outcome(self, step):
        best_worst_outcomes = [[0, float('inf')] for _ in range(self.n_players)]
        equilibria = list(self.find_equilibria(step=step))
        if len(equilibria) == 0:
            return None

        for multipliers in equilibria:
            _, out = self.bid_outcome(multipliers=multipliers)
            for i in range(self.n_players):
                best_worst_outcomes[i][0] = max(best_worst_outcomes[i][0], out[i][0] - out[i][1])
                best_worst_outcomes[i][1] = min(best_worst_outcomes[i][1], out[i][0] - out[i][1])

        return best_worst_outcomes

## for each person, run the game with all budget values under their real value
## check if it can improve it for them

## here, we are focusing mainly on underreports
def check_deviation_incentive(n_players, n_queries, valuations, tcpas, mu_cap, step):
    game = AutobiddingTcpa(n_players=n_players, n_queries=  n_queries, valuations= valuations, tcpas=tcpas, mu_cap=mu_cap)
    base_best_worst = game.check_best_worst_outcome(step= step)
    if base_best_worst is None:
        return None
    report = defaultdict(lambda: {"base_best": 0, "base_worst": 0, "underreport_best": [0, None], "underreport_worst": [0, None]})

    for i in range(n_players):
        report[i]["base_best"] = base_best_worst[i][0]
        report[i]["base_worst"] = base_best_worst[i][1]

    ## assuming no one would go tcpa above 1 (meaning they are buying things)
    ## at a higher price than their valuation of them
    for i in range(game.n_players):
        for j in [k * 0.02 for k in range(round(game.tcpas[i] / 0.02))]:            
            new_tcpas = list(game.tcpas)
            new_tcpas[i] = j
            new_game = AutobiddingTcpa(n_players=n_players, n_queries= n_queries, valuations= valuations, tcpas=new_tcpas, mu_cap= mu_cap)
            new_best_worst = new_game.check_best_worst_outcome(step=step)

            if new_best_worst is not None:
                if new_best_worst[i][0] > report[i]["underreport_best"][0]:
                    report[i]["underreport_best"][0] = new_best_worst[i][0]
                    report[i]["underreport_best"][1] = j
                if new_best_worst[i][1] > report[i]["underreport_worst"][0]:
                    report[i]["underreport_worst"][0] = new_best_worst[i][1]
                    report[i]["underreport_worst"][1] = j

    return report



## will have 1 - 2 more classes that implement the new criteria

def test_1():
    print(check_deviation_incentive(n_players=2, n_queries=3, valuations=[[40, 30, 20], [10, 13, 100]],
                          tcpas=[0.6, 0.7], mu_cap=1.0, step=0.01))

def run_tests():
    test_1()

if __name__ == "__main__":
    run_tests()
