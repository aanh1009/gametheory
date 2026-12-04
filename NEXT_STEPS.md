# Next steps: generating the simulation results


Parameters to be fed in for each simulation, all SPA:

1. Budget, utility:
   - Each row has:
      + A budget tightness variable (definition: the game calculates how much each person would spend if they bid their full valuation (mu = 1), and we constrain their budget to be a multiple of that spending)
      + N number of valuations (each for an interval)
      + N intervals (optional, divided equally if not specified)
   
   - Generate about 100 - 200 rows like that

2. Budget + tCPA, utility:
   - Each row has:
      + Budget tightness --> helps define budget (as above)
      + tCPA  tightness --> we calculate the ratios you'll get by bidding full --> constrain the tcpa based on that
      + valuations
      + intervals
      + a list of pairs of lied values: (a, b), where a is the budget value you lie, and b is the tcpa value you lie (1.0 means you're being honest on that constraint)
   -  Generate about 100 rows (this might be slower)

3. Intense competition, utility:
   - same as SPA but with another variable, rho (0 to 1), that controls how much the 2 bidders want the same intervals:
     their log-valuations are correlated with correlation rho across the intervals (random_market(rng, n_pieces, rho)).
      + rho = 0: independent tastes, little head-to-head competition
      + rho = 0.9: both mostly value the same intervals --> intense competition
     It is a statistical relationship across all intervals, not a fixed rule on each one.
   - e.g. rho in {0, 0.5, 0.9}, or a random rho per row (recorded) to plot the rate against it
