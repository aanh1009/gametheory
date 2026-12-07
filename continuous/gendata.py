# This file contains functions to generate data 
import numpy as np
import csv
import json
import os

def gen_data_budget(filename="data/budget_constraints.csv", num_instance=100, num_intervals=100,
                    lower_valuation=1, upper_valuation=100, seed=42, overwrite=False):
    
    # Skip if the file already exists
    if os.path.exists(filename) and not overwrite:
        print(f"{filename} already exists, skipping generation")
        return filename

    # Create the folder if needed
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)

    rng = np.random.default_rng(seed)

    with open(filename, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["widths", "v1_mass", "v2_mass", "B1", "B2"])

        for _ in range(num_instance):
            # Random interval widths (positive, sum to 1)
            widths = rng.dirichlet(np.ones(num_intervals))

            # Uniform valuations
            d1 = rng.uniform(lower_valuation, upper_valuation, num_intervals)
            d2 = rng.uniform(lower_valuation, upper_valuation, num_intervals)

            v1 = d1 * widths 
            v2 = d2 * widths 

            # Budgets: fraction of the RIVAL's total value
            B1 = rng.uniform(0.01, 1) * np.sum(v2)
            B2 = rng.uniform(0.01, 1) * np.sum(v1)

            wr.writerow([json.dumps(widths.tolist()),
                         json.dumps(v1.tolist()),
                         json.dumps(v2.tolist()),
                         B1, B2])

    print(f"Wrote {num_instance} instances to {filename}")
    return filename


if __name__ == "__main__":
    gen_data_budget(overwrite=True)