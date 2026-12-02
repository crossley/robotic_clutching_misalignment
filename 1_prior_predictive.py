"""Step 1: prior predictive checks (Supplementary Methods).

Simulates 2,000 datasets from each model's priors and summarises the
implied first-trial level, the trial-10/trial-1 ratio and extreme
values, so the priors can be checked for plausibility.

Output: results/prior_predictive.csv
"""

# model is imported first: it configures PyTensor
from model import OUTCOMES, RESULTS, build_model, load_data
import numpy as np
import pandas as pd
import pymc as pm


rows = []
for outcome, spec in OUTCOMES.items():
    d = load_data(outcome)
    with build_model(outcome, d, observed=False):
        prior = pm.sample_prior_predictive(2000, random_seed=20261130)["prior"]
    y = prior["y"].values.reshape(-1, len(d))
    sim = y if spec["counts"] else np.exp(y)
    level = np.exp(prior["a0"].values.ravel())
    ratio = np.exp(prior["b0"].values.ravel() * np.log(10))
    q = lambda x: np.quantile(x, [0.05, 0.5, 0.95])  # noqa: E731
    rows += [
        dict(outcome=outcome, quantity="aligned first-trial level",
             q05=q(level)[0], median=q(level)[1], q95=q(level)[2]),
        dict(outcome=outcome, quantity="trial 10 / trial 1 ratio",
             q05=q(ratio)[0], median=q(ratio)[1], q95=q(ratio)[2]),
    ]
    extreme = 20 if spec["counts"] else 1800 if outcome == "time" else None
    if extreme:
        rows.append(dict(outcome=outcome,
                         quantity=f"share of trials above {extreme}",
                         median=float((sim > extreme).mean())))

out = pd.DataFrame(rows)
out.to_csv(RESULTS / "prior_predictive.csv", index=False)
print(out.round(3).to_string(index=False))
