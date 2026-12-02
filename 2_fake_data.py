"""Step 2: fake-data simulation (Supplementary Methods).

Simulates datasets with the study's design and known misalignment
effects, fits the model to each, and records how often the 90%
credible intervals contain the true values (coverage), how wide they
are, and how close the estimates are to the truth.

Scenarios: no effect; an initial cost that fades to zero by trial 10;
a constant cost. Ring drops, being more variable, get larger effects.

  uv run python 2_fake_data.py [n_datasets]   (default 50; slow)

Output: results/fake_data.csv, results/fake_data_summary.csv
"""

# model is imported first: it configures PyTensor
from model import (OUTCOMES, RESULTS, build_model, effect_curves, load_data,
                   misalignment_effects, percent, simulate, summarise)
import sys

import numpy as np
import nutpie
import pandas as pd


N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
L10 = np.log(10)

# true values loosely based on the data; effects on the log scale
# (log 1.15 ~ 0.14, log 1.10 ~ 0.10, log 1.50 ~ 0.41, log 1.30 ~ 0.26)
LOG_TRUTH = dict(b0=-0.25, sd_u=0.2, sd_v=0.1, sigma=0.15, nu=8.0)
BASE = {
    "time": dict(LOG_TRUTH, a0=np.log(310), b0=-0.33, sigma=0.2),
    "drops": dict(a0=np.log(3), b0=-0.8, sd_u=0.6, sd_v=0.3, phi=3.0),
    "cipl": dict(LOG_TRUTH, a0=np.log(7.5)),
    "ciap": dict(LOG_TRUTH, a0=np.log(1500)),
}


def scenarios(initial, constant):
    return {
        "none": (0.0, 0.0),
        "fading": (initial, -initial / L10),
        "constant": (constant, 0.0),
    }


rows = []
for outcome in OUTCOMES:
    d = load_data(outcome)
    compiled = nutpie.compile_pymc_model(build_model(outcome, d))
    big = OUTCOMES[outcome]["counts"]
    rng = np.random.default_rng(20261130)
    for name, (A, B) in scenarios(*((0.41, 0.26) if big else (0.14, 0.10))).items():
        truth = dict(BASE[outcome], A_dir=np.full(3, A), B_dir=np.full(3, B))
        true_effects = {"Initial cost": A, "Learning difference": B * L10,
                        "Difference on trial 10": A + B * L10}
        for rep in range(N):
            y = simulate(outcome, d, truth, rng)
            fit = nutpie.sample(compiled.with_data(y_data=y), draws=1000,
                                tune=1000, chains=4, target_accept=0.95,
                                seed=int(rng.integers(1e9)),
                                progress_bar=False)
            est = misalignment_effects(effect_curves(fit["posterior"]))
            for effect, qs in est.items():
                for quantity, x in qs.items():
                    s = summarise(x)
                    true = true_effects[quantity]
                    rows.append(dict(
                        outcome=outcome, scenario=name, rep=rep,
                        effect=effect, quantity=quantity, truth=true,
                        median=s["median"], lo=s["ci90_lo"],
                        hi=s["ci90_hi"], p_pos=s["p_pos"],
                        covered=s["ci90_lo"] <= true <= s["ci90_hi"]))
        print(outcome, name, "done", flush=True)

r = pd.DataFrame(rows)
r["halfwidth"] = (r["hi"] - r["lo"]) / 2
r.to_csv(RESULTS / "fake_data.csv", index=False)

summary = (r.groupby(["outcome", "scenario", "effect", "quantity"])
           .agg(truth=("truth", "first"), estimate=("median", "mean"),
                halfwidth=("halfwidth", "mean"),
                coverage=("covered", "mean"), p_pos=("p_pos", "mean"))
           .reset_index())
for col in ["truth", "estimate", "halfwidth"]:
    summary[col + "_%"] = percent(summary[col])
summary.to_csv(RESULTS / "fake_data_summary.csv", index=False)
print(summary.groupby("outcome").coverage.agg(["min", "max"]))
