"""Step 5: prior sensitivity (Supplementary Methods).

Refits every outcome under four alternative priors and records the
misalignment effects:
  wider          effect priors and spreads doubled
  narrower       effect priors and spreads halved
  weak pooling   spreads between directions widened fivefold
  neutral        aligned learning-rate prior centred on zero

Output: results/prior_sensitivity.csv
"""

# model is imported first: it configures PyTensor
from model import OUTCOMES, RESULTS, build_model, effect_table, load_data
import nutpie
import pandas as pd


EFFECT_PRIORS = ["A_avg", "A_spread", "B_avg", "B_spread"]


def variants(p, counts):
    return {
        "baseline": {},
        "wider": {k: 2 * p[k] for k in EFFECT_PRIORS},
        "narrower": {k: p[k] / 2 for k in EFFECT_PRIORS},
        "weak pooling": {k: 5 * p[k] for k in ["A_spread", "B_spread"]},
        "neutral learning": {"b0": (0.0, 1.0 if counts else 0.5)},
    }


rows = []
for i, (outcome, spec) in enumerate(OUTCOMES.items()):
    d = load_data(outcome)
    for n, (variant, priors) in enumerate(
            variants(spec["priors"], spec["counts"]).items()):
        model = build_model(outcome, d, priors=priors)
        fit = nutpie.sample(nutpie.compile_pymc_model(model), draws=2000,
                            tune=2000, chains=4, target_accept=0.95,
                            seed=300 + 100 * i + n, progress_bar=False)
        rows += [dict(outcome=outcome, variant=variant, **row)
                 for row in effect_table(fit["posterior"])]
        print(outcome, variant, "done", flush=True)

pd.DataFrame(rows).to_csv(RESULTS / "prior_sensitivity.csv", index=False)
