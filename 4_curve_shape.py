"""Step 4: does the assumed learning-curve shape matter?
(Supplementary Methods, "Learning-curve shape")

Fits completion time with the power law, an exponential approach to a
plateau, and a flexible free-form curve; compares their predictive
accuracy by approximate leave-one-out cross-validation; and compares
the misalignment effects they imply.

Output: results/curve_shape_loo.csv, results/curve_shape_estimates.csv
"""

# model is imported first: it configures PyTensor
from model import (RESULTS, build_exponential_model, build_flexible_model,
                   build_model, effect_table, load_data)
import arviz as az
import numpy as np
import nutpie
import pandas as pd
import pymc as pm


d = load_data("time")
SHAPES = {
    "power": lambda: build_model("time", d),
    "exponential": lambda: build_exponential_model(d),
    "flexible": lambda: build_flexible_model(d),
}

elpd, estimates = {}, []
for n, (shape, build) in enumerate(SHAPES.items()):
    model = build()
    fit = nutpie.sample(nutpie.compile_pymc_model(model), draws=2500,
                        tune=2500, chains=4, target_accept=0.99,
                        seed=400 + n, progress_bar=False)
    with model:
        pm.compute_log_likelihood(fit, progressbar=False)
    loo = az.loo(fit, pointwise=True)
    elpd[shape] = np.asarray(loo.elpd_i).ravel()
    print(shape, "max Pareto k", float(np.max(loo.pareto_k)), flush=True)
    estimates += [dict(shape=shape, **row)
                  for row in effect_table(fit["posterior"], shape)]

best = elpd["power"]
loo_table = pd.DataFrame([
    dict(shape=shape, elpd=e.sum(),
         elpd_diff_vs_power=(e - best).sum(),
         se_diff=np.sqrt(len(e) * np.var(e - best)))
    for shape, e in elpd.items()])
loo_table.to_csv(RESULTS / "curve_shape_loo.csv", index=False)
pd.DataFrame(estimates).to_csv(RESULTS / "curve_shape_estimates.csv",
                               index=False)
print(loo_table.round(1).to_string(index=False))
