"""Step 3: fit the model to each outcome (the results in the paper).

For each outcome: sample the posterior, check the sampler, compute
leave-one-out diagnostics and posterior predictive draws, and
summarise the misalignment effects.

Output (per outcome): results/fit_<outcome>.nc (posterior, posterior
predictive and log likelihood); results/estimates.csv (all
misalignment effects, % vs aligned); results/diagnostics.csv
"""

# model is imported first: it configures PyTensor
from model import OUTCOMES, RESULTS, build_model, effect_table, load_data
import arviz as az
import nutpie
import pandas as pd
import pymc as pm


EFFECT_VARS = ["A_avg", "B_avg", "A_spread", "B_spread", "A_dir", "B_dir"]
estimates, diagnostics = [], []
for outcome, spec in OUTCOMES.items():
    d = load_data(outcome)
    model = build_model(outcome, d)
    fit = nutpie.sample(nutpie.compile_pymc_model(model), draws=2500,
                        tune=2500, chains=4, target_accept=0.99,
                        seed=spec["seed"], progress_bar=False)
    with model:
        pm.compute_log_likelihood(fit, progressbar=False)
        pm.sample_posterior_predictive(fit, extend_inferencedata=True,
                                       random_seed=1, progressbar=False)
    fit.to_netcdf(RESULTS / f"fit_{outcome}.nc")

    every = az.summary(fit, var_names=["~participant_z", "~A_z", "~B_z",
                                       "~participant_re", "~participant"],
                       kind="diagnostics")
    effects = az.summary(fit, var_names=EFFECT_VARS, kind="diagnostics")
    k = az.loo(fit, pointwise=True).pareto_k.values.ravel()
    diagnostics.append(dict(
        outcome=outcome,
        divergences=int(fit["sample_stats"]["diverging"].values.sum()),
        max_rhat=every["r_hat"].max(),
        min_ess_bulk=every["ess_bulk"].min(),
        min_ess_tail=every["ess_tail"].min(),
        min_ess_effects=effects[["ess_bulk", "ess_tail"]].min().min(),
        max_pareto_k=k.max(), n_pareto_k_above_0_7=int((k > 0.7).sum())))

    estimates += [dict(outcome=outcome, **row)
                  for row in effect_table(fit["posterior"])]
    print(outcome, diagnostics[-1], flush=True)

pd.DataFrame(estimates).to_csv(RESULTS / "estimates.csv", index=False)
pd.DataFrame(diagnostics).to_csv(RESULTS / "diagnostics.csv", index=False)
print(pd.DataFrame(diagnostics).round(3).to_string(index=False))
