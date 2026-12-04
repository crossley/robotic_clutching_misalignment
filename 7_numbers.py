"""Step 7: numbers quoted in the text that are not misalignment
effects (needs step 3). The misalignment effects themselves are in
results/estimates.csv, written by step 3.

Output: results/numbers_in_text.csv
"""

import arviz as az
import numpy as np
import pandas as pd

from model import RESULTS, draws, effect_curves, load_data, percent

# --------------------------------------------- numbers in the text
numbers = []
for outcome in ["time", "drops"]:
    post = az.from_netcdf(RESULTS / f"fit_{outcome}.nc")["posterior"]
    b0 = draws(post, "b0")
    q = np.quantile(b0, [0.05, 0.5, 0.95])
    numbers.append(dict(outcome=outcome,
                        quantity="aligned learning rate (b0)",
                        median=q[1], ci90_lo=q[0], ci90_hi=q[2]))
    q = 10 ** q  # aligned trial 10 / trial 1 (power law)
    numbers.append(dict(outcome=outcome,
                        quantity="aligned trial 10 / trial 1",
                        median=q[1], ci90_lo=q[0], ci90_hi=q[2]))
    # z-axis difference averaged over trials 1-5 (Abiri et al.'s window)
    z = effect_curves(post)["Z"][:, :5].mean(axis=1)
    q = percent(np.quantile(z, [0.05, 0.5, 0.95]))
    numbers.append(dict(outcome=outcome,
                        quantity="z-axis, mean of trials 1-5 (%)",
                        median=q[1], ci90_lo=q[0], ci90_hi=q[2],
                        p_pos=float((z > 0).mean())))

# share of zero-drop trials: observed and simulated (posterior predictive)
observed = load_data("drops")["y"].to_numpy()
simulated = az.from_netcdf(RESULTS / "fit_drops.nc")[
    "posterior_predictive"]["y"].values.reshape(-1, len(observed))
q = np.quantile((simulated == 0).mean(axis=1), [0.05, 0.5, 0.95])
numbers.append(dict(outcome="drops", quantity="share of zero-drop trials",
                    observed=(observed == 0).mean(), median=q[1],
                    ci90_lo=q[0], ci90_hi=q[2]))
out = pd.DataFrame(numbers)
out.to_csv(RESULTS / "numbers_in_text.csv", index=False)
print(out.round(3).to_string(index=False))
