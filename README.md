# Clutching misalignment: analysis code

Code for the Bayesian analysis in

> Kaplan DM, Trauntner AE, Crossley MJ. *Effects of Clutching-Related
> Visuomotor Misalignments on Performance in Simulated Robotic
> Surgery.*

Forty novices completed 10 virtual peg-transfer trials on a Versius
Trainer, either with the hand controllers aligned to the instruments
or with the right-hand controller displaced 10 cm horizontally (x),
in depth (y) or vertically (z). Completion time, ring drops and two
instrument path measures (CIPL, CIAP) are modelled with Bayesian
multilevel power-law learning curves, which estimate each
misalignment's effect on the first trial (initial cost) and on
improvement over the ten trials (learning difference). The models are
described in `model.py` and in the paper's Methods and Supplementary
Methods.

## Data

The data are available on request from the corresponding author (see
`data/README.md` for the file name and columns).

## Setup

Install [uv](https://docs.astral.sh/uv/), then

    uv sync

This installs Python 3.13 and the exact package versions in `uv.lock`
(PyMC 6.4, nutpie 0.16, ArviZ 1.3). No C compiler is needed.

## Running

Run the scripts in order with `uv run python <script>`. Results go to
`results/`, figures to `figures/`. Times are for a 10-core laptop.

| Script                   | Produces                                          | Paper                          | Time    |
|--------------------------|---------------------------------------------------|--------------------------------|---------|
| `1_prior_predictive.py`  | `prior_predictive.csv`                            | Suppl. Methods: prior predictive checks | 10 s |
| `2_fake_data.py`         | `fake_data.csv`, `fake_data_summary.csv`          | Suppl. Methods: fake-data simulation | ~30 min |
| `3_fit.py`               | `fit_<outcome>.nc`, `estimates.csv`, `diagnostics.csv` | Results; Suppl. Methods: diagnostics | 1 min |
| `4_curve_shape.py`       | `curve_shape_loo.csv`, `curve_shape_estimates.csv` | Suppl. Methods: learning-curve shape; Fig. S4 | 1.5 min |
| `5_prior_sensitivity.py` | `prior_sensitivity.csv`                           | Suppl. Methods: prior sensitivity; Fig. S5 | 4 min |
| `6_figures.py`           | `fig2_results`, `figS1_paths` ... `figS5_prior_sensitivity` (PDF and PNG) | Fig. 2, Figs. S1-S5 | 30 s |
| `7_numbers.py`           | `numbers_in_text.csv`                             | other numbers quoted in the text | 5 s |

Steps 3-7 reproduce every result in the main text; steps 1, 2, 4 and 5
are the checks reported in the Supplementary Methods. Step 6 needs
steps 3-5, and step 7 needs step 3. The final fits use fixed seeds, so
step 3 reproduces the paper's estimates exactly with the locked
package versions.

## Files

- `model.py`: data loading, the models, and the summaries of the
  misalignment effects (initial cost, learning difference, difference
  on trial 10, all as % relative to aligned).
- `1_...py` to `7_numbers.py`: the analysis steps above.
- `results/estimates.csv`: every misalignment effect reported in the
  paper (median, 50% and 90% credible intervals, P(>0), as % vs
  aligned), included so the numbers can be checked without the data.
