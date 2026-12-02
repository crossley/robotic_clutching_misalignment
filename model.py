"""Data loading and models for the clutching misalignment study.

Every outcome is modelled as a power-law learning curve. For
participant j in condition c on trial t,

    log y_jt = (a0 + A_c + u_j) + (b0 + B_c + v_j) * log t

where a0 and b0 are the aligned group's first-trial level and learning
rate, A_c and B_c are the misalignment effects (initial cost and
learning difference; zero for the aligned condition), and u_j, v_j
are participant deviations. The three directions' effects are
partially pooled: A_c ~ Normal(A_avg, A_spread), likewise for B.

Completion time, CIPL and CIAP use a Student-t likelihood on the log
scale. Ring drops use a negative binomial whose log mean follows the
curve.
"""

import os

# Compile with Numba so that no C compiler is needed.
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=,mode=NUMBA")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clutching_trials.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

CONDITIONS = ["Aligned", "X", "Y", "Z"]  # X horizontal, Y depth, Z vertical
DIRECTIONS = CONDITIONS[1:]

# Priors (Table 1 of the paper), on the log scale of the outcome.
LOG_PRIORS = dict(
    a0=(np.log(240), 0.5),  # aligned first-trial level
    b0=(-0.25, 0.2),        # aligned learning rate (power-law exponent)
    A_avg=0.2, A_spread=0.1,  # initial cost: average, spread
    B_avg=0.1, B_spread=0.05,  # learning difference: average, spread
    sd_u=0.3, sd_v=0.15,    # participant variation in level and rate
    sigma=0.3,              # residual scale
)
COUNT_PRIORS = dict(
    a0=(np.log(3), 0.75), b0=(-0.5, 0.4),
    A_avg=0.4, A_spread=0.2, B_avg=0.2, B_spread=0.1,
    sd_u=0.75, sd_v=0.3,
    phi=(2.0, 0.5),         # negative binomial dispersion
)

# seed: random seed of the final fit reported in the paper
OUTCOMES = {
    "time": dict(column="completion_time", label="Completion time (s)",
                 counts=False, priors=LOG_PRIORS, seed=20261130),
    "drops": dict(column="drops", label="Ring drops per trial",
                  counts=True, priors=COUNT_PRIORS, seed=20261201),
    "cipl": dict(column="tip_path_m", label="CIPL (m)", counts=False,
                 priors={**LOG_PRIORS, "a0": (np.log(6), 0.5)},
                 seed=20261201),
    "ciap": dict(column="angular_path_deg", label="CIAP (deg)",
                 counts=False,
                 priors={**LOG_PRIORS, "a0": (np.log(1200), 0.5)},
                 seed=20261201),
}


def load_data(outcome):
    """Trial-level data for one outcome, with modelling columns."""
    d = pd.read_csv(DATA)
    d["cond"] = d["group"].str.replace("-misaligned", "")
    d["cond_idx"] = d["cond"].map(CONDITIONS.index)
    d["pid"] = d["participant"].rank(method="dense").astype(int) - 1
    d["log_trial"] = np.log(d["trial"])
    # Participant 11's CIAP on trials 8 and 9 (4.89 deg; all other
    # trials 584-3276 deg) is implausible and treated as missing.
    bad = (d["participant"] == 11) & d["trial"].isin([8, 9])
    d.loc[bad, "angular_path_deg"] = np.nan
    d = d.sort_values(["participant", "trial"]).reset_index(drop=True)

    spec = OUTCOMES[outcome]
    d = d[d[spec["column"]].notna()].reset_index(drop=True)
    raw = d[spec["column"]]
    d["y"] = raw.astype(int) if spec["counts"] else np.log(raw)
    return d


def participant_conditions(d):
    """Condition index of each participant, in participant order."""
    return d.drop_duplicates("pid").sort_values("pid")["cond_idx"].to_numpy()


def _pooled(name, sd_avg, sd_spread):
    """Direction effects drawn around a common average (non-centred).
    Returns the effect for all four conditions, zero for aligned."""
    avg = pm.Normal(f"{name}_avg", 0.0, sd_avg)
    spread = pm.HalfNormal(f"{name}_spread", sd_spread)
    z = pm.Normal(f"{name}_z", 0.0, 1.0, dims="dir")
    effect = pm.Deterministic(f"{name}_dir", avg + spread * z, dims="dir")
    return pt.concatenate([pt.zeros(1), effect])


def _participants(sd_u, sd_v):
    """Correlated participant deviations in level and rate."""
    chol, _, _ = pm.LKJCholeskyCov(
        "participant", n=2, eta=2.0,
        sd_dist=pm.HalfNormal.dist(np.array([sd_u, sd_v])),
        compute_corr=True)
    z = pm.Normal("participant_z", 0.0, 1.0, dims=("pid", "coef"))
    return pm.Deterministic("participant_re", z @ chol.T,
                            dims=("pid", "coef"))


def _likelihood(outcome, eta, p, y):
    if OUTCOMES[outcome]["counts"]:
        phi = pm.Gamma("phi", *p["phi"])
        pm.NegativeBinomial("y", mu=pt.exp(eta), alpha=phi, observed=y,
                            dims="obs")
    else:
        sigma = pm.HalfNormal("sigma", p["sigma"])
        nu = pm.Gamma("nu", 2.0, 0.1)
        pm.StudentT("y", nu=nu, mu=eta, sigma=sigma, observed=y,
                    dims="obs")


def _coords(d):
    return {"dir": DIRECTIONS, "pid": np.arange(d["pid"].nunique()),
            "coef": ["level", "rate"], "obs": np.arange(len(d))}


def build_model(outcome, d, observed=True, priors=None):
    """The power-law model of the paper. observed=False gives the model
    without data, for prior predictive simulation. priors overrides
    entries of the outcome's default priors."""
    p = {**OUTCOMES[outcome]["priors"], **(priors or {})}
    cond = participant_conditions(d)
    with pm.Model(coords=_coords(d)) as model:
        log_t = pm.Data("log_trial", d["log_trial"].to_numpy(), dims="obs")
        pid = pm.Data("pid_idx", d["pid"].to_numpy(), dims="obs")
        y = pm.Data("y_data", d["y"].to_numpy(), dims="obs")
        a0 = pm.Normal("a0", *p["a0"])
        b0 = pm.Normal("b0", *p["b0"])
        A = _pooled("A", p["A_avg"], p["A_spread"])
        B = _pooled("B", p["B_avg"], p["B_spread"])
        u = _participants(p["sd_u"], p["sd_v"])
        level = a0 + A[cond] + u[:, 0]
        rate = b0 + B[cond] + u[:, 1]
        eta = level[pid] + rate[pid] * log_t
        _likelihood(outcome, eta, p, y if observed else None)
    return model


# --------------------------------------------------------------------
# Alternative learning-curve shapes (completion time only; see the
# Supplementary Methods, "Learning-curve shape").
# --------------------------------------------------------------------

def build_exponential_model(d):
    """Exponential approach to a plateau: the curve starts at s_j on
    trial 1 and decays at rate r towards the floor f_j. Misalignment
    shifts the start (S) and the floor (F)."""
    p = LOG_PRIORS
    cond = participant_conditions(d)
    with pm.Model(coords=_coords(d)) as model:
        trial = pm.Data("trial", d["trial"].to_numpy(), dims="obs")
        pid = pm.Data("pid_idx", d["pid"].to_numpy(), dims="obs")
        y = pm.Data("y_data", d["y"].to_numpy(), dims="obs")
        s0 = pm.Normal("s0", np.log(240), 0.5)
        f0 = pm.Normal("f0", np.log(130), 0.5)
        r = pm.LogNormal("r", np.log(0.3), 0.75)
        S = _pooled("S", 0.2, 0.1)
        F = _pooled("F", 0.2, 0.1)
        u = _participants(p["sd_u"], p["sd_u"])
        start = s0 + S[cond] + u[:, 0]
        floor = f0 + F[cond] + u[:, 1]
        eta = floor[pid] + (start[pid] - floor[pid]) * pt.exp(-r * (trial - 1))
        _likelihood("time", eta, p, y)
    return model


def _random_walk(name, first_sd, step_sd, shape=()):
    """A 10-trial curve: a first value, then 9 random steps."""
    first = first_sd * pm.Normal(f"{name}_init", 0.0, 1.0, shape=shape)
    step = pm.HalfNormal(f"{name}_step", step_sd)
    z = pm.Normal(f"{name}_z", 0.0, 1.0, shape=tuple(shape) + (9,))
    first = first[..., None]
    return pt.concatenate([first, first + pt.cumsum(step * z, axis=-1)],
                          axis=-1)


def build_flexible_model(d):
    """Free-form curves: an aligned curve and misalignment effects that
    may take any trial-by-trial shape (random walks over trials), on top
    of the participant levels and rates of the power-law model."""
    p = LOG_PRIORS
    cond = participant_conditions(d)
    with pm.Model(coords={**_coords(d), "trial": np.arange(1, 11)}) as model:
        tidx = pm.Data("trial_idx", d["trial"].to_numpy() - 1, dims="obs")
        log_t = pm.Data("log_trial", d["log_trial"].to_numpy(), dims="obs")
        pid = pm.Data("pid_idx", d["pid"].to_numpy(), dims="obs")
        y = pm.Data("y_data", d["y"].to_numpy(), dims="obs")
        a0 = pm.Normal("a0", np.log(240), 0.5)
        m_step = pm.HalfNormal("m_step", 0.2)
        m_z = pm.Normal("m_z", 0.0, 1.0, shape=9)
        aligned = pt.concatenate([pt.zeros(1), pt.cumsum(m_step * m_z)])
        avg = pm.Deterministic("D_avg", _random_walk("Davg", 0.2, 0.05),
                               dims="trial")
        spread = pm.HalfNormal("D_spread", 0.1)
        dev = _random_walk("Ddev", 1.0, 0.05, shape=(3,))
        D_dir = pm.Deterministic("D_dir", avg[None, :] + spread * dev,
                                 dims=("dir", "trial"))
        D = pt.concatenate([pt.zeros((1, 10)), D_dir], axis=0)
        u = _participants(p["sd_u"], p["sd_v"])
        c = pt.as_tensor(cond)[pid]
        eta = (a0 + u[pid, 0] + u[pid, 1] * log_t + aligned[tidx]
               + D[c, tidx])
        _likelihood("time", eta, p, y)
    return model


# --------------------------------------------------------------------
# Misalignment effects from posterior draws
# --------------------------------------------------------------------

def draws(post, name):
    """Posterior draws of a variable, chains and draws flattened."""
    x = post[name].values
    return x.reshape(-1, *x.shape[2:])


def effect_curves(post, shape="power"):
    """Log-scale difference from aligned on trials 1-10, as a dict
    {"Average", "X", "Y", "Z"} -> array (draws x 10)."""
    t = np.arange(1, 11)
    if shape == "power":
        A, B = draws(post, "A_avg")[:, None], draws(post, "B_avg")[:, None]
        avg = A + B * np.log(t)
        A, B = draws(post, "A_dir")[:, :, None], draws(post, "B_dir")[:, :, None]
        dirs = A + B * np.log(t)
    elif shape == "exponential":
        w = np.exp(-draws(post, "r")[:, None] * (t - 1))
        S, F = draws(post, "S_avg")[:, None], draws(post, "F_avg")[:, None]
        avg = F + (S - F) * w
        S, F = draws(post, "S_dir")[:, :, None], draws(post, "F_dir")[:, :, None]
        dirs = F + (S - F) * w[:, None, :]
    else:
        avg, dirs = draws(post, "D_avg"), draws(post, "D_dir")
    return {"Average": avg, **{k: dirs[:, i] for i, k in enumerate(DIRECTIONS)}}


def percent(x):
    """Log-scale difference -> % difference from aligned."""
    return 100 * (np.exp(x) - 1)


def summarise(x):
    """Median, 50% and 90% interval, and P(>0) of a vector of draws."""
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return dict(median=q[2], ci50_lo=q[1], ci50_hi=q[3], ci90_lo=q[0],
                ci90_hi=q[4], p_pos=float((x > 0).mean()))


def misalignment_effects(curves):
    """Initial cost, learning difference and trial-10 difference (all
    log scale) for each effect in the output of effect_curves."""
    return {k: {"Initial cost": c[:, 0],
                "Learning difference": c[:, 9] - c[:, 0],
                "Difference on trial 10": c[:, 9]}
            for k, c in curves.items()}


def effect_table(post, shape="power"):
    """Summaries (% vs aligned) of every misalignment effect, one row
    per effect and quantity."""
    return [dict(effect=effect, quantity=quantity, **summarise(percent(x)))
            for effect, quantities in misalignment_effects(
                effect_curves(post, shape)).items()
            for quantity, x in quantities.items()]


def simulate(outcome, d, truth, rng):
    """Simulate one dataset of the study's design under known values."""
    cond = participant_conditions(d)
    A = np.r_[0.0, truth["A_dir"]]
    B = np.r_[0.0, truth["B_dir"]]
    cov = np.diag([truth["sd_u"], truth["sd_v"]]) ** 2
    u = rng.multivariate_normal(np.zeros(2), cov, size=len(cond))
    level = truth["a0"] + A[cond] + u[:, 0]
    rate = truth["b0"] + B[cond] + u[:, 1]
    pid = d["pid"].to_numpy()
    eta = level[pid] + rate[pid] * d["log_trial"].to_numpy()
    if OUTCOMES[outcome]["counts"]:
        mu, phi = np.exp(eta), truth["phi"]
        return rng.negative_binomial(phi, phi / (phi + mu))
    return eta + truth["sigma"] * rng.standard_t(truth["nu"], size=len(d))
