"""Step 6: figures (needs steps 3-5).

  fig2_results.pdf               Fig. 2: completion time, ring drops
  figS1_paths.pdf                Fig. S1: CIPL, CIAP
  figS2_posteriors.pdf           Fig. S2: posterior histograms
  figS3_predictive_checks.pdf    Fig. S3: posterior predictive checks
  figS4_curve_shape.pdf          Fig. S4: learning-curve shape
  figS5_prior_sensitivity.pdf    Fig. S5: prior sensitivity
"""

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from model import (CONDITIONS, DIRECTIONS, FIGURES, OUTCOMES, RESULTS, draws,
                   load_data, participant_conditions, percent)

COLOR = {"Aligned": "#440154", "X": "#3b528b", "Y": "#21918c",
         "Z": "#73d055", "Average": "black"}
MARKER = {"Aligned": "o", "X": "s", "Y": "^", "Z": "D", "Average": "o"}
LABEL = {"Aligned": "aligned", "X": "x-axis misaligned",
         "Y": "y-axis misaligned", "Z": "z-axis misaligned",
         "Average": "average misalignment"}
TITLE = {"time": "Completion time", "drops": "Ring drops",
         "cipl": "CIPL", "ciap": "CIAP"}
XLIM = {"time": (-40, 60), "drops": (-75, 175), "cipl": (-40, 60),
        "ciap": (-40, 60)}
XTICKS = {"time": [-25, 0, 25, 50], "drops": [-50, 0, 50, 100, 150],
          "cipl": [-25, 0, 25, 50], "ciap": [-25, 0, 25, 50]}
QUANTITIES = ["Initial cost", "Learning difference"]
EFFECTS = ["Average"] + DIRECTIONS
ZERO = dict(color=COLOR["Aligned"], lw=0.9, ls="--", zorder=0)
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5})

estimates = pd.read_csv(RESULTS / "estimates.csv")
fits = {o: az.from_netcdf(RESULTS / f"fit_{o}.nc") for o in OUTCOMES}


def letter(ax, text, dx=-0.3):
    ax.text(dx, 1.06, text, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom")


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)


def interval(ax, y, q, color, marker, filled):
    """Median with 50% (thick) and 90% (thin) intervals; q = 5, 25, 50,
    75, 95% quantiles."""
    ax.hlines(y, q[0], q[4], color=color, lw=0.8)
    ax.hlines(y, q[1], q[3], color=color, lw=2.4)
    ax.plot(q[2], y, marker, color=color, ms=3,
            mfc=color if filled else "white", mew=0.7, zorder=3)


def strip_y(ax):
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


# ------------------------------------------------------ panel builders
def raw_panel(ax, outcome):
    """Observed group means per trial (markers) and the model's fitted
    group curves (lines; 90% band). Geometric means for log outcomes,
    arithmetic means for counts."""
    d = load_data(outcome)
    post = fits[outcome]["posterior"]
    take = np.random.default_rng(0).choice(10000, 1500, replace=False)
    a0, b0 = draws(post, "a0")[take], draws(post, "b0")[take]
    A = np.c_[np.zeros(len(take)), draws(post, "A_dir")[take]]
    B = np.c_[np.zeros(len(take)), draws(post, "B_dir")[take]]
    u = draws(post, "participant_re")[take]
    cond, log_t = participant_conditions(d), np.log(np.arange(1, 11))
    counts = OUTCOMES[outcome]["counts"]
    for c, name in enumerate(CONDITIONS):
        js = np.where(cond == c)[0]
        eta = (a0[:, None, None] + A[:, c, None, None] + u[:, js, 0, None]
               + (b0[:, None, None] + B[:, c, None, None]
                  + u[:, js, 1, None]) * log_t)
        curve = np.exp(eta).mean(1) if counts else np.exp(eta.mean(1))
        lo, med, hi = np.quantile(curve, [0.05, 0.5, 0.95], axis=0)
        g = d[d.cond == name].groupby("trial")["y"].mean()
        obs = g if counts else np.exp(g)
        t = np.arange(1, 11)
        ax.fill_between(t, lo, hi, color=COLOR[name], alpha=0.15, lw=0)
        ax.plot(t, med, color=COLOR[name], lw=1.1)
        ax.plot(obs.index, obs.values, MARKER[name], color=COLOR[name],
                mfc="white", ms=2.8, mew=0.7)
    ax.set_xticks(t)
    ax.set_xlabel("Trial")
    ax.set_ylabel(OUTCOMES[outcome]["label"])


def raw_legend(ax):
    handles = [Patch(color=COLOR[c]) for c in CONDITIONS] + [
        plt.Line2D([], [], ls="", marker="o", color="black", mfc="white",
                   ms=3, mew=0.7),
        (Patch(color="black", alpha=0.15, lw=0),
         plt.Line2D([], [], color="black", lw=1.1))]
    ax.legend(handles, [LABEL[c] for c in CONDITIONS]
              + ["observed mean", "model fit (90% CrI)"], frameon=False,
              fontsize=5.8, loc="upper right", handlelength=1.8,
              borderaxespad=0.1)


def effects_panel(ax, outcome, labels=True):
    """Initial cost and learning difference for the average and each
    direction: medians with 50% and 90% intervals."""
    e = estimates[estimates.outcome == outcome].set_index(
        ["effect", "quantity"])
    ticks = []
    for qi, quantity in enumerate(QUANTITIES):
        ticks.append(-qi * 5.2 - 1.5)
        for i, effect in enumerate(EFFECTS):
            r = e.loc[(effect, quantity)]
            q = [r.ci90_lo, r.ci50_lo, r["median"], r.ci50_hi, r.ci90_hi]
            interval(ax, -qi * 5.2 - i, q, COLOR[effect], MARKER[effect],
                     effect == "Average")
    ax.axvline(0, **ZERO)
    ax.set_yticks(ticks)
    ax.set_yticklabels(["Initial cost", "Learning\ndifference"]
                       if labels else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-9.6, 0.8)
    ax.set_xlim(*XLIM[outcome])
    ax.set_xticks(XTICKS[outcome])
    ax.set_xlabel("% vs aligned")
    ax.set_title(TITLE[outcome])


def effects_legend(fig):
    def glyph(effect):
        return plt.Line2D([], [], color=COLOR[effect], lw=1.6,
                          marker=MARKER[effect], ms=3.5, mew=0.7,
                          mfc=COLOR[effect] if effect == "Average"
                          else "white")
    fig.legend([glyph(e) for e in EFFECTS], [LABEL[e] for e in EFFECTS],
               loc="lower center", ncol=4, frameon=False, fontsize=6.3,
               columnspacing=1.2, bbox_to_anchor=(0.55, 0.035))
    fig.legend([plt.Line2D([], [], color="0.3", lw=2.6),
                plt.Line2D([], [], color="0.3", lw=0.8)],
               ["50% CrI", "90% CrI"], loc="lower center", ncol=2,
               frameon=False, fontsize=6.3, columnspacing=1.2,
               bbox_to_anchor=(0.55, 0.0))


# ------------------------------------------------- Fig. 2 and Fig. S1
def results_figure(outcomes, name):
    fig = plt.figure(figsize=(5.0, 5.0))
    gs = fig.add_gridspec(2, 2, left=0.19, right=0.98, top=0.93,
                          bottom=0.15, hspace=0.42, wspace=0.3)
    for c, outcome in enumerate(outcomes):
        ax = fig.add_subplot(gs[0, c])
        letter(ax, "ab"[c], dx=-0.42 if c == 0 else -0.3)
        raw_panel(ax, outcome)
        if c == 0:
            raw_legend(ax)
        ax = fig.add_subplot(gs[1, c])
        letter(ax, "cd"[c], dx=-0.42 if c == 0 else -0.12)
        effects_panel(ax, outcome, labels=c == 0)
    effects_legend(fig)
    save(fig, name)


# ------------------------------------------------------- Fig. S2
def posterior_figure():
    fig = plt.figure(figsize=(7.2, 8.4))
    gs = fig.add_gridspec(4, 3, width_ratios=[1.3, 1, 1], left=0.11,
                          right=0.985, top=0.965, bottom=0.05, hspace=0.62,
                          wspace=0.3)
    letters = iter("abcdefghijkl")
    for r, outcome in enumerate(OUTCOMES):
        ax = fig.add_subplot(gs[r, 0])
        letter(ax, next(letters))
        raw_panel(ax, outcome)
        if r == 0:
            raw_legend(ax)
        post = fits[outcome]["posterior"]
        lo, hi = XLIM[outcome]
        bins = np.linspace(lo, hi, 46)
        for qi, quantity in enumerate(QUANTITIES):
            ax = fig.add_subplot(gs[r, 1 + qi])
            letter(ax, next(letters), dx=-0.2)
            for i, effect in enumerate(EFFECTS):
                name = "A" if qi == 0 else "B"
                x = (draws(post, f"{name}_avg") if effect == "Average" else
                     draws(post, f"{name}_dir")[:, DIRECTIONS.index(effect)])
                x = percent(x * (np.log(10) if qi else 1))
                h, edges = np.histogram(x[(x >= lo) & (x <= hi)], bins)
                h = 0.9 * h / h.max() - 1.1 * i
                if effect == "Average":
                    ax.stairs(h, edges, baseline=-1.1 * i, color="black",
                              lw=0.8)
                else:
                    ax.stairs(h, edges, baseline=-1.1 * i, fill=True,
                              color=COLOR[effect], alpha=0.75, lw=0)
            ax.axvline(0, **ZERO)
            strip_y(ax)
            ax.set_xlim(lo, hi)
            ax.set_xticks(XTICKS[outcome])
            ax.set_xlabel("% vs aligned")
            ax.set_title(quantity)
            if r == 0 and qi == 0:
                ax.legend([Patch(facecolor="none", edgecolor="black",
                                 lw=0.8)], [LABEL["Average"]],
                          frameon=False, fontsize=5.8, loc="upper right",
                          handlelength=1.2, borderaxespad=0.1)
    save(fig, "figS2_posteriors")


# ------------------------------------------------------- Fig. S3
def predictive_figure():
    t = np.arange(1, 11)
    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(2, 3, left=0.08, right=0.98, top=0.93,
                          bottom=0.15, hspace=0.65, wspace=0.35)

    def band(ax, observed, simulated, ylabel, title):
        lo, med, hi = np.quantile(simulated, [0.05, 0.5, 0.95], axis=0)
        ax.fill_between(t, lo, hi, color="#c8c8c8", lw=0)
        ax.plot(t, med, color="0.45", lw=1)
        ax.plot(t, observed, "o-", color="black", ms=2.8, lw=1,
                mfc="white", mew=0.7)
        ax.set_xticks(t)
        ax.set_xlabel("Trial")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    for r, outcome in enumerate(["time", "drops"]):
        d = load_data(outcome)
        y, trial = d["y"].to_numpy(), d["trial"].to_numpy()
        sim = fits[outcome]["posterior_predictive"]["y"].values
        sim = sim.reshape(-1, len(d))
        sim = sim[np.random.default_rng(2).choice(len(sim), 1000,
                                                  replace=False)]
        per_trial = lambda f, v: np.array(  # noqa: E731
            [f(v[..., trial == k], axis=-1) for k in t]).T
        ax = fig.add_subplot(gs[r, 0])
        letter(ax, "ad"[r], dx=-0.22)
        if outcome == "time":
            bins = np.linspace(np.log(50), np.log(800), 36)
            mid = np.exp((bins[1:] + bins[:-1]) / 2)
            for s in sim[:80]:
                ax.plot(mid, np.histogram(s, bins, density=True)[0],
                        color="#c8c8c8", lw=0.6)
            ax.plot(mid, np.histogram(y, bins, density=True)[0],
                    color="black", lw=1.3)
            ax.set_xscale("log")
            ax.set_xticks([60, 100, 200, 400, 800], ["60", "100", "200",
                                                     "400", "800"])
            ax.minorticks_off()
            strip_y(ax)
            ax.set_xlabel("Completion time (s)")
            ax.set_title("Completion time, all trials")
            ax = fig.add_subplot(gs[r, 1])
            letter(ax, "b", dx=-0.22)
            band(ax, per_trial(np.std, y), per_trial(np.std, sim),
                 "SD of log completion time", "Spread across participants")
            ax = fig.add_subplot(gs[r, 2])
            letter(ax, "c", dx=-0.22)
            band(ax, np.exp(per_trial(np.max, y)),
                 np.exp(per_trial(np.max, sim)), "Completion time (s)",
                 "Slowest trial")
        else:
            k = np.arange(9)
            share = lambda v: np.stack(  # noqa: E731
                [(np.minimum(v, 8) == i).mean(-1) for i in k], -1)
            lo, hi = np.quantile(share(sim), [0.05, 0.95], axis=0)
            ax.vlines(k, lo, hi, color="#c8c8c8", lw=5)
            ax.plot(k, share(y), "o", color="black", ms=3, mfc="white",
                    mew=0.8)
            ax.set_xticks(k, [str(i) for i in k[:-1]] + ["8+"])
            ax.set_xlabel("Ring drops on a trial")
            ax.set_ylabel("Proportion of trials")
            ax.set_title("Ring drops, all trials")
            ax = fig.add_subplot(gs[r, 1])
            letter(ax, "e", dx=-0.22)
            zero = lambda v, axis: (v == 0).mean(axis)  # noqa: E731
            band(ax, per_trial(zero, y), per_trial(zero, sim),
                 "Proportion of trials", "Zero-drop trials")
            ax = fig.add_subplot(gs[r, 2])
            letter(ax, "f", dx=-0.22)
            band(ax, per_trial(np.max, y), per_trial(np.max, sim),
                 "Ring drops", "Most drops on a trial")
    fig.legend([plt.Line2D([], [], color="black", lw=1, marker="o",
                           mfc="white", ms=3),
                plt.Line2D([], [], color="#c8c8c8", lw=5)],
               ["observed", "simulated from fitted model (90%)"],
               loc="lower center", ncol=2, frameon=False, fontsize=6.5)
    save(fig, "figS3_predictive_checks")


# ------------------------------------------------- Fig. S4 and S5
def comparison_panel(ax, table, rows, column, labels, styles):
    """Medians and 90% intervals; one row per item in rows, with one
    marker per style (offset vertically)."""
    for i, row in enumerate(rows):
        for k, (key, marker, color, filled) in enumerate(styles):
            r = table[(table[column] == key) & (table.row == row)].iloc[0]
            y = -i - (k - (len(styles) - 1) / 2) * 0.22
            ax.hlines(y, r.ci90_lo, r.ci90_hi, color=color, lw=0.9)
            ax.plot(r["median"], y, marker, color=color, ms=3.2, mew=0.7,
                    mfc=color if filled else "white")
    ax.axvline(0, **ZERO)
    ax.set_yticks(-np.arange(len(rows)), labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("% vs aligned")


def curve_shape_figure():
    e = pd.read_csv(RESULTS / "curve_shape_estimates.csv")
    e["row"] = e["effect"]
    styles = [("power", "o", "black", True),
              ("exponential", "s", "0.45", False),
              ("flexible", "^", "0.65", False)]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.9), sharey=True)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.88, bottom=0.27,
                        wspace=0.12)
    for j, quantity in enumerate(QUANTITIES):
        letter(axes[j], "ab"[j], dx=-0.05 if j else -0.4)
        comparison_panel(axes[j], e[e.quantity == quantity], EFFECTS,
                         "shape", [LABEL[x] for x in EFFECTS], styles)
        axes[j].set_title(quantity)
    fig.legend([plt.Line2D([], [], color=c, marker=m, ms=3.2, lw=0.9,
                           mfc=c if f else "white")
                for _, m, c, f in styles],
               ["power law model", "exponential model", "flexible model"],
               loc="lower center", ncol=3, frameon=False, fontsize=6.5)
    save(fig, "figS4_curve_shape")


def prior_figure():
    """Every effect (average and each direction) under each prior
    variant: colour = effect, marker = variant, baseline filled."""
    p = pd.read_csv(RESULTS / "prior_sensitivity.csv")
    variants = [("baseline", "baseline priors", "o"),
                ("wider", "effect priors doubled", "^"),
                ("narrower", "effect priors halved", "v"),
                ("weak pooling", "weak pooling", "D"),
                ("neutral learning", "neutral learning prior", "s")]
    gap = len(variants) + 1.5
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 6.0), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.88, bottom=0.14,
                        hspace=0.55, wspace=0.18)
    for r, quantity in enumerate(QUANTITIES):
        for c, outcome in enumerate(OUTCOMES):
            ax = axes[r, c]
            letter(ax, "abcdefgh"[4 * r + c], dx=-0.55 if c == 0 else -0.1)
            table = p[(p.outcome == outcome) & (p.quantity == quantity)]
            for i, effect in enumerate(EFFECTS):
                for k, (variant, _, marker) in enumerate(variants):
                    x = table[(table.effect == effect)
                              & (table.variant == variant)].iloc[0]
                    y = -(i * gap + k)
                    ax.hlines(y, x.ci90_lo, x.ci90_hi, color=COLOR[effect],
                              lw=0.8)
                    ax.plot(x["median"], y, marker, color=COLOR[effect],
                            ms=3, mew=0.7, mfc=COLOR[effect] if k == 0
                            else "white")
            ax.axvline(0, **ZERO)
            ax.set_yticks(-(np.arange(len(EFFECTS)) * gap
                            + (len(variants) - 1) / 2),
                          [LABEL[e].replace(" misaligned", "\nmisaligned")
                           .replace(" misalignment", "\nmisalignment")
                           for e in EFFECTS])
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xlim(*XLIM[outcome])
            ax.set_xlabel("% vs aligned")
            ax.set_title(TITLE[outcome])
        top = axes[r, 0].get_position().y1
        fig.text(0.01, top + 0.075, quantity, fontsize=8, fontweight="bold")
    fig.legend([plt.Line2D([], [], color="0.3", marker=m, ms=3.5, lw=0.8,
                           mew=0.7, mfc="0.3" if k == 0 else "white")
                for k, (_, _, m) in enumerate(variants)],
               [lab for _, lab, _ in variants], loc="lower center",
               ncol=5, frameon=False, fontsize=6.3)
    save(fig, "figS5_prior_sensitivity")


results_figure(["time", "drops"], "fig2_results")
results_figure(["cipl", "ciap"], "figS1_paths")
posterior_figure()
predictive_figure()
curve_shape_figure()
prior_figure()
print("figures saved to", FIGURES)
