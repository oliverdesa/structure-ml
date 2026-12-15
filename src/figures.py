"""Rebuild the README figures from aggregate results only."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from representations import LEVELS

INK, GREY, TEAL, RED = "#182f40", "#4e6270", "#007568", "#aa4525"
COLORS = ["#516478", "#3967a3", TEAL, "#9a6936"]
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": GREY,
                     "ytick.color": INK, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0, "font.family": "DejaVu Sans"})


def save(fig, out, name):
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / (name + ".png"), dpi=190, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def performance(metrics, out):
    studies = metrics.study.unique()
    left = min(.17, metrics.lower.min() - .02)
    right = max(.96, metrics.upper.max() + .12)
    fig, axes = plt.subplots(len(studies), 2, figsize=(11, len(studies)*1.95), squeeze=False)
    fig.subplots_adjust(hspace=.48, wspace=.21)
    for i, study in enumerate(studies):
        for j, model in enumerate(["Forest", "Logistic"]):
            ax = axes[i, j]
            data = metrics[(metrics.study == study) & (metrics.model == model)].set_index("level").loc[list(LEVELS)]
            if i == 0:
                ax.set_title(["Random forest", "L2 logistic regression"][j], loc="left", weight="bold",
                             fontsize=14, pad=27)
            if j == 0:
                ax.text(0, 1.07, f"{study}    /    {data.cases.iloc[0]} CRC · {data.controls.iloc[0]} control",
                        transform=ax.transAxes, weight="bold", size=10.5)
            ax.set_xlim(left, right)
            ax.set_ylim(3.55, -.6)
            ax.set_xticks([.2, .4, .5, .6, .8])
            ax.grid(axis="x", color="#e2e7e9", linewidth=.7)
            ax.axvline(.5, ls="--", color="#8f9da4", lw=1)
            ax.set_axisbelow(True)
            ax.set_yticks(range(4), list(LEVELS) if j == 0 else [""]*4)
            ax.tick_params(labelbottom=i == len(studies)-1)
            for k, row in enumerate(data.itertuples()):
                color = COLORS[k]
                ax.plot([row.lower, row.upper], [k, k], color=color, lw=1.6, solid_capstyle="round")
                ax.scatter(row.auc, k, marker="D" if k == 2 else "o", color=color, s=45,
                           zorder=3, edgecolor="white", linewidth=.65)
                ax.text(right-.005, k, f"{row.auc:.3f}", ha="right", va="center", color=color, fontsize=10.5,
                        weight="bold" if k == 2 else "normal")
            if i == len(studies)-1:
                ax.set_xlabel("ROC AUC on the held-out study", labelpad=9)
    save(fig, out, "held-out")


def controls(metrics, within, matched, out):
    forest = metrics.query("level == 'Foldseek' and model == 'Forest'").set_index("study")
    all_rows = pd.concat([within, matched.assign(control="Matched")])
    left = min(.345, all_rows.auc.min()-.02, forest.auc.min()-.12)
    right = max(.84, all_rows.auc.max()+.08, forest.auc.max()+.13)
    fig, axes = plt.subplots(len(forest), 1, figsize=(10.7, 2*len(forest)), squeeze=False)
    fig.subplots_adjust(hspace=.62)
    rng = np.random.default_rng(7)
    for i, (study, ref) in enumerate(forest.iterrows()):
        ax = axes[i, 0]
        ax.set_title(study, loc="left", fontsize=11, weight="bold", pad=10)
        ax.set_ylim(2.55, -.55)
        ax.set_yticks(range(3), ["UniRef100 shuffled", "Sequence groups shuffled", "Groups shuffled within strata"])
        ax.set_xlim(left, right)
        ax.grid(axis="x", color="#e2e7e9", lw=.7)
        ax.set_axisbelow(True)
        ax.axvline(ref.auc, color=RED, lw=1.4)
        ax.text(ref.auc, 1.06, f"Foldseek  {ref.auc:.3f}", transform=ax.get_xaxis_transform(),
                ha="center", color=RED, weight="bold", size=10)
        for j, kind in enumerate(["UniRef100", "MMseqs2", "Matched"]):
            sample = all_rows.loc[(all_rows.study == study) & (all_rows.control == kind), "auc"]
            ax.scatter(sample, j+rng.uniform(-.22, .22, len(sample)), s=19, color=COLORS[j],
                       alpha=.67, edgecolors="none")
            ax.text(right-.005, j, f"{(sample >= ref.auc).sum()} / {len(sample)}", va="center",
                    ha="right", color=INK, size=10)
        if i == 0:
            ax.text(right-.005, 1.06, "≥ Foldseek", transform=ax.get_xaxis_transform(), ha="right", size=10)
        if i == len(forest)-1:
            ax.set_xlabel("ROC AUC on the held-out study", labelpad=9)
        else:
            ax.tick_params(labelbottom=False)
    save(fig, out, "controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=Path("results"))
    parser.add_argument("out", nargs="?", type=Path, default=Path("figures"))
    args = parser.parse_args()
    m = pd.read_csv(args.results/"metrics.csv")
    performance(m, args.out)
    controls(m, pd.read_csv(args.results/"within_family.csv"), pd.read_csv(args.results/"controls.csv"), args.out)
