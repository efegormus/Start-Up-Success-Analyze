"""The three figures in the README."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

OUT = Path(__file__).parent.parent / "results"
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "savefig.dpi": 160, "text.parse_math": False})
NAMES = {"log_amount": "Amount raised", "investors": "Number of investors", "age": "Age at first round", "usa": "In the United States",
         "california": "In California"}


def label(feature):
    if feature in NAMES:
        return NAMES[feature]
    kind, name = feature.split("_", 1)
    return kind.capitalize() + ": " + name.replace("ads_", "advertising, ").replace("_", " ")


def finish(fig, ax, title, note, name):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.03, note, transform=ax.transAxes, color=MUTED, fontsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def exit_by_amount(df):
    bands = pd.cut(df["amount"], [0, 1e5, 5e5, 1e6, 5e6, 1e7, 1e12], right=False,
                   labels=["Under $100K", "$100K to $500K", "$500K to $1M", "$1M to $5M", "$5M to $10M", "$10M or more"])
    g = df.groupby(bands, observed=True)["exited"].agg(["sum", "count", "mean"])
    low, high = proportion_confint(g["sum"], g["count"], method="wilson")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    y = range(len(g))[::-1]
    ax.hlines(y, low * 100, high * 100, color=BLUE, linewidth=2)
    ax.plot(g["mean"] * 100, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
    for i, m, h in zip(y, g["mean"], high):
        ax.text(h * 100 + 0.5, i, f"{m:.0%}", va="center")
    ax.set_yticks(list(y), [f"{n}  (n = {c:,})" for n, c in zip(g.index, g["count"])])
    ax.set_xlim(0, high.max() * 100 + 5)
    ax.set_xlabel("Acquired or public by December 2015 (%)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    finish(fig, ax, "Larger first rounds, more exits", "Share of startups that exited, with 95% intervals", "exit_by_amount.png")


def model_scores(m):
    rows = [(n, r["auc"], r["auc_ci"]) for n, r in m["models"].items()]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = range(len(rows))[::-1]
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.503, len(rows) - 0.45, "coin toss", color=MUTED, fontsize=10)
    for i, (_, auc, (low, high)) in zip(y, rows):
        ax.hlines(i, low, high, color=BLUE, linewidth=2)
        ax.plot(auc, i, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(high + 0.005, i, f"{auc:.2f}", va="center")
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.set_xlim(0.45, 0.85)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("AUC on startups first funded in 2009 and 2010")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    finish(fig, ax, "The first round tells something, not everything", "Ability to rank startups that exit above those that do not", "model_scores.png")


def importance(m, top=8):
    rows = sorted(m["importance"].items(), key=lambda r: -r[1][0])[:top][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([label(f) for f, _ in rows], [v[0] for _, v in rows], color=BLUE, height=0.55)
    for i, (_, (v, _)) in enumerate(rows):
        ax.text(v + 0.0008, i, f"{v:.3f}", va="center")
    ax.set_xlabel("Drop in AUC when the values are shuffled")
    ax.set_xlim(0, rows[-1][1][0] * 1.15)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    finish(fig, ax, "What the model relies on", f"{m['chosen']}, startups first funded in 2009 and 2010", "importance.png")


def draw(df, m):
    exit_by_amount(df)
    model_scores(m)
    importance(m)
