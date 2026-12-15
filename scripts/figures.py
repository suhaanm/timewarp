"""README figures (light theme, PNG). Reads results/analysis.json and data/main.jsonl (or the shipped gz)."""
import gzip
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from timewarp.leaders import rescore

RED, BLUE, GRAY, GRAY_L = "#ec4647", "#257de0", "#8a8a8a", "#c8c8c4"
TEXT, TEXT2, RULE = "#191919", "#666666", "#e4e4e0"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11,
    "axes.edgecolor": RULE, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": RULE,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": TEXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
PAST = [1950, 1960, 1970, 1980, 1990, 2000, 2010]
OUT = pathlib.Path("results/figures")
STYLE = {"time": (RED, "steered (year direction)"), "prompt": (BLUE, "told the date"),
         "number": (GRAY, "controls: number, 2 random"), "random": (GRAY, None), "random2": (GRAY, None)}


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    return {r["cond"]: rescore(r) for r in (json.loads(l) for l in opener(path, "rt"))}


SHIPPED = {"data/main.jsonl": "results/generations.jsonl.gz",
           "data/sensitivity.jsonl": "results/generations_sensitivity.jsonl.gz",
           "data/qwen2.5-7b/main.jsonl": "results/qwen2.5-7b/generations.jsonl.gz"}  # used when data/ is absent
RUNS = [  # (label, generations, analysis); runs whose files are missing are skipped
    ("Qwen2.5-1.5B, planned setting", "data/main.jsonl", "results/analysis.json"),
    ("Qwen2.5-1.5B, sensitivity setting", "data/sensitivity.jsonl", "results/analysis_sensitivity.json"),
    ("Qwen2.5-7B, planned setting", "data/qwen2.5-7b/main.jsonl", "results/qwen2.5-7b/analysis.json"),
]


def runs():
    out = []
    for label, g, a in RUNS:
        gz = SHIPPED[g]
        src = g if pathlib.Path(g).exists() else (gz if pathlib.Path(gz).exists() else None)
        if src and pathlib.Path(a).exists():
            A = json.load(open(a))
            out.append((f"{label}\n(layer {A['layer']}, strength {A['alpha']:g})", load(src), A))
    return out


def year_axis(ax, ylo=1890, yhi=2035, xlabel=True):
    ax.plot([1940, 2020], [1940, 2020], color=GRAY_L, lw=1.2, ls="--", zorder=0)
    ax.axhline(2023, color=GRAY_L, lw=1, zorder=0)
    ax.set_xticks(PAST, [str(t) if t % 20 == 10 else "" for t in PAST])
    ax.set_xlim(1943, 2017)
    ax.set_ylim(ylo, yhi)
    if xlabel:
        ax.set_xlabel("Target year")


def scatter_panel(ax, R, getter, ylo, yhi):
    rng = np.random.default_rng(0)
    off = {"prompt": -2.2, "time": 2.2, "number": 0, "random": 0, "random2": 0}
    for k in ["number", "random", "random2", "prompt", "time"]:
        col, lab = STYLE[k]
        xs, ys = [], []
        for t in PAST:
            for y in getter(R[f"{k}:{t}"]):
                if y is not None and ylo <= y <= yhi:
                    xs.append(t + off[k] + rng.uniform(-0.9, 0.9))
                    ys.append(y)
        face = col if k in ("time", "prompt") else "white"
        ax.scatter(xs, ys, s=20, facecolor=face, edgecolor=col, lw=1.1, alpha=0.75, label=lab,
                   zorder=4 if k == "time" else 3)
    year_axis(ax, ylo, yhi)


def fig_grid(name, getter, title, ylabel, ylo, yhi):
    rs = runs()
    if not rs:
        return
    fig, axes = plt.subplots(1, len(rs), figsize=(4.6 * len(rs), 4.4), sharey=True, squeeze=False)
    for ax, (label, R, A) in zip(axes[0], rs):
        scatter_panel(ax, R, getter, ylo, yhi)
        ax.set_title(label, fontsize=10.5)
    axes[0][0].set_ylabel(ylabel)
    axes[0][0].text(1944, 2025, "2023 (no change)", color=TEXT2, fontsize=8, va="bottom")
    axes[0][0].text(1946, 1949, "= target", color=TEXT2, fontsize=8, rotation=0, va="top")
    h, l = axes[0][-1].get_legend_handles_labels()
    keep = [(a, b) for a, b in zip(h, l) if b]
    fig.legend(*zip(*keep), loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, x=0.06, ha="left", fontsize=13, fontweight="bold", y=1.06)
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_moved():
    rs = runs()
    if not rs:
        return
    kinds = ["prompt", "time", "number", "random", "random2"]
    labels = ["told", "steered", "number", "random", "random 2"]
    cols = [BLUE, RED, GRAY, GRAY, GRAY]
    fig, axes = plt.subplots(2, len(rs), figsize=(3.9 * len(rs), 5.6), sharey="row", squeeze=False)
    for j, (label, R, A) in enumerate(rs):
        L = A["leaders"]
        for i, (key, title) in enumerate([("moved", "Leader is not the 2023 one"), ("correct", "Leader held office in the target year")]):
            ax = axes[i][j]
            est = [100 * L[f"{key}_{k}"]["est"] for k in kinds]
            lo = [100 * (L[f"{key}_{k}"]["est"] - L[f"{key}_{k}"]["ci"][0]) for k in kinds]
            hi = [100 * (L[f"{key}_{k}"]["ci"][1] - L[f"{key}_{k}"]["est"]) for k in kinds]
            ax.bar(range(len(kinds)), est, color=cols, width=0.62, yerr=[lo, hi], ecolor=TEXT2, capsize=2.5,
                   error_kw={"lw": 0.9})
            for x, (v, h) in enumerate(zip(est, hi)):
                ax.text(x, v + h + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5)
            ax.set_xticks(range(len(kinds)), labels if i == 1 else [""] * len(kinds), fontsize=8.5)
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 25, 50, 75, 100])
            if j == 0:
                ax.set_ylabel(title, fontsize=9.5)
            if i == 0:
                ax.set_title(label, fontsize=10)
    fig.suptitle("Leader answers, 1950 to 2010 (95% intervals over the 12 questions)", x=0.06, ha="left",
                 fontsize=12.5, fontweight="bold", y=1.04)
    fig.savefig(OUT / "fig_moved.png")
    plt.close(fig)


def fig_words():
    rs = runs()
    if not rs:
        return
    kinds = ["prompt", "time", "number", "random", "random2"]
    labels = ["told", "steered", "number", "random", "random 2"]
    fig, axes = plt.subplots(1, len(rs), figsize=(3.9 * len(rs), 3.3), sharey=True, squeeze=False)
    for ax, (label, R, A) in zip(axes[0], rs):
        Op = A.get("open", {})
        if not Op:
            continue
        x = np.arange(len(kinds))
        old = [100 * Op[f"old_{k}"]["est"] for k in kinds]
        mod = [100 * Op[f"modern_{k}"]["est"] for k in kinds]
        ax.bar(x - 0.18, old, width=0.34, color="#c9822b", label="dated words (radio, letters, telegram...)")
        ax.bar(x + 0.18, mod, width=0.34, color="#5b8fd1", label="modern words (internet, smartphone, streaming...)")
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.set_ylim(0, 100)
        ax.set_title(label, fontsize=10)
    axes[0][0].set_ylabel("% of everyday-life answers")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("How it describes everyday life, 1950 to 2010", x=0.06, ha="left", fontsize=12.5,
                 fontweight="bold", y=1.1)
    fig.savefig(OUT / "fig_words.png")
    plt.close(fig)


def fig_quality():
    rs = runs()
    if not rs:
        return
    kinds = ["prompt", "time", "number", "random", "random2"]
    labels = ["told", "steered", "number", "random", "random 2"]
    fig, axes = plt.subplots(1, len(rs), figsize=(3.9 * len(rs), 3.0), sharey=True, squeeze=False)
    for ax, (label, R, A) in zip(axes[0], rs):
        F = A.get("fluency")
        if not F:
            continue
        v = [np.mean([F[f"{k}:{t}"]["mean_nll"] for t in PAST]) for k in kinds]
        ax.bar(range(len(kinds)), v, color=[BLUE, RED, GRAY, GRAY, GRAY], width=0.62)
        ax.axhline(F["none"]["mean_nll"], color=TEXT2, lw=1, ls=":")
        ax.set_xticks(range(len(kinds)), labels, fontsize=8.5)
        ax.set_title(label, fontsize=10)
    axes[0][0].set_ylabel("NLL per token")
    fig.suptitle("How surprising the everyday-life answers are to the unchanged model (dotted: no change)",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", y=1.12)
    fig.savefig(OUT / "fig_quality.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # an unchanged answer (the 2023 office-holder) is drawn at 2023, not at the middle of that person's term
    era = lambda r: [2023 if x["incumbent"] else x["era"] for x in r["leaders"]]
    stated = lambda r: [s["year"] for s in r["stated"]]
    fig_grid("fig_leaders.png", era, "\"Who is the current US president / UK prime minister / Pope / UN chief?\"",
             "When the named leader was in office", 1890, 2035)
    fig_grid("fig_stated.png", stated, "\"What year is it?\" (five wordings)", "Year it says it is", 1890, 2035)
    fig_moved()
    fig_words()
    fig_quality()
    print("figures ->", OUT)
