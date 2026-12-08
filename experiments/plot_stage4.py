r"""Figures for Stage 4 (reads tuning.json, results.json and family_stats__<test>.json).

    .venv\Scripts\python experiments\plot_stage4.py results\stage4\synthetic_v1 synthetic_test

Colours: dataviz reference palette in fixed slot order (blue, orange, aqua, yellow, magenta). With five
families on one dot plot the all-pairs colour floor is not guaranteed past three slots, so every family
also has its own marker shape and a text label on the y-axis: identity never relies on colour alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "D", "^", "v"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SHORT = {"SEARCH_CLOTHING": "SEARCH", "TRY_ON_ITEM": "TRY_ON", "CHANGE_ATTRIBUTE": "CHANGE",
         "FILTER_PRICE": "FILTER", "RECOMMEND_OUTFIT": "RECOMMEND", "COMPARE_ITEMS": "COMPARE",
         "SELECT_ITEM": "SELECT", "SMALL_TALK_HELP": "SMALL_TALK"}
METRICS = [("intent_accuracy", "Intent accuracy"), ("intent_macro_f1", "Intent macro-F1"),
           ("slot_f1", "Slot F1 (exact span)"), ("frame_accuracy", "Semantic-frame accuracy")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def training_curves(run: Path, out: Path) -> None:
    tuning = json.loads((run / "tuning.json").read_text(encoding="utf-8"))
    res = json.loads((run / "results.json").read_text(encoding="utf-8"))
    encs = list(tuning["encoders"])
    fig, axes = plt.subplots(2, len(encs), figsize=(5.2 * len(encs), 6.2), squeeze=False)
    for c, enc in enumerate(encs):
        # top: learning-rate search (tuning seed) - validation selection score per epoch
        ax = axes[0][c]
        for i, run_ in enumerate(tuning["encoders"][enc]["runs"]):
            h = run_["history"]
            ax.plot([x["epoch"] for x in h], [x["val_selection_score"] for x in h], color=SERIES[i], lw=2,
                    marker=MARKERS[i], ms=4, label=f"lr {run_['lr']:g}" + ("  (chosen)" if run_["lr"] == tuning["encoders"][enc]["chosen_lr"] else ""))
        ax.set_title(f"{enc}: learning-rate search (seed {tuning['tuning_seed']})", fontsize=9, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation score\nmean(intent macro-F1, slot F1)")
        ax.legend(frameon=False, fontsize=8)
        _clean(ax)
        # bottom: final runs - train loss (left axis would need a 2nd scale -> plot as separate panel row)
        ax = axes[1][c]
        seeds = sorted(m for m in res["models"] if m.startswith(enc + "_s"))
        for i, m in enumerate(seeds):
            h = res["models"][m]["config"]["history"]
            ax.plot([x["epoch"] for x in h], [x["train_loss"] for x in h], color=SERIES[i % len(SERIES)], lw=1.6,
                    marker=MARKERS[i % len(MARKERS)], ms=3.5, label=m.split("_")[-1])
            best = res["models"][m]["config"]["best_epoch"]
            ax.scatter([best], [h[best - 1]["train_loss"]], s=60, facecolor="none", edgecolor=TEXT, lw=1, zorder=4)
        ax.set_yscale("log")
        ax.set_title(f"{enc}: training loss, 5 seeds (circle = epoch kept by early stopping)", fontsize=9, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training loss (log)")
        ax.legend(frameon=False, fontsize=8, ncol=5)
        _clean(ax)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def comparison(run: Path, test: str, out: Path) -> None:
    stats = json.loads((run / f"family_stats__{test}.json").read_text(encoding="utf-8"))
    fams = list(stats["families"])
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 3.2), sharey=True)
    for ax, (key, title) in zip(axes, METRICS):
        for i, fam in enumerate(fams):
            d = stats["families"][fam][key]
            lo, hi = d["ci95_template_cluster"]
            y = len(fams) - 1 - i
            ax.plot([lo, hi], [y, y], color=SERIES[i], lw=2, solid_capstyle="round", zorder=2)
            if len(d["per_seed"]) > 1:
                ax.scatter(d["per_seed"], [y] * len(d["per_seed"]), s=10, color=SERIES[i], alpha=0.55, zorder=3, lw=0)
            ax.scatter([d["mean"]], [y], s=46, color=SERIES[i], marker=MARKERS[i], edgecolor="white", lw=1.5, zorder=4)
            ax.annotate(f"{d['mean']:.3f}", (d["mean"], y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlim(0.5, 1.0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(fams)), list(reversed(fams)))
    axes[0].set_ylim(-0.6, len(fams) - 0.4)
    fig.suptitle(f"{test}: n={stats['n_utterances']} utterances / {stats['n_templates']} templates. Large mark = mean over "
                 "seeds; small dots = individual seeds; bar = 95% template-level bootstrap CI",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / f"model_comparison__{test}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def confusions(run: Path, test: str, out: Path) -> None:
    res = json.loads((run / "results.json").read_text(encoding="utf-8"))
    labels = [SHORT[x] for x in res["intent_labels"]]
    fams: dict[str, list[np.ndarray]] = {}
    for m, e in res["models"].items():
        fam = m.rsplit("_s", 1)[0] if m.rsplit("_s", 1)[-1].isdigit() else m
        fams.setdefault(fam, []).append(np.array(e["test"][test]["intent"]["confusion_matrix"], dtype=float))
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    n = len(fams)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.0 * cols, 5.2 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, (fam, cms) in zip(axes.flat, fams.items()):
        cm = np.mean(cms, axis=0)
        rs = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
        ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j] >= 0.05:
                    txt = f"{cm[i, j]:.0f}" if len(cms) == 1 else f"{cm[i, j]:.1f}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                            color="white" if norm[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
        ax.set_xlabel("Predicted intent")
        ax.set_ylabel("Gold intent")
        ax.set_title(fam + (f"  (mean of {len(cms)} seeds)" if len(cms) > 1 else ""), fontsize=9, loc="left")
        ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Intent confusion matrices on {test} (shade = share of gold row; numbers = counts)",
                 fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / f"confusion_matrices__{test}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("test_name")
    args = ap.parse_args()
    out = args.run_dir / "figures"
    out.mkdir(exist_ok=True)
    training_curves(args.run_dir, out)
    comparison(args.run_dir, args.test_name, out)
    confusions(args.run_dir, args.test_name, out)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
