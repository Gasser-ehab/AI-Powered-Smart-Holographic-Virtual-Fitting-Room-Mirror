r"""Figures for a finished run (reads results.json and template_cluster_stats__<test>.json).

    .venv\Scripts\python experiments\plot_baselines.py results\baselines\synthetic_v1 synthetic_test

Colours: first three categorical slots of the dataviz reference palette (documented as passing
all-pairs colour-vision checks); each model also has its own marker shape, so identity never
relies on colour alone. Confusion matrices use the single-hue blue sequential ramp.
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

SERIES = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "D"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SHORT = {"SEARCH_CLOTHING": "SEARCH", "TRY_ON_ITEM": "TRY_ON", "CHANGE_ATTRIBUTE": "CHANGE",
         "FILTER_PRICE": "FILTER", "RECOMMEND_OUTFIT": "RECOMMEND", "COMPARE_ITEMS": "COMPARE",
         "SELECT_ITEM": "SELECT", "SMALL_TALK_HELP": "SMALL_TALK"}
METRICS = [("intent_accuracy", "Intent accuracy"), ("intent_macro_f1", "Intent macro-F1"),
           ("slot_f1", "Slot F1 (exact span)"), ("frame_accuracy", "Semantic-frame accuracy")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})


def comparison(run: Path, test: str, out: Path) -> None:
    stats = json.loads((run / f"template_cluster_stats__{test}.json").read_text(encoding="utf-8"))
    models = list(stats["models"])
    fig, axes = plt.subplots(1, len(METRICS), figsize=(11, 2.6), sharey=True)
    for ax, (key, title) in zip(axes, METRICS):
        for i, m in enumerate(models):
            d = stats["models"][m][key]
            lo, hi = d["ci95_template_cluster"]
            y = len(models) - 1 - i
            ax.plot([lo, hi], [y, y], color=SERIES[i], lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([d["point"]], [y], s=46, color=SERIES[i], marker=MARKERS[i], edgecolor="white",
                       linewidth=1.5, zorder=3)
            ax.annotate(f"{d['point']:.3f}", (d["point"], y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT)
        ax.set_title(title, fontsize=9, loc="left", color=TEXT)
        ax.set_xlim(0.5, 1.0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(models)), list(reversed(models)))
    axes[0].set_ylim(-0.6, len(models) - 0.4)
    fig.suptitle(f"Stage 3 baselines on {test} (n={stats['n_utterances']} utterances, {stats['n_templates']} templates) "
                 "- point estimate with 95% template-level bootstrap CI", fontsize=9.5, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / f"model_comparison__{test}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def confusions(run: Path, test: str, out: Path) -> None:
    res = json.loads((run / "results.json").read_text(encoding="utf-8"))
    labels = [SHORT[x] for x in res["intent_labels"]]
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    models = list(res["models"])
    fig, axes = plt.subplots(1, len(models), figsize=(5.0 * len(models), 5.3))
    for ax, m in zip(np.atleast_1d(axes), models):
        cm = np.array(res["models"][m]["test"][test]["intent"]["confusion_matrix"], dtype=float)
        rows = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
        ax.set_xlabel("Predicted intent")
        ax.set_ylabel("Gold intent")
        acc = res["models"][m]["test"][test]["intent"]["accuracy"]
        ax.set_title(f"{m}  (accuracy {acc:.3f})", fontsize=9, loc="left", color=TEXT)
        ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Intent confusion matrices on {test} (cell shade = share of the gold row; numbers = counts)",
                 fontsize=9.5, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"confusion_matrices__{test}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("test_name")
    args = ap.parse_args()
    out = args.run_dir / "figures"
    out.mkdir(exist_ok=True)
    comparison(args.run_dir, args.test_name, out)
    confusions(args.run_dir, args.test_name, out)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
