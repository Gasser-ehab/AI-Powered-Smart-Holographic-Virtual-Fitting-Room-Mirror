r"""Draw the paper's figures from the results files (no number is typed in by hand).

    .venv\Scripts\python scripts\make_paper_figures.py   -> documentation/paper/fig_pipeline.png, fig_generalisation.png
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from fashion_nlu.paths import PROJECT_ROOT

OUT = PROJECT_ROOT / "documentation" / "paper"
INK, MUTED, GRID = "#1a1a1a", "#555555", "#dddddd"
BLUE, ORANGE = "#2a6fd6", "#d9622b"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "text.color": INK, "axes.labelcolor": INK})


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(3.45, 2.25), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")
    steps = [
        ("User turn", "\"try the second one in red\" (typed, or speech transcript)", "#f2f2f2"),
        ("NLU  (E1 / E2 / E3)", "TRY_ON_ITEM;  position = 2;  color = red", "#dfeafb"),
        ("Dialogue manager  (E4)", "reference resolver + state:  position 2  →  item ID", "#dfeafb"),
        ("Action executor", "run on the catalogue, or ask a clarification question", "#dfeafb"),
        ("Mirror  (demo, not evaluated)", "results, 3D hologram, photo try-on", "#f2f2f2"),
    ]
    h, gap = 10.4, 3.4
    for i, (head, body, fill) in enumerate(steps):
        y = 66 - (i + 1) * h - i * gap
        ax.add_patch(FancyBboxPatch((1, y), 88, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fill, ec="#8a8a8a", lw=0.6))
        ax.text(45, y + h * 0.68, head, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(45, y + h * 0.27, body, ha="center", va="center", fontsize=7)
        if i < len(steps) - 1:
            ax.annotate("", xy=(45, y - gap), xytext=(45, y), arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": INK, "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})
    top, bot = 66 - 3 * h - 2 * gap + h / 2, 66 - 4 * h - 3 * gap + h / 2
    ax.plot([89, 95, 95], [bot, bot, top], color=INK, lw=0.8)
    ax.annotate("", xy=(89, top), xytext=(95, top), arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": INK, "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})
    ax.text(97.5, (top + bot) / 2, "new state", rotation=90, ha="center", va="center", fontsize=6.5, color=MUTED)
    fig.savefig(OUT / "fig_pipeline.png", bbox_inches="tight", pad_inches=0.02)


def generalisation() -> None:
    load = lambda rel: json.loads((PROJECT_ROOT / rel).read_text(encoding="utf-8"))["families"]  # noqa: E731
    syn = load("results/stage4/synthetic_v1/family_stats__synthetic_test.json")
    cha = load("results/challenge/challenge_v1/family_stats__challenge_test.json")
    models = [("E1_rules", "Rules (E1)"), ("E2a_tfidf_lr+crf", "LR + CRF (E2a)"),
              ("E2b_tfidf_svm+crf", "SVM + CRF (E2b)"), ("E3a_distilbert", "DistilBERT (E3a)")]
    panels = [("intent_accuracy", "Intent accuracy"), ("slot_f1", "Slot F1"), ("frame_accuracy", "Frame accuracy")]
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.75), dpi=300, sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for i, (fam, _) in enumerate(models):
            for src, dy, color, marker in ((syn, -0.15, BLUE, "o"), (cha, 0.15, ORANGE, "s")):
                lo, hi = src[fam][key]["ci95_template_cluster"]
                ax.plot([lo, hi], [i + dy, i + dy], color=color, lw=1.1, solid_capstyle="round")
                ax.plot(src[fam][key]["mean"], i + dy, marker, color=color, ms=3.4, mec="white", mew=0.4)
        ax.set_title(title, fontsize=8, loc="left", pad=3)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"], fontsize=7, color=MUTED)
        ax.set_yticks(range(4), [m[1] for m in models], fontsize=7)
        ax.set_ylim(3.5, -0.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", ms=3.4, lw=1.1, label="synthetic test (unseen templates)"),
               plt.Line2D([], [], color=ORANGE, marker="s", ms=3.4, lw=1.1, label="challenge set (outside wording)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7, handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / "fig_generalisation.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    generalisation()
    print("->", OUT)
