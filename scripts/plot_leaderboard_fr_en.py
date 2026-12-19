"""Deux leaderboards côte à côte, français et anglais (docs/figures/leaderboard_fr_en.png).

    python scripts/plot_leaderboard_fr_en.py        # nécessite matplotlib ; valeurs : docs/report.md, §3.6
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "leaderboard_fr_en.png"
INK, MUTED, BLUE, GREY, LINE = "#191919", "#666666", "#257de0", "#c9c8c3", "#8a8984"
OURS = "Hyperglot (nous)"
BOARDS = {
    "Français": [(OURS, 2.678), ("WhiFlash", 1.651), ("AngelSlim", 1.541)],
    "Anglais": [("WhiFlash", 3.028), (OURS, 2.8446), ("AngelSlim", 2.247)],
}


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharex=True)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.75, bottom=0.17, wspace=0.62)
    for ax, (lang, rows) in zip(axes, BOARDS.items()):
        rows = sorted(rows, key=lambda r: -r[1])
        for i, (name, v) in enumerate(rows):
            ours = name == OURS
            ax.barh(i, v, height=0.68, color=BLUE if ours else GREY)
            w = "bold" if ours else "normal"
            ax.text(-0.06, i, f"{i + 1}. {name}", ha="right", va="center", fontsize=15, color=INK, weight=w)
            ax.text(v + 0.05, i, f"{v:.2f}".replace(".", ","), va="center", fontsize=18, color=INK, weight=w)
        ax.axvline(1, color=LINE, lw=1.4, ls="--", zorder=0)
        ax.text(1.03, len(rows) - 0.45, "sans drafter : 1", fontsize=11, color=MUTED, va="center")
        ax.set_title(lang, loc="left", fontsize=21, weight="bold", color=INK, pad=14, x=-0.42)
        ax.set(xlim=(0, 3.45), ylim=(len(rows) - 0.3, -0.6))
        ax.axis("off")
    fig.text(0.02, 0.93, "Leaderboard des drafters pour Qwen3-4B", fontsize=25, weight="bold", color=INK, va="center")
    fig.text(0.02, 0.865, "Tokens produits à chaque étape (τ). Plus la barre est longue, plus la génération est rapide.",
             fontsize=14.5, color=MUTED, va="center")
    fig.text(0.02, 0.06, "MT-Bench, 80 questions, 2 tours, k = 5, décodage glouton, mêmes réglages pour tous. "
             "WhiFlash : licence non commerciale.", fontsize=11.5, color=MUTED, va="center")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, facecolor="white")


if __name__ == "__main__":
    main()
