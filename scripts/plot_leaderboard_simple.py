"""Leaderboard simplifié : une seule mesure, trois langues (docs/figures/leaderboard_simple.png).

    python scripts/plot_leaderboard_simple.py        # nécessite matplotlib ; valeurs : docs/report.md, §3.6 et 3.9
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "leaderboard_simple.png"
INK, MUTED, BLUE, GREY = "#191919", "#666666", "#257de0", "#c9c8c3"
OURS = "Notre drafter"
DATA = {
    "Français": [(OURS, 2.678), ("WhiFlash", 1.651), ("AngelSlim", 1.541)],
    "Allemand": [(OURS, 2.578), ("AngelSlim", 1.496)],
    "Anglais": [("WhiFlash", 3.028), (OURS, 2.8446), ("AngelSlim", 2.247)],
}


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.subplots_adjust(left=0.2, right=0.95, top=0.86, bottom=0.08)
    y = 0.0
    for lang, rows in DATA.items():
        ax.text(-0.72, y, lang, fontsize=21, weight="bold", color=INK, va="center")
        y += 0.95
        for name, v in rows:
            ours = name == OURS
            ax.barh(y, v, height=0.74, color=BLUE if ours else GREY)
            ax.text(-0.05, y, name, ha="right", va="center", fontsize=16, color=INK, weight="bold" if ours else "normal")
            ax.text(v + 0.04, y, f"{v:.2f}".replace(".", ","), va="center", fontsize=19, color=INK,
                    weight="bold" if ours else "normal")
            y += 0.88
        y += 0.5
    ax.set(xlim=(0, 3.3), ylim=(y - 0.6, -0.5))
    ax.axis("off")
    fig.text(0.037, 0.95, "Qui devine le mieux la suite du texte ?", fontsize=26, weight="bold", color=INK, va="center")
    fig.text(0.037, 0.905, "Tokens produits à chaque étape. Sans drafter : 1. Plus la barre est longue, mieux c'est.",
             fontsize=15, color=MUTED, va="center")
    fig.text(0.037, 0.035, "Qwen3-4B, MT-Bench, 80 questions, k = 5. WhiFlash (licence non commerciale) : non mesuré en allemand.\n"
             "Notre drafter : E4b en français et en anglais, DE1 en allemand.", fontsize=11.5, color=MUTED, va="center")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, facecolor="white")


if __name__ == "__main__":
    main()
