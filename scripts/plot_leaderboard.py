"""Leaderboard des drafters de Qwen3-4B (docs/figures/leaderboard.png). Valeurs : docs/report.md, §3.6 à 3.9.

    python scripts/plot_leaderboard.py        # nécessite matplotlib
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "leaderboard.png"
INK, MUTED, LINE, BLUE, TINT = "#191919", "#666666", "#e3e3e0", "#257de0", "#eaf2fc"
COLS = [("Hyperglot", "E4b, français + anglais"), ("EAGLE-DE", "DE1, allemand + anglais"), ("AngelSlim", "drafter public"),
        ("WhiFlash", "public, non commercial"), ("Sans drafter", "Qwen3-4B seul")]
ROWS = [
    ("Tokens produits par cycle (τ, k = 5)", None),
    ("Conversation en français|MT-Bench FR", (2.678, None, 1.541, 1.651, 1.0)),
    ("Conversation en allemand|MT-Bench DE", (1.647, 2.578, 1.496, None, 1.0)),
    ("Conversation en anglais|MT-Bench EN", (2.8449, 2.826, 2.247, 3.028, 1.0)),
    ("Traduction anglais → français|WMT14", (1.896, None, 1.211, 1.309, 1.0)),
    ("Résumé en français|OrangeSum", (2.366, None, 1.419, 1.550, 1.0)),
    ("Vitesse réelle, 1 requête à la fois (tokens/s)", None),
    ("Français|MT-Bench FR", (49.5, None, 30.9, None, 19.3)),
    ("Allemand|MT-Bench DE", (33.4, 49.1, 28.1, None, 15.7)),
    ("Anglais|MT-Bench EN", (52.1, 52.7, 44.0, None, 18.9)),
    ("Vitesse réelle, 8 requêtes à la fois (tokens/s)", None),
    ("Français|MT-Bench FR", (224.6, None, 141.8, None, 154.6)),
    ("Allemand|MT-Bench DE", (150.1, 224.6, 126.1, None, 140.9)),
    ("Anglais|MT-Bench EN", (228.7, 234.2, 192.1, None, 141.4)),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 13))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 150), ylim=(130, 0))
    ax.axis("off")
    ax.text(6, 8, "Leaderboard des drafters pour Qwen3-4B", fontsize=24, weight="bold", color=INK, va="center")
    ax.text(6, 13.5, "Plus haut = mieux. Le meilleur score mesuré de chaque ligne est en bleu.", fontsize=13.5, color=MUTED, va="center")
    cx = [63 + 18.5 * i for i in range(5)]
    ax.add_patch(Rectangle((cx[0] - 9, 18), 36.5, 100.9, fc=TINT, ec="none"))
    for i, (x, (name, sub)) in enumerate(zip(cx, COLS)):
        ax.text(x, 22, name, ha="center", va="center", fontsize=14.5, weight="bold", color=BLUE if i < 2 else INK)
        ax.text(x, 25.7, sub, ha="center", va="center", fontsize=9.5, color=MUTED)
    y = 29
    for label, vals in ROWS:
        ax.plot([6, 146], [y, y], color=LINE, lw=1.2)
        if vals is None:
            ax.text(6, y + 4, label, fontsize=12.5, weight="bold", color=INK, va="center",
                    bbox={"fc": "none", "ec": "none"})
            y += 6.5
            continue
        name, bench = label.split("|")
        ax.text(6, y + 2.3, name, fontsize=13, color=INK, va="center")
        ax.text(6, y + 4.9, bench, fontsize=10, color=MUTED, va="center")
        best = max(v for v in vals if v is not None)
        for x, v in zip(cx, vals):
            top = v == best
            if top:
                ax.add_patch(FancyBboxPatch((x - 6, y + 1), 12, 4.4, boxstyle="round,pad=0,rounding_size=1", fc=BLUE, ec="none"))
            txt = "—" if v is None else f"{v:.{2 if best < 10 else 1}f}".replace(".", ",")
            ax.text(x, y + 3.3, txt, ha="center", va="center", fontsize=14, weight="bold" if top else "normal",
                    color="white" if top else (MUTED if v is None else INK))
        y += 6.4
    ax.plot([6, 146], [y, y], color=LINE, lw=1.2)
    ax.text(6, 121, "— : non mesuré. τ : MT-Bench, 80 questions, 2 tours. Vitesse : vLLM 0.34, 1 × T4, fp16, k = 3, 40 questions. "
            "Décodage glouton (température 0).\nMesures faites par l'équipe Hyperglot, mêmes réglages pour tous les drafters.",
            fontsize=10.5, color=MUTED, va="top", linespacing=1.5)
    print("bas du tableau", y)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, facecolor="white")


if __name__ == "__main__":
    main()
