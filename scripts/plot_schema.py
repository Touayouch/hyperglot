"""Schéma du fonctionnement d'Hyperglot : un cycle de génération, puis la fabrication du drafter.

Usage : python scripts/plot_schema.py  (écrit docs/figures/schema.png)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "schema.png"
INK, MUTED = "#1a1a19", "#5f5e5a"
BLUE, BLUE_BG = "#257de0", "#e6f0fc"
GREY, GREY_BG = "#8a8984", "#f3f2ee"
GREEN, GREEN_BG = "#0a8f5b", "#e2f5ec"
RED, RED_BG = "#c8372d", "#fbe8e6"


def box(ax, x, y, w, h, title, lines="", edge=GREY, fill=GREY_BG):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=1.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=13.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.0, lines, ha="center", va="top", fontsize=11.5, color=INK, linespacing=1.4)


def token(ax, x, y, text, edge=GREY, fill="white", w=7.0):
    ax.add_patch(FancyBboxPatch((x, y), w, 4, boxstyle="round,pad=0,rounding_size=0.8", fc=fill, ec=edge, lw=1.6))
    ax.text(x + w / 2, y + 1.9, text, ha="center", va="center", fontsize=12, color=INK)


def arrow(ax, points):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=MUTED, lw=1.8, solid_joinstyle="miter")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=17, color=MUTED, lw=1.8,
                                 shrinkA=0, shrinkB=0))


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 10.6))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 150), ylim=(0, 99.4))
    ax.axis("off")
    ax.text(5, 94.5, "Comment fonctionne Hyperglot", fontsize=22, weight="bold", color=INK, va="center")
    ax.text(5, 90.2, "Un petit modèle (le drafter) devine plusieurs mots d'avance. Le grand modèle les vérifie en une seule fois.",
            fontsize=13.5, color=MUTED, va="center")

    # 1. Un cycle de génération
    ax.text(5, 83.5, "1. Pendant la génération : un cycle", fontsize=16, weight="bold", color=INK, va="center")
    xs, w, y, h = (5, 41.5, 78, 114.5), 30.5, 61, 17
    box(ax, xs[0], y, w, h, "Texte déjà écrit", "Le grand modèle l'a lu.\nIl transmet au drafter\nce qu'il en a compris.")
    box(ax, xs[1], y, w, h, "Drafter Hyperglot", "Petit et rapide.\nIl devine 3 tokens,\nl'un après l'autre.", BLUE, BLUE_BG)
    box(ax, xs[2], y, w, h, "Grand modèle (Qwen3-4B)", "Il vérifie les 3 tokens\nen un seul passage.")
    box(ax, xs[3], y, w, h, "Résultat", "On garde les tokens justes.\nAu premier faux, on prend\ncelui du grand modèle.", GREEN, GREEN_BG)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, [(a + w + 0.6, y + h / 2), (b - 0.6, y + h / 2)])

    ty = 52.5
    ax.text(xs[0] + w / 2, ty + 2, "« La capitale de la France »", ha="center", va="center", fontsize=12.5, color=INK)
    tx = lambda i, j: xs[i] + 3.5 + 8.25 * j  # noqa: E731
    for j, t in enumerate(("est", "Paris", "et")):
        token(ax, tx(1, j), ty, t, BLUE, BLUE_BG)
    for j, t in enumerate(("est ✓", "Paris ✓", "et ✗")):
        ok = "✓" in t
        token(ax, tx(2, j), ty, t, GREEN if ok else RED, GREEN_BG if ok else RED_BG, 7.4)
    for j, t in enumerate(("est", "Paris", ",")):
        token(ax, tx(3, j), ty, t, GREEN if j < 2 else GREY, GREEN_BG if j < 2 else GREY_BG)
    ax.text(xs[3] + w / 2, ty - 2.4, "3 tokens en 1 cycle, au lieu de 1", ha="center", va="center", fontsize=12,
            weight="bold", color=INK)
    mid = xs[3] + w / 2
    arrow(ax, [(mid, ty - 4.4), (mid, 44.5), (xs[0] + w / 2, 44.5), (xs[0] + w / 2, ty - 0.6)])
    ax.text(xs[1] + w + 3, 44.5, "On recommence avec le texte allongé", ha="center", va="center", fontsize=12,
            color=MUTED, bbox=dict(fc="white", ec="none", pad=5))

    # 2. Fabrication du drafter
    ax.plot([5, 145], [39, 39], color="#dcdbd5", lw=1.2)
    ax.text(5, 34.5, "2. Avant : comment nous fabriquons le drafter", fontsize=16, weight="bold", color=INK, va="center")
    y = 12
    box(ax, xs[0], y, w, h, "Questions", "15 000 en français\n5 000 en anglais")
    box(ax, xs[1], y, w, h, "Réponses", "Écrites par Qwen3-4B,\npour que le drafter apprenne\nà deviner son style.")
    box(ax, xs[2], y, w, h, "Entraînement", "Départ : drafter public AngelSlim.\nNouveau vocabulaire choisi\npour le français et l'anglais.", BLUE, BLUE_BG)
    box(ax, xs[3], y, w, h, "Drafter Hyperglot (E4b)", "En français : 2,57 fois\nla vitesse du modèle seul\n(1 requête, vLLM, GPU T4).", GREEN, GREEN_BG)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, [(a + w + 0.6, y + h / 2), (b - 0.6, y + h / 2)])
    ax.text(5, 5, "Le grand modèle n'est pas modifié et décide de chaque token : le drafter change la vitesse, pas la qualité. "
            "Phrase d'exemple inventée pour l'illustration.", fontsize=11.5, color=MUTED, va="center")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=120, facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
