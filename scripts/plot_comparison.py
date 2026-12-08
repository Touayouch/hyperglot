"""Figure de comparaison : nos drafters et les drafters publics sur Qwen3-4B (docs/figures/comparaison.png).

    python scripts/plot_comparison.py        # nécessite matplotlib

Toutes les valeurs sont lues dans results/ (MT-Bench pour l'acceptation, vLLM pour la vitesse).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1] / "results"
OUT = R.parent / "docs" / "figures" / "comparaison.png"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1}
STYLE = {"Notre drafter": ("#257de0", "o"), "AngelSlim": ("#f47230", "s"), "WhiFlash": ("#00b894", "^")}
E0, E4B, DE1 = "e0_baselines_qwen3_4b", "e4b_eval_qwen3_4b", "de1_eval_qwen3_4b"
CURVES = {
    "Français": {"Notre drafter": f"{E4B}/e4b_vocab_mix__mt_bench_fr__k5.json",
                 "WhiFlash": f"{E0}/b1_whiflash__mt_bench_fr__k5.json",
                 "AngelSlim": f"{E0}/b1_angelslim__mt_bench_fr__k5.json"},
    "Allemand": {"Notre drafter": f"{DE1}/de1_vocab_mix_de__mt_bench_de__k5.json",
                 "AngelSlim": f"{DE1}/b1_angelslim__mt_bench_de__k5.json"},
    "Anglais": {"WhiFlash": f"{E0}/b1_whiflash__mt_bench_en__k5.json",
                "Notre drafter": f"{E4B}/e4b_vocab_mix__mt_bench_en__k5.json",
                "AngelSlim": f"{E0}/b1_angelslim__mt_bench_en__k5.json"},
}
SPEED = {"Français": ("phase5_speed", "e4b", "fr"), "Allemand": ("phase5_speed_de", "de1", "de"),
         "Anglais": ("phase5_speed", "e4b", "en")}


def num(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def speed(folder: str, name: str, run: str) -> float:
    return json.loads((R / folder / f"{name}.json").read_text(encoding="utf-8"))["runs"][run]["tok_per_s"]


def main() -> None:
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), sharey="row")
    for j, (lang, files) in enumerate(CURVES.items()):
        ax = axes[0, j]
        for i, (name, f) in enumerate(files.items()):
            s = json.loads((R / f).read_text(encoding="utf-8"))["summary"]
            color, marker = STYLE[name]
            ax.plot(range(1, 6), [100 * a for a in s["alpha"]], color=color, marker=marker, lw=2, ms=8,
                    mec="white", mew=1.2, clip_on=False, zorder=4 if name == "Notre drafter" else 3)
            y = 0.93 - 0.085 * i
            ax.plot(0.42, y, marker=marker, color=color, ms=8, transform=ax.transAxes, clip_on=False)
            ax.text(0.46, y, f"{name} : τ {num(s['tau'])}", transform=ax.transAxes, va="center", bbox=BOX, zorder=5,
                    weight="bold" if name == "Notre drafter" else "normal")
        ax.set_title(lang, loc="left", weight="bold", fontsize=13)
        ax.set(xticks=range(1, 6), ylim=(0, 80), xlabel="Nombre de tokens devinés à la suite")

        ax = axes[1, j]
        folder, ours, lg = SPEED[lang]
        for k, (name, key) in enumerate((("Notre drafter", ours), ("AngelSlim", "angelslim"))):
            for b, batch in enumerate(("b1", "b8")):
                gain = speed(folder, key, f"{lg}_{batch}") / speed(folder, "base", f"{lg}_{batch}")
                x = b + (k - 0.5) * 0.34
                ax.bar(x, gain, width=0.31, color=STYLE[name][0], zorder=3)
                y = gain + 0.07 if gain > 1 else 1.07  # au-dessus de la ligne « modèle seul »
                ax.text(x, y, f"×{num(gain)}", ha="center", va="bottom", bbox=BOX, zorder=5)
        ax.axhline(1, color=INK, lw=1, ls="--", zorder=4)
        ax.set(xticks=[0, 1], yticks=range(4), ylim=(0, 3.6), xlim=(-0.5, 1.5))
        ax.set_yticklabels([f"×{v}" for v in range(4)])
        ax.set_xticklabels(["1 requête à la fois", "8 requêtes à la fois"])
    axes[0, 0].set_ylabel("Cycles où ils sont tous acceptés (%)")
    axes[1, 0].set_ylabel("Vitesse par rapport au modèle seul")
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=2, ms=8, label=n) for n, (c, m) in STYLE.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.955), ncol=3, frameon=False)
    fig.suptitle("Nos drafters face aux drafters publics, sur Qwen3-4B", x=0.06, y=0.98, ha="left", weight="bold",
                 fontsize=16)
    fig.text(0.06, 0.012, "Haut : MT-Bench, 80 questions, 2 tours, k = 5. Bas : vLLM, 1 × T4, k = 3, 40 questions. "
             "Notre drafter : E4b (français, anglais), DE1 (allemand).\n"
             "WhiFlash (licence non commerciale) : non mesuré en allemand ni en vitesse. "
             "Tirets : vitesse du modèle seul, sans drafter." + chr(10) +
             "τ : nombre moyen de tokens produits par cycle (plus haut = mieux).", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0.01, 0.085, 1, 0.935), h_pad=2.5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
