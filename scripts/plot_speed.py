"""Speed-up of Qwen3-4B with each public drafter and with Hyperglot, French and English (docs/figures/speed.png).

    python scripts/plot_speed.py        # needs matplotlib; values: docs/report.md, §3.10 (vLLM 0.35, 1 x T4, batch 1)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "speed.png"
INK, MUTED, BLUE, GREY, LINE = "#191919", "#666666", "#257de0", "#c9c8c3", "#8a8984"
OURS = "Hyperglot"
BOARDS = {
    "French": [(OURS, 1.91), ("DeepSeek DSpark", 1.47), ("WhiFlash", 1.26), ("DeepSeek EAGLE-3", 1.22), ("AngelSlim", 1.19)],
    "English": [("DeepSeek DSpark", 2.42), ("WhiFlash", 2.11), (OURS, 2.02), ("AngelSlim", 1.70), ("DeepSeek EAGLE-3", 1.55)],
}


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), sharex=True)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.75, bottom=0.15, wspace=0.7)
    for ax, (lang, rows) in zip(axes, BOARDS.items()):
        rows = sorted(rows, key=lambda r: -r[1])
        for i, (name, v) in enumerate(rows):
            ours = name == OURS
            ax.barh(i, v, height=0.68, color=BLUE if ours else GREY)
            w = "bold" if ours else "normal"
            ax.text(-0.06, i, name, ha="right", va="center", fontsize=15, color=INK, weight=w)
            ax.text(v + 0.05, i, f"×{v:.2f}", va="center", fontsize=17, color=INK, weight=w)
        ax.axvline(1, color=LINE, lw=1.4, ls="--", zorder=0)
        ax.text(1.03, len(rows) - 0.45, "no drafter", fontsize=11, color=MUTED, va="center")
        ax.set_title(lang, loc="left", fontsize=21, weight="bold", color=INK, pad=14, x=-0.5)
        ax.set(xlim=(0, 2.9), ylim=(len(rows) - 0.3, -0.6))
        ax.axis("off")
    fig.text(0.02, 0.93, "Qwen3-4B with public drafters and Hyperglot", fontsize=25, weight="bold", color=INK, va="center")
    fig.text(0.02, 0.865, "Speed-up over Qwen3-4B alone. Longer is faster.", fontsize=14.5, color=MUTED, va="center")
    fig.text(0.02, 0.05, "vLLM 0.35, 1 × Tesla T4, fp16, batch 1, 40 MT-Bench prompts per language, 256 new tokens, greedy. "
             "WhiFlash: non-commercial license.", fontsize=11.5, color=MUTED, va="center")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, facecolor="white")


if __name__ == "__main__":
    main()
