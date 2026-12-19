"""Génère le notebook Kaggle d'évaluation.

    python scripts/make_kaggle_notebook.py OUT.ipynb [--limit N] [--gpu0 CFG ...] [--gpu1 CFG ...] [--no-tests]

Sans --gpu0/--gpu1 : jobs par défaut (validation B1 + E0 sur Qwen3-1.7B).
Chaque GPU exécute ses configs l'une après l'autre ; les deux GPU tournent en parallèle.
Un élément de job peut porter des options : "configs/x.yaml --datasets mt_bench_en".
Un élément commençant par "!" est une commande shell brute : "!bash scripts/kaggle_vllm_check.sh".
"""

import argparse
import json
import os

DEFAULT_GPU0 = [
    "configs/experiments/b1_check_nothink_qwen3_1p7b.yaml",
    "configs/experiments/e0_baselines_qwen3_1p7b.yaml --datasets mt_bench_en",
]
DEFAULT_GPU1 = [
    "configs/experiments/b1_check_think_qwen3_1p7b.yaml",
    "configs/experiments/e0_baselines_qwen3_1p7b.yaml --datasets mt_bench_fr",
]

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--limit", type=int)
ap.add_argument("--gpu0", nargs="*")
ap.add_argument("--gpu1", nargs="*")
ap.add_argument("--both", nargs="*", default=[], help="jobs sur les 2 GPU à la fois (gros modèle), lancés en premier, l'un après l'autre")
ap.add_argument("--no-tests", action="store_true")
args = ap.parse_args()
custom = args.gpu0 is not None or args.gpu1 is not None or bool(args.both)
GPU0 = (args.gpu0 or []) if custom else DEFAULT_GPU0
GPU1 = (args.gpu1 or []) if custom else DEFAULT_GPU1
LIMIT = f" --limit {args.limit}" if args.limit else ""

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "id": f"cell-{len(cells)}", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "id": f"cell-{len(cells)}", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


def job_cmd(job: str) -> str:
    # "!commande" = commande shell brute (ex. "!bash scripts/kaggle_vllm_check.sh"), sinon une config run_eval.
    return job[1:] if job.startswith("!") else f"python -u -m hyperglot.eval.run_eval --config {job}{LIMIT}"


NTFY = os.environ.get("HYPERGLOT_NTFY_TOPIC", "")  # canal de suivi en direct (secret, hors git)


def logged(cmd: str, log: str, tag: str) -> str:
    """Log complet dans un fichier + lignes de progression préfixées, affichées ET envoyées au canal de suivi
    (Kaggle ne diffuse pas les logs d'un run lancé par l'API avant sa fin). Fin d'étape signalée avec le code."""
    short = cmd[:70].replace("'", "")
    return (f"notify '[{tag}] début : {short}'; "
            f"{cmd} 2>&1 | tee /kaggle/working/{log} "
            f"| grep --line-buffered -E '=>|Error|Traceback|IDENTIQUE|DIFFÉRENT|pas [0-9]+/|Reprise' "
            f"| sed -u 's/^/[{tag}] /' | while IFS= read -r l; do echo \"$l\"; notify \"$l\"; done; "
            f"rc=${{PIPESTATUS[0]}}; notify \"[{tag}] fin d'étape, code $rc\"")


def gpu_block(gpu: int, jobs: list[str]) -> str:
    if not jobs:
        return ""
    cmds = [logged(job_cmd(job), f"log_gpu{gpu}_{i}.txt", f"gpu{gpu}") for i, job in enumerate(jobs)]
    return f"(export CUDA_VISIBLE_DEVICES={gpu}; " + "; ".join(cmds) + ") &\n"


def both_block(jobs: list[str]) -> str:
    """Jobs qui utilisent les 2 GPU : en série, AVANT les jobs par GPU."""
    return "".join(f"export CUDA_VISIBLE_DEVICES=0,1; {logged(job_cmd(job), f'log_gpu01_{i}.txt', 'gpu01')}\n"
                   for i, job in enumerate(jobs))


md(f"""
# Hyperglot — Évaluation sur Kaggle

**Réglages :** GPU T4 x2, Internet On. Généré par `scripts/make_kaggle_notebook.py`.

- GPU 0 : {", ".join(f"`{j}`" for j in GPU0) or "—"}
- GPU 1 : {", ".join(f"`{j}`" for j in GPU1) or "—"}
- limit : {args.limit or "aucune"}

Résultats dans `/kaggle/working/results/`. Si la session est coupée : relancer, les runs terminés sont sautés.
""")

code("""
import os, pathlib, shutil, subprocess
WORK = pathlib.Path("/kaggle/working")
CODE = WORK / "hyperglot"
os.environ["HYPERGLOT_RESULTS"] = str(WORK / "results")
os.environ["HYPERGLOT_OUT"] = str(WORK)
os.environ["HYPERGLOT_NTFY_TOPIC"] = "__NTFY__"  # suivi en direct (vide = désactivé)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN chargé")
except Exception:
    print("Pas de HF_TOKEN (pas grave)")
""")

code("""
# --- Récupération du code (dataset Kaggle privé hyperglot-src) ---
if not CODE.exists():
    found = sorted(pathlib.Path("/kaggle/input").rglob("pyproject.toml"))
    found = [p for p in found if (p.parent / "src" / "hyperglot").exists()]
    assert found, "Code introuvable : ajoutez le dataset hyperglot-src."
    shutil.copytree(found[0].parent, CODE)
os.chdir(CODE)
!pip install -q -e . --no-deps
!pip install -q pyyaml safetensors pytest
import transformers, torch
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
""")

md("## Environnement")
code("""
!python scripts/kaggle_env_check.py env
""")

if not args.no_tests:
    md("## Tests unitaires")
    code("""
!python -m pytest -q
""")

md("## Runs (2 GPU en parallèle)")
NOTIFY_FN = (
    "notify() { [ -n \"${HYPERGLOT_NTFY_TOPIC:-}\" ] && "
    "curl -s -m 5 -d \"$(date +%H:%M) $1\" \"https://ntfy.sh/$HYPERGLOT_NTFY_TOPIC\" >/dev/null 2>&1; true; }\n"
    "export -f notify\n"
    "notify '[run] démarrage des jobs'\n"
)
code("%%bash\n" + NOTIFY_FN + both_block(args.both) + gpu_block(0, GPU0) + gpu_block(1, GPU1)
     + "wait\nnotify '[run] FIN de tous les jobs'\n"
     + "grep -h \"=>\" /kaggle/working/log_gpu*.txt\ntail -n 3 /kaggle/working/log_gpu*.txt\n")

md("## Résumé")
code("""
import pandas as pd
pd.set_option("display.width", 200)
p = WORK / "results" / "summary.csv"
if p.exists():  # absent si aucun run run_eval (ex. tests de faisabilité) : pas une erreur
    df = pd.read_csv(p)
    display(df[["experiment", "drafter", "dataset", "k", "n_prompts", "tau", "ci_low", "ci_high", "alpha", "seconds"]])
else:
    print("Pas de summary.csv (aucun run run_eval dans ce notebook).")
""")

for c in cells:  # canal de suivi : injecté au moment de la génération, jamais écrit dans le dépôt
    c["source"] = [s.replace("__NTFY__", NTFY) for s in c["source"]]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("ok", len(cells), "cellules | GPU0:", GPU0, "| GPU1:", GPU1)
