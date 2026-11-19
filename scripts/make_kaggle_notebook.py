"""Génère le notebook Kaggle d'évaluation.

    python scripts/make_kaggle_notebook.py OUT.ipynb [--limit N] [--gpu0 CFG ...] [--gpu1 CFG ...] [--no-tests]

Sans --gpu0/--gpu1 : jobs par défaut (validation B1 + E0 sur Qwen3-1.7B).
Chaque GPU exécute ses configs l'une après l'autre ; les deux GPU tournent en parallèle.
Un élément de job peut porter des options : "configs/x.yaml --datasets mt_bench_en".
Un élément commençant par "!" est une commande shell brute : "!bash scripts/kaggle_vllm_check.sh".
"""

import argparse
import json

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
ap.add_argument("--no-tests", action="store_true")
args = ap.parse_args()
custom = args.gpu0 is not None or args.gpu1 is not None
GPU0 = (args.gpu0 or []) if custom else DEFAULT_GPU0
GPU1 = (args.gpu1 or []) if custom else DEFAULT_GPU1
LIMIT = f" --limit {args.limit}" if args.limit else ""

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "id": f"cell-{len(cells)}", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "id": f"cell-{len(cells)}", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


def gpu_block(gpu: int, jobs: list[str]) -> str:
    if not jobs:
        return ""
    cmds = []
    for i, job in enumerate(jobs):
        # "!commande" = commande shell brute (ex. "!bash scripts/kaggle_vllm_check.sh"), sinon une config run_eval.
        cmd = job[1:] if job.startswith("!") else f"python -u -m eagle_fr.eval.run_eval --config {job}{LIMIT}"
        cmds.append(f"{cmd} > /kaggle/working/log_gpu{gpu}_{i}.txt 2>&1")
    return f"(export CUDA_VISIBLE_DEVICES={gpu}; " + "; ".join(cmds) + ") &\n"


md(f"""
# EAGLE-FR — Évaluation sur Kaggle

**Réglages :** GPU T4 x2, Internet On. Généré par `scripts/make_kaggle_notebook.py`.

- GPU 0 : {", ".join(f"`{j}`" for j in GPU0) or "—"}
- GPU 1 : {", ".join(f"`{j}`" for j in GPU1) or "—"}
- limit : {args.limit or "aucune"}

Résultats dans `/kaggle/working/results/`. Si la session est coupée : relancer, les runs terminés sont sautés.
""")

code("""
import os, pathlib, shutil, subprocess
WORK = pathlib.Path("/kaggle/working")
CODE = WORK / "eagle-fr"
os.environ["EAGLE_FR_RESULTS"] = str(WORK / "results")
os.environ["EAGLE_FR_OUT"] = str(WORK)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN chargé")
except Exception:
    print("Pas de HF_TOKEN (pas grave)")
""")

code("""
# --- Récupération du code (dataset Kaggle privé eagle-fr-code) ---
if not CODE.exists():
    found = sorted(pathlib.Path("/kaggle/input").rglob("pyproject.toml"))
    found = [p for p in found if (p.parent / "src" / "eagle_fr").exists()]
    assert found, "Code introuvable : ajoutez le dataset eagle-fr-code."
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
code("%%bash\n" + gpu_block(0, GPU0) + gpu_block(1, GPU1) + "wait\ngrep -h \"=>\" /kaggle/working/log_gpu*.txt\ntail -n 3 /kaggle/working/log_gpu*.txt\n")

md("## Résumé")
code("""
import pandas as pd
pd.set_option("display.width", 200)
df = pd.read_csv(WORK / "results" / "summary.csv")
df[["experiment", "drafter", "dataset", "k", "n_prompts", "tau", "ci_low", "ci_high", "alpha", "seconds"]]
""")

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
