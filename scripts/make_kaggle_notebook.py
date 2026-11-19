import json
import sys

cells = []
# 2e argument facultatif : nombre de prompts par jeu (petit run de test). Absent = jeux complets.
LIMIT = f" --limit {int(sys.argv[2])}" if len(sys.argv) > 2 and sys.argv[2] else ""


def md(s):
    cells.append({"cell_type": "markdown", "id": f"cell-{len(cells)}", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "id": f"cell-{len(cells)}", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# EAGLE-FR — Évaluation sur Kaggle (phase 0 + phase 1 + E0)

**Réglages du notebook :** Accelerator = **GPU T4 x2**, Internet = **On**.

Ce notebook :
1. récupère le code (GitHub **ou** dataset Kaggle) ;
2. note l'environnement (torch, CUDA, GPU) → test de la phase 0 ;
3. lance les tests unitaires ;
4. **Validation de B1** (critère de la phase 1) : AngelSlim sur MT-Bench, k = 2, en non-thinking (GPU 0) et en thinking (GPU 1) ;
5. **E0** : baselines B1 + n-gram, MT-Bench EN (GPU 0) et FR (GPU 1), k = 3 et 5, 2 tours.

Les résultats sont dans `/kaggle/working/results/` (onglet *Output*). Envoyez `summary.csv` et les fichiers `env_check_*.json`.
Si la session est coupée : relancez tout, les runs déjà terminés sont sautés.
""")

code("""
# --- Réglages ---
REPO_URL = ""  # ex. "https://github.com/<compte>/eagle-fr.git". Vide = code ajouté comme dataset Kaggle (Add Input).

import os, pathlib, shutil, subprocess
WORK = pathlib.Path("/kaggle/working")
CODE = WORK / "eagle-fr"
os.environ["EAGLE_FR_RESULTS"] = str(WORK / "results")
os.environ["EAGLE_FR_OUT"] = str(WORK)

# Token Hugging Face facultatif (Add-ons > Secrets > HF_TOKEN) : téléchargements plus rapides.
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN chargé")
except Exception:
    print("Pas de HF_TOKEN (pas grave)")
""")

code("""
# --- Récupération du code ---
if not CODE.exists():
    if REPO_URL:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(CODE)], check=True)
    else:
        found = sorted(pathlib.Path("/kaggle/input").rglob("pyproject.toml"))
        found = [p for p in found if (p.parent / "src" / "eagle_fr").exists()]
        assert found, "Code introuvable : renseignez REPO_URL ou ajoutez le dossier eagle-fr comme dataset Kaggle."
        shutil.copytree(found[0].parent, CODE)
os.chdir(CODE)
# --no-deps : on garde le torch / transformers de Kaggle (on vérifie la version juste après).
!pip install -q -e . --no-deps
!pip install -q pyyaml safetensors pytest
import transformers, torch
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
from packaging.version import Version
if Version(transformers.__version__) < Version("4.51"):
    !pip install -q -U "transformers>=4.51"
    print("transformers mis à jour : REDÉMARREZ la session puis relancez tout.")
""")

md("## Phase 0 — environnement")
code("""
!python scripts/kaggle_env_check.py env
""")

md("## Tests unitaires (CPU, ~1 min)")
code("""
!python -m pytest -q
""")

md("""
## Phase 1 — validation de B1 (AngelSlim, Qwen3-1.7B, k = 2)
Valeur publiée par AngelSlim : τ = 2,17 sur MT-Bench (vLLM, mode non précisé).
Le run non-thinking vérifie aussi que la sortie est identique à la génération normale (`lossless`).
""")
code("""
%%bash
# Les deux runs tournent en parallèle (1 par GPU). Progression : fichiers log_*.txt dans /kaggle/working.
CUDA_VISIBLE_DEVICES=0 python -u -m eagle_fr.eval.run_eval --config configs/experiments/b1_check_nothink_qwen3_1p7b.yaml""" + LIMIT + """ > /kaggle/working/log_b1_nothink.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u -m eagle_fr.eval.run_eval --config configs/experiments/b1_check_think_qwen3_1p7b.yaml""" + LIMIT + """ > /kaggle/working/log_b1_think.txt 2>&1 &
wait
grep "=>" /kaggle/working/log_b1_*.txt
tail -n 3 /kaggle/working/log_b1_*.txt
""")

md("## E0 — baselines (B1 AngelSlim + B2 n-gram), MT-Bench EN (GPU 0) et FR (GPU 1)")
code("""
%%bash
CFG=configs/experiments/e0_baselines_qwen3_1p7b.yaml
CUDA_VISIBLE_DEVICES=0 python -u -m eagle_fr.eval.run_eval --config $CFG --datasets mt_bench_en""" + LIMIT + """ > /kaggle/working/log_e0_en.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u -m eagle_fr.eval.run_eval --config $CFG --datasets mt_bench_fr""" + LIMIT + """ > /kaggle/working/log_e0_fr.txt 2>&1 &
wait
grep "=>" /kaggle/working/log_e0_*.txt
tail -n 3 /kaggle/working/log_e0_*.txt
""")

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
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("ok", len(cells), "cellules")
