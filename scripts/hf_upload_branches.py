"""Envoie les drafters Hyperglot sur Hugging Face, un par branche du dépôt Hassan-touayouch/hyperglot.

À lancer sur Kaggle (l'envoi depuis un PC personnel est souvent trop lent), sans GPU :
    python scripts/hf_upload_branches.py
Entrées Kaggle : le dataset privé contenant le jeton (fichier hf_token, droits limités à ce dépôt) et les
notebooks d'entraînement (eagle-fr-train-de1, eagle-fr-train-m1-s2). Le jeton n'est jamais affiché.
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

REPO = "Hassan-touayouch/hyperglot"
BRANCHES = {  # branche -> (dossier du drafter cherché dans /kaggle/input, fiche)
    "qwen3-4b-de": ("train/de1_vocab_mix_de_qwen3_4b/drafter", "hf/qwen3-4b-de/README.md"),
    "ministral-3-8b": ("train/m1_ministral_fr15k_en5k/drafter", "hf/ministral-3-8b/README.md"),
}


def find(tail: str) -> Path:
    hits = sorted(d for d in Path("/kaggle/input").rglob(Path(tail).name)
                  if d.is_dir() and d.as_posix().endswith(tail) and (d / "config.json").exists())
    if not hits:
        raise SystemExit(f"introuvable dans /kaggle/input : {tail}")
    return hits[0]


def main() -> None:
    tok = next(Path("/kaggle/input").rglob("hf_token"), None)
    if tok is None:
        raise SystemExit("jeton introuvable (fichier hf_token)")
    api = HfApi(token=tok.read_text().strip())
    for branch, (tail, card) in BRANCHES.items():
        src = find(tail)
        files = sorted(p.name for p in src.iterdir() if p.suffix in (".json", ".safetensors"))
        print(f"=> {branch} : {src} {files}", flush=True)
        api.create_branch(REPO, branch=branch, exist_ok=True)
        api.upload_folder(repo_id=REPO, folder_path=str(src), revision=branch, allow_patterns=["*.json", "*.safetensors"],
                          commit_message=f"Drafter {branch}")
        api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=REPO, revision=branch,
                        commit_message=f"Fiche {branch}")
        info = api.model_info(REPO, revision=branch, files_metadata=True)
        print(f"=> {branch} envoyé : {[(s.rfilename, s.size) for s in info.siblings]}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    main()
