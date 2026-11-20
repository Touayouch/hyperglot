"""Sauvegarde et reprise (coupures Kaggle). Écriture atomique : un checkpoint présent est toujours complet."""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(ckpt_dir: str | Path, state: dict) -> Path:
    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "latest.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, d / "latest.pt")
    return d / "latest.pt"


def load_checkpoint(*candidates: str | Path | None) -> dict | None:
    """Premier checkpoint trouvé parmi les dossiers donnés (ex. sortie de la session courante, puis sortie
    d'une session Kaggle précédente montée en entrée)."""
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        f = p if p.is_file() else p / "latest.pt"
        if f.exists():
            return torch.load(f, map_location="cpu", weights_only=False)
    return None


def copy_checkpoint(src: str | Path, dst: str | Path) -> None:
    Path(dst).mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(src) / "latest.pt", Path(dst) / "latest.pt")
