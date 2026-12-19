"""Chargement / sauvegarde d'une tête EAGLE-3 au format des checkpoints publics.

Format visé : `config.json` + `model.safetensors`, avec les noms de poids des drafters
SpecForge / AngelSlim (`fc.*`, `midlayer.*`, `norm.*`, `lm_head.*`, `d2t`, `t2d`).
La compatibilité réelle avec vLLM / SGLang reste à valider en phase 5.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .eagle3_head import Eagle3Config, Eagle3Head

# Préfixes rencontrés selon les outils d'entraînement -> nom interne.
_PREFIX_MAP = [
    ("model.layers.0.", "midlayer."),
    ("layers.0.", "midlayer."),
    ("model.midlayer.", "midlayer."),
    ("model.fc.", "fc."),
    ("model.norm.", "norm."),
    ("model.embed_tokens.", "embed_tokens."),
]


def _normalize_key(key: str) -> str:
    for old, new in _PREFIX_MAP:
        if key.startswith(old):
            return new + key[len(old):]
    return key


def _resolve(path_or_repo: str | Path, revision: str | None = None) -> Path:
    p = Path(path_or_repo)
    if p.exists():
        return p
    # Drafter produit par un autre notebook Kaggle (sortie montée en entrée) : on cherche un dossier dont le
    # chemin se termine par le chemin donné, ex. "e2_ft_fr5k_qwen3_4b/drafter".
    kin = Path("/kaggle/input")
    if kin.exists():
        tail = tuple(p.parts)
        hits = sorted(d for d in kin.rglob(p.name) if d.is_dir() and d.parts[-len(tail):] == tail
                      and (d / "config.json").exists())
        if hits:
            return hits[0]
    from huggingface_hub import snapshot_download

    repo, revision = split_revision(str(path_or_repo), revision)
    return Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.bin"]))


def split_revision(repo: str, revision: str | None = None) -> tuple[str, str | None]:
    """"dépôt@branche" -> ("dépôt", "branche"), ex. "Hassan-touayouch/hyperglot@qwen3-4b" : un dépôt, un drafter par branche."""
    if revision is None and "@" in repo:
        repo, revision = repo.rsplit("@", 1)
    return repo, revision


def load_eagle3(path_or_repo: str | Path, revision: str | None = None, dtype: torch.dtype = torch.float32) -> Eagle3Head:
    root = _resolve(path_or_repo, revision)
    cfg = Eagle3Config.from_dict(json.loads((root / "config.json").read_text()))
    state: dict[str, torch.Tensor] = {}
    files = sorted(root.glob("*.safetensors"))
    if files:
        for f in files:
            state.update(load_file(str(f)))
    else:
        for f in sorted(root.glob("*.bin")):
            state.update(torch.load(f, map_location="cpu", weights_only=True))
    if not state:
        raise FileNotFoundError(f"Aucun poids trouvé dans {root}")
    state = {_normalize_key(k): v for k, v in state.items()}

    head = Eagle3Head(cfg)
    if "embed_tokens.weight" in state:
        w = state["embed_tokens.weight"]
        head.embed_tokens = torch.nn.Embedding(w.shape[0], w.shape[1])
    if "t2d" not in state and "d2t" in state:
        d2t = state["d2t"].long()
        t2d = torch.zeros(cfg.vocab_size, dtype=torch.bool)
        t2d[d2t + torch.arange(d2t.numel())] = True
        state["t2d"] = t2d
    if "d2t" not in state:
        raise KeyError("Le checkpoint n'a pas de table d2t : draft vocab inconnu.")
    state["d2t"] = state["d2t"].long()
    state["t2d"] = state["t2d"].bool()

    missing, unexpected = head.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise KeyError(f"Poids incompatibles. Manquants : {missing}. Inattendus : {unexpected}")
    for p in head.parameters():  # les buffers d2t / t2d gardent leur type entier / bool
        p.data = p.data.to(dtype)
    return head.eval()


def save_eagle3(head: Eagle3Head, out_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = head.cfg.to_dict()
    cfg["torch_dtype"] = str(dtype).replace("torch.", "")
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    state = {}
    for k, v in head.state_dict().items():
        v = v.detach().cpu()
        if v.is_floating_point():
            v = v.to(dtype)
        state[k] = v.contiguous()
    save_file(state, str(out / "model.safetensors"))
    return out
