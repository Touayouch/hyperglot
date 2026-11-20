"""Données d'entraînement : réponses régénérées par le target (phase 3), sous forme d'ids exacts.

Sous-ensembles EMBOÎTÉS et reproductibles : pour chaque langue, les exemples sont mélangés une fois (seed) ;
les `val_per_lang` premiers servent à la validation, puis FR-1k ⊂ FR-5k ⊂ FR-20k sont les n suivants.
"""

from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Example:
    id: str
    lang: str
    ids: list[int]  # prompt formaté + réponse, tronqué à max_len
    loss_start: int  # index du 1er token de réponse (les tokens à prédire commencent là)


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def load_regen(sources: list[str]) -> list[dict]:
    """Lit des dossiers de shards (shard_*.jsonl[.gz]) ou des fichiers JSONL."""
    files: list[Path] = []
    for s in sources:
        p = Path(s)
        if not p.exists() and Path("/kaggle/input").exists():
            # Sortie d'un autre notebook montée en entrée : le chemin exact dépend de Kaggle, on cherche par nom.
            hits = sorted(d for d in Path("/kaggle/input").rglob(p.name) if d.is_dir())
            if hits:
                p = hits[0]
        files += sorted(p.glob("shard_*.jsonl*")) if p.is_dir() else [p]
    rows = []
    for f in files:
        with _open(f) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise FileNotFoundError(f"aucune donnée dans {sources}")
    return rows


def to_example(row: dict, max_len: int) -> Example | None:
    p, r = row["prompt_token_ids"], row["response_token_ids"]
    ids = (p + r)[:max_len]
    if len(ids) <= len(p) + 1:  # pas (assez) de réponse après troncature
        return None
    return Example(id=row["id"], lang=row["lang"], ids=ids, loss_start=len(p))


def make_splits(rows: list[dict], n: dict[str, int], val_per_lang: int, max_len: int, seed: int
                ) -> tuple[list[Example], dict[str, list[Example]]]:
    """Renvoie (train, val par langue). `n` = nb d'exemples d'entraînement par langue, ex. {"fr": 5000, "en": 0}."""
    train: list[Example] = []
    val: dict[str, list[Example]] = {}
    for lang in sorted({r["lang"] for r in rows}):
        exs = [e for e in (to_example(r, max_len) for r in rows if r["lang"] == lang) if e is not None]
        exs.sort(key=lambda e: e.id)  # ordre indépendant de l'ordre des shards
        random.Random(f"{seed}-{lang}").shuffle(exs)
        val[lang] = exs[:val_per_lang]
        want = n.get(lang, 0)
        pool = exs[val_per_lang:]
        if want > len(pool):
            raise ValueError(f"{lang} : {want} exemples demandés, {len(pool)} disponibles")
        train += pool[:want]
    return train, val
