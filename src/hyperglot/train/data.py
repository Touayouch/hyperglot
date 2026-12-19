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
            if hits:  # toutes les parties : une régénération peut être répartie sur plusieurs notebooks
                files += sorted(f for d in hits for f in d.glob("shard_*.jsonl*"))
                continue
        files += sorted(p.glob("shard_*.jsonl*")) if p.is_dir() else [p]
    names = [f.name for f in files]
    print(f"Données régénérées : {len(files)} fichiers ({', '.join(str(f.parent) for f in files[:1] + files[-1:])})", flush=True)
    if len(sources) == 1 and len(set(names)) != len(names):
        raise ValueError(f"shards en double pour {sources[0]} : {sorted(n for n in set(names) if names.count(n) > 1)}")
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


def keep_row(row: dict, filters: dict) -> bool:
    """Filtres qualité (journal 2026-11-20) : réponse dans la bonne langue, pas de boucle de génération."""
    from hyperglot.data.quality import guess_lang, has_loop

    from hyperglot.data.quality import known_langs

    langs = ("fr", "en") if row["lang"] in ("fr", "en") else ("fr", "en", row["lang"])
    if (filters.get("wrong_lang", True) and row["lang"] in known_langs()
            and guess_lang(row.get("response", ""), langs) not in (row["lang"], "?")):
        return False
    if filters.get("loops", True) and has_loop(row["response_token_ids"]):
        return False
    return True


def make_splits(rows: list[dict], n: dict[str, int], val_per_lang: int, max_len: int, seed: int,
                filters: dict | None = None, max_source_share: float | dict | None = None,
                ) -> tuple[list[Example], dict[str, list[Example]]]:
    """Renvoie (train, val par langue). `n` = nb d'exemples d'entraînement par langue, ex. {"fr": 5000, "en": 0}.
    n < 0 : tous les exemples disponibles après la validation (outil `hyperglot`).

    `max_source_share` plafonne la part de chaque source (champ `source`) dans val + train : les premiers prompts
    régénérés surreprésentent certaines sources (ex. Logic Inference : 23 % au lieu de 7 % visés).
    """
    filters = filters or {}
    train: list[Example] = []
    val: dict[str, list[Example]] = {}
    for lang in sorted({r["lang"] for r in rows}):
        lang_rows = [r for r in rows if r["lang"] == lang and keep_row(r, filters)]
        lang_rows.sort(key=lambda r: r["id"])  # ordre indépendant de l'ordre des shards
        random.Random(f"{seed}-{lang}").shuffle(lang_rows)
        want = n.get(lang, 0)
        total = want + val_per_lang if want >= 0 else len(lang_rows)

        def cap_for(src: str) -> int | None:
            """Plafond pour une source : float = même part pour toutes, dict = part par source (clé "default")."""
            if not max_source_share:
                return None
            share = max_source_share.get(src, max_source_share.get("default")) if isinstance(max_source_share, dict) \
                else max_source_share
            return None if share is None else max(1, int(share * total))

        taken: dict[str, int] = {}
        exs: list[Example] = []
        for r in lang_rows:
            src = r.get("source", "?")
            cap = cap_for(src)
            if cap is not None and taken.get(src, 0) >= cap:
                continue
            e = to_example(r, max_len)
            if e is None:
                continue
            taken[src] = taken.get(src, 0) + 1
            exs.append(e)
            if len(exs) >= total:
                break
        val[lang] = exs[:val_per_lang]
        pool = exs[val_per_lang:]
        if want > len(pool):
            raise ValueError(f"{lang} : {want} exemples demandés, {len(pool)} disponibles après filtres et plafonds")
        train += pool if want < 0 else pool[:want]
    return train, val
