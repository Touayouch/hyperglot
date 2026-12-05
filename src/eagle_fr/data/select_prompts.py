"""Phase 3 — sélection et nettoyage des prompts d'entraînement (FR et EN).

On garde uniquement le 1er message utilisateur ; les réponses seront régénérées par le target.
Filtres : licence de la source, longueur, doublons (exacts, après normalisation), recouvrement avec les jeux
d'évaluation, part maximale par source et part maximale de code.
Sortie : JSONL {id, lang, source, license, code, prompt}.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import Counter

from .prompts import load_eval_set


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"[^\w ]", "", t).strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(normalize(text).encode()).hexdigest()


def eval_hashes(names: list[str]) -> set[str]:
    hs: set[str] = set()
    for name in names:
        for row in load_eval_set(name):
            for turn in row["turns"]:
                hs.add(text_hash(turn))
    return hs


def first_user_message(messages: list[dict], text_key: str) -> str | None:
    for m in messages:
        if m.get("role") == "user":
            return (m.get(text_key) or "").strip()
    return None


def _ok_length(p: str | None, cfg: dict) -> bool:
    return p is not None and cfg["min_prompt_chars"] <= len(p) <= cfg["max_prompt_chars"]


def is_flagged(p: str) -> bool:
    """Contenu marqué NSFW dans la source (ex. HC3/Reddit) : exclu d'un dataset destiné aux entreprises."""
    return "nsfw" in p[:40].lower()


def select_fr(cfg: dict, banned: set[str]) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    fcfg = cfg["fr"]
    ds = load_dataset(fcfg["repo"], split=fcfg["split"], revision=fcfg.get("revision"))
    rng = random.Random(cfg["seed"])
    order = list(range(len(ds)))
    rng.shuffle(order)
    allowed = fcfg["sources"]
    quota = {s: int(v["max_share"] * fcfg["n"]) for s, v in allowed.items()}
    max_code = int(fcfg["max_code_share"] * fcfg["n"])
    taken: Counter = Counter()
    stats: Counter = Counter()
    seen = set(banned)
    out: list[dict] = []
    n_code = 0
    for i in order:
        if len(out) >= fcfg["n"]:
            break
        row = ds[i]
        src = row["source"]
        if src not in allowed:
            stats["exclu_licence"] += 1
            continue
        if taken[src] >= quota[src]:
            stats["quota_source_atteint"] += 1
            continue
        if row["code"] and n_code >= max_code:
            stats["quota_code_atteint"] += 1
            continue
        p = first_user_message(row["conversation"], "text")
        if not _ok_length(p, cfg):
            stats["longueur"] += 1
            continue
        if is_flagged(p):
            stats["nsfw"] += 1
            continue
        h = text_hash(p)
        if h in seen:
            stats["doublon_ou_eval"] += 1
            continue
        seen.add(h)
        taken[src] += 1
        n_code += int(row["code"])
        out.append({"id": f"fr-{i}", "lang": "fr", "source": src, "license": allowed[src]["license"],
                    "code": bool(row["code"]), "prompt": p})
    return out, {"filtres": dict(stats), "par_source": dict(taken), "code": n_code}


def select_en(cfg: dict, banned: set[str]) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    ecfg = cfg["en"]
    ds = load_dataset(ecfg["repo"], split=ecfg["split"], revision=ecfg.get("revision")).shuffle(seed=cfg["seed"])
    stats: Counter = Counter()
    seen = set(banned)
    out: list[dict] = []
    for row in ds:
        if len(out) >= ecfg["n"]:
            break
        p = first_user_message(row["messages"], "content")
        if not _ok_length(p, cfg):
            stats["longueur"] += 1
            continue
        if is_flagged(p):
            stats["nsfw"] += 1
            continue
        h = text_hash(p)
        if h in seen:
            stats["doublon_ou_eval"] += 1
            continue
        seen.add(h)
        out.append({"id": f"en-{row['prompt_id'][:16]}", "lang": "en", "source": "UltraChat 200k",
                    "license": ecfg["license"], "code": False, "prompt": p})
    return out, {"filtres": dict(stats), "par_source": {"UltraChat 200k": len(out)}}


def dolly_prompt(instruction: str, context: str | None) -> str:
    """Dolly : la consigne seule n'a pas de sens pour closed_qa / extraction / résumé, on y joint le contexte."""
    instruction = (instruction or "").strip()
    context = (context or "").strip()
    return f"{instruction}\n\n{context}" if context else instruction


def _de_rows(name: str, scfg: dict):
    """Itère (id, prompt) pour une source allemande native. Ordre déterministe (mélangé ensuite)."""
    from datasets import load_dataset

    ds = load_dataset(scfg["repo"], split=scfg["split"], revision=scfg["revision"])
    if name == "dolly_de":
        for r in ds:
            yield f"dolly-{r['id']}", dolly_prompt(r["instruction"], r["context"])
    elif name == "oasst2_de":
        for r in ds:
            if r["parent_id"] is None and r["lang"] == "de" and not r["deleted"] and r["review_result"] is not False:
                yield f"oasst2-{r['message_id']}", r["text"].strip()
    elif name == "aya_de":
        for k, r in enumerate(ds):
            if r["language_code"] == "deu":
                yield f"aya-{k}", r["inputs"].strip()
    elif name == "ultrachat_de":
        for r in ds:
            yield f"ucde-{r['prompt_id'][:16]}", r["prompt"].strip()
    else:
        raise KeyError(f"source allemande inconnue : {name}")


def select_de(cfg: dict, banned: set[str]) -> tuple[list[dict], dict]:
    """Prompts allemands natifs (sources à licence commerciale), avec un plafond par source."""
    dcfg = cfg["de"]
    rng = random.Random(cfg["seed"])
    stats: Counter = Counter()
    taken: Counter = Counter()
    seen = set(banned)
    out: list[dict] = []
    for name, scfg in dcfg["sources"].items():
        rows = list(_de_rows(name, scfg))
        rng.shuffle(rows)
        for rid, p in rows:
            if taken[name] >= scfg["max_n"]:
                stats["quota_source_atteint"] += 1
                break
            if not _ok_length(p, cfg):
                stats["longueur"] += 1
                continue
            if is_flagged(p):
                stats["nsfw"] += 1
                continue
            h = text_hash(p)
            if h in seen:
                stats["doublon_ou_eval"] += 1
                continue
            seen.add(h)
            taken[name] += 1
            out.append({"id": f"de-{rid}", "lang": "de", "source": scfg["label"], "license": scfg["license"],
                        "code": False, "prompt": p})
    rng.shuffle(out)
    return out, {"filtres": dict(stats), "par_source": dict(taken)}
