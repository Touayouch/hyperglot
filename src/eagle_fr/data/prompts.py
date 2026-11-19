"""Chargement des jeux d'évaluation (jamais utilisés pour l'entraînement).

Format commun : liste de dicts {"id": str, "category": str, "turns": [str, ...]}.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

# FastChat (lm-sys), MT-Bench original, 80 questions. Licence du dépôt FastChat : Apache-2.0 (à confirmer dans le journal).
MT_BENCH_EN_URL = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
MT_BENCH_FR_REPO = "bofenghuang/mt-bench-french"


def _read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_mt_bench(lang: str, cache_dir: str | Path | None = None) -> list[dict]:
    """MT-Bench EN (FastChat) ou FR (bofenghuang). Les `question_id` sont les mêmes : prompts parallèles."""
    if lang == "fr":
        from huggingface_hub import hf_hub_download

        rows = _read_jsonl(hf_hub_download(MT_BENCH_FR_REPO, "question.jsonl", repo_type="dataset"))
    elif lang == "en":
        cache = Path(cache_dir or Path.home() / ".cache" / "eagle_fr") / "mt_bench_en_question.jsonl"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(urllib.request.urlopen(MT_BENCH_EN_URL, timeout=60).read())
        rows = _read_jsonl(cache)
    else:
        raise ValueError(f"langue inconnue : {lang}")
    return [{"id": f"mtbench-{r['question_id']}", "category": r["category"], "turns": list(r["turns"])} for r in rows]


DATASETS = {
    "mt_bench_en": lambda: load_mt_bench("en"),
    "mt_bench_fr": lambda: load_mt_bench("fr"),
}


def load_eval_set(name: str, limit: int | None = None) -> list[dict]:
    if name not in DATASETS:
        raise KeyError(f"jeu inconnu : {name} (disponibles : {sorted(DATASETS)})")
    rows = DATASETS[name]()
    return rows[:limit] if limit else rows
