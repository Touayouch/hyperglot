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


# E5 (Q6) : tâches françaises hors dialogue. Fichiers parquet publics, sans autorisation à demander.
WMT14_REPO, WMT14_FILE = "wmt/wmt14", "fr-en/test-00000-of-00001.parquet"  # newstest2014, 3 003 phrases
ORANGESUM_REPO, ORANGESUM_FILE = "EdinburghNLP/orange_sum", "abstract/test/0000.parquet"  # 1 500 articles


def _parquet_rows(repo: str, filename: str, revision: str | None = None) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    return pq.read_table(hf_hub_download(repo, filename, repo_type="dataset", revision=revision)).to_pylist()


def load_translation_en_fr(n: int = 200, sentences: int = 3) -> list[dict]:
    """Traduction EN -> FR : n extraits de `sentences` phrases consécutives de newstest2014, répartis sur tout le jeu."""
    rows = [r["translation"]["en"] for r in _parquet_rows(WMT14_REPO, WMT14_FILE)]
    step = len(rows) // n
    out = []
    for i in range(n):
        src = " ".join(rows[i * step:i * step + sentences])
        prompt = ("Traduis le texte suivant de l'anglais vers le français. Réponds uniquement par la traduction.\n\n" + src)
        out.append({"id": f"wmt14-{i * step}", "category": "translation", "turns": [prompt]})
    return out


def load_summary_fr(n: int = 200, max_words: int = 600) -> list[dict]:
    """Résumé en français : n articles OrangeSum (abstract, test), répartis sur tout le jeu, tronqués à max_words mots."""
    rows = _parquet_rows(ORANGESUM_REPO, ORANGESUM_FILE, revision="refs/convert/parquet")
    step = len(rows) // n
    out = []
    for i in range(n):
        text = " ".join(rows[i * step]["text"].split()[:max_words])
        prompt = "Résume l'article suivant en quelques phrases, en français.\n\n" + text
        out.append({"id": f"orangesum-{i * step}", "category": "summary", "turns": [prompt]})
    return out


DATASETS = {
    "mt_bench_en": lambda: load_mt_bench("en"),
    "mt_bench_fr": lambda: load_mt_bench("fr"),
    "translation_en_fr": load_translation_en_fr,
    "summary_fr": load_summary_fr,
}


def load_eval_set(name: str, limit: int | None = None) -> list[dict]:
    if name not in DATASETS:
        raise KeyError(f"jeu inconnu : {name} (disponibles : {sorted(DATASETS)})")
    rows = DATASETS[name]()
    return rows[:limit] if limit else rows
