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


# MT-Bench DE : version relue à la main (VAGO solutions) + correctifs d'Aleph Alpha (script `ed` publié avec le dataset).
MT_BENCH_DE_REPO, MT_BENCH_DE_REV = "VAGOsolutions/MT-Bench-TrueGerman", "517dd6dee7ab7fd9ec0a3f0d100711ddbe9757cf"
MT_BENCH_DE_PATCH_REPO, MT_BENCH_DE_PATCH_REV = "Aleph-Alpha/MTBench-German", "7a8c9df74afc77866d3893f11c6aaf2c0b0fc71f"


def apply_ed_script(lines: list[str], script: str) -> list[str]:
    """Applique un script `ed` produit par `diff -e` (commandes a, c, d, de la fin du fichier vers le début)."""
    out = list(lines)
    cmds = script.splitlines()
    i = 0
    while i < len(cmds):
        cmd = cmds[i].strip()
        i += 1
        if not cmd or cmd in ("w", "q", "wq"):
            continue
        op, rng = cmd[-1], cmd[:-1]
        a, _, b = rng.partition(",")
        start = int(a)
        end = int(b) if b else start
        body: list[str] = []
        if op in "ac":
            while cmds[i] != ".":
                body.append(cmds[i])
                i += 1
            i += 1
        if op == "a":
            out[start:start] = body
        elif op == "c":
            out[start - 1:end] = body
        elif op == "d":
            del out[start - 1:end]
        else:
            raise ValueError(f"commande ed non gérée : {cmd!r}")
    return out


def load_mt_bench(lang: str, cache_dir: str | Path | None = None) -> list[dict]:
    """MT-Bench EN (FastChat), FR (bofenghuang) ou DE (VAGO + Aleph Alpha). Mêmes `question_id` : prompts parallèles."""
    if lang == "de":
        from huggingface_hub import hf_hub_download

        base = Path(hf_hub_download(MT_BENCH_DE_REPO, "question_de.jsonl", repo_type="dataset",
                                    revision=MT_BENCH_DE_REV)).read_text(encoding="utf-8").splitlines()
        patch = Path(hf_hub_download(MT_BENCH_DE_PATCH_REPO, "question_de.diff.ed", repo_type="dataset",
                                     revision=MT_BENCH_DE_PATCH_REV)).read_text(encoding="utf-8")
        rows = [json.loads(line) for line in apply_ed_script(base, patch) if line.strip()]
    elif lang == "fr":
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
    "mt_bench_de": lambda: load_mt_bench("de"),
    "translation_en_fr": load_translation_en_fr,
    "summary_fr": load_summary_fr,
}


def load_eval_set(name: str, limit: int | None = None) -> list[dict]:
    """Jeu connu (DATASETS) ou fichier JSONL au format {"id", "category", "turns": [...]} (outil `eagle-fr`)."""
    if name.endswith(".jsonl") and Path(name).exists():
        rows = [json.loads(l) for l in Path(name).read_text(encoding="utf-8").splitlines() if l.strip()]
        return rows[:limit] if limit else rows
    if name not in DATASETS:
        raise KeyError(f"jeu inconnu : {name} (disponibles : {sorted(DATASETS)})")
    rows = DATASETS[name]()
    return rows[:limit] if limit else rows
