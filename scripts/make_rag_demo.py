"""Démo de l'outil `eagle-fr` : un cas d'entreprise typique, le RAG en français (question + passage de document).

    python scripts/make_rag_demo.py --out demo_rag/

Source : PIAF (Etalab, licence MIT, révision figée), questions en français sur des articles de Wikipédia.
Écrit `train.jsonl` et `test.jsonl` (champ `prompt`). Le test est découpé **par article** : aucun passage du test
n'est vu à l'entraînement, comme pour une entreprise qui ajoute de nouveaux documents. Au plus `--per-article`
questions par article de test (diversité) ; les autres questions de ces articles ne servent pas.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PIAF_REPO, PIAF_REV = "AgentPublic/piaf", "bda8c063bc7297180796cd835d1974c0bc71c521"
PIAF_FILE = "plain_text/train-00000-of-00001.parquet"
TEMPLATE = ("Réponds à la question en t'appuyant uniquement sur le document ci-dessous. "
            "Si le document ne permet pas de répondre, dis-le.\n\nDocument :\n{context}\n\nQuestion : {question}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--per-article", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from eagle_fr.data.prompts import _parquet_rows

    rows = _parquet_rows(PIAF_REPO, PIAF_FILE, revision=PIAF_REV)
    titles = sorted({r["title"] for r in rows})
    random.Random(args.seed).shuffle(titles)
    n_test_articles = -(-args.n_test // args.per_article)
    test_titles = set(titles[:n_test_articles])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "test": 0, "ecartees": 0}
    per_title: dict[str, int] = {}
    with (out / "train.jsonl").open("w", encoding="utf-8") as ftr, (out / "test.jsonl").open("w", encoding="utf-8") as fte:
        for r in rows:
            split = "test" if r["title"] in test_titles else "train"
            if split == "test":
                per_title[r["title"]] = per_title.get(r["title"], 0) + 1
                if per_title[r["title"]] > args.per_article:
                    counts["ecartees"] += 1
                    continue
            prompt = TEMPLATE.format(context=r["context"].strip(), question=r["question"].strip())
            (fte if split == "test" else ftr).write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")
            counts[split] += 1
    print(json.dumps({**counts, "articles_test": len(test_titles), "source": f"{PIAF_REPO}@{PIAF_REV[:8]}"}))


if __name__ == "__main__":
    main()
