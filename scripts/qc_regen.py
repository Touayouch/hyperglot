"""Phase 3 — contrôle qualité des réponses régénérées.

    python scripts/qc_regen.py results/kaggle/<run>/regen/<nom> [--show 50] [--out results/data/qc_<nom>.json]

Par langue : nombre, réponses tronquées (finish_reason == "length"), vides, longueur (tokens), langue de la
réponse (heuristique par mots-outils FR vs EN), boucles de répétition. Affiche `--show` exemples tirés au sort
(moitié FR, moitié EN) pour la relecture humaine des 50 exemples demandée par le README.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from hyperglot.data.quality import guess_lang, has_loop


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for f in sorted(Path(args.dir).glob("shard_*.jsonl")) for l in f.open(encoding="utf-8")]
    report: dict = {"dir": args.dir, "n": len(rows), "par_langue": {}}
    for lang in sorted({r["lang"] for r in rows}):
        rs = [r for r in rows if r["lang"] == lang]
        lens = [len(r["response_token_ids"]) for r in rs]
        langs = Counter(guess_lang(r["response"]) for r in rs)
        st = {
            "n": len(rs),
            "tronquees": sum(r["finish_reason"] == "length" for r in rs),
            "vides": sum(not r["response"].strip() for r in rs),
            "boucles": sum(has_loop(r["response_token_ids"]) for r in rs),
            "tokens_reponse_moy": round(statistics.mean(lens), 1),
            "tokens_reponse_med": statistics.median(lens),
            "tokens_reponse_p90": sorted(lens)[int(0.9 * (len(lens) - 1))],
            "tokens_prompt_moy": round(statistics.mean(len(r["prompt_token_ids"]) for r in rs), 1),
            "langue_detectee": dict(langs),
            "mauvaise_langue": sum(v for k, v in langs.items() if k not in (lang, "?")),
            "par_source": dict(Counter(r["source"] for r in rs)),
        }
        st["part_utilisable"] = round(1 - (st["tronquees"] + st["vides"]) / max(len(rs), 1), 4)
        report["par_langue"][lang] = st
        print(f"[{lang}] {json.dumps(st, ensure_ascii=False)}")

    if args.show:
        rng = random.Random(args.seed)
        sample = []
        for lang in report["par_langue"]:
            rs = [r for r in rows if r["lang"] == lang]
            sample += rng.sample(rs, min(len(rs), args.show // len(report["par_langue"])))
        for i, r in enumerate(sample):
            flag = []
            if r["finish_reason"] == "length":
                flag.append("TRONQUÉE")
            if guess_lang(r["response"]) not in (r["lang"], "?"):
                flag.append("LANGUE?")
            print(f"\n--- [{i}] {r['lang']} | {r['source']} | {len(r['response_token_ids'])} tok {' '.join(flag)}")
            print("Q:", r["prompt"][:200].replace("\n", " "))
            print("R:", r["response"][:300].replace("\n", " "))
        report["echantillon_ids"] = [r["id"] for r in sample]
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
