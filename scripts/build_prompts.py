"""Construit les pools de prompts FR et EN (phase 3).

    python scripts/build_prompts.py --config configs/data/prompts_v1.yaml --out data/prompts

Écrit data/prompts/{fr,en}_v1.jsonl (hors git) et results/data/prompts_v1_stats.json (dans git).
Allemand : --config configs/data/prompts_de_v1.yaml -> data/prompts/de_v1.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from hyperglot.data.select_prompts import eval_hashes, select_de, select_en, select_fr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/prompts_v1.yaml")
    ap.add_argument("--out", default="data/prompts")
    ap.add_argument("--stats", default="results/data", help="dossier du fichier de statistiques")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    version = Path(args.config).stem.split("_")[-1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    banned = eval_hashes(cfg["dedupe_against"])
    stats = {"config": cfg, "n_eval_hashes": len(banned)}
    for lang, fn in (("fr", select_fr), ("en", select_en), ("de", select_de)):
        if lang not in cfg:
            continue
        rows, st = fn(cfg, banned)
        path = out / f"{lang}_{version}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lens = sorted(len(r["prompt"]) for r in rows)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = (cfg.get("expected_sha256") or {}).get(lang)
        check = "pas de référence" if not expected else ("IDENTIQUE" if sha == expected else "DIFFÉRENT")
        st.update({"n": len(rows), "chars_median": lens[len(lens) // 2] if lens else 0, "fichier": str(path),
                   "sha256": sha, "verification": check})
        stats[lang] = st
        print(f"{lang}: {len(rows)} prompts -> {path} | sha256 {sha[:12]}… : {check} | {st['par_source']}", flush=True)

    sp = Path(args.stats) / f"{Path(args.config).stem}_stats.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"-> {sp}")


if __name__ == "__main__":
    main()
