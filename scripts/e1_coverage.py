"""E1 — Couverture des vocabulaires de draft (README, section 6.5 ; question Q4). CPU seulement.

    python scripts/e1_coverage.py --config configs/experiments/e1_coverage.yaml

Corpus : réponses « assistant » de corpus publics (FR : angeluriot/french_instruct, EN : ultrachat_200k).
LIMITE : ce ne sont PAS des réponses générées par Qwen3 (proxy). À refaire en phase 3 sur les réponses régénérées.

Vocabulaires comparés (tous de taille N, 32 000 par défaut) :
- les draft vocabs publics (AngelSlim, WhiFlash…) lus dans leur table t2d ;
- V-EN, V-FR, V-MIX(w) construits sur la partie « build » des corpus.
La couverture est mesurée sur une partie « test » séparée de chaque corpus.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import yaml
from transformers import AutoTokenizer

from hyperglot.model.io import load_eagle3
from hyperglot.vocab.build_vocab import count_tokens, mix_weights, top_k_vocab, vocab_mask
from hyperglot.vocab.coverage import bootstrap_coverage, missing_tokens


def load_responses(spec: dict, n: int, seed: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset(spec["repo"], split=spec["split"])
    if spec.get("exclude_code") and "code" in ds.column_names:
        ds = ds.filter(lambda r: not r["code"])
    ds = ds.shuffle(seed=seed)
    out: list[str] = []
    conv_key, text_key = spec["conversation_key"], spec["text_key"]
    for row in ds:
        for msg in row[conv_key]:
            if msg["role"] == "assistant" and msg[text_key].strip():
                out.append(msg[text_key])
                break  # une réponse par conversation : plus de diversité
        if len(out) >= n:
            break
    return out


def tokenize(tok, texts: list[str], end_id: int) -> list[np.ndarray]:
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    return [np.array(x + [end_id], dtype=np.int64) for x in ids]  # le target termine par <|im_end|>


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    t0 = time.time()
    seed, n_build, n_test, size = cfg["seed"], cfg["n_build"], cfg["n_test"], cfg["vocab_size"]

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    vocab_size = len(tok)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")

    docs: dict[str, dict[str, list[np.ndarray]]] = {}
    for lang, spec in cfg["corpora"].items():
        texts = load_responses(spec, n_build + n_test, seed)
        ids = tokenize(tok, texts, end_id)
        docs[lang] = {"build": ids[:n_build], "test": ids[n_build:]}
        print(f"{lang}: {len(ids)} réponses, {sum(map(len, ids))} tokens", flush=True)

    # Le vocabulaire du modèle (151 669 tokens) est plus petit que la matrice (151 936) : on prend le max.
    vsize = max(vocab_size, 151936)
    counts = {lang: {part: count_tokens(d[part], vsize) for part in d} for lang, d in docs.items()}

    vocabs: dict[str, np.ndarray] = {}
    for name, repo in cfg.get("public_drafters", {}).items():
        head = load_eagle3(repo)
        vocabs[name] = head.t2d.numpy().nonzero()[0]
        del head
    forced = [end_id]
    vocabs["V-EN"] = top_k_vocab(counts["en"]["build"], size, forced)
    vocabs["V-FR"] = top_k_vocab(counts["fr"]["build"], size, forced)
    for w in cfg["mix_weights_fr"]:
        vocabs[f"V-MIX-{int(w * 100)}FR"] = top_k_vocab(mix_weights(counts["en"]["build"], counts["fr"]["build"], w), size, forced)

    results: dict = {"config": cfg, "versions": {"python": platform.python_version()}, "vocab_sizes": {}, "coverage": {},
                     "overlap": {}, "missing_fr": {}}
    masks = {name: vocab_mask(ids, vsize) for name, ids in vocabs.items()}
    for name, mask in masks.items():
        results["vocab_sizes"][name] = int(mask.sum())
        results["coverage"][name] = {lang: bootstrap_coverage(docs[lang]["test"], mask, seed=seed) for lang in docs}
        results["missing_fr"][name] = [
            {"id": i, "count": c, "token": tok.convert_ids_to_tokens(i), "text": tok.decode([i])}
            for i, c in missing_tokens(counts["fr"]["test"], mask, top=cfg.get("show_missing", 25))
        ]
    names = list(masks)
    for a in names:
        results["overlap"][a] = {b: int((masks[a] & masks[b]).sum()) for b in names}
    results["seconds"] = round(time.time() - t0, 1)

    out = Path(cfg.get("out_dir", "results/e1_coverage"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    lines = ["| Vocabulaire | Couverture EN | Couverture FR | Écart FR − EN |", "|---|---|---|---|"]
    for name in names:
        c = results["coverage"][name]
        fmt = lambda r: f"{100 * r['coverage']:.2f} % [{100 * r['ci_low']:.2f} ; {100 * r['ci_high']:.2f}]"
        lines.append(f"| {name} | {fmt(c['en'])} | {fmt(c['fr'])} | {100 * (c['fr']['coverage'] - c['en']['coverage']):+.2f} pts |")
    table = "\n".join(lines)
    (out / "coverage.md").write_text(table + "\n")
    print(table)
    for name in cfg.get("public_drafters", {}):
        print(f"\nTokens FR les plus fréquents absents de {name} :")
        print(", ".join(repr(m["text"]) + f"×{m['count']}" for m in results["missing_fr"][name][:20]))
    print(f"-> {out}/coverage.json ({results['seconds']} s)")


if __name__ == "__main__":
    main()
