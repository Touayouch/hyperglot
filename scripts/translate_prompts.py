"""2e langue — traduit des prompts UltraChat (MIT) en allemand avec le target (vLLM, greedy, non-thinking).

    python scripts/translate_prompts.py --n 11000 --out /kaggle/working/prompts/de_tr_v1.jsonl --part 0 --nparts 2

Complète les prompts allemands natifs (configs/data/prompts_de_v1.yaml), trop peu nombreux et trop dominés par
Dolly. Seuls les prompts sont traduits : les réponses seront ensuite régénérées par le target, comme pour le reste.
- Les prompts déjà utilisés pour l'anglais (data/prompts/en_v1.jsonl, si présent) et ceux de MT-Bench sont exclus.
- Filtres : traduction complète (pas tronquée), longueur cohérente avec la source, texte bien en allemand,
  préambule du type « Hier ist die Übersetzung : » retiré.
Tourne dans le venv vLLM (scripts/kaggle_vllm_setup.sh).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

UC_REPO, UC_REV, UC_SPLIT = "HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a", "train_sft"
INSTRUCTION = ("Translate the following text into German. Keep the meaning, the tone and any formatting. "
               "Do not answer it and do not add anything: output only the German translation.\n\n")
PREAMBLE = re.compile(r"^\s*(hier ist die (deutsche )?übersetzung|übersetzung)\s*:?\s*\n+", re.I)
DE_WORDS = {"der", "die", "das", "und", "ist", "nicht", "ich", "sie", "es", "ein", "eine", "zu", "mit", "für",
            "auf", "den", "dem", "von", "wie", "was", "sind", "auch", "werden", "kann", "bitte", "über", "oder"}
EN_WORDS = {"the", "and", "is", "not", "you", "to", "of", "with", "for", "on", "that", "this", "what", "how",
            "are", "can", "please", "about", "or", "in", "it", "be"}


def clean_translation(text: str) -> str:
    t = PREAMBLE.sub("", text.strip())
    return t.strip().strip('"„“').strip()


def looks_german(text: str) -> bool:
    words = re.findall(r"[a-zäöüß]+", text.lower())
    de = sum(w in DE_WORDS for w in words)
    en = sum(w in EN_WORDS for w in words)
    need = 1 if len(words) < 15 else 2
    return de >= need and de > 2 * en


def pick_sources(n: int, max_chars: int, seed: int, exclude: set[str]) -> list[dict]:
    from datasets import load_dataset

    from hyperglot.data.select_prompts import first_user_message, is_flagged, text_hash

    ds = load_dataset(UC_REPO, split=UC_SPLIT, revision=UC_REV)
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    out, seen = [], set(exclude)
    for i in order:
        if len(out) >= n:
            break
        row = ds[i]
        p = first_user_message(row["messages"], "content")
        if not p or not 20 <= len(p) <= max_chars or is_flagged(p):
            continue
        h = text_hash(p)
        if h in seen:
            continue
        seen.add(h)
        out.append({"id": f"de-tr-{row['prompt_id'][:16]}", "en": p})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=11000, help="nb de prompts à traduire (avant filtres)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=2000, help="prompts sources plus longs ignorés")
    ap.add_argument("--seed", type=int, default=1, help="≠ seed du pool anglais (0)")
    ap.add_argument("--exclude", nargs="*", default=["data/prompts/en_v1.jsonl"],
                    help="fichiers JSONL de prompts déjà utilisés (cherchés aussi dans /kaggle/input)")
    ap.add_argument("--limit", type=int, help="petit test")
    args = ap.parse_args()

    from hyperglot.data.select_prompts import eval_hashes, text_hash

    exclude = eval_hashes(["mt_bench_en", "mt_bench_fr", "mt_bench_de"])
    for name in args.exclude:
        hits = [Path(name)] if Path(name).exists() else sorted(Path("/kaggle/input").rglob(Path(name).name))
        for path in hits[:1]:
            for line in path.read_text(encoding="utf-8").splitlines():
                exclude.add(text_hash(json.loads(line)["prompt"]))
            print(f"exclus : {path}", flush=True)
    src = pick_sources(args.n, args.max_chars, args.seed, exclude)[args.part::args.nparts]
    if args.limit:
        src = src[: args.limit]
    print(f"part {args.part}/{args.nparts} : {len(src)} prompts à traduire", flush=True)

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.9, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=1536)
    convs = [[{"role": "user", "content": INSTRUCTION + r["en"]}] for r in src]
    outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)

    stats = {"tronque": 0, "longueur": 0, "pas_allemand": 0, "gardes": 0}
    out = Path(args.out)
    out = out.with_name(f"{out.stem}.part{args.part}{out.suffix}") if args.nparts > 1 else out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r, o in zip(src, outs):
            c = o.outputs[0]
            de = clean_translation(c.text)
            if c.finish_reason != "stop":
                stats["tronque"] += 1
                continue
            if not 0.6 <= len(de) / len(r["en"]) <= 2.0:
                stats["longueur"] += 1
                continue
            if not looks_german(de):
                stats["pas_allemand"] += 1
                continue
            stats["gardes"] += 1
            f.write(json.dumps({"id": r["id"], "lang": "de", "source": "UltraChat 200k (traduit par Qwen3-4B)",
                                "license": "mit", "code": False, "prompt": de, "prompt_en": r["en"]},
                               ensure_ascii=False) + "\n")
    print(json.dumps(stats), "->", out, flush=True)


if __name__ == "__main__":
    main()
