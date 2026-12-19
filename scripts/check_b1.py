"""Vérification rapide d'un drafter EAGLE-3 public avec l'évaluateur maison.

Exemple (CPU, ~8 Go de RAM) :
    python scripts/check_b1.py --target Qwen/Qwen3-1.7B --drafter AngelSlim/Qwen3-1.7B_eagle3 --k 2 3

C'est un contrôle de cohérence (quelques prompts écrits à la main), pas l'expérience E0.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from hyperglot.data.chat_template import build_prompt_ids, eos_token_ids
from hyperglot.eval.acceptance import AcceptanceStats, greedy_generate, speculative_generate
from hyperglot.eval.drafters import Eagle3Drafter
from hyperglot.eval.stats import bootstrap_tau
from hyperglot.eval.target import Target
from hyperglot.model.io import load_eagle3

PROMPTS = {
    "en": [
        "Explain how photosynthesis works in simple terms.",
        "Write a short email to a colleague to reschedule a meeting to Friday.",
        "What are the main differences between Python lists and tuples?",
        "Give me three tips to sleep better.",
    ],
    "fr": [
        "Explique simplement comment fonctionne la photosynthèse.",
        "Écris un court e-mail à un collègue pour déplacer une réunion à vendredi.",
        "Quelles sont les principales différences entre les listes et les tuples en Python ?",
        "Donne-moi trois conseils pour mieux dormir.",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--drafter", default="AngelSlim/Qwen3-1.7B_eagle3")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--check-lossless", action="store_true", help="compare aussi avec la génération normale")
    ap.add_argument("--out", default="results/check_b1.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.target)
    model = AutoModelForCausalLM.from_pretrained(args.target, dtype=dtype).to(args.device)
    target = Target(model)
    head = load_eagle3(args.drafter, dtype=dtype).to(args.device)
    drafter = Eagle3Drafter(head, model.get_input_embeddings())
    eos = eos_token_ids(tok, model.config)
    print(f"aux layers = {target.aux_layer_ids}, eos = {sorted(eos)}")

    results: dict = {
        "target": args.target,
        "drafter": args.drafter,
        "dtype": args.dtype,
        "device": args.device,
        "max_new_tokens": args.max_new_tokens,
        "aux_layer_ids": target.aux_layer_ids,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version()},
        "runs": {},
    }
    for k in args.k:
        for lang, prompts in PROMPTS.items():
            per_prompt: list[AcceptanceStats] = []
            lossless = []
            t0 = time.time()
            for p in prompts:
                ids = build_prompt_ids(tok, [{"role": "user", "content": p}])
                res = speculative_generate(target, drafter, ids, k=k, max_new_tokens=args.max_new_tokens, eos_ids=eos)
                per_prompt.append(res.stats)
                if args.check_lossless:
                    lossless.append(res.tokens == greedy_generate(target, ids, args.max_new_tokens, eos))
            total = AcceptanceStats(k=k)
            for s in per_prompt:
                total.merge(s)
            run = {**total.to_dict(), **{"bootstrap": bootstrap_tau(per_prompt)}, "seconds": round(time.time() - t0, 1)}
            if lossless:
                run["lossless"] = lossless
            results["runs"][f"{lang}_k{k}"] = run
            print(f"[k={k} {lang}] tau={run['tau']:.3f} alpha={[round(a, 3) for a in run['alpha']]} lossless={lossless or '-'}")
            print("   exemple :", tok.decode(res.tokens[:60]).replace("\n", " ")[:200])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
