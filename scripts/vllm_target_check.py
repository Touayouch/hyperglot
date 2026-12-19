"""vLLM peut-il servir un target 8B sur 2 × T4 (tensor parallel) ? Débit de génération (pour la phase 3).

    python scripts/vllm_target_check.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --tp 2

Tourne dans le venv vLLM (voir scripts/kaggle_vllm_check.sh). Essaie d'abord le format HF, puis le mode « mistral ».
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hyperglot.data.prompts import load_eval_set  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=80)
    args = ap.parse_args()
    import vllm
    from vllm import LLM, SamplingParams

    out_dir = Path(os.environ.get("HYPERGLOT_RESULTS", "results")) / "feasibility"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.model.split("/")[-1]
    res: dict = {"model": args.model, "vllm": vllm.__version__, "tp": args.tp, "attempts": []}
    llm = None
    for extra in ({}, {"tokenizer_mode": "mistral", "config_format": "mistral", "load_format": "mistral"}):
        try:
            t0 = time.time()
            llm = LLM(model=args.model, dtype="float16", tensor_parallel_size=args.tp, max_model_len=4096,
                      gpu_memory_utilization=0.85, enforce_eager=True, seed=0, limit_mm_per_prompt={"image": 0}, **extra)
            res["attempts"].append({"extra": extra, "ok": True, "load_seconds": round(time.time() - t0, 1)})
            break
        except Exception:
            res["attempts"].append({"extra": extra, "ok": False, "error": traceback.format_exc()[-2500:]})
    if llm is None:
        (out_dir / f"vllm_{name}.json").write_text(json.dumps(res, indent=2))
        print("=> vLLM : impossible de charger le modèle (voir JSON)")
        raise SystemExit(1)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    for ds in ("mt_bench_fr", "mt_bench_en"):
        rows = load_eval_set(ds, limit=args.limit)
        t0 = time.time()
        outs = llm.chat([[{"role": "user", "content": r["turns"][0]}] for r in rows], sp, use_tqdm=False)
        dt = time.time() - t0
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        res[ds] = {"n_prompts": len(rows), "tokens": n, "seconds": round(dt, 1), "tok_per_s": round(n / dt, 1),
                   "example": outs[0].outputs[0].text[:300]}
        print(f"=> vLLM {name} {ds}: {n} tokens en {dt:.1f} s = {n / dt:.0f} tok/s (batch {len(rows)})", flush=True)
    (out_dir / f"vllm_{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
