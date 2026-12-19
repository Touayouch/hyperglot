"""Mesure τ avec vLLM (moteur utilisé par AngelSlim), pour valider notre évaluateur maison.

    python scripts/vllm_acceptance.py --target Qwen/Qwen3-1.7B --drafter AngelSlim/Qwen3-1.7B_eagle3 --k 2

Mêmes prompts et réglages que `b1_check_nothink_qwen3_1p7b` (MT-Bench 1er tour, greedy, non-thinking, 512 tokens).
τ = 1 + tokens acceptés / nombre de drafts (métriques Prometheus de vLLM).
Tourne dans un environnement séparé (vLLM impose sa version de torch) : on importe seulement
`hyperglot.data.prompts` via sys.path, sans installer le paquet.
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


def spec_metrics(llm) -> dict:
    """Lit les compteurs de décodage spéculatif. Les noms varient selon la version : on garde tout ce qui contient 'spec_decode'."""
    out: dict = {}
    for m in llm.get_metrics():
        if "spec_decode" not in m.name:
            continue
        if hasattr(m, "values"):  # vecteur (par position)
            out[m.name] = list(m.values)
        elif hasattr(m, "value"):
            out[m.name] = m.value
        else:
            out[m.name] = repr(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--drafter", default="AngelSlim/Qwen3-1.7B_eagle3")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--datasets", nargs="+", default=["mt_bench_en", "mt_bench_fr"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=os.path.join(os.environ.get("HYPERGLOT_RESULTS", "results"), "vllm_check"))
    args = ap.parse_args()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"vllm": vllm.__version__, "torch": torch.__version__, "target": args.target, "drafter": args.drafter,
                 "k": args.k, "max_new_tokens": args.max_new_tokens, "runs": {}}
    try:
        llm = LLM(
            model=args.target,
            dtype="float16",
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            enforce_eager=True,
            disable_log_stats=False,
            seed=0,
            speculative_config={"method": "eagle3", "model": args.drafter, "num_speculative_tokens": args.k},
        )
    except Exception:
        res["load_error"] = traceback.format_exc()[-4000:]
        (out_dir / "vllm_check.json").write_text(json.dumps(res, indent=2))
        print(res["load_error"])
        raise SystemExit(1)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    for ds in args.datasets:
        rows = load_eval_set(ds, limit=args.limit)
        before = spec_metrics(llm)
        t0 = time.time()
        outs = llm.chat([[{"role": "user", "content": r["turns"][0]}] for r in rows], sp,
                        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        after = spec_metrics(llm)
        delta = {}
        for name, v in after.items():
            b = before.get(name)
            if isinstance(v, list):
                delta[name] = [x - (b[i] if b else 0) for i, x in enumerate(v)]
            elif isinstance(v, (int, float)):
                delta[name] = v - (b or 0)
        drafts = next((v for n, v in delta.items() if n.endswith("num_drafts")), None)
        accepted = next((v for n, v in delta.items() if n.endswith("num_accepted_tokens")), None)
        per_pos = next((v for n, v in delta.items() if "per_pos" in n), None)
        run = {
            "n_prompts": len(rows),
            "seconds": round(time.time() - t0, 1),
            "generated_tokens": sum(len(o.outputs[0].token_ids) for o in outs),
            "metrics_delta": delta,
        }
        if drafts:
            run["tau"] = 1.0 + accepted / drafts
            if per_pos:
                run["alpha"] = [a / drafts for a in per_pos]
        res["runs"][ds] = run
        print(f"=> vLLM {ds} k={args.k} : tau={run.get('tau')} alpha={run.get('alpha')} ({run['seconds']} s)", flush=True)
    (out_dir / "vllm_check.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
