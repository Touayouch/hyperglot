"""Phase 5 : vitesse réelle (tokens/s) avec vLLM, avec et sans drafter EAGLE-3.

    python scripts/vllm_speed.py --name base
    python scripts/vllm_speed.py --name fr20k --drafter /chemin/drafter --k 3
    # sur Kaggle, chemin relatif cherché dans les sorties de notebooks en entrée :
    /tmp/vllm_env/bin/python scripts/vllm_speed.py --name e4 --drafter train/e4_vocab_fr20k_qwen3_4b/drafter

Un appel = une configuration = un processus (vLLM libère mal la mémoire GPU entre deux LLM).
Mesure, sur MT-Bench 1er tour (EN et FR, mêmes questions), greedy, non-thinking :
- batch 1 : les prompts un par un, comme un chat (cas où le décodage spéculatif aide le plus) ;
- batch 8 : débit quand le serveur est un peu chargé (le gain baisse, il faut le montrer).
tokens/s = tokens générés / temps mur. τ = 1 + tokens acceptés / drafts (compteurs vLLM).
Les textes générés sont gardés pour vérifier que la sortie est identique à la cible seule (décodage sans perte).
Autonome : ne dépend que de vLLM (prompts lus depuis FastChat et Hugging Face).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import urllib.request
from pathlib import Path

MT_BENCH_EN_URL = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
MT_BENCH_FR_REPO = "bofenghuang/mt-bench-french"


def load_first_turns(lang: str) -> list[dict]:
    if lang == "de":  # MT-Bench DE corrigé (script ed) : chargeur commun du projet
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from hyperglot.data.prompts import load_mt_bench

        return [{"id": r["id"], "prompt": r["turns"][0]} for r in load_mt_bench("de")]
    if lang == "fr":
        from huggingface_hub import hf_hub_download

        text = Path(hf_hub_download(MT_BENCH_FR_REPO, "question.jsonl", repo_type="dataset")).read_text(encoding="utf-8")
    else:
        text = urllib.request.urlopen(MT_BENCH_EN_URL, timeout=60).read().decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [{"id": f"mtbench-{r['question_id']}", "prompt": r["turns"][0]} for r in rows]


def spec_counters(llm) -> dict:
    out: dict = {}
    for m in llm.get_metrics():
        if "spec_decode" not in m.name:
            continue
        if hasattr(m, "values"):
            out[m.name] = list(m.values)
        elif hasattr(m, "value"):
            out[m.name] = m.value
    return out


def tau_from(before: dict, after: dict) -> float | None:
    def delta(suffix: str):
        for n, v in after.items():
            if n.endswith(suffix) and isinstance(v, (int, float)):
                return v - (before.get(n) or 0)
        return None

    drafts, accepted = delta("num_drafts"), delta("num_accepted_tokens")
    return 1.0 + accepted / drafts if drafts else None


def resolve_drafter(path: str) -> str:
    """Chemin local, sinon sortie d'un notebook Kaggle précédent (/kaggle/input/...), sinon dépôt Hugging Face."""
    p = Path(path)
    if p.exists() or p.is_absolute() or not Path("/kaggle/input").exists():
        return path
    hits = sorted(d for d in Path("/kaggle/input").rglob(p.name)
                  if d.is_dir() and d.as_posix().endswith(p.as_posix()) and (d / "config.json").exists())
    return str(hits[0]) if hits else path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--target", default="Qwen/Qwen3-4B")
    ap.add_argument("--drafter", help="dossier ou dépôt HF du drafter EAGLE-3 ; absent = cible seule")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--revision", help="branche ou commit du dépôt du drafter (ex. qwen3-4b pour Hassan-touayouch/hyperglot)")
    ap.add_argument("--method", default="eagle3", choices=["eagle3", "dflash", "dspark"],
                    help="type de drafter pour vLLM (dflash : z-lab ; dspark : DeepSeek dflash_*)")
    ap.add_argument("--n-per-lang", type=int, default=80)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--langs", nargs="+", default=["en", "fr"], choices=["en", "fr", "de"])
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel (ex. 2 pour un 8B sur 2 x T4)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="gpu_memory_utilization de vLLM")
    ap.add_argument("--out", default=os.path.join(os.environ.get("HYPERGLOT_RESULTS", "results"), "phase5_speed"))
    args = ap.parse_args()
    if args.drafter:
        args.drafter = resolve_drafter(args.drafter)

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {
        "name": args.name, "target": args.target, "drafter": args.drafter, "k": args.k if args.drafter else None,
        "method": args.method if args.drafter else None,
        "revision": args.revision,
        "vllm": vllm.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "max_new_tokens": args.max_new_tokens, "runs": {},
    }
    kw = dict(model=args.target, dtype="float16", max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              tensor_parallel_size=args.tp,
              disable_log_stats=False, seed=0)
    if args.drafter:
        kw["speculative_config"] = {"method": args.method, "model": args.drafter, "num_speculative_tokens": args.k}
        if args.revision:
            kw["speculative_config"]["revision"] = args.revision
    t0 = time.time()
    try:
        llm = LLM(**kw)
    except Exception:
        res["load_error"] = traceback.format_exc()[-4000:]
        (out_dir / f"{args.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(res["load_error"])
        raise SystemExit(1)
    res["load_seconds"] = round(time.time() - t0, 1)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    ctk = {"enable_thinking": False}

    def chat(prompts: list[str]):
        return llm.chat([[{"role": "user", "content": p}] for p in prompts], sp, chat_template_kwargs=ctk, use_tqdm=False)

    chat(["Bonjour, présente-toi en une phrase.", "Hello, introduce yourself in one sentence.",
          "Hallo, stell dich in einem Satz vor."])  # chauffe

    for lang in args.langs:
        rows = load_first_turns(lang)[: args.n_per_lang]
        prompts = [r["prompt"] for r in rows]
        for bs in args.batch_sizes:
            before = spec_counters(llm)
            texts, n_tok = [], 0
            t = time.time()
            for i in range(0, len(prompts), bs):
                for o in chat(prompts[i:i + bs]):
                    texts.append(o.outputs[0].text)
                    n_tok += len(o.outputs[0].token_ids)
            sec = time.time() - t
            run = {"n_prompts": len(prompts), "batch": bs, "seconds": round(sec, 1), "tokens": n_tok,
                   "tok_per_s": round(n_tok / sec, 2), "tau": tau_from(before, spec_counters(llm))}
            if bs == 1:
                run["texts"] = dict(zip([r["id"] for r in rows], texts))
            res["runs"][f"{lang}_b{bs}"] = run
            print(f"=> {args.name} {lang} batch {bs} : {run['tok_per_s']} tok/s, tau={run['tau']} ({run['seconds']} s)", flush=True)
            (out_dir / f"{args.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
