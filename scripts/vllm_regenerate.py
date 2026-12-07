"""Phase 3 — régénère les réponses avec le target (vLLM, greedy, non-thinking).

    python scripts/vllm_regenerate.py --inputs fr_v1.jsonl en_v1.jsonl --model Qwen/Qwen3-4B \
        --out /kaggle/working/regen/qwen3_4b_v1 --part 0 --nparts 2

- Les prompts sont découpés en shards de `--shard-size`. Le process `part` traite les shards j tels que
  j % nparts == part (un process par GPU). Un shard déjà écrit est sauté : on peut relancer après une coupure.
- Chaque ligne de sortie garde le texte ET les ids exacts (prompt formaté par le chat template + réponse),
  pour que l'entraînement voie exactement ce que le target a produit.
- `finish_reason == "length"` = réponse tronquée : gardée dans le fichier, filtrée plus tard.
Tourne dans le venv vLLM (scripts/kaggle_vllm_setup.sh).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

T_PROCESS_START = time.time()  # le budget compte aussi le chargement du modèle


def find_input(name: str) -> Path:
    p = Path(name)
    if p.exists():
        return p
    hits = sorted(Path("/kaggle/input").rglob(Path(name).name)) if Path("/kaggle/input").exists() else []
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--limit", type=int, help="nb max de prompts PAR fichier d'entrée (petit run de test)")
    ap.add_argument("--limits", type=int, nargs="+", help="nb max de prompts pour CHAQUE fichier d'entrée, dans l'ordre")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--time-budget-h", type=float, default=9.5,
                    help="ne plus démarrer de shard au-delà de ce temps (Kaggle JETTE toute la sortie d'un run coupé "
                         "à 12 h : il faut finir proprement avant ; journal du 2026-11-20)")
    ap.add_argument("--resume-from", nargs="*", default=[],
                    help="dossiers de shards d'un run précédent (cherchés aussi dans /kaggle/input) : déjà faits")
    args = ap.parse_args()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Reprise depuis la sortie d'un run précédent (ex. coupé à 12 h) : on recopie ses shards complets.
    for name in args.resume_from:
        src = Path(name)
        if not src.exists() and Path("/kaggle/input").exists():
            hits = sorted(d for d in Path("/kaggle/input").rglob(Path(name).name) if d.is_dir())
            src = hits[0] if hits else src
        n_copied = 0
        for f in sorted(src.glob("shard_*.jsonl")) if src.exists() else []:
            if not (out / f.name).exists():
                (out / f.name).write_bytes(f.read_bytes())
                n_copied += 1
        print(f"reprise depuis {src} : {n_copied} shards recopiés", flush=True)
    rows: list[dict] = []
    limits = args.limits or [args.limit] * len(args.inputs)
    if len(limits) != len(args.inputs):
        raise SystemExit("--limits : une valeur par fichier d'entrée")
    for name, lim in zip(args.inputs, limits):
        path = find_input(name)
        if path.suffix == ".gz":  # prompts compressés (upload plus rapide)
            import gzip

            lines = gzip.open(path, "rt", encoding="utf-8").read().splitlines()
        else:
            lines = path.read_text(encoding="utf-8").splitlines()
        rows += [json.loads(l) for l in lines[: lim or None] if l.strip()]
    shards = [rows[i : i + args.shard_size] for i in range(0, len(rows), args.shard_size)]
    mine = [(j, s) for j, s in enumerate(shards) if j % args.nparts == args.part]
    todo = [(j, s) for j, s in mine if not (out / f"shard_{j:05d}.jsonl").exists()]
    print(f"{len(rows)} prompts, {len(shards)} shards ; part {args.part}/{args.nparts} : {len(mine)} shards, "
          f"{len(todo)} à faire", flush=True)

    meta = {"model": args.model, "vllm": vllm.__version__, "torch": torch.__version__, "dtype": "float16",
            "temperature": 0.0, "max_tokens": args.max_tokens, "enable_thinking": args.enable_thinking,
            "inputs": args.inputs, "shard_size": args.shard_size, "limit": args.limit, "limits": args.limits}
    (out / f"meta_part{args.part}.json").write_text(json.dumps(meta, indent=2))
    if not todo:
        return

    llm = LLM(model=args.model, dtype="float16", max_model_len=args.max_model_len, gpu_memory_utilization=0.90,
              tensor_parallel_size=args.tp, seed=0, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t_start, n_tok_total = time.time(), 0
    t_shard_max = 0.0
    for j, shard in todo:
        elapsed_h = (time.time() - T_PROCESS_START) / 3600
        # Arrêt propre si le prochain shard risque de dépasser le budget (estimé avec le shard le plus long vu).
        if elapsed_h + t_shard_max / 3600 > args.time_budget_h:
            print(f"=> budget de temps atteint ({elapsed_h:.2f} h) : arrêt propre, shards restants pour un autre run",
                  flush=True)
            break
        t0 = time.time()
        msgs = [[{"role": "user", "content": r["prompt"]}] for r in shard]
        outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": args.enable_thinking}, use_tqdm=False)
        tmp = out / f"shard_{j:05d}.jsonl.tmp"
        n_tok = 0
        with tmp.open("w", encoding="utf-8") as f:
            for r, o in zip(shard, outs):
                c = o.outputs[0]
                n_tok += len(c.token_ids)
                f.write(json.dumps({
                    **r,
                    "response": c.text,
                    "finish_reason": c.finish_reason,
                    "prompt_token_ids": list(o.prompt_token_ids),
                    "response_token_ids": list(c.token_ids),
                    "model": args.model,
                }, ensure_ascii=False) + "\n")
        tmp.rename(out / f"shard_{j:05d}.jsonl")  # écriture atomique : un shard présent est complet
        n_tok_total += n_tok
        dt = time.time() - t0
        t_shard_max = max(t_shard_max, dt)
        print(f"=> shard {j} ({len(shard)} prompts) : {n_tok} tokens en {dt:.0f} s = {n_tok / dt:.0f} tok/s | "
              f"total {n_tok_total} tokens en {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
