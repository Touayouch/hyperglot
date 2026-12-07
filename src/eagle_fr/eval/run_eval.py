"""Évalue un ou plusieurs drafters sur des jeux d'évaluation, à partir d'une config YAML.

    python -m eagle_fr.eval.run_eval --config configs/experiments/e0_baselines_qwen3_1p7b.yaml

Sorties (dossier $EAGLE_FR_RESULTS, par défaut `results/`) :
- `<experience>/<drafter>__<jeu>__k<k>.json` : config, versions, stats par prompt (recalcul du bootstrap possible) ;
- une ligne par run dans `summary.csv`.
Un run dont le JSON existe déjà est sauté : on peut relancer après une coupure Kaggle.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from eagle_fr.data.chat_template import build_prompt_ids, eos_token_ids
from eagle_fr.data.prompts import load_eval_set
from eagle_fr.eval.acceptance import AcceptanceStats, greedy_generate, speculative_generate
from eagle_fr.eval.drafters import Drafter, Eagle3Drafter, NgramDrafter, NoDrafter
from eagle_fr.eval.stats import bootstrap_tau
from eagle_fr.eval.target import Target, load_target_model
from eagle_fr.model.io import load_eagle3

SUMMARY_FIELDS = [
    "timestamp", "experiment", "target", "drafter", "dataset", "k", "turns", "n_prompts", "cycles",
    "tau", "ci_low", "ci_high", "alpha", "device", "dtype", "seconds",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def versions() -> dict:
    import transformers

    v = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}
    if torch.cuda.is_available():
        v["cuda"] = torch.version.cuda
        v["gpu"] = torch.cuda.get_device_name(0)
    return v


def build_drafter(spec: dict, target: Target, dtype: torch.dtype) -> Drafter:
    kind = spec["type"]
    if kind == "none":
        return NoDrafter()
    if kind == "ngram":
        return NgramDrafter(max_n=spec.get("max_n", 4), min_n=spec.get("min_n", 1))
    if kind == "eagle3":
        head = load_eagle3(spec["path"], revision=spec.get("revision"), dtype=dtype).to(target.device)
        return Eagle3Drafter(head, target.model.get_input_embeddings())
    raise ValueError(f"type de drafter inconnu : {kind}")


def evaluate(cfg: dict) -> None:
    out_root = Path(cfg.get("out_root") or os.environ.get("EAGLE_FR_RESULTS", "results"))
    exp_dir = out_root / cfg["name"]
    exp_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tcfg = cfg["target"]
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, tcfg.get("dtype", "float16" if device == "cuda" else "float32"))
    tok = AutoTokenizer.from_pretrained(tcfg["model_id"], revision=tcfg.get("revision"))
    # device_map: auto -> modèle réparti sur tous les GPU visibles (cibles 8B sur 2 × T4).
    model = load_target_model(tcfg["model_id"], dtype, device, tcfg.get("revision"), device_map=tcfg.get("device_map"))
    target = Target(model, aux_layer_ids=tcfg.get("aux_layer_ids"), fp32_lm_head=tcfg.get("fp32_lm_head", False))
    default_aux = list(target.aux_layer_ids)
    eos = eos_token_ids(tok, model.config)
    thinking = tcfg.get("enable_thinking", False)
    n_turns = cfg.get("turns", 1)
    max_new = cfg.get("max_new_tokens", 256)

    for dspec in cfg["drafters"]:
        drafter = None  # chargé seulement si un run reste à faire
        for ds_name in cfg["datasets"]:
            prompts = load_eval_set(ds_name, limit=cfg.get("limit"))
            for k in cfg["k"]:
                ds_short = Path(ds_name).stem if ds_name.endswith(".jsonl") else ds_name  # jeu fourni en fichier
                out_file = exp_dir / f"{dspec['name']}__{ds_short}__k{k}.json"
                if out_file.exists():
                    print(f"[skip] {out_file} existe déjà")
                    continue
                if drafter is None:
                    drafter = build_drafter(dspec, target, dtype)
                # Couches aux propres à ce drafter (diagnostic), sinon celles de la config du target.
                target.aux_layer_ids = list(dspec.get("aux_layer_ids") or default_aux)
                set_seed(cfg.get("seed", 0))
                t0 = time.time()
                per_prompt, records = [], []
                for i, row in enumerate(prompts):
                    stats = AcceptanceStats(k=k)
                    messages: list[dict] = []
                    lossless = []
                    generated: list[list[int]] = []  # tokens produits par le target (utiles pour E1)
                    divergences: list[dict] = []  # diagnostic fp16 : où et pourquoi la sortie diffère du greedy
                    for turn in row["turns"][:n_turns]:
                        messages.append({"role": "user", "content": turn})
                        ids = build_prompt_ids(tok, messages, enable_thinking=thinking)
                        res = speculative_generate(target, drafter, ids, k=k, max_new_tokens=max_new, eos_ids=eos)
                        stats.merge(res.stats)
                        generated.append(res.tokens)
                        if cfg.get("check_lossless"):
                            ref, margins = greedy_generate(target, ids, max_new, eos, return_margins=True)
                            same = res.tokens == ref
                            lossless.append(same)
                            if not same:
                                j = next((i for i, (a, b) in enumerate(zip(res.tokens, ref)) if a != b), min(len(res.tokens), len(ref)))
                                divergences.append({
                                    "turn": len(generated) - 1, "pos": j, "len_spec": len(res.tokens), "len_ref": len(ref),
                                    "ref_margin_at_div": margins[j] if j < len(margins) else None,
                                    "ref_margin_median": float(np.median(margins)) if margins else None,
                                    "ref_token": ref[j] if j < len(ref) else None,
                                    "spec_token": res.tokens[j] if j < len(res.tokens) else None,
                                })
                        # Sortie identique au greedy : on peut l'utiliser comme réponse pour le tour suivant.
                        answer = tok.decode([t for t in res.tokens if t not in eos], skip_special_tokens=True)
                        messages.append({"role": "assistant", "content": answer})
                    per_prompt.append(stats)
                    rec = {"id": row["id"], "category": row["category"], "accepted": stats.accepted_per_cycle,
                           "proposed": stats.proposed_per_cycle, "tau": stats.tau, "tokens": generated}
                    if lossless:
                        rec["lossless"] = lossless
                    if divergences:
                        rec["divergences"] = divergences
                    records.append(rec)
                    print(f"  [{dspec['name']} {ds_name} k={k}] {i + 1}/{len(prompts)} tau={stats.tau:.2f}", flush=True)

                total = AcceptanceStats(k=k)
                for s in per_prompt:
                    total.merge(s)
                boot = bootstrap_tau(per_prompt, seed=cfg.get("seed", 0))
                elapsed = round(time.time() - t0, 1)
                result = {
                    "experiment": cfg["name"], "drafter": dspec, "dataset": ds_name, "k": k, "turns": n_turns,
                    "max_new_tokens": max_new, "target": tcfg, "device": device, "dtype": str(dtype),
                    "versions": versions(), "summary": {**total.to_dict(), "bootstrap": boot},
                    "seconds": elapsed, "per_prompt": records,
                }
                out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False))
                append_summary(out_root / "summary.csv", {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "experiment": cfg["name"],
                    "target": tcfg["model_id"], "drafter": dspec["name"], "dataset": ds_name, "k": k,
                    "turns": n_turns, "n_prompts": len(prompts), "cycles": total.cycles,
                    "tau": round(total.tau, 4), "ci_low": round(boot["ci_low"], 4), "ci_high": round(boot["ci_high"], 4),
                    "alpha": json.dumps([round(a, 4) for a in total.alpha()]), "device": device,
                    "dtype": str(dtype).replace("torch.", ""), "seconds": elapsed,
                })
                print(f"=> {dspec['name']} {ds_name} k={k} : tau={total.tau:.3f} "
                      f"[{boot['ci_low']:.3f}, {boot['ci_high']:.3f}] ({elapsed}s)", flush=True)


def append_summary(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, help="surcharge `limit` (tests rapides)")
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--datasets", nargs="+", help="ne garder que ces jeux (ex. pour répartir sur 2 GPU)")
    ap.add_argument("--drafters", nargs="+", help="ne garder que ces drafters (par nom)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.datasets:
        cfg["datasets"] = [d for d in cfg["datasets"] if d in args.datasets]
    if args.drafters:
        cfg["drafters"] = [d for d in cfg["drafters"] if d["name"] in args.drafters]
    if args.limit is not None:
        cfg["limit"] = args.limit
        cfg["name"] = f"{cfg['name']}__limit{args.limit}"
    if args.max_new_tokens is not None:
        cfg["max_new_tokens"] = args.max_new_tokens
    evaluate(cfg)


if __name__ == "__main__":
    main()
