"""`eagle-fr` : entraîner un drafter EAGLE-3 sur les requêtes d'une entreprise (« apportez vos données »).

    eagle-fr prepare --prompts mes_requetes.jsonl --out projet/        # nettoyage + jeu de test tenu à l'écart
    eagle-fr regen   --dir projet/ --target Qwen/Qwen3-4B              # réponses du modèle (vLLM, GPU)
    eagle-fr config  --dir projet/ --target Qwen/Qwen3-4B --init AngelSlim/Qwen3-4B_eagle3
    eagle-fr train   --dir projet/                                     # drafter adapté au domaine (GPU)
    eagle-fr eval    --dir projet/                                     # τ du nouveau drafter vs le drafter de départ

Formats acceptés pour `--prompts` : JSONL (champ `prompt`, `question`, `instruction`, `text` ou `messages`),
CSV (colonne `prompt`, sinon la 1re colonne) ou texte (une requête par ligne). Toutes les étapes écrivent dans
`--dir` : on peut s'arrêter et reprendre à tout moment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

PROMPT_KEYS = ("prompt", "question", "instruction", "text", "query", "input")
MIN_CHARS, MAX_CHARS = 5, 8000


# --------------------------------------------------------------------------- prepare


def read_prompts(path: Path) -> list[str]:
    """Lit un fichier de requêtes (JSONL, CSV ou texte) et renvoie les textes bruts."""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig")
    out: list[str] = []
    if suffix in (".jsonl", ".json"):
        lines = text.splitlines() if suffix == ".jsonl" else None
        rows = [json.loads(l) for l in lines if l.strip()] if lines is not None else json.loads(text)
        for r in rows:
            out.append(_prompt_of(r))
    elif suffix == ".csv":
        reader = csv.DictReader(text.splitlines())
        col = "prompt" if reader.fieldnames and "prompt" in reader.fieldnames else (reader.fieldnames or [None])[0]
        out = [row.get(col) or "" for row in reader]
    else:
        out = text.splitlines()
    return out


def _prompt_of(r) -> str:
    if isinstance(r, str):
        return r
    if isinstance(r, dict):
        if isinstance(r.get("messages"), list):  # format chat : 1er message utilisateur
            return next((m.get("content", "") for m in r["messages"] if m.get("role") == "user"), "")
        for k in PROMPT_KEYS:
            if isinstance(r.get(k), str):
                return r[k]
    return ""


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


def _clean(raw: list[str], seen: set[str], stats: Counter) -> list[str]:
    out = []
    for t in raw:
        t = (t or "").strip()
        if len(t) < MIN_CHARS or len(t) > MAX_CHARS:
            stats["longueur"] += 1
            continue
        h = hashlib.sha1(_norm(t).encode()).hexdigest()
        if h in seen:
            stats["doublons"] += 1
            continue
        seen.add(h)
        out.append(t)
    return out


def prepare(prompt_files: list[str], out: Path, lang: str | None = None, n_test: int = 100, seed: int = 0,
            test_files: list[str] | None = None) -> dict:
    """Nettoie, dédoublonne et découpe les requêtes en train / test (le test ne sert jamais à l'entraînement).

    Avec `test_files`, le jeu de test est fourni (ex. découpé par document, pour éviter les fuites) : les requêtes
    d'entraînement identiques à une requête de test sont retirées.
    """
    from eagle_fr.data.quality import guess_lang

    seen: set[str] = set()
    stats = Counter()
    test_given = _clean([t for f in test_files or [] for t in read_prompts(Path(f))], seen, Counter())
    raw = [t for f in prompt_files for t in read_prompts(Path(f))]
    stats["lus"] = len(raw)
    prompts = _clean(raw, seen, stats)
    if not prompts:
        raise ValueError("aucune requête utilisable")
    detected = Counter(guess_lang(t, ("fr", "en", "de")) for t in prompts)
    if lang is None:  # langue majoritaire (hors '?'), français par défaut
        known = [(n, l) for l, n in detected.items() if l != "?"]
        lang = max(known)[1] if known else "fr"
    random.Random(seed).shuffle(prompts)
    if test_files:
        test, train = test_given[:n_test] if n_test else test_given, prompts
    else:
        n_test = min(n_test, len(prompts) // 5)  # au plus 20 % des requêtes
        test, train = prompts[:n_test], prompts[n_test:]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.jsonl").open("w", encoding="utf-8") as f:
        for i, t in enumerate(train):
            f.write(json.dumps({"id": f"user-{i}", "lang": lang, "source": "user", "license": "user", "prompt": t},
                               ensure_ascii=False) + "\n")
    with (out / "test.jsonl").open("w", encoding="utf-8") as f:
        for i, t in enumerate(test):
            f.write(json.dumps({"id": f"test-{i}", "category": "user", "turns": [t]}, ensure_ascii=False) + "\n")
    info = {"lang": lang, "langues_detectees": dict(detected), "train": len(train), "test": len(test),
            "rejets": {k: v for k, v in stats.items() if k != "lus"}, "lus": stats["lus"], "seed": seed}
    (out / "prepare.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


# --------------------------------------------------------------------------- config


def make_configs(d: Path, target: str, init: str, vocab: str = "rebuild", n_train: int = -1,
                 extra_regen: list[str] | None = None, n_extra: int = 0, devices: tuple[str, str] | None = None,
                 time_budget_h: float = 10.0, epochs: int = 1) -> tuple[Path, Path]:
    """Écrit train.yaml et eval.yaml dans `d`, avec la recette d'EAGLE-FR (E4b)."""
    import yaml

    info = json.loads((d / "prepare.json").read_text(encoding="utf-8"))
    lang = info["lang"]
    regen = [str(d / "regen")] + list(extra_regen or [])
    n_val = max(10, min(200, info["train"] // 10))
    data: dict = {"regen": regen, f"n_{lang}": n_train, "val_per_lang": n_val, "max_len": 2048,
                  "filters": {"wrong_lang": False, "loops": True}}  # données métier : code, mélange de langues…
    if extra_regen and n_extra:
        data["n_en"] = n_extra
    drafter: dict = {"init": init, "vocab": vocab, "vocab_lang": lang, "vocab_mix_fr": 0.5 if n_extra else 1.0,
                     "vocab_sources": regen}
    target_cfg: dict = {"model_id": target, "dtype": "float16", "aux_layer_ids": None}
    if devices:
        target_cfg["device"], drafter["device"] = devices
    train_cfg = {
        "name": f"{d.name}_drafter", "seed": 0, "out_dir": str(d / "train"), "target": target_cfg,
        "drafter": drafter, "data": data,
        "train": {"epochs": epochs, "lr": 6.0e-5, "warmup_steps": 30, "grad_accum": 16, "ttt_steps": 3,
                  "step_decay": 0.9, "grad_clip": 0.5, "fp16": True, "ckpt_minutes": 30, "log_every": 10,
                  "eval_every": 250, "export_dtype": "bfloat16", "time_budget_h": time_budget_h},
    }
    drafters = [{"name": "nouveau", "type": "eagle3", "path": str(d / "train" / "drafter")}]
    if init != "scratch":
        drafters.append({"name": "depart", "type": "eagle3", "path": init})
    eval_cfg = {
        "name": "eval", "out_root": str(d / "results"),
        "target": {"model_id": target, "dtype": "float16", "fp32_lm_head": True, "enable_thinking": False},
        "drafters": drafters, "datasets": [str(d / "test.jsonl")], "k": [5], "turns": 1, "max_new_tokens": 256,
    }
    tp, ep = d / "train.yaml", d / "eval.yaml"
    tp.write_text(yaml.safe_dump(train_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    ep.write_text(yaml.safe_dump(eval_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return tp, ep


# --------------------------------------------------------------------------- main


def _repo_script(name: str) -> Path:
    return Path(__file__).resolve().parents[2] / "scripts" / name


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="eagle-fr", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="nettoyer les requêtes et tenir un jeu de test à l'écart")
    p.add_argument("--prompts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lang", help="langue des requêtes (défaut : détectée ; fr, en, de…)")
    p.add_argument("--n-test", type=int, default=100)
    p.add_argument("--test-prompts", nargs="*", help="jeu de test fourni (sinon tiré des requêtes)")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("regen", help="régénérer les réponses avec le modèle cible (vLLM)")
    p.add_argument("--dir", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--python", default=sys.executable, help="interpréteur où vLLM est installé")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--nparts", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--time-budget-h", type=float, default=9.5)

    p = sub.add_parser("config", help="écrire train.yaml et eval.yaml (recette EAGLE-FR)")
    p.add_argument("--dir", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--init", default="scratch", help="drafter EAGLE-3 de départ pour ce modèle (dépôt HF), ou scratch")
    p.add_argument("--keep-vocab", action="store_true", help="garder le draft vocab du drafter de départ")
    p.add_argument("--n-train", type=int, default=-1, help="nb d'exemples d'entraînement (défaut : tous)")
    p.add_argument("--extra-regen", nargs="*", default=[], help="réponses anglaises générales à mélanger")
    p.add_argument("--n-extra", type=int, default=0)
    p.add_argument("--devices", nargs=2, metavar=("TARGET", "DRAFTER"), help="ex. cuda:0 cuda:1")
    p.add_argument("--time-budget-h", type=float, default=10.0)
    p.add_argument("--epochs", type=int, default=1)

    p = sub.add_parser("train", help="entraîner le drafter")
    p.add_argument("--dir", required=True)

    p = sub.add_parser("eval", help="mesurer τ sur le jeu de test (nouveau drafter vs drafter de départ)")
    p.add_argument("--dir", required=True)
    p.add_argument("--drafters", nargs="+")

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        info = prepare(args.prompts, Path(args.out), args.lang, args.n_test, args.seed, args.test_prompts)
        print(json.dumps(info, indent=2, ensure_ascii=False))
    elif args.cmd == "regen":
        d = Path(args.dir)
        cmd = [args.python, str(_repo_script("vllm_regenerate.py")), "--inputs", str(d / "train.jsonl"),
               "--model", args.target, "--out", str(d / "regen"), "--part", str(args.part),
               "--nparts", str(args.nparts), "--max-tokens", str(args.max_tokens),
               "--time-budget-h", str(args.time_budget_h)]
        raise SystemExit(subprocess.call(cmd))
    elif args.cmd == "config":
        tp, ep = make_configs(Path(args.dir), args.target, args.init, "keep" if args.keep_vocab else "rebuild",
                              args.n_train, args.extra_regen, args.n_extra,
                              tuple(args.devices) if args.devices else None, args.time_budget_h, args.epochs)
        print(f"écrit : {tp}\nécrit : {ep}")
    elif args.cmd == "train":
        import yaml

        from eagle_fr.train.train_online import train

        train(yaml.safe_load((Path(args.dir) / "train.yaml").read_text(encoding="utf-8")))
    elif args.cmd == "eval":
        import yaml

        from eagle_fr.eval.run_eval import evaluate

        cfg = yaml.safe_load((Path(args.dir) / "eval.yaml").read_text(encoding="utf-8"))
        if args.drafters:
            cfg["drafters"] = [x for x in cfg["drafters"] if x["name"] in args.drafters]
        evaluate(cfg)


if __name__ == "__main__":
    main()
