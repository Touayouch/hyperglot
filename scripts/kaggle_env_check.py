"""Phase 0 — vérification de l'environnement Kaggle (GPU T4).

Usage dans une cellule de notebook Kaggle (GPU T4 x2, Internet activé) :

    !python kaggle_env_check.py env            # versions torch / CUDA / GPU
    !python kaggle_env_check.py vllm           # installe vLLM, génère avec Qwen3-1.7B, puis teste EAGLE-3
    !python kaggle_env_check.py sglang         # installe SGLang et teste l'import

Lancer "vllm" et "sglang" dans deux sessions séparées : chacun peut changer
la version de torch. Les résultats sont écrits en JSON dans $HYPERGLOT_OUT
(par défaut /kaggle/working, sinon le dossier courant).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

OUT_DIR = Path(os.environ.get("HYPERGLOT_OUT", "/kaggle/working" if Path("/kaggle/working").exists() else "."))
TARGET = os.environ.get("HYPERGLOT_TARGET", "Qwen/Qwen3-1.7B")
DRAFTER = os.environ.get("HYPERGLOT_DRAFTER", "AngelSlim/Qwen3-1.7B_eagle3")


def save(name: str, data: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"env_check_{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(json.dumps(data, indent=2, ensure_ascii=False))
    print(f"\n-> résultats écrits dans {path}")


def pip_install(*pkgs: str) -> tuple[bool, str]:
    proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]


def pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def check_env() -> dict:
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: pkg_version(p) for p in ["torch", "transformers", "accelerate", "datasets", "vllm", "sglang", "triton"]},
    }
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        info["gpus"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
                "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1),
            }
            for i in range(torch.cuda.device_count())
        ]
        info["bf16_supported"] = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = repr(e)
    try:
        info["disk_free_gb"] = round(os.statvfs(str(OUT_DIR)).f_bavail * os.statvfs(str(OUT_DIR)).f_frsize / 1e9, 1)
    except Exception:
        pass
    return info


def check_vllm() -> dict:
    res: dict = {"target": TARGET, "drafter": DRAFTER}
    ok, log = pip_install("vllm")
    res["install_ok"], res["install_log_tail"] = ok, log if not ok else ""
    res["env_after_install"] = check_env()
    if not ok:
        return res

    prompts = ["Explique en trois phrases ce qu'est la photosynthèse.", "Explain photosynthesis in three sentences."]
    script = f"""
import json, time
from vllm import LLM, SamplingParams
prompts = {prompts!r}
sp = SamplingParams(temperature=0.0, max_tokens=128)
out = {{}}
for name, extra in [("plain", {{}}), ("eagle3", {{"speculative_config": {{"method": "eagle3", "model": {DRAFTER!r}, "num_speculative_tokens": 2}}}})]:
    try:
        llm = LLM(model={TARGET!r}, dtype="float16", max_model_len=2048, gpu_memory_utilization=0.85, enforce_eager=True, **extra)
        msgs = [[{{"role": "user", "content": p}}] for p in prompts]
        t = time.time()
        res = llm.chat(msgs, sp, chat_template_kwargs={{"enable_thinking": False}})
        dt = time.time() - t
        ntok = sum(len(r.outputs[0].token_ids) for r in res)
        out[name] = {{"ok": True, "tokens": ntok, "seconds": round(dt, 2), "tok_per_s": round(ntok / dt, 1),
                     "texts": [r.outputs[0].text[:300] for r in res]}}
        del llm
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        out[name] = {{"ok": False, "error": repr(e), "trace": traceback.format_exc()[-2000:]}}
if out.get("plain", {{}}).get("ok") and out.get("eagle3", {{}}).get("ok"):
    out["identical_outputs"] = out["plain"]["texts"] == out["eagle3"]["texts"]
print("@@RESULT@@" + json.dumps(out))
"""
    # Sous-processus séparé : vLLM est importé après l'installation, et un plantage n'arrête pas ce script.
    t = time.time()
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=3600)
    res["run_seconds"] = round(time.time() - t, 1)
    marker = [line for line in proc.stdout.splitlines() if line.startswith("@@RESULT@@")]
    if marker:
        res["runs"] = json.loads(marker[-1][len("@@RESULT@@"):])
    else:
        res["runs"] = None
        res["stderr_tail"] = proc.stderr[-4000:]
    return res


def check_sglang() -> dict:
    res: dict = {}
    ok, log = pip_install("sglang[all]")
    res["install_ok"], res["install_log_tail"] = ok, log if not ok else ""
    res["env_after_install"] = check_env()
    if ok:
        proc = subprocess.run([sys.executable, "-c", "import sglang; print(sglang.__version__)"], capture_output=True, text=True)
        res["import_ok"] = proc.returncode == 0
        res["import_output"] = (proc.stdout + proc.stderr)[-2000:]
    return res


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "env"
    try:
        data = {"env": check_env, "vllm": check_vllm, "sglang": check_sglang}[mode]()
    except Exception:  # noqa: BLE001
        data = {"fatal_error": traceback.format_exc()}
    data["mode"] = mode
    data["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save(mode, data)


if __name__ == "__main__":
    main()
