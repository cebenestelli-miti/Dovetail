"""Optional local AI models (Full mode): check whether they're installed, and install them
from Settings. They go into their own environment (.venv) next to the Lite one, so a failed
or half-finished download never breaks Lite. Reopening the app picks .venv up (ft.bat)."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

from .project import ROOT

TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
SIZE_NOTE = "about 8 GB"
_ok_cache: dict = {}


def full_python() -> Path:
    sub = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    return ROOT / ".venv" / sub


def gpu() -> str:
    """Name of the NVIDIA card, or "" if there isn't one."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        r = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=10)
        first = (r.stdout or "").strip().splitlines()
        return first[0].split(":", 1)[-1].split("(UUID")[0].strip() if r.returncode == 0 and first else ""
    except Exception:
        return ""


def installed() -> bool:
    """True when .venv has Torch and the local model packages."""
    py = full_python()
    if not py.exists():
        return False
    stamp = py.stat().st_mtime
    if _ok_cache.get("stamp") == stamp:
        return _ok_cache["ok"]
    try:
        r = subprocess.run([str(py), "-c", "import torch, faster_whisper, sentence_transformers, open_clip, transformers"],
                           capture_output=True, timeout=120)
        ok = r.returncode == 0
    except Exception:
        ok = False
    _ok_cache.update(stamp=stamp, ok=ok)
    return ok


def catalogue(cfg: dict) -> list[dict]:
    """The models the Full installer fetches; no heavyweight imports."""
    from .match import TEXT_MODEL
    from .hits import AST_MODEL
    from .engine import redact
    clip = cfg.get("clip", {})
    return [
        {"name": "Whisper (faster-whisper)", "model": redact(cfg.get("whisper", {}).get("model", "large-v3-turbo")),
         "purpose": "Transcribes spoken words and their timestamps."},
        {"name": "Sentence Transformers", "model": TEXT_MODEL,
         "purpose": "Matches the script to footage descriptions by meaning."},
        {"name": "Audio Spectrogram Transformer (AST)", "model": AST_MODEL,
         "purpose": "Recognises and compares tool sounds and other audio cues."},
        {"name": "OpenCLIP", "model": redact(f"{clip.get('model', 'ViT-L-14-quickgelu')} / {clip.get('pretrained', 'dfn2b')}"),
         "purpose": "Compares pictures and supports visual pre-checks."},
    ]


def status() -> dict:
    from .project import load_config
    here = importlib.util.find_spec("torch") is not None
    return {"gpu": gpu(), "installed": installed(), "active": here, "size": SIZE_NOTE,
            "models": catalogue(load_config())}


def install(job) -> dict:
    """Create .venv, install Torch and the Full packages, then fetch the model files."""
    import os
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    py = full_python()
    base = getattr(sys, "_base_executable", None) or sys.executable
    steps = []
    if not py.exists():
        steps.append(("Setting up", [base, "-m", "venv", str(ROOT / ".venv")]))
    steps += [
        ("Updating pip", [str(py), "-m", "pip", "install", "--upgrade", "pip", "--progress-bar", "off"]),
        ("Downloading PyTorch (the biggest part)", [str(py), "-m", "pip", "install", "torch", "torchvision",
                                                     "--index-url", TORCH_INDEX, "--progress-bar", "off"]),
        ("Installing the model packages", [str(py), "-m", "pip", "install", "-r", str(ROOT / "requirements-full.txt"),
                                           "--progress-bar", "off"]),
        ("Downloading the AI models", [str(py), "-u", "-m", "footage_tool", "models", "--fetch"]),
    ]
    for i, (stage, cmd) in enumerate(steps):
        job.set_progress(stage, i, len(steps))
        job.log(f"-- {stage}")
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            line = line.rstrip().split("\r")[-1]
            if line and not line.startswith(("Requirement already satisfied", "  Using cached")):
                job.log(line)
        if p.wait():
            job.log(f"Stopped: '{stage}' didn't finish. Check your internet and disk space, then press Download again; "
                    "it carries on from where it got to.")
            return {"ok": False}
    _ok_cache.clear()
    job.log("Done. Close Dovetail and open it again, then set Mode to Full in Settings.")
    return {"ok": True}


def fetch() -> None:
    """Download every local model's files now, so the first Process doesn't stall on it.
    Runs inside .venv (Full). Each model is cached by its library, so re-running is quick."""
    from .project import load_config
    cfg = load_config()
    wm = cfg.get("whisper", {}).get("model", "large-v3-turbo")
    print(f"Whisper ({wm}) - speech to text")
    from faster_whisper import download_model
    download_model(wm)
    from .match import TEXT_MODEL
    print(f"{TEXT_MODEL} - matching words")
    from sentence_transformers import SentenceTransformer
    SentenceTransformer(TEXT_MODEL)
    from .hits import AST_MODEL
    print(f"{AST_MODEL} - sounds (drills, saws)")
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    ASTFeatureExtractor.from_pretrained(AST_MODEL)
    ASTForAudioClassification.from_pretrained(AST_MODEL)
    c = cfg.get("clip", {})
    print(f"CLIP {c.get('model', 'ViT-L-14-quickgelu')} - pictures")
    import open_clip
    open_clip.create_model_and_transforms(c.get("model", "ViT-L-14-quickgelu"), pretrained=c.get("pretrained", "dfn2b"))
    print("All models downloaded.")
