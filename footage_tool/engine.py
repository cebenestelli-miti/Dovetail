"""Mode and credential handling. Existing installs retain Full until validation."""
import os
import sys
import subprocess
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def hardware_mode():
    # Probe in a separate process: never import Torch into a Lite process.
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return "lite"
    try:
        r = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.is_available())"],
                           capture_output=True, text=True, timeout=25)
        return "full" if r.returncode == 0 and r.stdout.strip() == "True" else "lite"
    except Exception:
        return "lite"

def mode(cfg):
    return os.environ.get("FOOTAGE_TOOL_ENGINE") or cfg.get("engine", {}).get("mode") or hardware_mode()

def key_path():
    return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "FootageTool" / "gemini.key"

def api_key():
    try:
        saved = key_path().read_text(encoding="utf-8").strip()
    except OSError:
        saved = ""
    return saved or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

def save_key(value):
    if not isinstance(value, str) or not value.strip() or any(c.isspace() for c in value.strip()):
        raise ValueError("Enter a valid Gemini key.")
    path = key_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.strip(), encoding="utf-8")

def redact(value):
    s = str(value)
    for key in {api_key(), os.environ.get("GEMINI_API_KEY"), os.environ.get("GOOGLE_API_KEY")}:
        if key:
            s = s.replace(key, "[redacted]")
    return s

def safe_error(e):
    return type(e).__name__
