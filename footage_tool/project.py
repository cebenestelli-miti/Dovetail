"""Settings, paths and small helpers shared by every stage."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".mxf", ".mkv", ".avi", ".mts", ".m2ts"}
BACKENDS = ("clip", "qwen", "qwen3", "gemini")   # qwen3 = a newer local model, same code


def load_config() -> dict:
    path = ROOT / "config.toml"
    if not path.exists():
        example = (ROOT / "config.example.toml").read_bytes()
        try:
            with path.open("xb") as f:
                f.write(example)
        except FileExistsError:
            pass
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    if os.environ.get("FOOTAGE_TOOL_PROJECT"):
        cfg["project"]["name"] = os.environ["FOOTAGE_TOOL_PROJECT"]
    return cfg


class Project:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        from .engine import mode
        self.engine = mode(self.cfg)
        p = self.cfg["project"]
        self.name = p["name"]
        self.dir = ROOT / "projects" / self.name
        meta = read_json(self.dir / "project.json") or {}
        self.title = meta.get("title") or self.name
        # A project can have its own footage folder (set when it's made in Projects);
        # otherwise the one in config.toml.
        footage = Path(meta.get("footage") or p["footage"])
        self.footage = footage if footage.is_absolute() else ROOT / footage
        self.clips_dir = self.dir / "clips"
        self.clips_dir.mkdir(parents=True, exist_ok=True)

    # ---- clips -------------------------------------------------------
    def source_files(self) -> list[Path]:
        if not self.footage.exists():
            raise SystemExit(f"Footage folder not found: {self.footage}")
        gone = {str(Path(x.get("source", ""))).lower() for x in self.excluded()}
        files = [f for f in self.footage.rglob("*")
                 if f.is_file() and f.suffix.lower() in VIDEO_EXT and not f.name.startswith("._")
                 and str(f).lower() not in gone]
        return sorted(files)

    def excluded(self) -> list[dict]:
        """Clips removed from this project (their files stay where they are)."""
        return read_json(self.dir / "excluded.json") or []

    @staticmethod
    def clip_id(src: Path) -> str:
        st = src.stat()
        h = hashlib.sha1(f"{src.name}|{st.st_size}".encode()).hexdigest()[:8]
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", src.stem)[:40]
        return f"{stem}-{h}"

    def clip_dir(self, cid: str) -> Path:
        d = self.clips_dir / cid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def indexed(self) -> list[dict]:
        """Clips that finished indexing, in filming order."""
        out = []
        for d in sorted(self.clips_dir.iterdir()) if self.clips_dir.exists() else []:
            info = read_json(d / "info.json")
            if info and info.get("indexed"):
                out.append(info)
        out.sort(key=lambda i: (i.get("created") or "", i["source"]))
        return out

    def script_text(self) -> str:
        """The project's script, used as naming background when Gemini describes clips:
        [project] script = "<file>" in config.toml, else projects/<name>/script.txt (or .md)."""
        p = self.cfg["project"].get("script")
        cands = ([Path(p) if Path(p).is_absolute() else ROOT / p] if p else
                 [self.dir / "script.txt", self.dir / "script.md"])
        for f in cands:
            if f.exists():
                return f.read_text(encoding="utf-8", errors="replace")
        return ""

    def log_path(self, cid: str, backend: str) -> Path:
        return self.clip_dir(cid) / "logs" / f"{backend}.json"

    def read_log(self, cid: str, backend: str) -> dict | None:
        return read_json(self.log_path(cid, backend))

    def write_log(self, cid: str, backend: str, log: dict) -> None:
        write_json(self.log_path(cid, backend), log)

    def shotlist_path(self) -> Path | None:
        for p in (self.footage / "shotlist.txt", ROOT / "shotlist.txt"):
            if p.exists():
                return p
        return None


# ---- json --------------------------------------------------------------
def read_json(path: Path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


# ---- progress ----------------------------------------------------------
class Progress:
    def __init__(self, label: str, total: int):
        self.label, self.total, self.n, self.t0 = label, total, 0, time.time()

    _lock = __import__("threading").Lock()     # clips can finish on several threads at once

    def step(self, what: str = "") -> None:
        with self._lock:
            self.n += 1
            el = time.time() - self.t0
            eta = el / self.n * (self.total - self.n)
            print(f"[{self.label}] {self.n}/{self.total}  {what[:60]:<60}  "
                  f"elapsed {fmt_secs(el)}  left ~{fmt_secs(eta)}", flush=True)


def fmt_secs(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"
