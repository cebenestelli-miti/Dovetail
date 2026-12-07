"""Renaming original clips to what Gemini sees, and finding a clip again after a rename.

A clip's folder in the project is keyed by an id made when it was first indexed, so a new
file name doesn't make it a new clip: the indexer matches files by their path, and if a
file was renamed or moved somewhere else, by its exact size (video files practically never
share one). Every rename the tool does is logged in the project's renames.json."""
from __future__ import annotations

import re
import time
import threading
from datetime import datetime
from pathlib import Path

from .project import Project, read_json, write_json

BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


NAME_PARTS = [("ai", "What happens"), ("date", "Filmed date"),
              ("time", "Filmed time"), ("original", "Original name"), ("camera", "Camera")]
DEFAULT_NAME_PARTS = ["ai", "date", "time", "original"]

def clean_parts(parts):
    valid = {key for key, _ in NAME_PARTS}
    if not isinstance(parts, list) or not parts:
        raise ValueError("Keep at least one name part.")
    if any(not isinstance(x, str) or x not in valid for x in parts) or len(set(parts)) != len(parts):
        raise ValueError("Choose each name part only once.")
    return parts

def _safe_part(value):
    return re.sub(r"\s+", " ", BAD.sub(" ", str(value or ""))).strip(" .")

def _new_name(info: dict, name: str, parts=None) -> str:
    parts = clean_parts(DEFAULT_NAME_PARTS if parts is None else parts)
    original = Path(info.get("original_file") or info.get("file") or info.get("source") or "")
    ai = _safe_part(name)
    ai = ai[:1].upper() + ai[1:]
    date, clock = "", ""
    try:
        stamp = datetime.fromisoformat(str(info.get("created")))
        date, clock = stamp.strftime("%Y-%m-%d"), stamp.strftime("%H%M")
    except (TypeError, ValueError):
        pass
    values = {"ai": ai, "date": date, "time": clock,
              "original": _safe_part(original.stem), "camera": _safe_part(info.get("camera"))}
    def join():
        # Adjacent date + time read naturally as one filming timestamp.
        out = []
        previous = None
        for key in parts:
            value = values[key]
            if not value:
                continue
            if key == "time" and previous == "date":
                out[-1] += " " + value
            else:
                out.append(value)
            previous = key
        return " - ".join(out)
    stem = join()
    excess = len(stem) + len(original.suffix) - 120
    if excess > 0 and "ai" in parts:
        values["ai"] = ai[:max(0, len(ai) - excess)].rstrip(" .")
        stem = join()
    if re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", stem, re.I):
        stem = "_" + stem
    return stem

def name_preview(pr: Project) -> str:
    parts = pr.cfg.get("library", {}).get("name_parts", DEFAULT_NAME_PARTS)
    fallback = None
    for info in pr.indexed():
        log = pr.read_log(info["id"], "gemini") or {}
        if log.get("name"):
            stem = _new_name(info, log["name"], parts)
            suffix = Path(info.get("original_file") or info["file"]).suffix
            if stem:
                return stem + suffix
        if fallback is None:
            fallback = info
    if fallback:
        stem = _new_name(fallback, "What happens", parts)
        return stem + Path(fallback.get("original_file") or fallback["file"]).suffix if stem else "No matching name parts for this clip"
    return "Preview appears after a clip is processed."


_rename_lock = threading.RLock()

def rename_to_description(pr: Project, info: dict, name: str, say=print) -> dict:
    with _rename_lock:
        latest = read_json(pr.clip_dir(info["id"]) / "info.json") or info
        return _rename_to_description(pr, latest, name, say)

def _rename_to_description(pr: Project, info: dict, name: str, say=print) -> dict:
    """Rename one clip's original file after Gemini has described it (when the setting is
    on and the tool hasn't renamed it before). Returns the clip's info, updated."""
    if not (pr.cfg.get("library") or {}).get("rename_clips", False):
        return info
    if info.get("original_file"):            # renamed once already: leave it alone
        return info
    src = Path(info["source"])
    stem = _new_name(info, name, pr.cfg.get("library", {}).get("name_parts", DEFAULT_NAME_PARTS))
    if not stem or not src.exists():
        return info
    dst = src.with_name(stem + src.suffix)
    n = 2
    while dst.exists() and dst != src:
        dst = src.with_name(f"{stem} {n}{src.suffix}")
        n += 1
    if dst == src:
        return info
    try:
        src.rename(dst)
    except OSError as e:                     # open in another app, read-only drive...
        say(f"  couldn't rename {src.name}: {e}")
        return info
    d = pr.clip_dir(info["id"])
    i2 = read_json(d / "info.json") or info
    i2.update(source=str(dst), file=dst.name, original_file=src.name,
              renamed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(d / "info.json", i2)
    log = read_json(pr.dir / "renames.json") or []
    log.append({"clip": info["id"], "from": src.name, "to": dst.name,
                "folder": str(dst.parent), "at": i2["renamed_at"]})
    write_json(pr.dir / "renames.json", log)
    say(f"  renamed {src.name} -> {dst.name}")
    return i2


def known_ids(pr: Project) -> tuple[dict, dict]:
    """Existing clips by source path, and by size for clips whose file has gone missing."""
    by_path, by_size = {}, {}
    for d in pr.clips_dir.iterdir() if pr.clips_dir.exists() else []:
        info = read_json(d / "info.json")
        if not info or not info.get("source"):
            continue
        by_path[str(Path(info["source"])).lower()] = info["id"]
        if not Path(info["source"]).exists() and info.get("size_bytes"):
            by_size.setdefault(int(info["size_bytes"]), []).append(info["id"])
    return by_path, by_size


def id_for(src: Path, by_path: dict, by_size: dict) -> tuple[str, bool]:
    """(clip id, moved) for a file in the footage folder."""
    cid = by_path.get(str(src).lower())
    if cid:
        return cid, False
    same = by_size.get(src.stat().st_size) or []
    if len(same) == 1:                       # renamed or moved outside the tool
        return same.pop(), True
    return Project.clip_id(src), False


def rename_file(pr: Project, info: dict, new_stem: str) -> dict:
    """Rename a clip's original file by hand (from the Library's info sheet)."""
    stem = re.sub(r"\s+", " ", BAD.sub(" ", new_stem or "")).strip(" .")[:120].strip(" .")
    if not stem:
        raise ValueError("Give it a name.")
    src = Path(info["source"])
    if not src.exists():
        raise ValueError("The original file isn't where it was; open the folder and check.")
    dst = src.with_name(stem + src.suffix)
    if dst == src:
        return info
    if dst.exists():
        raise ValueError("There's already a file with that name in the folder.")
    try:
        src.rename(dst)
    except OSError as e:
        raise ValueError(f"Couldn't rename it: {e}") from e
    d = pr.clip_dir(info["id"])
    i2 = read_json(d / "info.json") or info
    i2.setdefault("original_file", src.name)
    i2.update(source=str(dst), file=dst.name, renamed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(d / "info.json", i2)
    log = read_json(pr.dir / "renames.json") or []
    log.append({"clip": info["id"], "from": src.name, "to": dst.name, "folder": str(dst.parent),
                "at": i2["renamed_at"], "by": "hand"})
    write_json(pr.dir / "renames.json", log)
    return i2
