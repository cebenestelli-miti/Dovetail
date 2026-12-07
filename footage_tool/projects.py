"""Projects: each is a folder in projects/ with its own clips, script, choices, cut list and
Gemini spend. Everything in it is saved as you work, so a project is simply picked up again
by opening it. project.json holds its title and (optionally) its own footage folder."""
from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path

from .project import ROOT, VIDEO_EXT, Project, read_json, write_json

PROJECTS = ROOT / "projects"


def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "project"
    out, n = s, 2
    while (PROJECTS / out).exists():
        out, n = f"{s}-{n}", n + 1
    return out


def listing(current: str) -> list[dict]:
    out = []
    for d in sorted(p for p in PROJECTS.iterdir() if p.is_dir()) if PROJECTS.exists() else []:
        meta = read_json(d / "project.json") or {}
        clips = d / "clips"
        n = sum(1 for c in clips.iterdir() if (c / "info.json").exists()) if clips.exists() else 0
        if not n and not (d / "script.txt").exists() and not meta:
            continue                          # not a project (an empty or stray folder)
        files = [f for f in (d / "script.txt", d / "last_match.json", d / "script_choices.json",
                             d / "project.json") if f.exists()]
        changed = max((f.stat().st_mtime for f in files), default=d.stat().st_mtime)
        script = (d / "script.txt").read_text(encoding="utf-8") if (d / "script.txt").exists() else ""
        first = next((ln.strip() for ln in script.splitlines()
                      if ln.strip() and not ln.strip().upper().startswith(("CHAPTER", "NOTE"))), "")
        spend = (read_json(d / "gemini_spend.json") or {}).get("spent_usd", 0.0)
        inside = _videos_inside(d, meta)
        out.append({"name": d.name, "title": meta.get("title") or d.name, "clips": n,
                    "footage_inside": len(inside),
                    "footage_inside_gb": round(sum(f.stat().st_size for f in inside) / 1e9, 1),
                    "script": first[:120], "lines": sum(1 for ln in script.splitlines() if ln.strip()),
                    "changed": datetime.fromtimestamp(changed).strftime("%d %b %Y, %H:%M"),
                    "changed_ts": changed, "spent_usd": spend, "current": d.name == current,
                    "footage": meta.get("footage") or ""})
    out.sort(key=lambda p: (not p["current"], -p["changed_ts"]))
    return out


def create(title: str, footage: str = "") -> dict:
    title = title.strip() or "New project"
    name = _slug(title)
    d = PROJECTS / name
    (d / "clips").mkdir(parents=True)
    folder = Path(footage.strip().strip('"')) if footage.strip() else d / "footage"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(d / "project.json", {"title": title, "footage": str(folder),
                                    "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    open_project(name)
    return {"name": name, "footage": str(folder)}


def open_project(name: str) -> None:
    if not (PROJECTS / name).is_dir():
        raise ValueError("No such project")
    from .settings import set_value
    set_value("project", "name", name)


def rename(name: str, title: str) -> None:
    d = PROJECTS / name
    meta = read_json(d / "project.json") or {}
    meta["title"] = title.strip() or name
    write_json(d / "project.json", meta)


def _videos_inside(d: Path, meta: dict) -> list[Path]:
    """Video files in the project's own footage folder, when that folder is inside it."""
    folder = Path(meta.get("footage") or "")
    if not meta.get("footage") or not folder.exists():
        return []
    try:
        folder.resolve().relative_to(d.resolve())
    except ValueError:
        return []                          # footage lives elsewhere: never touched
    return [f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXT]


def delete(name: str, current: str, with_footage: bool = False) -> None:
    """Delete a project: its index, descriptions, script, choices and exports. Footage kept
    outside the project folder is never touched; footage inside it only when asked."""
    import shutil
    d = PROJECTS / name
    if not name or not d.is_dir() or d.resolve().parent != PROJECTS.resolve():
        raise ValueError("No such project")
    others = [x for x in listing(current) if x["name"] != name]
    if name == current and not others:
        raise PermissionError("It's your only project. Make a new one first, then delete this.")
    meta = read_json(d / "project.json") or {}
    inside = _videos_inside(d, meta)
    if inside and not with_footage:
        raise PermissionError(f"Its footage folder has {len(inside)} video file(s). Tick "
                              "'also delete its footage' to delete them too.")
    if name == current:                    # the open one: switch to the most recent other
        open_project(max(others, key=lambda x: x["changed_ts"])["name"])
    shutil.rmtree(d)
