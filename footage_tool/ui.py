"""The everyday UI: `ft ui` opens Library and Script in the browser (this laptop only).

Library: footage, what's been processed, search, the which-way-up check.
Script:  paste or edit a script, match footage, accept maybes, make the cut.
Long jobs (processing new footage, rendering) run in the background with a log."""
from __future__ import annotations

import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .project import ROOT, Project, read_json, write_json

try:   # at module level: handlers' annotations are read from here (see review.py)
    from fastapi import Request
except ImportError:
    Request = None

HERE = Path(__file__).parent


class Job:
    """One background job at a time, with its output kept for the page to show."""

    STAGES = {"index": "Indexing clips", "speech": "Writing down speech", "gemini":
              "Describing with Gemini", "upload": "Uploading to Gemini", "clip": "CLIP",
              "qwen": "Describing with Qwen", "qwen3": "Describing with Qwen3"}

    def __init__(self):
        self.title, self.lines, self.running, self.done_at, self.result = "", [], False, 0.0, {}
        self.progress = None
        self.lock = threading.Lock()

    def set_progress(self, stage: str, done: int | None = None, total: int | None = None,
                     left: str = "") -> None:
        """For the page's progress bar. No total = still working, no count yet."""
        with self.lock:
            self.progress = {"stage": stage, "done": done, "total": total, "left": left}

    def log(self, *parts):
        from .engine import redact
        line = redact(" ".join(str(p) for p in parts))
        with self.lock:
            self.lines.extend(line.splitlines() or [""])
            self.lines = self.lines[-300:]

    def start(self, title: str, fn) -> bool:
        with self.lock:
            if self.running:
                return False
            self.title, self.lines, self.running, self.result = title, [], True, {}
            self.progress = {"stage": "Starting", "done": None, "total": None, "left": ""}

        def go():
            try:
                self.result = fn() or {}
            except SystemExit as e:
                self.log(str(e))
            except Exception as e:                               # noqa: BLE001
                self.log(f"Stopped with an error: {e}")
            finally:
                with self.lock:
                    self.running, self.done_at, self.progress = False, time.time(), None
        threading.Thread(target=go, daemon=True).start()
        return True

    def run_ft(self, args: list[str]) -> dict:
        """Run an ft command in a child process, streaming its output into the log."""
        import os
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        p = subprocess.Popen([sys.executable, "-u", "-m", "footage_tool", *args], cwd=ROOT, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        import re
        step = re.compile(r"^\[(\w+)\]\s+(\d+)/(\d+).*?(?:left ~(\S+))?\s*$")
        for line in p.stdout:
            line = line.rstrip().split("\r")[-1]
            if not line or line.startswith(("W1", "Loading weights")):
                continue
            self.log(line)
            m = step.match(line)
            if m:                     # "[gemini] 3/18  ...  left ~2m10s" from Progress.step
                self.set_progress(self.STAGES.get(m.group(1), m.group(1)), int(m.group(2)),
                                  int(m.group(3)), m.group(4) or "")
            elif line.startswith(("Pre-checking", "Gemini ", "Indexing", "Re-indexing")):
                self.set_progress(line.split("(")[0].split(":")[0].strip().rstrip("."))
        p.wait()
        if p.returncode:
            self.log(f"(finished with code {p.returncode})")
        return {}

    def state(self) -> dict:
        with self.lock:
            return {"title": self.title, "running": self.running, "lines": self.lines[-60:],
                    "done_at": self.done_at, "result": self.result, "progress": self.progress}


def _ffmpeg():
    from .media import _exe
    return _exe("ffmpeg")


def _thumb(pr: Project, cid: str, t: float | None, width: int = 320) -> Path:
    """A frame from the clip's proxy (already the right way up), cached."""
    d = pr.clip_dir(cid)
    info = read_json(d / "info.json") or {}
    if t is None:
        t = float(info.get("duration", 2)) / 2
    t = max(0.0, min(float(t), float(info.get("duration", t + 1)) - 0.2))
    v = int((d / "proxy.mp4").stat().st_mtime) if (d / "proxy.mp4").exists() else 0
    out = d / "thumbs" / f"{v}-{int(round(t * 10))}-{width}.jpg"   # new proxy, new stills
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}",
                        "-i", str(d / "proxy.mp4"), "-frames:v", "1", "-vf", f"scale={width}:-2",
                        "-y", str(out)], check=False)
    return out


def _clip_row(pr: Project, info: dict) -> dict:
    log = pr.read_log(info["id"], "gemini") or pr.read_log(info["id"], "qwen") or {}
    tr = read_json(pr.clip_dir(info["id"]) / "transcript.json") or {}
    said = " ".join(s.get("text", "") for s in tr.get("segments", [])).strip()
    hits = read_json(pr.clip_dir(info["id"]) / "hits.json") or {}
    from .montage import timelapse_span
    secs = int(info["duration"])
    pre = read_json(pr.clip_dir(info["id"]) / "precheck.json") or {}
    why = ""                                      # why it wasn't described, if it wasn't
    if not log:
        why = ("Probably junk, so not sent to Gemini: " + ", ".join(pre["junk"])) if pre.get("junk") \
            else "Not described yet. Press Process in Library."
    return {"id": info["id"], "file": info["file"], "rot": info.get("rotation") or 0,
            "source": info.get("source", ""), "folder": str(Path(info.get("source", "")).parent),
            "original_file": info.get("original_file", ""), "seconds": round(info["duration"], 1),
            "why": why, "camera": info.get("camera") or "",
            "label": log.get("name") or "(not described yet)",
            "described": bool(log), "len": f"{secs // 60}:{secs % 60:02d}",
            "created": (info.get("created") or "")[:16].replace("T", " "),
            "speech": bool(said), "timelapse": bool(timelapse_span(info)),
            "tools": len(hits.get("bursts", [])) > 0,
            "search": " ".join([info["file"], log.get("name", ""), said] +
                               [f"{s.get('action', '')} {s.get('description', '')}"
                                for s in log.get("segments", [])]).lower()}


def serve(pr: Project, port: int = 8766, open_browser: bool = True) -> None:
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

    app = FastAPI(title="Dovetail")
    job = Job()
    side = Job()        # small jobs (turning a clip) that may run while processing does
    plan_lock = threading.Lock()

    def local_only(request: Request):
        if request.client and request.client.host not in ("127.0.0.1", "::1", "testclient"):
            raise HTTPException(403, "Only from this laptop.")

    def fresh() -> Project:
        return Project()

    @app.get("/", response_class=HTMLResponse)
    def library_page():
        return (HERE / "ui_library.html").read_text(encoding="utf-8")

    @app.get("/script", response_class=HTMLResponse)
    def script_page():
        return (HERE / "ui_script.html").read_text(encoding="utf-8")

    @app.get("/api/status")
    def status():
        p = fresh()
        idx = p.indexed()
        try:
            files = p.source_files()
        except SystemExit:
            files = []
        spend = read_json(p.dir / "gemini_spend.json") or {"spent_usd": 0.0}
        from .money import fmt
        unsure = [{"id": i["id"], "file": i["file"]} for i in idx
                  if (i.get("rotation_check") or {}).get("by") == "unsure"
                  and i.get("rotation_override") is None]
        described = sum(1 for i in idx if p.read_log(i["id"], "gemini") or p.read_log(i["id"], "qwen"))
        return {"project": p.name, "title": p.title, "folder": str(p.footage), "clips": len(idx),
                "files": len(files), "new": max(0, len(files) - len(idx)),
                "not_described": len(idx) - described,
                "minutes": round(sum(i["duration"] for i in idx) / 60, 1),
                "spent": fmt(spend["spent_usd"], 2), "budget": fmt(p.cfg["gemini"]["budget_usd"]),
                "local_only": bool(p.cfg["project"].get("local_only")),
                "unsure": unsure, "job": job.state()}

    @app.get("/api/clips")
    def clips():
        p = fresh()
        return {"clips": [_clip_row(p, i) for i in p.indexed()]}

    @app.get("/api/clip/{cid}/moments")
    def moments(cid: str):
        """A clip's moments as Gemini described them, for choosing footage by hand."""
        p = fresh()
        info = read_json(p.clip_dir(cid) / "info.json")
        if not info:
            raise HTTPException(404)
        log = p.read_log(cid, "gemini") or p.read_log(cid, "qwen") or {}
        segs = [{"start": round(s["start"], 1), "end": round(s["end"], 1),
                 "text": f"{s.get('action', '')}. {s.get('description', '')}".strip(". ")}
                for s in log.get("segments", [])]
        if not segs:
            segs = [{"start": 0.0, "end": round(info["duration"], 1), "text": "whole clip"}]
        return {"file": info["file"], "label": log.get("name", ""), "moments": segs}

    @app.get("/thumb/{cid}")
    def thumb(cid: str, t: float | None = None, w: int = 320):
        p = fresh()
        if not (p.clip_dir(cid) / "proxy.mp4").exists():
            raise HTTPException(404)
        f = _thumb(p, cid, t, max(120, min(w, 960)))
        if not f.exists():
            raise HTTPException(404)
        return FileResponse(f, media_type="image/jpeg")

    @app.get("/turn/{cid}/{deg}")
    def turned(cid: str, deg: int):
        """A still turned `deg` degrees anticlockwise, for the which-way-up choice."""
        from PIL import Image
        p = fresh()
        src = _thumb(p, cid, None, 480)
        out = src.with_name(f"turn{deg % 360}-{src.name}")
        if not out.exists():
            Image.open(src).rotate(deg % 360, expand=True).save(out, quality=85)
        return FileResponse(out, media_type="image/jpeg")

    @app.post("/api/rotate")
    async def rotate(request: Request):
        local_only(request)
        b = await request.json()
        p = fresh()
        info = next((i for i in p.indexed() if i["id"] == b.get("clip")), None)
        if not info:
            raise HTTPException(404)
        by = int(b.get("by", 0))           # turn from how the clip is shown now
        if b.get("manual") and not by:
            return {"ok": True}            # already right: leave it as it is
        if b.get("manual"):
            by = (int(info.get("rotation") or 0) + by) % 360
            by = by - 360 if by > 180 else by
            if by == 0:                    # back to the stored picture
                by = 360
        if by == 0:          # it was right after all: remember that, nothing to redo
            ov = read_json(p.dir / "rotation_overrides.json") or {}
            ov[info["id"]] = 0
            write_json(p.dir / "rotation_overrides.json", ov)
            d = p.clip_dir(info["id"])
            i2 = read_json(d / "info.json")
            i2["rotation_override"] = 0
            write_json(d / "info.json", i2)
            return {"ok": True}
        # Turning one clip doesn't get in the way of processing the others, so it can run
        # alongside; only two turns at once have to wait for each other.
        runner = job if not job.state().get("running") else side
        if not runner.start(f"Turning {info['file']}",
                            lambda: runner.run_ft(["rotate", info["file"], "--by", str(by)])):
            raise HTTPException(409, "Another clip is still being turned; try again in a moment.")
        return {"ok": True}

    @app.post("/api/process")
    def process(request: Request):
        local_only(request)
        if not job.start("Processing new footage",
                         lambda: job.run_ft(["run", "--now", "--yes"])):
            raise HTTPException(409, "Something else is running; try again when it's done.")
        return {"ok": True}

    @app.get("/api/job")
    def job_state():
        return job.state()

    # ---- script ---------------------------------------------------------------
    @app.get("/api/script")
    def get_script():
        p = fresh()
        f = p.dir / "script.txt"
        return {"text": f.read_text(encoding="utf-8") if f.exists() else ""}

    @app.post("/api/script")
    async def save_script(request: Request):
        """Keep edits made from the cards (an added or removed shot) without matching."""
        local_only(request)
        text = (await request.json()).get("text", "")
        if len([l for l in text.splitlines() if l.strip()]) > 2:     # a real script
            (fresh().dir / "script.txt").write_text(text, encoding="utf-8")
        return {"ok": True}

    @app.get("/api/script/last")
    def last_match():
        """The last match, saved, so the cut list is there when the app opens."""
        return read_json(fresh().dir / "last_match.json") or {}

    @app.post("/api/ai-help", response_class=PlainTextResponse)
    async def ai_help(request: Request):
        """What to paste into an AI chat: convert (format only), pick (clips for my script),
        generate (a script from my footage)."""
        from . import aihelp
        b = await request.json()
        return aihelp.text(fresh(), b.get("mode", "convert"), b.get("text", ""))

    @app.get("/api/instruction", response_class=PlainTextResponse)
    def instruction():
        import re
        doc = (ROOT / "SCRIPT_FORMAT.md").read_text(encoding="utf-8")
        m = re.search(r"\(copy everything between the lines\)\s*\n-{20,}\n(.*?)\n-{20,}", doc, re.S)
        return (m.group(1).strip() if m else doc)

    def _plan(p, text, progress=None):
        from . import scriptcut
        # A real script also becomes Gemini's background for describing new footage; a
        # quick one- or two-line request is kept on its own so it doesn't replace that.
        real = sum(1 for ln in text.splitlines() if ln.strip()) > 2
        (p.dir / ("script.txt" if real else "quick-script.txt")).write_text(text, encoding="utf-8")
        with plan_lock:
            return scriptcut.plan(p, text, quiet=True, progress=progress)

    @app.post("/api/script/plan")
    async def plan(request: Request):
        """Starts matching in the background; the page follows /api/job for the bar and
        picks the rows up from its result."""
        local_only(request)
        b = await request.json()
        p = fresh()
        text = b.get("text", "")

        def go():
            res = _plan(p, text, progress=job.set_progress)
            out = {"kind": "plan", "rows": res["rows"], "count": res["count"],
                   "total": res["total"], "pickups": res["pick_txt"], "spent": status()["spent"]}
            write_json(p.dir / "last_match.json", {"text": text, "at": time.time(), "result": out})
            return out
        if not job.start("Matching footage", go):
            raise HTTPException(409, "Something else is running; try again when it's done.")
        return {"ok": True}

    @app.get("/media/{cid}/proxy.mp4")
    def proxy(cid: str):
        """The clip's working copy (right way up), for instant previews of single shots."""
        f = fresh().clip_dir(cid) / "proxy.mp4"
        if not f.exists():
            raise HTTPException(404)
        return FileResponse(f, media_type="video/mp4")

    @app.post("/api/script/preview")
    async def preview(request: Request):
        """Render just one line (a montage, time-lapse or placeholder) to watch it."""
        local_only(request)
        b = await request.json()
        p = fresh()
        text, n = b.get("text", ""), int(b.get("n", 0))

        def go():
            from . import montage as M
            from . import scriptcut
            lm = read_json(p.dir / "last_match.json") or {}
            saved = (lm.get("result") or {}).get("rows", [])
            if saved and not lm.get("stale") and text.strip() == lm.get("text", "").strip() and all("cuts" in r for r in saved):
                with plan_lock:
                    res = scriptcut.plan(p, text, quiet=True, progress=job.set_progress,
                                         only_line=n, frozen_rows=saved)
            else:
                res = _plan(p, text, progress=job.set_progress)
            mine = [q for q in res["pieces"] if q.get("line") == n]
            if not mine:
                raise SystemExit("Nothing to preview for that line.")
            out_dir = p.dir / "previews"
            out_dir.mkdir(exist_ok=True)
            pieces = []
            for q in mine:
                if "placeholder" in q:
                    pieces.append(scriptcut.card(out_dir / "cards", q["placeholder"], q["label"]))
                else:
                    pieces.append(q)
            name = f"line-{n}-{int(time.time())}.mp4"
            M.render_mp4(pieces, out_dir / name, p.cfg["index"].get("gpu_decode", True),
                         progress=job.set_progress)
            return {"kind": "preview", "n": n, "url": f"/preview/{name}"}
        if not job.start(f"Preview of line {n}", go):
            raise HTTPException(409, "Something else is running; try again when it's done.")
        return {"ok": True}

    @app.get("/preview/{name}")
    def preview_file(name: str):
        f = fresh().dir / "previews" / name
        if "/" in name or "\\" in name or not f.exists():
            raise HTTPException(404)
        return FileResponse(f, media_type="video/mp4")

    @app.post("/api/script/update-line")
    async def update_line(request: Request):
        """Rebuild one changed script row; never rematch unrelated timeline cuts."""
        local_only(request)
        b = await request.json()
        p = fresh()
        text, n = b.get("text", ""), b.get("n")
        from . import scriptcut, timeline
        lm = read_json(p.dir / "last_match.json") or {}
        old_rows = (lm.get("result") or {}).get("rows", [])
        old_row = next((r for r in old_rows if r["n"] == n and r.get("key") == b.get("old_key")), None)
        if not old_row or lm.get("stale"):
            raise HTTPException(409, "Match the script before updating this line.")
        old_items, new_items = scriptcut.parse(lm.get("text", "")), scriptcut.parse(text)
        # Line-level controls must not silently apply other pending script edits.
        if len(old_items) != len(new_items) or any(
            a != c for a, c in zip(old_items, new_items) if a["n"] != n):
            raise HTTPException(409, "Other script lines changed. Save or match those changes first.")
        def go():
            with plan_lock:
                res = scriptcut.plan(p, text, quiet=True, progress=job.set_progress,
                                     only_line=n, reserved_rows=[r for r in old_rows if r["n"] != n])
                updated = res["rows"][0]
                result = lm["result"]
                result["rows"] = [updated if r["n"] == n else r for r in old_rows]
                timeline.clear_line(p, old_row["key"])
                timeline.refresh_result(result)
                result["pickups"] = timeline.pickups_text(result["rows"])
                result["spent"] = status()["spent"]
                lm["text"] = text
                lm["at"] = time.time()
                real = sum(1 for ln in text.splitlines() if ln.strip()) > 2
                (p.dir / ("script.txt" if real else "quick-script.txt")).write_text(text, encoding="utf-8")
                write_json(p.dir / "last_match.json", lm)
                return result
        if not job.start(f"Updating line {n}", go):
            raise HTTPException(409, "Something else is running; try again when it's done.")
        return {"ok": True}

    @app.get("/api/timeline/history")
    def timeline_history():
        from .timeline import history
        return history(fresh())

    @app.post("/api/timeline/edit")
    async def timeline_edit(request: Request):
        local_only(request)
        if job.state().get("running"):
            raise HTTPException(409, "Wait until the current operation finishes.")
        b = await request.json()
        from .timeline import apply
        try:
            with plan_lock:
                return apply(fresh(), b.get("action"), b.get("n"), b.get("key"),
                             b.get("index"), b.get("expected"))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/script/choose")
    async def choose(request: Request):
        local_only(request)
        b = await request.json()
        p = fresh()
        from .timeline import clear_line
        clear_line(p, b.get("key", ""))
        f = p.dir / "script_choices.json"
        ch = read_json(f) or {}
        cur = ch.get(b.get("key", "")) or {}
        if b.get("wrong"):                 # rule out the footage this line used
            cur.pop("clip", None)
            cur.pop("start", None)
            cur["wrong"] = (cur.get("wrong") or []) + [w for w in b["wrong"]
                                                     if w not in (cur.get("wrong") or [])]
        elif b.get("clip"):
            cur.update({"clip": b["clip"], "start": float(b.get("start", 0))})
            if b.get("end"):                   # an out point marked in the Editor
                cur["end"] = float(b["end"])
            else:
                cur.pop("end", None)
        elif b.get("wider"):               # nothing to rule out: just look further
            cur["wider"] = int(cur.get("wider") or 0) + 1
        elif b.get("clear_wrong"):
            cur.pop("wrong", None)
            cur.pop("wider", None)
        else:
            cur.pop("clip", None)
            cur.pop("start", None)
        if cur:
            ch[b["key"]] = cur
        else:
            ch.pop(b.get("key", ""), None)
        write_json(f, ch)
        if b.get("patch") and b.get("clip"):    # the Editor: update the saved cut list in place
            return {"ok": True, "row": _patch_last(p, b)}
        lm = read_json(p.dir / "last_match.json") or {}
        if lm:
            lm["stale"] = True
            write_json(p.dir / "last_match.json", lm)
        return {"ok": True}

    def _patch_last(p, b):
        """Put a hand-picked clip (and in/out) straight into last_match.json, so the Editor
        and Script pages show it without matching again. Make the cut re-plans anyway."""
        lm = read_json(p.dir / "last_match.json") or {}
        info = next((i for i in p.indexed() if i["id"] == b["clip"]), None)
        rows = (lm.get("result") or {}).get("rows") or []
        row = next((r for r in rows if r.get("key") == b.get("key")), None)
        if not row or not info:
            return None
        st = max(0.0, float(b.get("start", 0)))
        dur = (float(b["end"]) - st) if b.get("end") else (row.get("on_screen") or row.get("len") or 4)
        dur = max(0.3, min(dur, info["duration"] - st))
        row.update(status="chosen", verdict="chosen by you", how="chosen by you",
                   used=f"{info['file']} @ {st:.0f}s", thumb={"clip": info["id"], "t": round(st, 1)},
                   on_screen=round(dur, 1), pieces=1, spans=[[info["id"], st, st + dur]],
                   cuts=[{"clip": info["id"], "file": info["file"], "start": round(st, 2),
                          "dur": round(dur, 2), "speed": 1.0, "kind": "shot",
                          "clip_len": round(info["duration"], 2)}])
        from .timeline import refresh_result
        refresh_result(lm["result"])
        write_json(p.dir / "last_match.json", lm)
        return row

    @app.post("/api/script/make")
    async def make(request: Request):
        local_only(request)
        b = await request.json()
        p = fresh()
        text, render = b.get("text", ""), bool(b.get("render", True))
        name = (b.get("name") or "script").strip() or "script"

        def go():
            from . import scriptcut
            job.log("Working out the cut...")
            lm = read_json(p.dir / "last_match.json") or {}
            saved = (lm.get("result") or {}).get("rows", [])
            if saved and not lm.get("stale") and text.strip() == lm.get("text", "").strip() and all("cuts" in r for r in saved):
                with plan_lock:
                    res = scriptcut.plan(p, text, quiet=True, progress=job.set_progress, frozen_rows=saved)
            else:
                res = _plan(p, text, progress=job.set_progress)
            if not res["pieces"]:
                raise ValueError("The timeline is empty. Restore a cut or match footage before exporting.")
            out = scriptcut.export(p, res, name, render=render, say=job.log,
                                   progress=job.set_progress)
            job.log("Done.")
            return {"kind": "make", **out}
        if not job.start("Making the cut", go):
            raise HTTPException(409, "Something else is running; try again when it's done.")
        return {"ok": True}

    @app.get("/edit", response_class=HTMLResponse)
    def edit_page():
        return (HERE / "ui_edit.html").read_text(encoding="utf-8")

    @app.get("/projects", response_class=HTMLResponse)
    def projects_page():
        return (HERE / "ui_projects.html").read_text(encoding="utf-8")

    @app.get("/api/projects")
    def projects_list():
        from . import projects
        from .money import fmt
        p = fresh()
        rows = projects.listing(p.name)
        for r in rows:
            r["spent"] = fmt(r["spent_usd"])
        spend = (read_json(p.dir / "gemini_spend.json") or {}).get("spent_usd", 0.0)
        return {"projects": rows, "current": p.name, "current_title": p.title,
                "spent": fmt(spend), "budget": fmt(p.cfg["gemini"]["budget_usd"])}

    def _not_busy():
        if job.state().get("running"):
            raise HTTPException(409, "Something is still running in this project; wait for it "
                                     "to finish before switching.")

    @app.post("/api/projects/open")
    async def projects_open(request: Request):
        local_only(request)
        _not_busy()
        from . import projects
        try:
            projects.open_project((await request.json()).get("name", ""))
        except ValueError as e:
            raise HTTPException(404, str(e))
        return {"ok": True}

    @app.post("/api/projects/new")
    async def projects_new(request: Request):
        local_only(request)
        _not_busy()
        from . import projects
        b = await request.json()
        try:
            return projects.create(b.get("title", ""), b.get("footage", ""))
        except OSError as e:
            raise HTTPException(400, f"Couldn't make that folder: {e}")

    @app.post("/api/projects/delete")
    async def projects_delete(request: Request):
        local_only(request)
        from . import projects
        b = await request.json()
        _not_busy()
        try:
            projects.delete(b.get("name", ""), fresh().name, bool(b.get("with_footage")))
        except ValueError as e:
            raise HTTPException(404, str(e))
        except PermissionError as e:
            raise HTTPException(409, str(e))
        return {"ok": True}

    @app.post("/api/projects/rename")
    async def projects_rename(request: Request):
        local_only(request)
        from . import projects
        b = await request.json()
        projects.rename(b.get("name", ""), b.get("title", ""))
        return {"ok": True}

    @app.get("/brand/dovetail.png")
    def brand_icon():
        return FileResponse(HERE / "assets" / "dovetail.png", media_type="image/png")

    @app.get("/favicon.ico")
    def favicon():
        return FileResponse(HERE / "assets" / "dovetail.ico", media_type="image/x-icon")

    @app.get("/shell.css")
    def shell_css():
        return FileResponse(HERE / "ui_shell.css", media_type="text/css")

    @app.get("/shell.js")
    def shell_js():
        return FileResponse(HERE / "ui_shell.js", media_type="text/javascript")

    @app.get("/api/settings")
    def get_settings():
        from . import settings
        from .library import name_preview
        return {"groups": settings.current(), "name_preview": name_preview(fresh())}

    @app.post("/api/settings")
    async def post_settings(request: Request):
        local_only(request)
        from . import settings
        values = await request.json()
        folder = values.pop("_footage_folder", None)
        p = fresh()
        path = None
        if folder is not None:
            path = Path(str(folder).strip().strip('"'))
            if not path.is_absolute() or not path.is_dir():
                raise HTTPException(400, "That folder doesn't exist. Choose an existing folder.")
        try:
            changed = settings.save(values)
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e))
        if path is not None:
            meta = read_json(p.dir / "project.json") or {"title": p.title}
            meta["footage"] = str(path)
            write_json(p.dir / "project.json", meta)
            changed.append("_footage_folder")
        from .library import name_preview
        return {"changed": changed, "name_preview": name_preview(fresh())}

    @app.post("/api/settings/preview-name")
    async def preview_name(request: Request):
        local_only(request)
        from .library import clean_parts, name_preview
        p = fresh()
        try:
            parts = clean_parts((await request.json()).get("parts"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        p.cfg = {**p.cfg, "library": {**p.cfg.get("library", {}), "name_parts": parts}}
        return {"name_preview": name_preview(p)}

    @app.get("/api/models")
    def models_status():
        from . import models
        return {**models.status(), "job": job.state() if job.title == "Local AI models" else None}

    @app.post("/api/models/install")
    def models_install(request: Request):
        local_only(request)
        from . import models
        if not models.gpu():
            raise HTTPException(400, "No NVIDIA graphics card found. The local models need one; Lite works without.")
        if not job.start("Local AI models", lambda: models.install(job)):
            raise HTTPException(409, "Something else is running; try again when it's done.")
        return {"ok": True}

    @app.get("/api/clip/{cid}/details")
    def clip_details(cid: str):
        """What Gemini said about a clip, step by step, for the Library's info sheet."""
        p = fresh()
        log = p.read_log(cid, "gemini") or p.read_log(cid, "qwen") or {}
        return {"name": log.get("name", ""), "setting": log.get("setting", ""),
                "segments": [{"start": s.get("start", 0), "end": s.get("end", 0),
                              "action": s.get("action", ""), "description": s.get("description", "")}
                             for s in log.get("segments") or []]}

    @app.post("/api/clip/{cid}/edit")
    async def clip_edit(cid: str, request: Request):
        """Hand corrections from the info sheet: the file's name, Gemini's name for the clip
        and its step-by-step description. The first edit keeps Gemini's original alongside."""
        local_only(request)
        b = await request.json()
        p = fresh()
        info = next((i for i in p.indexed() if i["id"] == cid), None)
        if not info:
            raise HTTPException(404)
        if b.get("file") is not None and b["file"].strip() != Path(info["file"]).stem:
            if job.state().get("running"):
                raise HTTPException(409, "Processing is running; rename the file when it's done.")
            from .library import rename_file
            try:
                info = rename_file(p, info, b["file"])
            except ValueError as e:
                raise HTTPException(400, str(e))
        if b.get("name") is not None or b.get("segments") is not None:
            backend = "gemini" if p.read_log(cid, "gemini") else "qwen"
            log = p.read_log(cid, backend)
            if not log:
                raise HTTPException(400, "This clip has no description to edit yet.")
            d = p.clip_dir(cid) / "logs"
            if not (d / f"{backend}-original.json").exists():
                write_json(d / f"{backend}-original.json", log)       # Gemini's own words, kept
            if b.get("name") is not None:
                log["name"] = b["name"].strip() or log.get("name", "")
            for seg, new in zip(log.get("segments") or [], b.get("segments") or []):
                seg["action"] = (new.get("action") or "").strip()
                seg["description"] = (new.get("description") or "").strip()
            log["edited_by_hand"] = time.strftime("%Y-%m-%d %H:%M:%S")
            p.write_log(cid, backend, log)
        return {"ok": True, "file": info["file"]}

    @app.post("/api/clip/{cid}/reveal")
    def clip_reveal(cid: str, request: Request):
        """Show the original file in Explorer, selected."""
        local_only(request)
        info = next((i for i in fresh().indexed() if i["id"] == cid), None)
        if not info:
            raise HTTPException(404)
        try:
            subprocess.Popen(["explorer", "/select,", str(Path(info["source"]))])
        except Exception:                                        # noqa: BLE001
            pass
        return {"path": info["source"]}

    @app.post("/api/clip/{cid}/remove")
    def clip_remove(cid: str, request: Request):
        """Take a clip out of this project: its proxy, stills, sound and description go; the
        original file stays where it is, and Process won't add it back."""
        local_only(request)
        if job.state().get("running"):
            raise HTTPException(409, "Processing is running; remove clips when it's finished.")
        p = fresh()
        d = p.clip_dir(cid)
        info = read_json(d / "info.json")
        if not info or d.parent != p.clips_dir:
            raise HTTPException(404)
        ex = p.excluded()
        ex.append({"id": cid, "source": info.get("source", ""), "file": info.get("file", ""),
                   "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_json(p.dir / "excluded.json", ex)
        import shutil
        shutil.rmtree(d, ignore_errors=True)
        return {"ok": True}

    @app.post("/api/pick-folder")
    def pick_folder(request: Request):
        """Windows' own folder picker, on this computer (the browser can't give full paths)."""
        local_only(request)
        import subprocess
        import sys
        code = ("import tkinter as t, tkinter.filedialog as f; r = t.Tk(); r.withdraw(); "
                "r.attributes('-topmost', True); print(f.askdirectory(title='Choose the footage folder') or '')")
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               timeout=600)
        except Exception as e:                                   # noqa: BLE001
            raise HTTPException(500, f"Couldn't open the folder picker: {e}. Paste the path instead.")
        if r.returncode:
            raise HTTPException(500, "Couldn't open the folder picker. Paste the path instead.")
        out = r.stdout.strip()
        return {"path": str(Path(out)) if out else ""}

    @app.post("/api/project/footage")
    async def set_footage(request: Request):
        """Point the open project at a different footage folder."""
        local_only(request)
        path = Path(((await request.json()).get("path") or "").strip().strip('"'))
        if not str(path) or not path.is_absolute() or not path.is_dir():
            raise HTTPException(400, "That folder doesn't exist. Use the full path, e.g. D:\\Footage\\Shed build")
        p = fresh()
        meta = read_json(p.dir / "project.json") or {"title": p.title}
        meta["footage"] = str(path)
        p.dir.mkdir(parents=True, exist_ok=True)
        write_json(p.dir / "project.json", meta)
        return {"path": str(path)}

    @app.post("/api/open-footage")
    def open_footage(request: Request):
        local_only(request)
        d = fresh().footage
        try:
            import os
            os.startfile(str(d))                                 # Windows
        except Exception:                                        # noqa: BLE001
            pass
        return {"path": str(d)}

    @app.post("/api/open-exports")
    def open_exports(request: Request):
        local_only(request)
        d = fresh().dir / "exports"
        d.mkdir(exist_ok=True)
        try:
            import os
            os.startfile(str(d))                                 # Windows
        except Exception:                                        # noqa: BLE001
            return {"path": str(d)}
        return {"path": str(d)}

    url = f"http://127.0.0.1:{port}/projects"     # opens on Projects
    print(f"\nDovetail: {url}   (press Ctrl+C here to close it)")
    if open_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
