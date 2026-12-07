"""Option B: Qwen-VL through Ollama. Free, local, slower; reads actions better than CLIP."""
from __future__ import annotations

import base64
import json
import time

import numpy as np
import requests

from .logschema import FRAMINGS, RESPONSE_SCHEMA, make_log, prompt
from .project import Progress, Project


def check(cfg: dict, name: str = "qwen") -> str:
    q = cfg[name]
    try:
        tags = requests.get(q["host"] + "/api/tags", timeout=5).json()
    except Exception:
        return "Ollama is not running (start the Ollama app)"
    names = [m["name"] for m in tags.get("models", [])]
    if not any(n == q["model"] or n.startswith(q["model"] + ":") for n in names):
        return f"model not pulled: run  ollama pull {q['model']}"
    return "ok"


SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"},
                   "framing": {"type": "string", "enum": FRAMINGS},
                   "setting": {"type": "string"}},
    "required": ["name", "framing", "setting"],
}


def _summary_prompt(segments: list[dict], dur: float) -> str:
    lines = "\n".join(f"- {s['start']:.0f}-{s['end']:.0f} s: {s.get('action', '')}. "
                      f"{s.get('description', '')}" for s in segments)
    return (f"These are the logged parts of one {dur:.0f} s raw video clip of hands-on work:\n"
            f"{lines}\n\nReturn JSON with name (a 3 to 6 word plain label for the main thing "
            "happening across the whole clip, like an editor would write on it), framing "
            "(the most common of close-up, medium, wide, screen) and setting (a few words).")


def _ask(q: dict, text: str, images: list[str] | None, schema: dict) -> dict:
    msg = {"role": "user", "content": text}
    if images:
        msg["images"] = images
    r = requests.post(q["host"] + "/api/chat", timeout=900, json={
        "model": q["model"], "stream": False, "format": schema, "keep_alive": "10m",
        "options": {"temperature": 0, "num_ctx": 16384}, "messages": [msg]})
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def run(pr: Project, redo: bool = False, limit: int | None = None, name: str = "qwen") -> None:
    """name = the config section and log name: "qwen", or "qwen3" for the newer model."""
    q = pr.cfg[name]
    status = check(pr.cfg, name)
    if status != "ok":
        raise SystemExit(f"Qwen: {status}")
    clips = [i for i in pr.indexed() if redo or not pr.read_log(i["id"], name)][: limit or None]
    if not clips:
        print("Qwen: nothing to do.")
        return
    win = float(q.get("window_seconds", 60))
    per = int(q.get("max_frames", 12))
    print(f"Qwen {q['model']} via Ollama, {len(clips)} clips "
          f"({per} frames per {win:.0f} s window)")
    prog = Progress(name, len(clips))
    for info in clips:
        d = pr.clip_dir(info["id"])
        frames = sorted((d / "frames").glob("*.jpg"))
        times = info["frame_times"][: len(frames)]
        if not frames:
            prog.step(f"{info['file']} (no frames)")
            continue
        t0 = time.time()
        dur = float(info["duration"])
        n_win = max(1, int(np.ceil(dur / win - 0.25)))   # a short tail joins the last window
        edges = np.linspace(0, dur, n_win + 1)
        raws, sent, failed = [], 0, None
        for k in range(n_win):
            a, b = edges[k], edges[k + 1]
            in_win = [i for i, t in enumerate(times) if a <= t < b or (k == n_win - 1 and t >= a)]
            if not in_win:
                continue
            pick = np.unique(np.linspace(0, len(in_win) - 1, min(per, len(in_win))).round().astype(int))
            idx = [in_win[j] for j in pick]
            where = (f"\nThe clip is {dur:.1f} s long." if n_win == 1 else
                     f"\nThis is part {k + 1} of {n_win} of a {dur:.1f} s clip, covering "
                     f"{a:.1f} s to {b:.1f} s. Only describe this part.")
            try:
                raw = _ask(q, prompt(False, [times[i] for i in idx]) + where,
                           [base64.b64encode(frames[i].read_bytes()).decode() for i in idx],
                           RESPONSE_SCHEMA)
            except Exception as e:
                failed = e
                break
            sent += len(idx)
            for sg in raw.get("segments") or []:   # keep each part's segments inside its window
                try:
                    sg["start"] = min(max(float(sg.get("start", a)), a), b)
                    sg["end"] = min(max(float(sg.get("end", b)), a), b)
                except (TypeError, ValueError):
                    continue
            raws.append(raw)
        if failed or not raws:
            prog.step(f"{info['file']} FAILED: {failed}")
            continue
        merged = {"segments": [sg for r in raws for sg in r.get("segments") or []],
                  "quality_notes": "; ".join(sorted({r.get("quality_notes", "") for r in raws}
                                                    - {"", "none"})) or "none"}
        if len(raws) == 1:
            merged.update({k: raws[0].get(k) for k in ("name", "framing", "setting")})
        else:   # one quick text-only call to name the whole clip from its parts
            try:
                merged.update(_ask(q, _summary_prompt(merged["segments"], dur), None,
                                   SUMMARY_SCHEMA))
            except Exception:
                longest = max(merged["segments"], key=lambda s: s["end"] - s["start"])
                merged.update(name=longest.get("action", ""), framing=raws[0].get("framing"),
                              setting=raws[0].get("setting", ""))
        log = make_log(info, name, merged, time.time() - t0, model=q["model"],
                       frames_sent=sent, windows=len(raws), cost_usd=0.0)
        pr.write_log(info["id"], name, log)
        prog.step(f"{info['file']} -> {log['name']}  ({len(raws)} part{'s' * (len(raws) > 1)})")
    try:  # free the GPU for whatever runs next
        requests.post(q["host"] + "/api/generate", json={"model": q["model"], "keep_alive": 0},
                      timeout=30)
    except Exception:
        pass
