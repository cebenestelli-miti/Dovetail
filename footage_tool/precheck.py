"""Free local checks that decide what Gemini actually needs to see.

  1. junk        lens cap, pocket, accidental clips: never sent
  2. idle trim   10 s+ stretches with nothing moving in frame and no sound: cut out
  3. talking     mostly speech over a still picture: described from Whisper, not sent
Everything is measured from files step 1 already made; nothing is uploaded."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .project import Project, read_json, write_json

VERSION = "pre-v3"
STEP = 0.5            # stills are 2 per second
CHANGE = 0.02         # >2% of pixels changed between stills = something is happening
LOUD_DB = -30         # louder than this = something audible
IDLE_MIN_S = 10       # only cut stretches at least this long
PAD_S = 1.0           # keep a second either side of each active part
TRIM_WORTH = 0.85     # only trim when it removes 15% or more


def _picture_change(frames: list[Path]) -> tuple[list[float], list[float], list[float]]:
    """Per still: share of pixels changed since the last one, brightness, contrast."""
    from PIL import Image
    prev, change, bright, contrast = None, [], [], []
    for f in frames:
        a = np.asarray(Image.open(f).convert("L").resize((160, 90)), dtype=np.float32)
        bright.append(float(a.mean()))
        contrast.append(float(a.std()))
        change.append(0.0 if prev is None else float((np.abs(a - prev) > 18).mean()))
        prev = a
    return change, bright, contrast


TALK_LABELS = ["a person talking to the camera, face and shoulders",
               "a person working with tools", "hands working on something close up",
               "a workshop or site with nobody in it", "materials or a vehicle",
               "a computer screen"]
_clip_text = None


def _talking_share(d: Path) -> float:
    """Share of stills where CLIP's best label is 'person talking to the camera'."""
    global _clip_text
    p = d / "clip_embeddings.npy"
    if not p.exists():
        return 0.0
    try:
        if _clip_text is None:
            from .vision_clip import Clip
            from .project import load_config
            m = Clip(load_config())
            _clip_text = m.text([f"a photo of {t}" for t in TALK_LABELS])
            del m
        E = np.load(p).astype(np.float32)
        return float(((E @ _clip_text.T).argmax(1) == 0).mean())
    except Exception:
        return 0.0   # no CLIP available: never skip a clip on this test


def _ranges(flags: list[bool], step: float) -> list[list[float]]:
    out, start = [], None
    for k, f in enumerate(flags + [False]):
        if f and start is None:
            start = k
        elif not f and start is not None:
            out.append([start * step, k * step])
            start = None
    return out


def _very_blurry(frames):
    import cv2
    # Uniform sample, so long recordings are not disproportionately expensive.
    picks = [frames[i] for i in np.linspace(0, len(frames)-1, min(40, len(frames))).astype(int)]
    focus = [cv2.Laplacian(im, cv2.CV_64F).var() for f in picks
             if (im := cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)) is not None]
    return bool(focus and np.mean(np.array(focus) < 12) > .8)

def analyze(pr: Project, info: dict, redo: bool = False) -> dict:
    d = pr.clip_dir(info["id"])
    path = d / ("precheck-lite.json" if pr.engine == "lite" else "precheck.json")
    cached = read_json(path)
    if cached and cached.get("version") == VERSION and not redo:
        return cached
    dur = float(info["duration"])
    frames = sorted((d / "frames").glob("*.jpg"))
    # Reuse mode-independent measurements on a switch; do not reuse CLIP's verdict.
    base = read_json(d / "precheck.json") if pr.engine == "lite" and not redo else None
    if base and base.get("version") == VERSION:
        junk = list(base["junk"])
        if _very_blurry(frames):
            junk.append("very blurry")
        res = {**base, "junk": junk, "talk": False, "to_camera": 0.0}
        write_json(path, res)
        return res
    change, bright, contrast = _picture_change(frames) if frames else ([], [], [])
    q = read_json(d / "quality.json") or {}
    db, hop = q.get("loudness", {}).get("db", []), q.get("loudness", {}).get("hop", 0.25)
    motion = q.get("shake", {}).get("motion", [])
    tr = (read_json(d / "transcript.json") or {}).get("segments", [])

    # activity per still: picture changing, or sound
    active = []
    for k, c in enumerate(change):
        t = k * STEP
        loud = db[int(t / hop): int((t + STEP) / hop) + 1]
        active.append(c > CHANGE or (max(loud) if loud else -90) > LOUD_DB)
    if active:
        active[0] = active[1] if len(active) > 1 else True

    # 1. junk
    junk = []
    if dur < 2:
        junk.append("under 2 s")
    if bright and np.mean(np.array(bright) < 25) > 0.8:
        junk.append("dark (lens cap or pocket?)")
    if contrast and np.mean(np.array(contrast) < 8) > 0.8:
        junk.append("flat picture (covered lens?)")
    if active and dur >= 2 and np.mean(active) < 0.03:
        junk.append("nothing moving and no sound")

    if pr.engine == "lite" and _very_blurry(frames):
        junk.append("very blurry")

    speech = sum(max(0.0, s["end"] - s["start"]) for s in tr)
    speech_frac = speech / dur if dur else 0
    change_med = float(np.median(change)) if change else 0.0
    motion_med = float(np.median(motion)) if motion else 0.0
    # 3. talking head needs speech AND CLIP seeing a person talking to camera: speech alone
    # isn't enough (a lapel mic hears narration over work shots), nor is a still picture.
    to_camera = _talking_share(d) if pr.engine == "full" and speech_frac >= 0.6 and dur >= 5 else 0.0
    talk = speech_frac >= 0.6 and to_camera >= 0.7 and motion_med < 1.0

    res = {"version": VERSION, "duration": dur, "step": STEP, "active": [int(a) for a in active],
           "junk": junk, "talk": talk, "speech_frac": round(speech_frac, 2),
           "to_camera": round(to_camera, 2), "change_median": round(change_med, 4),
           "motion_median": round(motion_med, 2)}
    write_json(path, res)
    return res


def settings(cfg: dict) -> dict:
    p = cfg.get("precheck", {})
    return {"junk": p.get("junk", True), "idle_trim": p.get("idle_trim", True),
            "idle_min_seconds": float(p.get("idle_min_seconds", IDLE_MIN_S)),
            "talking_head": p.get("talking_head", True)}


def decide(p: dict, cfg: dict) -> dict:
    """Apply the on/off switches in config.toml to a clip's measurements."""
    st = settings(cfg)
    dur = p["duration"]
    whole = [[0.0, round(dur, 2)]]
    if st["junk"] and p["junk"]:
        return {"send": "skip-junk", "keep": whole, "idle_s": 0.0}
    if st["talking_head"] and p["talk"]:
        return {"send": "skip-talk", "keep": whole, "idle_s": 0.0}
    if not st["idle_trim"]:
        return {"send": "whole", "keep": whole, "idle_s": 0.0}
    idle = [r for r in _ranges([not a for a in p["active"]], p["step"])
            if r[1] - r[0] >= st["idle_min_seconds"]]
    keep, pos = [], 0.0
    for a, b in idle:
        if a + PAD_S > pos:
            keep.append([pos, a + PAD_S])
        pos = max(pos, b - PAD_S)
    if pos < dur:
        keep.append([pos, dur])
    keep = [[round(max(0, a), 2), round(min(dur, b), 2)] for a, b in keep if b - a > 0.3]
    kept = sum(b - a for a, b in keep)
    if idle and kept < TRIM_WORTH * dur:
        return {"send": "trim", "keep": keep, "idle_s": round(dur - kept, 1)}
    return {"send": "whole", "keep": whole, "idle_s": 0.0}


def sent_seconds(pr: Project, info: dict) -> float:
    dc = decide(analyze(pr, info), pr.cfg)
    if dc["send"].startswith("skip"):
        return 0.0
    return sum(b - a for a, b in dc["keep"])


def report(pr: Project) -> None:
    clips = pr.indexed()
    tot = sent = 0.0
    print(f"{'clip':32s} {'min':>5s}  {'decision':10s} {'sent':>6s}  why")
    for i in clips:
        p = analyze(pr, i)
        p = {**p, **decide(p, pr.cfg)}
        s = sent_seconds(pr, i)
        tot += i["duration"]
        sent += s
        why = ", ".join(p["junk"]) if p["send"] == "skip-junk" else (
            f"speech {p['speech_frac']:.0%}, to camera {p['to_camera']:.0%}" if p["talk"] else
            f"{p['idle_s'] / 60:.1f} min idle cut" if p["send"] == "trim" else "")
        print(f"{i['file'][:32]:32s} {i['duration'] / 60:5.1f}  {p['send']:10s} "
              f"{s / 60:5.1f}m  {why}")
    print(f"\nFootage {tot / 60:.1f} min -> sent to Gemini {sent / 60:.1f} min "
          f"({100 * (1 - sent / tot) if tot else 0:.0f}% saved before Batch's half price)")


# ---- trimmed upload and mapping its times back -----------------------
def make_trimmed(pr: Project, info: dict, keep: list[list[float]]) -> Path:
    """Join the kept parts of the 480p copy into one short file for Gemini."""
    from . import media
    d = pr.clip_dir(info["id"])
    out = d / "gemini.mp4"
    has_a = info.get("has_audio", False)
    parts, labels = [], []
    for k, (a, b) in enumerate(keep):
        parts.append(f"[0:v]trim=start={a}:end={b},setpts=PTS-STARTPTS[v{k}]")
        labels.append(f"[v{k}]")
        if has_a:
            parts.append(f"[0:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS[a{k}]")
            labels.append(f"[a{k}]")
    n = len(keep)
    parts.append("".join(labels) + f"concat=n={n}:v=1:a={1 if has_a else 0}"
                 + ("[v][a]" if has_a else "[v]"))
    args = media._input(d / "proxy.mp4", False) + [
        "-filter_complex", ";".join(parts), "-map", "[v]"] + (["-map", "[a]"] if has_a else []) + [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-c:a", "aac", "-b:a", "64k",
        "-movflags", "+faststart", "-y", str(out)]
    media._try([args], "trimmed copy")
    return out


def to_original(t: float, keep: list[list[float]]) -> float:
    """A time in the trimmed copy -> the same moment in the full clip."""
    cum = 0.0
    for a, b in keep:
        if t <= cum + (b - a) + 1e-6:
            return round(a + (t - cum), 2)
        cum += b - a
    return keep[-1][1] if keep else t


def talk_log(pr: Project, info: dict, p: dict) -> dict:
    """A talking-head clip described from what was said, plus Qwen's picture notes if any."""
    from .logschema import make_log
    tr = (read_json(pr.clip_dir(info["id"]) / "transcript.json") or {}).get("segments", [])
    q = pr.read_log(info["id"], "qwen") or {}
    words = " ".join(s["text"] for s in tr).split()
    name = "Talking to camera" + (f': "{" ".join(words[:7])}…"' if words else "")
    objs = sorted({o for s in q.get("segments", []) for o in s.get("objects", [])})[:6]
    segs = [{"start": s["start"], "end": s["end"], "action": "talking to camera",
             "objects": objs, "framing": q.get("framing") or "medium",
             "description": s["text"]} for s in tr]
    raw = {"name": name, "framing": q.get("framing") or "medium",
           "setting": q.get("setting", ""), "segments": segs, "quality_notes": ""}
    log = make_log(info, "gemini", raw, 0.0, model="local: Whisper transcript"
                   + (" + Qwen picture notes" if q else ""), cost_usd=0.0, source="talk")
    log["name"] = name   # keep the quote marks as written
    return log
