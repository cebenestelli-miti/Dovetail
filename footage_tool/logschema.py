"""The one log format every vision option writes, and the one prompt Qwen and Gemini get."""
from __future__ import annotations

from . import LOG_VERSION

FRAMINGS = ["close-up", "medium", "wide", "screen"]

# JSON schema handed to Qwen (Ollama "format") and Gemini (response schema).
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "framing": {"type": "string", "enum": FRAMINGS},
        "setting": {"type": "string"},
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "action": {"type": "string"},
                    "objects": {"type": "array", "items": {"type": "string"}},
                    "framing": {"type": "string", "enum": FRAMINGS},
                    "description": {"type": "string"},
                },
                "required": ["start", "end", "action", "objects", "framing", "description"],
            },
        },
        "quality_notes": {"type": "string"},
    },
    "required": ["name", "framing", "setting", "segments", "quality_notes"],
}

PROMPT = """You are logging raw footage for a video editor. The footage is mostly hands-on \
building, trade and site work (tools, materials, vehicles, people talking to camera) and \
sometimes screen recordings of software.

Describe only what is actually visible{audio}. Do not guess at a story or a purpose.

Return JSON with:
- name: a 3 to 6 word plain label for the main thing happening, like an editor would write \
on a clip ("Cutting PVC pipe with hacksaw", "Talking to camera in shed", "Unloading ute").
- framing: close-up, medium, wide, or screen (a screen recording).
- setting: where it is, in a few words.
- segments: the clip split wherever the action or shot changes, in order, covering the \
whole clip. start and end are seconds from the start of the clip, written as plain numbers \
(95.5, never 1:35 or 1.35 for minutes). For each: action (short \
verb phrase), objects (tools, materials, vehicles, people visible), framing, and a one \
sentence description.
- quality_notes: blur, shake, bad exposure, obstructions, or "none".
{times}"""


def prompt(with_audio: bool, frame_times: list[float] | None = None) -> str:
    times = ""
    if frame_times:
        listed = ", ".join(f"image {i + 1} = {t:.1f} s" for i, t in enumerate(frame_times))
        times = (f"\nYou are given {len(frame_times)} still frames from the clip, in order: "
                 f"{listed}. Use these times for start and end.")
    return PROMPT.format(audio=" and audible" if with_audio else "", times=times)


BACKGROUND = """

PROJECT BACKGROUND, from the creator's script for this video (written before or while
filming, so it says what was PLANNED, not what this clip shows):
<<<
{script}
>>>
Use it ONLY to name things and people you can actually see or hear, e.g. "the 50 mm flute
pipe" or "the switchboard" instead of "a pipe" or "a grey box", when it is clearly that
thing. Never describe something because the script says it happens; describe only what is
visible and audible in this clip. If you can't tell which named thing it is, describe it
plainly. Use the script's own names and units."""


def background(script: str | None, limit: int = 8000) -> str:
    """The project's script as naming background for the describe prompt ('' if none)."""
    if not script or not script.strip():
        return ""
    s = script.strip()
    if len(s) > limit:
        s = s[:limit] + "\n[...]"
    return BACKGROUND.format(script=s)


def make_log(info: dict, backend: str, raw: dict, seconds: float, **extra) -> dict:
    """Normalise any backend's answer into the shared log."""
    dur = float(info["duration"])
    segs = []
    for s in raw.get("segments") or []:
        try:
            a, b = max(0.0, float(s.get("start", 0))), min(dur, float(s.get("end", dur)))
        except (TypeError, ValueError):
            continue
        if b <= a:
            continue
        fr = s.get("framing") if s.get("framing") in FRAMINGS else raw.get("framing")
        segs.append({"start": round(a, 2), "end": round(b, 2),
                     "action": str(s.get("action", "")).strip(),
                     "objects": [str(o).strip() for o in s.get("objects") or [] if str(o).strip()],
                     "framing": fr or "medium",
                     "description": str(s.get("description", "")).strip()})
    segs.sort(key=lambda s: s["start"])
    if not segs:
        segs = [{"start": 0.0, "end": round(dur, 2), "action": raw.get("name", ""),
                 "objects": [], "framing": raw.get("framing") or "medium",
                 "description": raw.get("name", "")}]
    return {
        "version": LOG_VERSION, "backend": backend, "clip": info["id"],
        "source": info["source"], "duration": dur,
        "name": _tidy_name(raw.get("name") or segs[0]["action"]),
        "framing": raw.get("framing") or segs[0]["framing"],
        "setting": str(raw.get("setting", "")).strip(),
        "segments": segs,
        "notes": {"quality": str(raw.get("quality_notes", "")).strip()},
        "seconds": round(seconds, 2), **extra,
    }


def _tidy_name(s: str) -> str:
    s = " ".join(str(s).replace("\n", " ").split()).strip(" .\"'")
    words = s.split()
    if len(words) > 8:
        s = " ".join(words[:8])
    return s[:1].upper() + s[1:]


def log_text(log: dict) -> list[str]:
    """Texts a matcher compares against shot-list lines."""
    out = [log["name"]]
    for s in log["segments"]:
        out.append(f"{s['action']}. {s['description']} Objects: {', '.join(s['objects'])}")
    return out
