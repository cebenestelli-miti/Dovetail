"""Text to paste into any AI chat (Claude, ChatGPT, Gemini...): the script format plus, when
it helps, the footage list Gemini already wrote, so the AI can write a script from the
footage or pick the clips for a script you wrote. Nothing here calls an AI itself."""
from __future__ import annotations

import re

from .project import ROOT, Project, read_json


def format_text() -> str:
    """The script format and the converting rules, as in SCRIPT_FORMAT.md."""
    doc = (ROOT / "SCRIPT_FORMAT.md").read_text(encoding="utf-8")
    m = re.search(r"\(copy everything between the lines\)\s*\n-{20,}\n(.*?)\n-{20,}", doc, re.S)
    return m.group(1).strip() if m else doc


def _mmss(t: float) -> str:
    t = int(round(t or 0))
    return f"{t // 60}:{t % 60:02d}"


def footage_list(pr: Project) -> str:
    """Every described clip in filming order: what happens when, and what's said."""
    out = []
    clips = sorted(pr.indexed(), key=lambda i: (i.get("created") or "", i["file"]))
    for i in clips:
        log = pr.read_log(i["id"], "gemini") or pr.read_log(i["id"], "qwen")
        if not log or not log.get("segments"):
            continue
        tr = read_json(pr.clip_dir(i["id"]) / "transcript.json") or {}
        said = tr.get("segments") or []
        when = (i.get("created") or "")[:16].replace("T", " ")
        out.append(f"=== {i['file']} | filmed {when or 'unknown'} | {_mmss(i['duration'])} long"
                   f" | {log.get('name', '')}")
        for s in log["segments"]:
            a, b = float(s.get("start", 0)), float(s.get("end", 0))
            words = " ".join(x.get("text", "").strip() for x in said
                             if a - 0.5 <= float(x.get("start", 0)) < b).strip()
            line = f"  {_mmss(a)}-{_mmss(b)}  {s.get('action', '')}. {s.get('description', '')}".rstrip()
            if words:
                line += f'  [said: "{words[:160]}{"..." if len(words) > 160 else ""}"]'
            out.append(line)
    return "\n".join(out) if out else "(no described footage yet: press Process in Library first)"


GENERATE = """You are writing a video script for an automatic editing tool, from footage that has
already been filmed and logged. No existing script is included. The script format contains
fictional examples to explain the syntax only; never copy them into your script. Below are:
the script format, then the FOOTAGE LIST (every clip
in filming order with what happens when, and anything said), then the person's shot list,
idea and any voiceover.

How to write it:
- If they gave a shot list, follow its order: it's their plan for the video. Use the
  footage that best shows each item; skip items that weren't filmed (or leave them as a
  shot line with no USE line), and fit in other good footage where it helps the story.
- Tell the story their idea describes. Where they gave voiceover, use their words exactly as
  VO: lines, placed where they fit the footage. If they gave none, you may suggest short VO:
  lines, and start each with (draft).
- Keep the work in the order it was done: never show a later stage of the work before an
  earlier one. General scenery (animals, views, the site) can go anywhere.
- When someone explains something on camera, use it whole as a TALK: shot (it keeps its
  sound), not chopped into short clips, and put no voiceover over it.
- Under every shot line put one or more USE lines with the exact footage:
    USE: <file name exactly as in the list> @ m:ss-m:ss
  Take the times from the list. Most cuts are 3 to 8 seconds; TALK and SOUND moments can be
  longer. Several USE lines under one shot play one after another: use that to cover a long
  voiceover with several clips.
- Only use clips and times that are in the list. Never invent footage. If the story needs
  something that isn't there, write the shot line with no USE line (it becomes a placeholder
  to film), or mark it (suggested).
- Don't use the same moment twice. Keep the story roughly in filming order unless the notes
  say otherwise.

Reply with the script only."""

PICK = """Below are: the script format, then a FINISHED SCRIPT, then the FOOTAGE LIST (every clip
in filming order with what happens when, and anything said). Your only job is to pick the
footage for each shot line of the script.

- Under each shot line (and each + line) add one or more USE lines:
    USE: <file name exactly as in the list> @ m:ss-m:ss
  Take the times from the list. Several USE lines under one shot play one after another:
  use that when a shot line has a long voiceover, so it isn't one long clip.
- Do not change, add, remove or reorder ANY other line or word of the script.
- Only use clips and times that are in the list. If nothing fits a shot line, give it no USE
  line. Don't use the same moment twice. GRAPHIC, PHOTO and OTHER lines get no USE line.

Reply with the full script, unchanged except for the added USE lines."""


EDIT = """Below are: the script format, then MY SCRIPT, then the FOOTAGE LIST (every clip in
filming order with what happens when, and anything said). Edit my script so it fits the
footage that was actually filmed, then pick the footage for it.

- Keep every VO: line word for word, in the same order. Those are my words.
- The shot lines are yours to fix: rewrite them to match what the footage really shows,
  split one into several (use + lines), merge, add or remove shot lines, and turn stage
  directions (pauses, sound cues) into NOTE: lines.
- Under every shot line put one or more USE lines with the exact footage:
    USE: <file name exactly as in the list> @ m:ss-m:ss
  Most cuts are 3 to 8 seconds. Cover a long voiceover with several clips.
- Only use clips and times that are in the list; never invent footage. If my story needs
  something that wasn't filmed, keep a shot line for it with no USE line (a placeholder to
  film), and add a NOTE: line saying so.
- Don't use the same moment twice.

Reply with the edited script only."""


def text(pr: Project, mode: str, script: str = "") -> str:
    fmt = format_text()
    if mode == "generate":
        return (f"{GENERATE}\n\n===== SCRIPT FORMAT =====\n{fmt}\n\n===== FOOTAGE LIST =====\n"
                f"{footage_list(pr)}\n\n===== MY SHOT LIST, IDEA AND ANY VOICEOVER =====\n"
                "(Paste your shot list here, then a line or two on what the video is about, "
                "then any voiceover you already have.)\n")
    if mode == "edit":
        return (f"{EDIT}\n\n===== SCRIPT FORMAT =====\n{fmt}\n\n===== MY SCRIPT =====\n"
                f"{script.strip()}\n\n===== FOOTAGE LIST =====\n{footage_list(pr)}\n")
    if mode == "pick":
        return (f"{PICK}\n\n===== SCRIPT FORMAT =====\n{fmt}\n\n===== FINISHED SCRIPT =====\n"
                f"{script.strip()}\n\n===== FOOTAGE LIST =====\n{footage_list(pr)}\n")
    return fmt
