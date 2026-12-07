"""Which way up? For apps whose rotation tag can't be trusted (Blackmagic Camera on
Android tags every clip 90 degrees, right or not), CLIP looks at the stills both ways
and keeps the one that looks like a normal upright photo."""
from __future__ import annotations

from pathlib import Path

import numpy as np

PROMPTS = ["a photo of a person working in a workshop", "a photo of hands using a tool",
           "a photo of people standing and talking", "a photo of a room with a floor and walls",
           "a photo of materials on a workbench", "a photo of a vehicle outside",
           "an upright photo taken with a phone"]
_model = None
_text = None


def _clip():
    global _model, _text
    if _model is None:
        from .project import load_config
        from .vision_clip import Clip
        _model = Clip(load_config())
        _text = _model.text(PROMPTS)
    return _model, _text


def tag_is_right(frames: list[Path], rotation: int) -> tuple[bool, float]:
    """True if the stills (decoded ignoring the tag) look better turned by the tag's angle.
    Returns (verdict, margin). Small margins mean 'keep ignoring the tag'."""
    from PIL import Image
    if not frames or not rotation:
        return False, 0.0
    try:
        m, text = _clip()
    except Exception:
        return False, 0.0
    pick = [frames[i] for i in np.linspace(0, len(frames) - 1, min(8, len(frames))).astype(int)]
    tmp = pick[0].parent / "_rot"
    tmp.mkdir(exist_ok=True)
    turned = []
    for k, f in enumerate(pick):
        # rotation is anticlockwise degrees, the way FFmpeg would turn it; PIL turns
        # anticlockwise too
        out = tmp / f"{k}.jpg"
        Image.open(f).rotate(rotation, expand=True).save(out, quality=90)
        turned.append(out)
    a = (m.images(pick) @ text.T).max(1).mean()
    b = (m.images(turned) @ text.T).max(1).mean()
    for f in turned:
        f.unlink(missing_ok=True)
    tmp.rmdir()
    margin = float(b - a)
    return margin > 0.01, round(margin, 4)


# ---- asking a vision model: pick the upright one of four ------------------
# Asking "which way should this turn?" invites clockwise/anticlockwise mix-ups. Showing
# the same still four ways round and asking which one is upright is a plain comparison.
VERSION = 2
TURNS = [0, 90, 180, -90]                    # degrees anticlockwise
LETTERS = "ABCD"
QUESTION = ("This image shows the same video still four ways round in a 2x2 grid: A top "
            "left, B top right, C bottom left, D bottom right. Which one is the right way up? Judge from people (heads above feet), "
            "floors and the ground at the bottom, gravity, walls and any text. If none can be "
            "told apart (for example looking straight down at a bench with nothing to go by), "
            "answer none.")
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string",
                                                      "enum": ["A", "B", "C", "D", "none"]}},
          "required": ["answer"]}


def _sample(frames: list[Path], n: int = 3) -> list[Path]:
    k = len(frames)
    return [frames[i] for i in np.linspace(k * 0.15, k * 0.85, min(n, k)).astype(int)]


def _versions(frame: Path, order: list[int]) -> list[bytes]:
    """One image: the still four ways round in a labelled 2x2 grid."""
    import io

    from PIL import Image, ImageDraw
    cell = 384
    im = Image.open(frame).convert("RGB")
    grid = Image.new("RGB", (cell * 2, cell * 2), (40, 40, 40))
    draw = ImageDraw.Draw(grid)
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=40)
    except Exception:
        font = None
    for k, t in enumerate(order):
        v = im.rotate(t, expand=True)
        v.thumbnail((cell - 12, cell - 12))
        x, y = (k % 2) * cell, (k // 2) * cell
        grid.paste(v, (x + (cell - v.width) // 2, y + (cell - v.height) // 2))
        draw.rectangle([x + 4, y + 4, x + 54, y + 58], fill=(255, 255, 255))
        draw.text((x + 15, y + 8), LETTERS[k], fill=(0, 0, 0), font=font)
    b = io.BytesIO()
    grid.save(b, "JPEG", quality=85)
    return [b.getvalue()]


def _vote(frames: list[Path], ask, stills: int = 3) -> int | None:
    """Glance at a few stills; act only when every answer agrees (with 3 stills a
    guesser gets through about 6% of the time)."""
    import random
    votes = []
    for k, f in enumerate(_sample(frames, stills)):
        order = TURNS[:]
        random.Random(k * 7 + 3).shuffle(order)     # no favourite position to lean on
        ans = ask(_versions(f, order))
        if ans in LETTERS:
            votes.append(order[LETTERS.index(ans)])
        if len(set(votes)) > 1:
            return None                              # disagreement: don't guess
    if len(votes) == stills and len(set(votes)) == 1:
        return votes[0]
    return None


def ask_gemini(pr, frames: list[Path], clip_id: str) -> int | None:
    """Degrees anticlockwise to turn the stored picture, or None if unsure / unavailable."""
    import json
    from .engine import api_key, safe_error
    g = pr.cfg["gemini"]
    if pr.cfg["project"].get("local_only") or not api_key():
        return None
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key())
    from .vision_gemini import Ledger
    led = Ledger(pr)

    def ask(images):
        parts = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in images]
        parts.append(types.Part(text=QUESTION))
        contents = [types.Content(role="user", parts=parts)]
        kw = dict(response_mime_type="application/json", response_json_schema=SCHEMA,
                  temperature=0, media_resolution="MEDIA_RESOLUTION_LOW")
        try:   # a one-word answer needs no long hidden "thinking" (that was most of the cost)
            r = client.models.generate_content(
                model=g["model"], contents=contents, config=types.GenerateContentConfig(
                    **kw, thinking_config=types.ThinkingConfig(thinking_level="minimal")))
        except Exception as e:
            if "thinking" not in str(e).lower():
                raise
            r = client.models.generate_content(
                model=g["model"], contents=contents, config=types.GenerateContentConfig(
                    **kw, thinking_config=types.ThinkingConfig(thinking_level="low")))
        um = r.usage_metadata
        usd = ((um.prompt_token_count or 0) * g["price_input_per_m"]
               + ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0))
               * g["price_output_per_m"]) / 1e6
        led.add(clip_id, usd, {"input": um.prompt_token_count or 0,
                               "output": (um.candidates_token_count or 0)
                               + (um.thoughts_token_count or 0), "purpose": "orientation"})
        return json.loads(r.text).get("answer")
    return _vote(frames, ask, stills=2)


def ask_qwen(pr, frames: list[Path]) -> int | None:
    import base64
    from .vision_qwen import _ask, check
    if check(pr.cfg) != "ok":
        return None

    def ask(images):
        return _ask(pr.cfg["qwen"], QUESTION, [base64.b64encode(b).decode() for b in images],
                    SCHEMA).get("answer")
    return _vote(frames, ask)


def decide(pr, frames: list[Path], rotation: int, clip_id: str, order=None) -> dict:
    """Which way to turn a clip from an app whose rotation tag can't be trusted.
    Gemini first (it proved reliable; Qwen 7B contradicted itself); local-only projects
    use Qwen. When unsure, nothing is turned and the clip is flagged for a person to check.
    Returns degrees anticlockwise from the stored picture and who decided."""
    if pr.engine == "lite":
        order = ("gemini",)
    if order is None:
        order = ("qwen",) if pr.cfg["project"].get("local_only") else ("gemini", "qwen")
    fns = {"qwen": lambda: ask_qwen(pr, frames), "gemini": lambda: ask_gemini(pr, frames, clip_id)}
    tried = []
    for name in order:
        try:
            t = fns[name]()
        except Exception as e:      # no key, no Ollama, network...: try the next one
            print(f"    ({name} orientation check unavailable: {type(e).__name__})")
            continue
        tried.append(name)
        if t is not None:
            return {"turn": t, "by": name, "v": VERSION}
    return {"turn": 0, "by": "unsure", "asked": tried, "v": VERSION}
