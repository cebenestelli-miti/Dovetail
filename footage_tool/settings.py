"""The settings page: which settings it shows, and saving them into config.toml
(only the changed values are rewritten; comments and layout stay as they are)."""
from __future__ import annotations

import re
import json

from .library import NAME_PARTS, DEFAULT_NAME_PARTS, clean_parts

from .project import ROOT, load_config

# section, key, label, kind, default, help, [choices as (value, label)]
FIELDS = [
    ("AI on this computer", [
        ("engine", "mode", "Mode", "choice", "full", "Lite uses Gemini only. Full also uses AI models on this computer (needs an NVIDIA card).",
         [("lite", "Lite (Gemini only)"), ("full", "Full (uses NVIDIA GPU)")]),
        ("gemini", "api_key", "Gemini key", "secret", "", "Paste your own key from aistudio.google.com (Get API key). It's saved on this computer only and never shown again."),
    ]),
    ("Library", [
        ("library", "rename_clips", "Rename clips to what Gemini sees", "bool", False,
         "Automatically rename newly processed clips in Lite or Full. Original names are kept "
         "in the project; clips already renamed are left alone."),
        ("library", "name_parts", "File name", "list", DEFAULT_NAME_PARTS,
         "Pick the parts in the order you want. Changes apply only to newly processed clips.",
         NAME_PARTS),
    ]),
    ("Speed", [
        ("index", "workers", "Clips processed at once", "number", 3,
         "How many clips are set up side by side (proxies, stills, sound). More is faster "
         "until your drive or graphics card is maxed out; 2 to 4 suits most laptops."),
        ("gemini", "parallel", "Clips sent to Gemini at once", "number", 4,
         "Same cost either way, just quicker. Lower it if Google says you're sending too fast."),
    ]),
    ("Building the cut", [
        ("cut", "montage_cut", "Montage cut length (seconds)", "number", 1.5,
         "How long each quick cut in a MONTAGE stays on screen."),
        ("cut", "tool_cut", "Tool cut length (seconds)", "number", 1.0,
         "How long each TOOLCUTS cut stays on screen, from the moment the tool bites."),
        ("cut", "timelapse_speed", "Stand-in time-lapse speed (times faster)", "number", 8.0,
         "When there's no recorded time-lapse, TIMELAPSE lines speed the footage up this much."),
    ]),
    ("Gemini pre-checks (free, run on your laptop before anything is sent)", [
        ("precheck", "junk", "Skip junk clips", "bool", True,
         "Lens cap, pocket, still-and-silent and under-2-second clips aren't sent."),
        ("precheck", "idle_trim", "Cut idle stretches", "bool", True,
         "Parts with nothing moving and no sound are cut from the upload. Times still match "
         "the full clip."),
        ("precheck", "idle_min_seconds", "Shortest stretch to cut (seconds)", "number", 10,
         "Lower cuts more, but risks cutting slow moments you might want."),
        ("precheck", "talking_head", "Describe talking-to-camera clips from the transcript",
         "bool", True, "Clips where you're mostly talking to camera aren't sent; "
         "the transcript describes them."),
    ]),
    ("Gemini", [
        ("gemini", "batch", "Batch mode (half price)", "bool", True,
         "One job sent to Google; answers come back within hours (up to 24) instead of "
         "minutes. Turn off when you want results straight away."),
        ("gemini", "fps", "Frames Gemini looks at", "choice", 0.5,
         "Fewer frames cost less. Sound is always included.",
         [(0.25, "1 every 4 s (cheapest)"), (0.5, "1 every 2 s (recommended)"),
          (1.0, "1 per second"), (2.0, "2 per second (fast action)")]),
        ("gemini", "media_resolution", "Picture detail", "choice", "low",
         "Low is plenty for knowing what's happening. Medium costs about 4 times more.",
         [("low", "Low (recommended)"), ("medium", "Medium")]),
        ("gemini", "budget_usd", "Spending limit for this project (US$, as Google charges)",
         "number", 5.0, "The tool stops before going over this. Also set a cap in Google AI "
         "Studio. Costs everywhere else are shown in the currency below."),
    ]),
    ("Costs shown in", [
        ("display", "currency", "Currency", "choice", "AUD",
         "Gemini is priced in US dollars; the tool converts at the day's rate (fetched once a "
         "day, European Central Bank rates).",
         [("AUD", "Australian dollars"), ("USD", "US dollars"), ("NZD", "NZ dollars"),
          ("GBP", "British pounds"), ("EUR", "Euros"), ("CAD", "Canadian dollars")]),
    ]),
    ("This project", [
        ("project", "local_only", "Local only (never send to Gemini)", "bool", False,
         "For client footage. Uses Qwen on your laptop instead: free, slower, less accurate."),
    ]),
    ("Speech", [
        ("whisper", "model", "Whisper model (Full only)", "choice", "large-v3-turbo",
         "Turbo is accurate and fast on your GPU. Small is quicker on a laptop without one.",
         [("large-v3-turbo", "Large v3 turbo (recommended)"), ("medium", "Medium"),
          ("small", "Small (fastest)")]),
    ]),
]


def current() -> list[dict]:
    from .engine import mode, api_key
    cfg = load_config()
    out = []
    for group, fields in FIELDS:
        items = []
        for f in fields:
            sec, key, label, kind, default, help_ = f[:6]
            items.append({"id": f"{sec}.{key}", "label": label, "kind": kind, "help": help_,
                          "value": ("key set" if api_key() else "not set") if kind == "secret" else mode(cfg) if sec == "engine" else cfg.get(sec, {}).get(key, default), "default": default,
                          "choices": [{"value": v, "label": lab} for v, lab in (f[6] if len(f) > 6 else [])]})
        out.append({"group": group, "fields": items})
    return out


def _fmt(v) -> str:
    if isinstance(v, list):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(float(v)) if isinstance(v, float) else str(v)
    return '"' + str(v).replace('"', "") + '"'


def _clean(field, raw):
    kind = field[3]
    if kind == "list":
        return clean_parts(raw)
    if kind == "bool":
        return raw in (True, "true", "on", 1, "1")
    if kind == "number":
        v = float(raw)
        if v < 0:
            raise ValueError("must not be negative")
        return v
    allowed = [c[0] for c in field[6]]
    for c in allowed:
        if str(c) == str(raw):
            return c
        if isinstance(c, (int, float)) and not isinstance(c, bool):
            try:
                if float(raw) == float(c):
                    return c
            except (TypeError, ValueError):
                pass
    raise ValueError(f"not one of {allowed}")


def save(values: dict) -> list[str]:
    """Write changed values into config.toml. Returns the ids that changed."""
    from .engine import mode
    cfg = load_config()
    selected = values.get("engine.mode", mode(cfg))
    local = values.get("project.local_only", cfg["project"].get("local_only", False))
    if selected == "lite" and local in (True, "true", "on", 1, "1"):
        raise ValueError("Local-only projects require Full mode.")
    if selected == "full" and values.get("engine.mode") == "full":
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            raise ValueError("Full needs the local AI models. Download them below, then reopen Dovetail.")
    by_id = {f"{f[0]}.{f[1]}": f for _, fs in FIELDS for f in fs}
    for fid, raw in values.items():
        if fid not in by_id:
            continue
        f = by_id[fid]
        if f[3] == "secret":
            if not isinstance(raw, str) or not raw.strip() or any(c.isspace() for c in raw.strip()):
                raise ValueError("Enter a valid Gemini key.")
        else:
            _clean(f, raw)
    load_config()
    path = ROOT / "config.toml"
    lines = path.read_text(encoding="utf-8").splitlines()
    changed = []
    for fid, raw in values.items():
        if fid not in by_id:
            continue
        f = by_id[fid]
        if f[3] == "secret":
            from .engine import save_key
            save_key(raw)
            changed.append(fid)
            continue
        sec, key = f[0], f[1]
        val = _fmt(_clean(f, raw))
        # find the section
        start = next((i for i, l in enumerate(lines) if l.split("#")[0].strip() == f"[{sec}]"), None)
        if start is None:
            lines += ["", f"[{sec}]", f"{key} = {val}"]
            changed.append(fid)
            continue
        end = next((i for i in range(start + 1, len(lines)) if lines[i].split("#")[0].strip().startswith("[")),
                   len(lines))
        pat = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)([^#]*?)(\s*(#.*)?)$")
        for i in range(start + 1, end):
            m = pat.match(lines[i])
            if m:
                if m.group(2).strip() != val:
                    gap = len(m.group(2)) + len(m.group(3)) - len(m.group(3).lstrip()) - len(val)
                    lines[i] = m.group(1) + val + (" " * max(1, gap) + m.group(4)
                                                   if m.group(4) else "")
                    changed.append(fid)
                break
        else:
            last = max((i for i in range(start + 1, end) if lines[i].strip()), default=start)
            lines.insert(last + 1, f"{key} = {val}")
            changed.append(fid)
    if changed:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed


def set_value(sec: str, key: str, value) -> None:
    """Write one value into config.toml (used to switch projects), keeping the layout."""
    load_config()
    path = ROOT / "config.toml"
    lines = path.read_text(encoding="utf-8").splitlines()
    val = _fmt(value)
    start = next((i for i, l in enumerate(lines) if l.split("#")[0].strip() == f"[{sec}]"), None)
    if start is None:
        lines += ["", f"[{sec}]", f"{key} = {val}"]
    else:
        end = next((i for i in range(start + 1, len(lines))
                    if lines[i].split("#")[0].strip().startswith("[")), len(lines))
        pat = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)([^#]*?)(\s*(#.*)?)$")
        for i in range(start + 1, end):
            m = pat.match(lines[i])
            if m:
                lines[i] = m.group(1) + val + ("  " + m.group(4) if m.group(4) else "")
                break
        else:
            lines.insert(start + 1, f"{key} = {val}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
