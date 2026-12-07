"""Step 3: a script in, a rough cut out.

The script follows SCRIPT_FORMAT.md (any AI can write or convert one with the instruction
there). Only the tags mean anything to the tool; the shot text is free and is matched to
the footage by meaning, so nothing here depends on a project or on how a script is worded.

  CHAPTER: <title>
  [mm:ss] (suggested) TAGS 30s: <what we see>      all parts before the text optional
  + <another shot>                                  same step as the line above (shares its VO)
  VO: <voiceover for the shot above>
  NOTE: <ignored>
  FILLER: <voiceover with no shot of its own; laid over a montage of the chapter's work>
  TAGS: SOUND TALK MONTAGE TIMELAPSE GRAPHIC PHOTO OTHER, and a length like 30s

Every line becomes footage or a labelled placeholder, in script order: an MP4, an .otio
(V1 picture; A1 sound kept at full volume; A2 sound under voiceover, turned down in the
MP4), a cut list, and a pickup list of what still needs filming."""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import numpy as np

from . import montage as M
from .project import Project, read_json, write_json

WPS = 2.6              # voiceover words per second (about 155 a minute)
MATCH_OK = 0.35        # text match needed to use footage (below: placeholder)
MATCH_SUGGESTED = 0.42 # stricter for (suggested) shots: a poor fit is worse than a pickup
UNDER_VO_DB = -18      # footage sound under voiceover, in the MP4
DEFAULTS = {"shot": 4.0, "talk": 8.0, "montage": 8.0, "toolcuts": 8.0, "timelapse": 6.0}
TAG_WORDS = {"SOUND", "TALK", "MONTAGE", "TIMELAPSE", "TOOLCUTS", "FAST", "GRAPHIC", "PHOTO",
             "OTHER"}
GROUP_STYLES = ("montage", "timelapse", "toolcuts")   # lines built from many cuts
PLACEHOLDER_TAGS = {"GRAPHIC": "graphic", "PHOTO": "photo", "OTHER": "external"}

RX_AT = re.compile(r"^\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]\s*")
RX_SUGGESTED = re.compile(r"^\(\s*suggested\s*\)\s*", re.I)
RX_LEN = re.compile(r"^(\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?$", re.I)


def _clock(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 60:02d}:{s % 60:02d}"


# ---- reading the script ------------------------------------------------------
def _tags(line: str) -> tuple[set[str], float | None, str]:
    """Split 'MONTAGE SOUND 30s: text' into ({'MONTAGE','SOUND'}, 30.0, 'text'). Only when
    every word before the colon is a tag or a length, so 'Note: ...' in a shot stays text."""
    head, sep, rest = line.partition(":")
    if not sep:
        return set(), None, line
    words = head.replace(",", " ").split()
    tags, length = set(), None
    for w in words:
        if w.upper() in TAG_WORDS:
            tags.add(w.upper())
        elif RX_LEN.match(w):
            length = float(RX_LEN.match(w).group(1))
        else:
            return set(), None, line
    return (tags, length, rest.strip()) if words else (set(), None, line)


RX_USE = re.compile(r"^(?P<file>.+?)\s*(?:@\s*(?P<a>\d{1,2}:\d{2}(?::\d{2})?(?:\.\d)?)"
                    r"(?:\s*(?:-|–|—|to)\s*(?P<b>\d{1,2}:\d{2}(?::\d{2})?(?:\.\d)?))?)?\s*$", re.I)


def _secs(t: str | None) -> float | None:
    if not t:
        return None
    parts = [float(x) for x in t.split(":")]
    return parts[0] * 3600 + parts[1] * 60 + parts[2] if len(parts) == 3 else parts[0] * 60 + parts[1]


def parse_use(text: str) -> dict | None:
    """USE: <clip file name> @ m:ss-m:ss   (the end, or the whole time, can be left out)"""
    m = RX_USE.match(text.strip().strip("`\"'"))
    if not m or not m.group("file").strip():
        return None
    return {"file": m.group("file").strip().strip("`\"'"), "start": _secs(m.group("a")),
            "end": _secs(m.group("b"))}


def find_clip(name: str, allc: list[dict]) -> dict | None:
    """A clip by the name a script gives it: its file name now, its original name, with or
    without the extension; a unique close match if nothing is exact."""
    n = name.lower().strip()
    def names(c):
        out = []
        for f in (c.get("file") or "", c.get("original_file") or ""):
            if f:
                out += [f.lower(), Path(f).stem.lower()]
        return out
    exact = [c for c in allc if n in names(c)]
    if exact:
        return exact[0]
    near = [c for c in allc if any(x.startswith(n) or n.startswith(x) for x in names(c) if x)]
    return near[0] if len(near) == 1 else None


def parse(text: str) -> list[dict]:
    items, chapter, problems, chapter_at = [], "", [], None
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        plus = line.startswith("+")         # another shot in the step above
        if plus:
            line = line[1:].strip()
        at = None
        m = RX_AT.match(line)
        if m:
            at = int(m.group(1)) * 60 + int(m.group(2)) if not m.group(3) else \
                int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            line = line[m.end():]
        key, sep, rest = line.partition(":")
        k = key.strip().upper()
        if not (sep and k == "FILLER") and items:
            items[-1].pop("open", None)       # any other line ends a FILLER block
        if sep and (k == "CHAPTER" or re.fullmatch(r"CHAPTER\s+\w+", k)):
            chapter = rest.strip()
            chapter_at = at                   # a chapter's time belongs to its first shot
            continue
        if sep and k == "NOTE":
            continue
        if sep and k == "USE":
            # the exact clip (and time) for the shot line above, picked by whoever wrote it
            if items and items[-1]["kind"] == "footage" and items[-1]["tags"] != ["FILLER"]:
                ref = parse_use(rest)
                if ref:
                    items[-1].setdefault("use", []).append(ref)
                else:
                    problems.append(f"line {no}: couldn't read the USE line ({rest.strip()[:40]})")
            continue
        if sep and k == "FILLER":
            # voiceover with no shot of its own: laid over a montage of this chapter's work;
            # FILLER lines in a row are one block
            if items and items[-1]["tags"] == ["FILLER"] and items[-1].get("open"):
                items[-1]["vo"] = (items[-1]["vo"] + " " + rest.strip()).strip()
                continue
            what = f"{chapter} work in progress" if chapter else "work in progress"
            items.append({"n": len(items) + 1, "chapter": chapter, "raw": raw.strip(),
                          "vo": rest.strip(), "at": at, "dur": None, "suggested": False,
                          "kind": "footage", "style": "montage", "tags": ["FILLER"],
                          "text": f"(filler) {what}", "query": what, "sound_tag": False,
                          "step": len(items) + 1,
                          "open": True})
            continue
        if sep and k in ("VO", "V/O"):
            if items:                     # a step's voiceover belongs to its first shot
                head = items[items[-1]["step"] - 1]
                head["vo"] = (head["vo"] + " " + rest.strip()).strip()
            else:
                problems.append(f"line {no}: voiceover before any shot (ignored)")
            continue
        step_of = (items[-1]["step"] if plus and items and items[-1]["tags"] != ["FILLER"]
                   and items[-1]["chapter"] == chapter
                   else None)
        if plus and step_of is None:
            problems.append(f"line {no}: '+' shot with no step above it (made its own step)")
        if step_of:
            at = None                     # a step's time belongs to its first shot
        if at is None and chapter_at is not None and not step_of:
            at = chapter_at
            chapter_at = None
        elif not step_of:
            chapter_at = None
        suggested = bool(RX_SUGGESTED.match(line))
        line = RX_SUGGESTED.sub("", line)
        tags, length, body = _tags(line)
        kind = next((PLACEHOLDER_TAGS[t] for t in ("GRAPHIC", "PHOTO", "OTHER") if t in tags),
                    "footage")
        style = ("toolcuts" if "TOOLCUTS" in tags else "montage" if "MONTAGE" in tags
                 else "timelapse" if "TIMELAPSE" in tags else "talk" if "TALK" in tags
                 else "shot")
        items.append({"n": len(items) + 1, "chapter": chapter, "raw": raw.strip(), "vo": "",
                      "at": at, "dur": length, "suggested": suggested, "kind": kind,
                      "style": style, "tags": sorted(tags), "text": body, "query": body,
                      "fast": "FAST" in tags, "step": step_of or len(items) + 1,
                      "sound_tag": bool(tags & {"SOUND", "TALK", "TOOLCUTS"})})
    for it in items:                    # sound stays up unless a voiceover is over it
        it["step_vo"] = items[it["step"] - 1]["vo"]
        it["keep_sound"] = it["sound_tag"] or not it["step_vo"]
    if problems:
        print("Script notes:\n  " + "\n  ".join(problems))
    return items


def plan_lengths(items: list[dict]) -> None:
    """Each line's length: its stated length, else long enough for its voiceover, else a
    default; then lines between two script times are stretched or squeezed to fit (within
    reason, never cutting a voiceover short)."""
    steps: dict[int, list[dict]] = {}
    for it in items:
        steps.setdefault(it.get("step", it["n"]), []).append(it)
    for shots in steps.values():          # a step's voiceover is shared by its shots
        vo_text = shots[0]["vo"]
        vo = len(vo_text.split()) / WPS + 0.6 if vo_text else 0.0
        free = [it for it in shots if not it["dur"]]
        left = max(0.0, vo - sum(it["dur"] for it in shots if it["dur"]))
        share = left / len(free) if free else 0.0
        for it in shots:
            it["vo_len"] = round(share if not it["dur"] else 0.0, 1)
            it["len"] = it["dur"] or (max(1.5, share) if vo_text else DEFAULTS[it["style"]])
    anchors = [k for k, it in enumerate(items) if it["at"] is not None]
    for a, b in zip(anchors, anchors[1:]):
        group = items[a:b]
        span = items[b]["at"] - items[a]["at"]
        free = [it for it in group if not it["dur"]]
        fixed = sum(it["len"] for it in group if it["dur"])
        want = sum(it["len"] for it in free)
        if span <= 0 or not free or want <= 0:
            continue
        f = min(6.0, max(0.5, (span - fixed) / want))   # fit the script's times, within reason
        for it in free:
            it["len"] = max(it["vo_len"], it["len"] * f)
    for it in items:
        it["len"] = round(max(1.5, it["len"]), 1)


# ---- finding footage ------------------------------------------------------------
def _units(pr: Project, clips: list[dict]) -> list[dict]:
    """Searchable pieces of footage: Gemini's segments, with what was said in them."""
    out = []
    for info in clips:
        tr = (read_json(pr.clip_dir(info["id"]) / "transcript.json") or {}).get("segments", [])
        for s in M._segments(pr, info, label=True):
            said = [x for x in tr if x.get("text", "").strip()
                    and s["start"] - 0.5 <= x["start"] < s["end"]]
            out.append({**s, "info": info, "said": said,
                        "speech": " ".join(x["text"].strip() for x in said)})
    return out


def _overlaps(used: list, info: dict, a: float, b: float) -> bool:
    return any(u[0] == info["id"] and a < u[2] and b > u[1] for u in used)


def _best_window(pr, unit, length, used, talk, after=None) -> tuple[float, float] | None:
    info, a, b = unit["info"], unit["start"], unit["end"]
    t0 = M.real_start(info)
    if after is not None and t0 is not None and not talk and b - max(a, after - t0) >= length:
        a = max(a, after - t0)             # keep moving forward inside the segment too
    length = min(length, info["duration"])
    if talk and unit["said"]:                      # start where the talking starts
        st = max(0.0, unit["said"][0]["start"] - 0.3)
        st = min(st, max(0.0, info["duration"] - length))
        return None if _overlaps(used, info, st, st + length) else (st, length)
    if b - a < length:                              # short segment: run on past its end
        st = max(0.0, min(a, info["duration"] - length))
        return None if _overlaps(used, info, st, st + length) else (st, length)
    sc = M.moment_scores(M.signals(pr, info))
    w = max(1, int(round(length / M.STEP)))
    best = None
    for k in range(int(np.ceil(a / M.STEP)), int(b / M.STEP) - w + 1):
        st = k * M.STEP
        if k + w > len(sc) or _overlaps(used, info, st, st + length):
            continue
        v = float(sc[k:k + w].mean())
        if best is None or v > best[0]:
            best = (v, st)
    return (best[1], length) if best else None


TOP_K = 10             # nearest descriptions per line that the checker looks at
SIM_FLOOR = 0.15       # below this a description isn't even worth checking


def _unit_text(u: dict, talk: bool) -> str:
    said = f' Said: "{u["speech"][:1500]}"' if talk and u["speech"] else ""
    return f"{u['text']}{said}"


GROUP_K = 12           # montages and time-lapses draw on more footage


WIDEN_PER_WRONG = 8    # each "Wrong" lets a line look this much further down its list


def shortlist(units, it, wrong: int = 0, pr=None) -> list[tuple[int, float]]:
    """The nearest descriptions to a line by meaning: [(unit index, similarity)]. Lines
    with footage marked wrong look further, so rejecting keeps finding new candidates."""
    talk = it["style"] == "talk"
    sim = M._similarity(it["query"], [_unit_text(u, talk) for u in units], pr)
    k = (GROUP_K if it["style"] in GROUP_STYLES else TOP_K) + WIDEN_PER_WRONG * wrong
    return [(int(i), float(sim[i])) for i in np.argsort(-sim)[:k] if sim[i] >= SIM_FLOOR]


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object",
        "properties": {"line": {"type": "integer"},
                       "verdicts": {"type": "array", "items": {
                           "type": "object",
                           "properties": {"c": {"type": "integer"},
                                          "v": {"type": "string",
                                                "enum": ["yes", "partly", "no"]}},
                           "required": ["c", "v"]}}},
        "required": ["line", "verdicts"]}}},
    "required": ["lines"],
}

JUDGE_PROMPT = """You are helping an editor find footage for a video script.
For each script shot below there are numbered candidates: descriptions of moments in the
raw footage, written earlier by a video model. For EVERY candidate, say whether that
footage would show what the shot asks to see:
  yes    = the same action on the same thing (the shot could use it as is)
  partly = the same thing or place, but a different step of the work, or only part of it
  no     = a different action, object or place
Judge only what must be SEEN. Ignore notes about sound, music, timing or length.
For TALK shots, yes only if what is said (see "Said:") is about the SPECIFIC subject the
shot names. Someone explaining a different idea, plan or problem is no.
For MONTAGE and TIMELAPSE shots, yes = the footage shows that SPECIFIC activity on that
SPECIFIC thing (any step of it). The same kind of action on something else (cutting a
different pipe, screwing instead of cutting) is no; related work nearby is partly.
Be strict: sharing a material or tool (pipe, screws, rebar) is not enough for yes.
"""
JUDGE_VERSION = 2      # bump when the wording above changes, so saved answers are redone


def judge(pr: Project, items: list[dict], units: list[dict],
          lists: dict[int, list[tuple[int, float]]], progress=None) -> dict[int, dict[int, str]] | None:
    """Gemini's yes/partly/no for each line's shortlist, from the saved descriptions only
    (no footage is sent). {line n: {unit index: verdict}}; None if Gemini can't be used.
    Answers are kept in judge_cache.json, so re-running a script costs nothing."""
    import hashlib
    import json
    from .engine import api_key
    if pr.cfg["project"].get("local_only") or pr.cfg.get("script", {}).get("judge") == "off" \
            or not api_key():
        return None
    cache_f = pr.dir / "judge_cache.json"
    cache = read_json(cache_f) or {}
    by_n = {it["n"]: it for it in items}

    def key(it, k):
        talk = it["style"] == "talk"
        return hashlib.sha1(f"v{JUDGE_VERSION}|{it['style']}|{it['query']}|{_unit_text(units[k], talk)}"
                            .encode()).hexdigest()[:16]
    out = {n: {} for n in lists}
    todo = []
    for n, lst in lists.items():
        miss = [k for k, _ in lst if key(by_n[n], k) not in cache]
        for k, _ in lst:
            if key(by_n[n], k) in cache:
                out[n][k] = cache[key(by_n[n], k)]
        if miss:
            todo.append((n, miss))
    if not todo:
        return out
    from google import genai
    from google.genai import types
    from .vision_gemini import Ledger
    g = pr.cfg["gemini"]
    client, led, usd = genai.Client(api_key=api_key()), Ledger(pr), 0.0
    for b in range(0, len(todo), 15):                       # 15 lines per request
        chunk = todo[b:b + 15]
        if progress:
            progress("Checking matches with Gemini", b // 15, -(-len(todo) // 15))
        text = [JUDGE_PROMPT]
        for n, ks in chunk:
            it = by_n[n]
            tag = {"talk": " (TALK)", "montage": " (MONTAGE)", "toolcuts": " (MONTAGE)",
                   "timelapse": " (TIMELAPSE)"}
            text.append(f"\nSHOT {n}{tag.get(it['style'], '')}: {it['query']}")
            for c, k in enumerate(ks, 1):
                text.append(f"  {c}. {_unit_text(units[k], it['style'] == 'talk')}")
        kw = dict(response_mime_type="application/json", response_json_schema=JUDGE_SCHEMA,
                  temperature=0, thinking_config=types.ThinkingConfig(thinking_level="low"))
        try:
            r = client.models.generate_content(model=g["model"], contents="\n".join(text),
                                               config=types.GenerateContentConfig(**kw))
        except Exception as e:                                   # noqa: BLE001
            print(f"  (Gemini check failed: {type(e).__name__}; using similarity only for these lines)")
            return None
        um = r.usage_metadata
        cost = ((um.prompt_token_count or 0) * g["price_input_per_m"]
                + ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0))
                * g["price_output_per_m"]) / 1e6
        usd += cost
        led.add("script", cost, {"input": um.prompt_token_count or 0,
                                 "output": (um.candidates_token_count or 0)
                                 + (um.thoughts_token_count or 0), "purpose": "script check"})
        ans = {a["line"]: a["verdicts"] for a in json.loads(r.text).get("lines", [])}
        for n, ks in chunk:
            for v in ans.get(n, []):
                if 1 <= v.get("c", 0) <= len(ks):
                    k = ks[v["c"] - 1]
                    out[n][k] = v["v"]
                    cache[key(by_n[n], k)] = v["v"]
    write_json(cache_f, cache)
    from .money import fmt
    print(f"Checked {sum(len(ks) for _, ks in todo)} matches with Gemini ({fmt(usd)}).")
    return out


RANK = {"yes": 2, "partly": 1}


def find_shot(pr, units, it, used, lst, verdicts,
              after=None) -> tuple[dict | None, float, str, str]:
    """Best footage for one line: (piece or None, similarity, what it matched, verdict).
    With Gemini's verdicts: only yes (or partly, unless the shot is only suggested), best
    verdict first. Without them: similarity above a pass mark."""
    talk = it["style"] == "talk"
    if verdicts is not None:
        # yes first; failing that a "partly" goes in as a Maybe (Wrong rules it out)
        ok = {"yes", "partly"} if not it["suggested"] else {"yes"}
        order = sorted([(k, s) for k, s in lst if verdicts.get(k) in ok],
                       key=lambda ks: (-RANK[verdicts[ks[0]]], -ks[1]))
        if after is not None:          # footage recorded after the previous line first
            def later(k):
                t0 = M.real_start(units[k]["info"])
                return t0 is not None and t0 + units[k]["end"] > after
            order = [ks for ks in order if later(ks[0])] + [ks for ks in order if not later(ks[0])]
    else:
        bar = MATCH_SUGGESTED if it["suggested"] else MATCH_OK
        order = [(k, s) for k, s in lst if s >= bar]
    for k, s in order:
        u = units[k]
        win = _best_window(pr, u, it["len"], used, talk, after)
        if win:
            st, ln = win
            used.append((u["info"]["id"], st, st + ln))
            return ({"info": u["info"], "start": st, "dur": ln, "speed": 1.0, "kind": "shot",
                     "real": (M.real_start(u["info"]) or 0) + st}, s, u["text"],
                    verdicts.get(k, "") if verdicts is not None else "")
    alt = next((units[k] for k, _ in sorted(lst, key=lambda ks: -ks[1])
                if verdicts is not None and verdicts.get(k) == "partly"), None)
    if alt:
        st = alt["said"][0]["start"] if talk and alt["said"] else alt["start"]
        it["_maybe"] = {"clip": alt["info"]["id"], "file": alt["info"]["file"],
                        "start": round(st, 1), "text": alt["text"],
                        "span": [alt["info"]["id"], alt["start"], alt["end"]]}
        return None, 0.0, alt["text"], f"maybe: {alt['info']['file']} @ {st:.0f}s"
    return None, max((s for _, s in lst), default=0.0), "", ""


def alternatives(units, lst, verdicts, spans, talk, n=5) -> list[dict]:
    """Other footage that could do for a line, best first, for the card's image stack:
    Gemini's yes, then partly (or by similarity without a check), not what's already used."""
    def taken(u):
        return any(sp[0] == u["info"]["id"] and u["start"] < sp[2] and u["end"] > sp[1]
                   for sp in spans)
    if verdicts is not None:
        cand = [(k, s) for k, s in lst if verdicts.get(k) in ("yes", "partly")]
        cand.sort(key=lambda ks: (-RANK[verdicts[ks[0]]], -ks[1]))
    else:
        cand = sorted(lst, key=lambda ks: -ks[1])
    out = []
    for k, _ in cand:
        u = units[k]
        if taken(u):
            continue
        st = u["said"][0]["start"] if talk and u.get("said") else u["start"]
        out.append({"clip": u["info"]["id"], "file": u["info"]["file"], "start": round(st, 1),
                    "end": round(u["end"], 1), "text": u["text"],
                    "verdict": verdicts.get(k, "") if verdicts is not None else ""})
        if len(out) >= n:
            break
    return out


def build_group(pr, it, clips, allc, units=None, lst=None, verdicts=None,
                used=None, after=None) -> tuple[list[dict], list[str]]:
    """A montage or time-lapse line, built the way `ft montage` builds them. With Gemini's
    verdicts, only footage it said shows that activity is used."""
    q, total = it["query"], it["len"]
    segs, notes = None, []
    if verdicts is not None and units is not None:
        ok = [(k, s) for k, s in (lst or []) if verdicts.get(k) == "yes"]
        if not ok and not it["suggested"]:   # nothing certain: related footage, as a Maybe
            ok = [(k, s) for k, s in (lst or []) if verdicts.get(k) == "partly"]
            if ok:
                it["_partly"] = True
        if not ok:
            return [], ["Gemini found no footage of this activity"]
        segs = [{"info": units[k]["info"], "start": units[k]["start"], "end": units[k]["end"],
                 "match": s} for k, s in ok]
        notes.append(f"{len(ok)} stretch(es) of footage passed the Gemini check")
    if it["style"] == "toolcuts":
        pieces, more = M.tool_cuts(pr, q, clips, total, segs, used, after)
        return pieces, notes + more
    if it["style"] == "timelapse":
        try:
            tl = M.pick_timelapse(pr, q, clips, allc, segs)
            # Just the time-lapse: a TIMELAPSE line asks for nothing else. (A MONTAGE is the
            # tag for mixed speeds and close-ups.)
            pieces, more = M.timelapse_with_inserts(pr, q, clips, tl, total, 0, 1.5, segs, used)
            return pieces, notes + more
        except SystemExit as e:
            # No recorded time-lapse: speed the normal footage right up instead.
            # (Slower if there isn't enough footage to speed up that much.)
            tl_fast = M.cut_setting(pr, "timelapse_speed", M.TIMELAPSE_SPEED)
            for sp in (tl_fast, tl_fast / 2, M.SPEED_UP):
                pieces, more = M.work_montage(pr, q, clips, total, 2.0, "speed", segs, used,
                                              after, speed=sp)
                if len(pieces) >= max(1, int(round(total / 2.0)) // 2):
                    break
            return pieces, notes + ["no recorded time-lapse of this work, so the footage is "
                                    f"sped up {sp:.0f}x"] + more
    # Montages play at normal speed; FAST speeds every cut up.
    style = "speed" if it.get("fast") else "trim"
    cut = 4.0 if it.get("cover") else M.cut_setting(pr, "montage_cut", 1.5)  # cover: longer shots
    pieces, more = M.work_montage(pr, q, clips, total, cut, style, segs, used, after)
    return pieces, notes + more


# ---- placeholder cards ------------------------------------------------------------
LABEL = {"graphic": "GRAPHIC / CAD", "photo": "PHOTO", "external": "OTHER FOOTAGE",
         "footage": "TO FILM", "suggested": "SUGGESTED SHOT"}


def card(out_dir: Path, it: dict, label: str) -> dict:
    """A placeholder: a dark title card saying what goes here, as a silent clip."""
    from PIL import Image, ImageDraw, ImageFont
    from . import media
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{it['n']:03d}-{M.slug(it['text'])[:40]}.mp4"
    if not path.exists():
        img = Image.new("RGB", (M.OUT_W, M.OUT_H), (24, 26, 30))
        d = ImageDraw.Draw(img)

        def font(size):
            for f in ("arial.ttf", "DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
                try:
                    return ImageFont.truetype(f, size)
                except OSError:
                    pass
            return ImageFont.load_default()
        d.text((120, 140), label, fill=(240, 180, 60), font=font(54))
        y = 260
        for ln in textwrap.wrap(it["text"], 48)[:6]:
            d.text((120, y), ln, fill=(235, 235, 235), font=font(64))
            y += 84
        if it["vo"]:
            for ln in textwrap.wrap("VO: " + it["vo"], 70)[:4]:
                d.text((120, y + 40), ln, fill=(150, 160, 170), font=font(40))
                y += 54
        png = path.with_suffix(".png")
        img.save(png)
        media._try([[media._exe("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin",
                     "-loop", "1", "-i", str(png), "-f", "lavfi", "-i",
                     "anullsrc=r=48000:cl=stereo", "-t", f"{it['len']:.2f}", "-r", str(M.OUT_FPS),
                     "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                     "-c:a", "aac", "-shortest", "-y", str(path)]], "placeholder card")
        png.unlink(missing_ok=True)
    info = {"id": f"placeholder-{it['n']}", "file": path.name, "source": str(path),
            "duration": it["len"], "fps": M.OUT_FPS, "has_audio": False}
    return {"info": info, "start": 0.0, "dur": it["len"], "speed": 1.0, "kind": "placeholder"}


# ---- the whole thing ------------------------------------------------------------
def line_key(it: dict) -> str:
    """What identifies a script line for choices made in the UI (its own text)."""
    return " ".join(it["raw"].split())


COVER_FROM = 12.0      # a single shot line with this much voiceover becomes several clips


def _used_in_script(it, allc, wrong, notes) -> list[dict]:
    """The clips a USE line names, in order, as pieces. Each runs from its start to its end;
    without an end, the line's time is shared between them."""
    refs = it.get("use") or []
    share = it["len"] / max(1, len(refs))
    out = []
    for r in refs:
        info = find_clip(r["file"], allc)
        if not info:
            notes.append(f"couldn't find the clip {r['file']!r} named in the script")
            continue
        st = max(0.0, min(r["start"] or 0.0, info["duration"] - 0.3))
        en = r["end"] if r["end"] and r["end"] > st else st + share
        en = min(en, info["duration"])
        if any(w[0] == info["id"] and st < w[2] and en > w[1] for w in wrong):
            notes.append(f"{info['file']} @ {st:.0f}s marked wrong")
            continue
        out.append({"info": info, "start": st, "dur": en - st, "speed": 1.0, "kind": "shot",
                    "real": (M.real_start(info) or 0) + st})
    return out


def overrides(pr: Project) -> dict:
    """Choices made in the UI per script line: {line key: {clip, start}} for footage put in
    by hand, and/or {"wrong": [[clip, start, end], ...]} for footage marked wrong."""
    return read_json(pr.dir / "script_choices.json") or {}


def _chosen(pr, it, choice, info_by_id) -> dict | None:
    info = info_by_id.get(choice.get("clip"))
    if not info:
        return None
    st = max(0.0, min(float(choice.get("start", 0)), info["duration"] - 0.5))
    want = float(choice["end"]) - st if choice.get("end") else it["len"]   # an out point, if marked
    ln = max(0.3, min(want, info["duration"] - st))
    return {"info": info, "start": st, "dur": ln, "speed": 1.0, "kind": "shot",
            "real": (M.real_start(info) or 0) + st}


def plan(pr: Project, text: str, clips_glob: str | None = None, quiet: bool = False,
         progress=None, only_line=None, reserved_rows=(), frozen_rows=()) -> dict:
    """Work out the whole cut from a script: what each line uses, placeholders, pickups.
    Nothing is written; export() makes the files."""
    import fnmatch
    say = (lambda *a, **k: None) if quiet else print
    items = parse(text)
    if not items:
        raise SystemExit("No shots found in the script.")
    plan_lengths(items)
    if only_line is not None:
        items = [it for it in items if it["n"] == only_line]
        if not items:
            raise ValueError("That script line no longer exists.")
    frozen = {(r["n"], r.get("key")): r for r in frozen_rows if "cuts" in r}
    def frozen_row(it):
        return frozen.get((it["n"], line_key(it)))
    progress = progress or (lambda *a, **k: None)
    progress("Reading the script and footage")
    allc = pr.indexed()
    info_by_id = {c["id"]: c for c in allc}
    clips = [c for c in allc if not clips_glob or fnmatch.fnmatch(c["file"].lower(),
                                                                   clips_glob.lower())]
    units = _units(pr, [c for c in clips if not M.timelapse_span(c)])
    say(f"{len(items)} shots in the script; {len(clips)} clips to search.\n")
    progress("Finding candidates with Gemini embeddings" if pr.engine == "lite" else "Finding candidates (first time loads the text model)")
    chosen = overrides(pr)
    from .timeline import state, cuts_for
    edited = state(pr)["edits"]
    def saved(it):
        fr = frozen_row(it)
        if fr is not None:
            return fr["cuts"]
        return None if only_line is not None else cuts_for(edited, it, line_key(it))

    for it in items:      # a USE line naming no clip we have: match that line as usual instead
        if it.get("use") and not any(find_clip(r["file"], allc) for r in it["use"]):
            it["use_missing"] = [r["file"] for r in it.pop("use")]
    for it in items:
        # A long voiceover over a single shot line is covered by several clips, not one long one.
        if (it["style"] == "shot" and it["kind"] == "footage" and not it.get("use")
                and it["len"] >= COVER_FROM and not (chosen.get(line_key(it)) or {}).get("clip")):
            it["style"], it["cover"] = "montage", True
    def tries(it):        # each Wrong (or "keep looking" on a placeholder) widens the search
        ch = chosen.get(line_key(it)) or {}
        return len(ch.get("wrong") or []) + int(ch.get("wider") or 0)
    if pr.engine == "lite" and units:
        from .embeddings import encode
        queries = [it for it in items if it["kind"] == "footage" and not it.get("use") and saved(it) is None]
        texts = [it["query"] for it in queries]
        for talk in {it["style"] == "talk" for it in queries}:
            texts.extend(_unit_text(u, talk) for u in units)
        if texts:
            try:
                encode(pr, texts)
            except Exception as exc:
                raise RuntimeError("Gemini embedding failed: " + type(exc).__name__) from None
    lists = {it["n"]: shortlist(units, it, tries(it), pr)
             for it in items if it["kind"] == "footage" and units and not it.get("use") and saved(it) is None}
    verdicts = judge(pr, items, units, lists, progress) if lists else None
    if lists and verdicts is None:
        say("Gemini check not used (no key, local-only project, or turned off): "
            "matching by similarity only, which can pick related but wrong footage.")

    def unit_of(p):
        return next((u for u in units if u["info"]["id"] == p["info"]["id"]
                     and u["start"] <= p["start"] < u["end"]), None)

    pieces, rows, pickups, last_real = [], [], [], None
    used = [(c["clip"], c["start"], c["start"] + c["dur"])
            for r in reserved_rows for c in r.get("cuts", []) if c.get("kind") != "timelapse"]
    for i_line, it in enumerate(items):
        progress("Building the cut", i_line, len(items))
        how, score, matched, notes, verdict = "", 0.0, "", [], ""
        ch = chosen.get(line_key(it)) or {}
        wrong = ch.get("wrong") or []
        if wrong and it["n"] in lists:     # footage marked wrong for this line is never used
            lists[it["n"]] = [(k, s) for k, s in lists[it["n"]]
                              if not any(w[0] == units[k]["info"]["id"] and units[k]["start"] < w[2]
                                         and units[k]["end"] > w[1] for w in wrong)]
        fr = frozen_row(it)
        exact = saved(it) if it["kind"] == "footage" else None
        if fr is not None and not fr["cuts"] and fr["status"] != "removed":
            exact = None
            got = []
            verdict, how = "chosen by you", fr.get("how", "")

        if exact is not None:
            got = []
            for c in exact:
                info = info_by_id.get(c["clip"])
                if not info:
                    raise ValueError("A saved timeline cut is missing its source clip. Replace the line in the Editor.")
                st = c["start"]
                got.append({"info":info, "start":st, "dur":c["dur"], "speed":c["speed"],
                            "kind":c.get("kind","shot"), "real": (M.real_start(info) or 0) + st})
            verdict, how = "chosen by you", "edited in timeline"
        pick = ch if fr is None and exact is None and it["kind"] == "footage" and ch.get("clip") else None
        if pick and it["style"] in GROUP_STYLES:
            # your chosen stretch becomes the montage's footage
            info = info_by_id.get(pick["clip"])
            seg = next((k for k, u in enumerate(units) if info and u["info"]["id"] == info["id"]
                        and u["start"] <= float(pick.get("start", 0)) < u["end"]), None)
            if seg is not None:
                got, notes = build_group(pr, it, clips, allc, units, [(seg, 1.0)], {seg: "yes"},
                                         used, last_real)
                if got:
                    verdict, how, pick = "chosen by you", it["style"], None
                    matched = units[seg]["text"]
                    notes = ["your chosen footage"] + [n for n in notes if "passed" not in n]
        if pick and it["style"] in GROUP_STYLES:
            pick = None                    # couldn't use it: fall back to matching
            got = None
        if it.get("use_missing"):
            notes.append("couldn't find " + ", ".join(repr(f) for f in it["use_missing"])
                         + " (named in the script), so this line was matched as usual")
        if verdict == "chosen by you":
            pass
        elif not pick and it.get("use") and (got := _used_in_script(it, allc, wrong, notes)):
            verdict, how = "picked in the script", "script"
            matched = next((u["text"] for u in units if u["info"]["id"] == got[0]["info"]["id"]
                            and u["start"] <= got[0]["start"] < u["end"]), "")
        elif pick and (p := _chosen(pr, it, pick, info_by_id)):
            got, verdict, how = [p], "chosen by you", it["style"]
            matched = next((u["text"] for u in units if u["info"]["id"] == p["info"]["id"]
                            and u["start"] <= p["start"] < u["end"]), "")
        elif it["kind"] != "footage":
            got = []
        elif it["style"] in GROUP_STYLES:
            got, notes = build_group(pr, it, clips, allc, units, lists.get(it["n"], []),
                                     None if verdicts is None else verdicts.get(it["n"], {}),
                                     used, last_real)
            how = it["style"]
        else:
            p, score, matched, verdict = find_shot(
                pr, units, it, used, lists.get(it["n"], []),
                None if verdicts is None else verdicts.get(it["n"], {}), last_real)
            got = [p] if p else []
            how = "talk" if it["style"] == "talk" else "shot"
        if got:
            for p in got:                  # nothing is used twice, montages included
                if p["kind"] != "timelapse" and (p["info"]["id"], p["start"],
                                                 p["start"] + p["dur"]) not in used:
                    used.append((p["info"]["id"], p["start"], p["start"] + p["dur"]))
            reals = [p["real"] for p in got if p.get("real")]
            # Only footage Gemini (or you) is sure of moves the story forward in time; a
            # maybe can come from anywhere and would drag every later line out of order.
            # Clips the script names are placed where the script says (a pickup filmed later
            # can go early), so they don't move the time order for the lines after them.
            sure = verdict not in ("partly", "picked in the script") and not it.get("_partly")
            if reals and sure:
                last_real = max(reals)     # the next line prefers footage after this
            for p in got:
                p["line"] = it["n"]
                p["track"] = "A1" if it["keep_sound"] else "A2"
                p["gain_db"] = 0 if it["keep_sound"] else UNDER_VO_DB
            pieces += got
            src = got[0]["info"]["file"] + (f" @ {got[0]['start']:.0f}s" if len(got) == 1
                                             else f" +{len(got) - 1} more")
            status = ("chosen" if verdict in ("chosen by you", "picked in the script") else
                      "maybe" if verdict == "partly" or it.get("_partly") else "yes")
        elif exact is not None:
            src, status = "Removed in Editor", "removed"
            verdict = "Removed in Editor"
        else:
            label = (LABEL["suggested"] if it["suggested"] and it["kind"] == "footage"
                     else LABEL[it["kind"]])
            if fr is not None:
                it = {**it, "len": fr.get("on_screen", it["len"])}
            pieces.append({"placeholder": it, "label": label, "line": it["n"], "track": "A1",
                           "gain_db": 0, "dur": it["len"], "speed": 1.0, "kind": "placeholder"})
            src = f"PLACEHOLDER ({label.lower()})"
            status = "graphic" if it["kind"] != "footage" else "film"
            if it["kind"] == "footage":
                pickups.append({**it, "maybe": verdict if verdict.startswith("maybe") else "",
                                "maybe_text": matched if verdict.startswith("maybe") else ""})
        first = next((p for p in got if p.get("info")), None)
        spans = []                         # the footage stretches this line used (for "Wrong")
        for p in got:
            u = unit_of(p) if p.get("kind") != "timelapse" else None
            span = ([u["info"]["id"], u["start"], u["end"]] if u else
                    [p["info"]["id"], p["start"], p["start"] + p["dur"]])
            if span not in spans:
                spans.append(span)
        rows.append({**{k: it[k] for k in ("n", "step", "chapter", "at", "len", "vo", "suggested",
                                           "style", "kind", "tags", "raw")},
                     "key": line_key(it), "sound": it["sound_tag"], "shot": it["text"],
                     "used": src, "how": how, "status": status,
                     "match": round(score, 2) if score else None, "matched": matched,
                     "verdict": verdict, "notes": notes, "maybe": it.get("_maybe"),
                     "pieces": len(got), "spans": spans,
                     "alts": (alternatives(units, lists.get(it["n"], []),
                                           None if verdicts is None else verdicts.get(it["n"], {}),
                                           spans, it["style"] == "talk")
                              if it["kind"] == "footage" else []),
                     "wrong": len(wrong) + int(ch.get("wider") or 0),
                     "keep_sound": it["keep_sound"], "step_vo": it.get("step_vo", ""),
                     # each cut in order, for the Editor's timeline and playback
                     "cuts": [{"clip": p["info"]["id"], "file": p["info"]["file"],
                               "start": round(p["start"], 2), "dur": round(p["dur"], 2),
                               "speed": round(p["speed"], 3), "kind": p.get("kind", "cut"),
                               "clip_len": round(p["info"]["duration"], 2)}
                              for p in got],
                     "thumb": ({"clip": first["info"]["id"], "t": round(first["start"], 1)}
                               if first else None),
                     "on_screen": round(sum(p["dur"] / p["speed"] for p in got)
                                        if got else 0 if exact is not None else it["len"], 3 if exact is not None else 1)})

        if fr is not None:
            rows[-1] = dict(fr)

    # cut list
    t0 = items[0]["at"] or 0.0              # count from the script's first time
    lines, t, chap = ["Rough cut", ""], t0, None
    for r, it in zip(rows, items):
        if it["chapter"] != chap:
            chap = it["chapter"]
            lines += ["", f"== {chap} =="]
        on = r["on_screen"]
        r["starts_at"] = round(t, 1)
        want = f" (script {_clock(r['at'])})" if r["at"] is not None else ""
        m = ("  (maybe: partly fits, check it)" if r["status"] == "maybe" else
             f"  ({r['verdict']}, partly fits)" if r.get("verdict", "").startswith("maybe") else
             f"  Gemini: {r['verdict']}" if r.get("verdict") and r["verdict"] != "chosen by you" else
             "  (chosen by you)" if r.get("verdict") else
             f"  match {r['match']:.2f}" if r["match"] and not r["used"].startswith("PLACEHOLDER")
             else "")
        lines.append(f"{_clock(t)}{want}  {r['n']:>2}. {r['shot']}")
        if r["vo"]:
            lines.append(f"        VO ({it['vo_len']:.0f}s): {r['vo']}")
        lines.append(f"        -> {r['used']}, {on:.1f}s{m}")
        if r.get("matched"):
            lines.append(f"           ({r['matched'][:110]})")
        for nt in r["notes"]:
            lines.append(f"        note: {nt}")
        t += on
    lines += ["", f"Total {_clock(t - t0)} (ends at {_clock(t)})"]

    pick = [f"Pickup list: {len(pickups)} shots not found in the footage", ""]
    for it in pickups:
        pick.append(f"- [{it['chapter']}] {it['text']}" + (" (suggested)" if it["suggested"] else "")
                    + f"  ~{it['len']:.0f}s")
        if it.get("maybe"):
            pick.append(f"    {it['maybe']} partly fits: {it['maybe_text'][:100]}")
    check = [r for r in rows if r["status"] == "maybe"]
    if check:
        pick += ["", f"To check ({len(check)} in the cut as Maybe: related footage, may be wrong):"]
        pick += [f"- {r['shot']}  ->  {r['used']}" for r in check]
    others = [it for it in items if it["kind"] != "footage"]
    if others:
        pick += ["", "Also needed (not filmed footage):"]
        pick += [f"- {LABEL[it['kind']].lower()}: {it['text']}" for it in others]
    count = {k: sum(1 for r in rows if r["status"] == k)
             for k in ("yes", "chosen", "maybe", "film", "graphic", "removed")}
    return {"items": items, "rows": rows, "pieces": pieces, "pickups": pickups,
            "cut_txt": "\n".join(lines), "pick_txt": "\n".join(pick), "count": count,
            "total": round(t - t0, 1)}


def export(pr: Project, res: dict, name: str, render: bool = True,
           say=print, progress=None) -> dict:
    """Write a planned cut: placeholder cards, cut list, pickup list, .otio and the MP4."""
    out_dir = pr.dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{M.slug(name)}-cut"
    n = 2
    while any(base.with_suffix(e).exists() for e in (".mp4", ".otio")):
        base, n = out_dir / f"{M.slug(name)}-cut-{n}", n + 1
    cards = out_dir / f"{base.name}-placeholders"
    pieces = []
    progress = progress or (lambda *a, **k: None)
    n_cards = sum(1 for p in res["pieces"] if "placeholder" in p)
    for p in res["pieces"]:
        if "placeholder" in p:
            progress("Making placeholder cards", sum(1 for q in pieces if q["kind"] == "placeholder"),
                     n_cards)
            c = card(cards, p["placeholder"], p["label"])
            c.update({k: p[k] for k in ("line", "track", "gain_db")})
            pieces.append(c)
        else:
            pieces.append(p)
    base.with_suffix(".txt").write_text(res["cut_txt"], encoding="utf-8")
    picks = out_dir / f"{base.name}-pickups.txt"
    picks.write_text(res["pick_txt"], encoding="utf-8")
    write_json(base.with_suffix(".json"), [{k: v for k, v in r.items()} for r in res["rows"]])
    out = {"cut_list": str(base.with_suffix(".txt")), "pickups": str(picks)}
    try:
        M.write_otio(pieces, base.with_suffix(".otio"), base.name, name)
        out["otio"] = str(base.with_suffix(".otio"))
        say(f"Timeline: {out['otio']}")
    except ImportError:
        say("(.otio skipped: opentimelineio not installed)")
    if render:
        say("Rendering 1080p MP4...")
        M.render_mp4(pieces, base.with_suffix(".mp4"), pr.cfg["index"].get("gpu_decode", True),
                     progress=progress)
        out["mp4"] = str(base.with_suffix(".mp4"))
        say(f"Video:    {out['mp4']}")
    return out


def run(pr: Project, script: Path, clips_glob: str | None = None,
        no_render: bool = False) -> None:
    res = plan(pr, script.read_text(encoding="utf-8"), clips_glob)
    print(res["cut_txt"].replace("Rough cut", f"Rough cut of {script.name}", 1))
    print("\n" + res["pick_txt"])
    out = export(pr, res, script.stem, render=not no_render, say=print)
    print(f"Cut list: {out['cut_list']}\nPickups:  {out['pickups']}")
