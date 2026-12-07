"""Step 2: work montages and time-lapses with inserts, from the index.

  ft montage "drilling and screwing the mould" --clips "install flutes*" --total 20 --cut 1.5
  ft montage "drilling and screwing the mould" --clips "install flutes*" --timelapse "TL*" \
             --total 20 --inserts 3 --insert-len 2

What a moment is worth is measured locally (picture change, tool sound, focus, shake).
Gemini's segments only say WHERE the matching work is. Exports: 1080p MP4 + .otio."""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import media
from .project import Project, read_json, write_json

STEP = 0.5
SPEED_UP = 3.0
TIMELAPSE_SPEED = 8.0   # normal footage sped up to stand in for a time-lapse
TOOL_CUT = 1.0         # seconds on screen per tool cut


def cut_setting(pr, key: str, default: float) -> float:
    """A cut-building setting from Settings ([cut] in config.toml), else the default."""
    try:
        v = float((pr.cfg.get("cut") or {}).get(key, default))
        return v if v > 0 else default
    except (TypeError, ValueError):
        return default
OUT_W, OUT_H, OUT_FPS = 1920, 1080, 30


# ---- per-clip signals every 0.5 s --------------------------------------
def signals(pr: Project, info: dict) -> dict:
    d = pr.clip_dir(info["id"])
    cache = read_json(d / "signals.json")
    if cache and cache.get("v") == 2:
        return cache
    from PIL import Image
    frames = sorted((d / "frames").glob("*.jpg"))
    prev, change = None, []
    for f in frames:
        a = np.asarray(Image.open(f).convert("L").resize((160, 90)), dtype=np.float32)
        change.append(0.0 if prev is None else float((np.abs(a - prev) > 18).mean()))
        prev = a
    n = len(change)
    q = read_json(d / "quality.json") or {}
    db, hop = q.get("loudness", {}).get("db", []), q.get("loudness", {}).get("hop", 0.25)
    fe = q.get("focus_exposure", {})
    focus = fe.get("focus_centre", [])
    sh = q.get("shake", {})
    loud = [max(db[int(k * STEP / hop): int((k + 1) * STEP / hop)] or [-90]) for k in range(n)]
    foc = [focus[min(k, len(focus) - 1)] if focus else 0 for k in range(n)]
    shk = [max([v for t, v in zip(sh.get("t", []), sh.get("shake", [])) if k * STEP <= t < (k + 1) * STEP]
               or [0]) for k in range(n)]
    out = {"v": 2, "step": STEP, "change": change, "loud": loud, "focus": foc, "shake": shk,
           "hf": _high_freq_share(d / "audio.wav", n)}
    write_json(d / "signals.json", out)
    return out


def _high_freq_share(wav: Path, n: int) -> list[float]:
    """Per 0.5 s: share of sound energy above 3 kHz. Drills, saws and drivers are high;
    talking and laughing are low."""
    import wave
    try:
        with wave.open(str(wav)) as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    except (FileNotFoundError, wave.Error):
        return [0.0] * n
    hop = int(sr * STEP)
    f = np.fft.rfftfreq(hop, 1 / sr)
    win = np.hanning(hop)
    out = []
    for k in range(n):
        c = x[k * hop:(k + 1) * hop]
        if len(c) < hop:
            out.append(0.0)
            continue
        F = np.abs(np.fft.rfft(c * win)) ** 2
        out.append(round(float(F[f > 3000].sum() / (F[f > 80].sum() + 1e-9)), 3))
    return out


def tool_sound(sig: dict) -> np.ndarray:
    """0..1 per 0.5 s: louder than the clip usually is AND high-pitched (drills, saws,
    drivers), as opposed to talking or laughing."""
    loud = np.array(sig["loud"], dtype=float)
    if loud.size == 0:
        return loud
    loud = np.clip((loud - np.median(loud)) / 15, 0, 1)
    hf = np.array(sig.get("hf") or [0.0] * len(loud), dtype=float)[: len(loud)]
    return loud * np.clip(hf / 0.2, 0, 1)


def moment_scores(sig: dict) -> np.ndarray:
    """Worth of each 0.5 s: something happening, tool sound (not voices), sharp, steady."""
    ch = np.array(sig["change"])
    if ch.size == 0:
        return ch
    ch = np.clip(ch / (np.percentile(ch, 90) + 1e-6), 0, 1.5)
    loud = np.array(sig["loud"])
    loud = np.clip((loud - np.median(loud)) / 15, 0, 1)            # louder than usual
    hf = np.array(sig.get("hf") or [0.0] * len(loud), dtype=float)[: len(loud)]
    hf = np.clip(hf / 0.2, 0, 1)
    tool = loud * hf                                                # loud AND high = tools
    voice = loud * (1 - hf)                                         # loud but low = talk/laugh
    foc = np.array(sig["focus"], dtype=float)
    foc = np.clip(foc / (np.median(foc) + 1e-6), 0.3, 1.5)
    shk = np.array(sig["shake"], dtype=float)
    shk = np.clip(shk / (np.percentile(shk, 90) + 1e-6), 0, 1.5)
    return 0.6 * ch + 0.6 * tool - 0.4 * voice + 0.3 * (foc - 1) - 0.4 * shk


# ---- real time ----------------------------------------------------------
def real_start(info: dict) -> float | None:
    s = info.get("created")
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def timelapse_span(info: dict) -> tuple[float, float, float] | None:
    """(real start, real end, real seconds per video second) if this is a time-lapse:
    start from its creation time / timecode, end from the original file's modified time."""
    a = real_start(info)
    try:
        b = os.path.getmtime(info["source"])
    except OSError:
        return None
    if a is None or info.get("has_audio") or info["duration"] <= 0:
        return None
    factor = (b - a) / info["duration"]
    return (a, b, factor) if factor >= 5 else None


# ---- what matches the request ------------------------------------------
_tm = None


def _similarity(query: str, texts: list[str], pr=None) -> np.ndarray:
    global _tm
    if pr is not None and pr.engine == "lite":
        from .embeddings import encode
        try:
            v = encode(pr, [query, *texts])
        except Exception as exc:
            raise RuntimeError("Gemini embedding failed: " + type(exc).__name__) from None
        return v[1:] @ v[0]
    try:
        if _tm is None:
            from .match import TextMatcher
            _tm = TextMatcher()
        q = _tm.enc([query])[0]
        return _tm.enc(texts) @ q
    except Exception:   # no text model: plain word overlap
        qw = set(re.findall(r"[a-z]+", query.lower()))
        return np.array([len(qw & set(re.findall(r"[a-z]+", t.lower()))) / (len(qw) or 1)
                         for t in texts])


def _segments(pr: Project, info: dict, label: bool = False) -> list[dict]:
    """Gemini's segments, or the whole clip when its times don't add up. label=True puts
    Gemini's name for the whole clip in front of each (for matching by meaning)."""
    log = pr.read_log(info["id"], "gemini") or pr.read_log(info["id"], "qwen") or {}
    segs = log.get("segments") or []
    dur = info["duration"]
    covered = max((s["end"] for s in segs), default=0)
    if not segs or covered < 0.6 * dur:
        text = " ".join([log.get("name", "")] + [s.get("description", "") for s in segs])
        return [{"start": 0.0, "end": dur, "text": text or info["file"], "whole": True}]
    clip = f"[{log['name']}] " if label and log.get("name") else ""
    return [{"start": s["start"], "end": s["end"],
             "text": f"{clip}{s['action']}. {s['description']}", "whole": False} for s in segs]


def candidates(pr: Project, query: str, clips: list[dict]) -> list[dict]:
    """Every 0.5 s window inside segments that match the request, with its worth."""
    rows = []
    for info in clips:
        for s in _segments(pr, info, label=True):
            rows.append((info, s))
    if not rows:
        return []
    sim = _similarity(query, [s["text"] for _, s in rows], pr)
    keep_at = max(float(sim.max()) - 0.25, 0.2 if sim.max() > 0.3 else 0.0)
    out = []
    for (info, s), v in zip(rows, sim):
        if v < keep_at:
            continue
        out.append({"info": info, "start": s["start"], "end": s["end"], "match": float(v)})
    return out


TOOL_WORDS = re.compile(r"\b(drill\w*|screw\w*|driv\w*|cut\w*|saw\w*|grind\w*|sand\w*|"
                        r"hammer\w*|nail\w*|weld\w*|rout\w*|plan(e|ing)|chisel\w*|"
                        r"mix\w*|vibrat\w*|compact\w*|blow\w*|spray\w*)\b", re.I)


def needs_tools(query: str) -> bool:
    """Only requests that name a powered/noisy action require tool sound."""
    return bool(TOOL_WORDS.search(query))


def pick_moments(pr: Project, segs: list[dict], n: int, length: float,
                 lengths: list[float] | None = None, min_gap: float = 0.0,
                 require_tools: bool = True, exclude: list | None = None) -> list[dict]:
    """n moments of the given source length, spread across the job in real-time order,
    never two of the same moment (also across angles). exclude: (clip id, start, end)
    already used elsewhere in the cut."""
    exclude = exclude or []
    lengths = lengths or [length] * n
    pool = []
    for s in segs:
        info = s["info"]
        sig = signals(pr, info)
        sc = moment_scores(sig)
        tl = tool_sound(sig)
        has_sound = bool(info.get("has_audio"))
        t0 = real_start(info) or 0.0
        for L in sorted(set(lengths)):
            w = max(1, int(round(L / STEP)))
            a = int(np.ceil(s["start"] / STEP))
            b = int(s["end"] / STEP) - w
            for k in range(a, b + 1):
                if k + w > len(sc):
                    break
                if any(e[0] == info["id"] and k * STEP < e[2] and k * STEP + L > e[1]
                       for e in exclude):
                    continue
                tool = float(tl[k:k + w].max()) if has_sound and len(tl) else 0.0
                pool.append({"info": info, "start": k * STEP, "len": L, "real": t0 + k * STEP,
                             "score": float(sc[k:k + w].mean()) + 0.5 * s["match"] + tool,
                             "tool": tool, "sound": has_sound})
    if not pool:
        return []
    # Spread over the FOOTAGE, not the clock: gaps between clips (breaks, other jobs)
    # shouldn't leave empty stretches. Each bin holds an equal share of matching footage.
    times = np.unique([p["real"] for p in pool])
    edges = np.quantile(times, np.linspace(0, 1, n + 1))
    edges[-1] += 1e-6
    chosen: list[dict] = []

    def clashes(p):
        return any(abs(p["real"] - c["real"]) < max(p["len"], c["len"]) + 1.0 + min_gap
                   for c in chosen)
    def working(p):
        # A request naming a noisy action (drilling, cutting...) needs that sound;
        # quiet work (placing, measuring) and silent clips go on movement and match.
        return p["tool"] >= 0.15 if (require_tools and p["sound"]) else True

    def best(cands):
        good = [p for p in cands if working(p)]
        return max(good or cands, key=lambda p: p["score"]) if cands else None
    for k in range(n):
        L = lengths[k]
        inbin = [p for p in pool if edges[k] <= p["real"] < edges[k + 1] and p["len"] == L
                 and not clashes(p)]
        good = [p for p in inbin if working(p)]
        if good:
            chosen.append(max(good, key=lambda p: p["score"]))
    for k in range(len(chosen), n):      # bins without tool work: best working moment anywhere,
        L = lengths[k]                   # and only then anything at all
        pick = best([p for p in pool if p["len"] == L and not clashes(p)])
        if pick is None:
            break
        chosen.append(pick)
    chosen.sort(key=lambda p: p["real"])
    return chosen


# ---- building the two kinds ----------------------------------------------
def _tool_note(moments: list[dict]) -> list[str]:
    quiet = sum(1 for m in moments if m.get("sound") and m.get("tool", 0) < 0.15)
    return ([f"{quiet} of {len(moments)} moments have no tool sound (not enough tool work "
             "matched the request), so they were picked on movement."] if quiet else [])


def after_time(segs: list[dict], t: float | None) -> list[dict]:
    """Only the parts of these segments recorded after real time t (seconds since epoch)."""
    if t is None:
        return segs
    out = []
    for s in segs:
        t0 = real_start(s["info"])
        if t0 is None:
            continue
        a = max(s["start"], t - t0)
        if s["end"] - a >= 1.0:
            out.append({**s, "start": a})
    return out


def work_montage(pr, query, clips, total, cut, style, segs=None, exclude=None,
                 after=None, speed=None) -> tuple[list[dict], list[str]]:
    """segs: footage already chosen (e.g. checked by Gemini); else found by meaning.
    exclude: moments used elsewhere. after: prefer footage recorded after this real time,
    so a script's lines keep moving forward (falls back to any time if that's too thin)."""
    n = max(1, int(round(total / cut)))
    fast = speed or SPEED_UP
    speeds = [1.0 if style == "trim" else fast if style == "speed" else
              (1.0 if k % 2 == 0 else fast) for k in range(n)]
    lengths = [cut * s for s in speeds]
    if segs is None:
        segs = candidates(pr, query, [c for c in clips if not timelapse_span(c)])
    notes = []
    moments = []
    later = after_time(segs, after)
    if after is not None and later:
        moments = pick_moments(pr, later, n, cut, lengths, require_tools=needs_tools(query),
                               exclude=exclude)
    if len(moments) < max(1, n // 2):
        if after is not None:
            notes.append("not enough matching footage after the previous line, so this also "
                         "uses earlier footage")
        moments = pick_moments(pr, segs, n, cut, lengths, require_tools=needs_tools(query),
                               exclude=exclude)
    notes += _tool_note(moments) if needs_tools(query) else []
    if len(moments) < n:
        notes.append(f"Only found {len(moments)} good moments for {n} cuts. "
                     f"Try a longer cut, a shorter total, or more clips.")
    by_len = {}
    for L, s in zip(lengths, speeds):
        by_len.setdefault(L, []).append(s)
    pieces = []
    for m in moments:
        sp = by_len[m["len"]].pop(0) if by_len.get(m["len"]) else 1.0
        pieces.append({"info": m["info"], "start": m["start"], "dur": m["len"], "speed": sp,
                       "kind": "cut", "score": round(m["score"], 2), "real": m["real"]})
    return pieces, notes


def timelapse_with_inserts(pr, query, clips, tl_info, total, inserts, insert_len, segs=None,
                           exclude=None):
    span = timelapse_span(tl_info)
    if not span:
        raise SystemExit(f"{tl_info['file']} doesn't look like a time-lapse (needs no sound, a "
                         "creation time, and the original file's modified time).")
    a, b, factor = span
    inside = [c for c in clips if c["id"] != tl_info["id"] and not timelapse_span(c)
              and (real_start(c) or 0) < b and (real_start(c) or 0) + c["duration"] > a]
    ids = {c["id"] for c in inside}
    segs = (candidates(pr, query, inside) if segs is None else
            [dict(s) for s in segs if s["info"]["id"] in ids])
    for s in segs:                                     # only the part inside the time-lapse
        t0 = real_start(s["info"])
        s["start"] = max(s["start"], a - t0)
        s["end"] = min(s["end"], b - t0)
    segs = [s for s in segs if s["end"] - s["start"] >= insert_len]
    # Wrap the time-lapse around the matching work (a few minutes either side), rather than
    # squeezing hours of time-lapse into a few seconds and cramming the inserts together.
    r0, r1 = 0.0, tl_info["duration"]
    if segs:
        lo = min((real_start(s["info"]) or 0) + s["start"] for s in segs)
        hi = max((real_start(s["info"]) or 0) + s["end"] for s in segs)
        pad = max(120.0, 0.25 * (hi - lo))
        r0 = max(0.0, (lo - pad - a) / factor)
        r1 = min(tl_info["duration"], (hi + pad - a) / factor)
    a, b = span[0] + r0 * factor, span[0] + r1 * factor
    tl_budget = max(1.0, total - inserts * insert_len)
    tl_speed = max(1.0, (r1 - r0) / tl_budget)     # never slower than it was recorded
    # Leave time-lapse on screen between inserts: ideally 1 s, less if that leaves too
    # few inserts, but never none (inserts glued together look like a jump cut).
    moments = []
    for on_screen in (1.0, 0.6, 0.3):
        gap = on_screen * tl_speed * factor   # real seconds that make that much time-lapse
        moments = pick_moments(pr, segs, inserts, insert_len, min_gap=gap,
                               require_tools=needs_tools(query), exclude=exclude)
        if len(moments) >= inserts:
            break
    notes = _tool_note(moments) if needs_tools(query) else []
    if len(moments) < inserts:
        notes.append(f"Only {len(moments)} insert(s) found filmed during the time-lapse "
                     f"({datetime.fromtimestamp(a):%H:%M}–{datetime.fromtimestamp(b):%H:%M}).")
    tl_dur = r1
    tl_budget = max(1.0, total - len(moments) * insert_len)
    tl_speed = max(1.0, (r1 - r0) / tl_budget)
    pieces, pos = [], r0
    a0 = span[0]
    for m in moments:
        at = (m["real"] - a0) / factor                 # where this moment is in the time-lapse
        if at - pos > 0.05:
            pieces.append({"info": tl_info, "start": pos, "dur": at - pos, "speed": tl_speed,
                           "kind": "timelapse"})
        pieces.append({"info": m["info"], "start": m["start"], "dur": insert_len, "speed": 1.0,
                       "kind": "insert", "score": round(m["score"], 2), "real": m["real"]})
        pos = max(pos, at + insert_len / factor)       # clock carries on, never backwards
    if tl_dur - pos > 0.05:
        pieces.append({"info": tl_info, "start": pos, "dur": tl_dur - pos, "speed": tl_speed,
                       "kind": "timelapse"})
    notes.append(f"Used the time-lapse from {r0:.0f} s to {r1:.0f} s ("
                 f"{datetime.fromtimestamp(a):%H:%M}–{datetime.fromtimestamp(b):%H:%M}, "
                 f"{factor:.0f}x), played a further {tl_speed:.1f}x faster to fit.")
    return pieces, notes


# ---- exports -------------------------------------------------------------
def render_mp4(pieces: list[dict], out: Path, gpu: bool = True, progress=None) -> None:
    tmp = out.parent / (out.stem + ".parts")
    tmp.mkdir(parents=True, exist_ok=True)
    enc = (["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21"] if media.has_nvenc()
           else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
    t_start = time.time()
    for k, p in enumerate(pieces):
        if progress:
            el = time.time() - t_start
            left = f"{int(el / k * (len(pieces) - k)) // 60}m{int(el / k * (len(pieces) - k)) % 60:02d}s" if k else ""
            progress("Rendering pieces", k, len(pieces) + 1, left)
        info = p["info"]
        out_len = p["dur"] / p["speed"]
        vf = (f"setpts=(PTS-STARTPTS)/{p['speed']},scale={OUT_W}:{OUT_H}:"
              f"force_original_aspect_ratio=decrease:flags=bicubic{media._tonemap(info)},"
              f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={OUT_FPS},format=yuv420p")
        real_audio = info.get("has_audio") and p["speed"] == 1.0
        part = tmp / f"{k:03d}.mp4"
        pre = [media._exe("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin"]

        def cmd(use_gpu):
            a = list(pre)
            if use_gpu and media.has_cuda_decode():
                a += ["-hwaccel", "cuda"]
            a += media.rotation_args(info)
            a += ["-ss", f"{p['start']:.3f}", "-t", f"{p['dur']:.3f}", "-i", info["source"]]
            if not real_audio:
                a += ["-f", "lavfi", "-t", f"{out_len:.3f}",
                      "-i", "anullsrc=r=48000:cl=stereo"]
            a += ["-map", "0:v:0", "-map", "0:a:0" if real_audio else "1:a:0", "-vf", vf]
            if real_audio:   # tiny fades so hard cuts don't click
                fo = max(0.0, out_len - 0.03)
                gain = f",volume={p['gain_db']}dB" if p.get("gain_db") else ""
                a += ["-af", "aresample=48000,aformat=channel_layouts=stereo,"
                             f"afade=t=in:d=0.01,afade=t=out:st={fo:.3f}:d=0.03{gain}"]
            return a + enc + ["-color_primaries", "bt709", "-color_trc", "bt709",
                              "-colorspace", "bt709", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
                              "-t", f"{out_len:.3f}", "-video_track_timescale", "30000",
                              "-y", str(part)]
        media._try([cmd(gpu), cmd(False)], f"piece {k + 1}")
    # Join by decoding every piece and encoding once: copying pieces end to end keeps each
    # one's audio lead-in, so sound drifts and drops out at the joins.
    parts = sorted(tmp.glob("[0-9][0-9][0-9].mp4"))
    args = [media._exe("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin"]
    for part in parts:
        args += ["-i", str(part)]
    # Make every piece identical in shape and sound format first: concat refuses to join
    # pieces whose pixel shape (SAR), frame rate or audio layout differ even slightly.
    norm = "".join(f"[{k}:v:0]scale={OUT_W}:{OUT_H},setsar=1,fps={OUT_FPS},format=yuv420p[v{k}];"
                   f"[{k}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{k}];"
                   for k in range(len(parts)))
    chain = "".join(f"[v{k}][a{k}]" for k in range(len(parts)))
    args += ["-filter_complex", f"{norm}{chain}concat=n={len(parts)}:v=1:a=1[v][a]",
             "-map", "[v]", "-map", "[a]"] + enc + [
             "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
             "-movflags", "+faststart", "-y", str(out)]
    if progress:
        progress("Joining into one video", len(pieces), len(pieces) + 1)
    media._try([args], "joining pieces")
    shutil.rmtree(tmp, ignore_errors=True)


def write_otio(pieces: list[dict], out: Path, name: str, query: str) -> None:
    """V1 = picture. Sound on its own tracks (editors like Kdenlive keep it separate):
    A1 = sound to keep, A2 = sound under voiceover (a piece's "track"). Sped-up cuts and
    placeholders are silent."""
    import opentimelineio as otio
    tl = otio.schema.Timeline(name=name)
    video = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    tl.tracks.append(video)
    names = sorted({p.get("track", "A1") for p in pieces}) or ["A1"]
    audio = {n: otio.schema.Track(name=n, kind=otio.schema.TrackKind.Audio) for n in names}
    for n in names:
        tl.tracks.append(audio[n])

    def gap(sec, rate):
        return otio.schema.Gap(source_range=otio.opentime.TimeRange(
            otio.opentime.RationalTime(0, rate), otio.opentime.RationalTime(sec * rate, rate)))
    for k, p in enumerate(pieces):
        info = p["info"]
        rate = round(info.get("fps") or 30, 3) or 30
        ref = otio.schema.ExternalReference(
            target_url=Path(info["source"]).resolve().as_posix(),   # plain path: Kdenlive can't read file:// links
            available_range=otio.opentime.TimeRange(
                otio.opentime.RationalTime(0, rate),
                otio.opentime.RationalTime(info["duration"] * rate, rate)))
        clip = otio.schema.Clip(
            name=f"{info['file']} @ {p['start']:.1f}s",
            media_reference=ref,
            source_range=otio.opentime.TimeRange(
                otio.opentime.RationalTime(p["start"] * rate, rate),
                otio.opentime.RationalTime(p["dur"] * rate, rate)))
        if p["speed"] != 1.0:
            clip.effects.append(otio.schema.LinearTimeWarp(time_scalar=p["speed"]))
        tag = {"clip": info["id"], "kind": p["kind"], "request": query, "piece": k}
        if p.get("line"):
            tag["script_line"] = p["line"]
        clip.metadata["footage_tool"] = tag
        clip.markers.append(otio.schema.Marker(
            name=p["kind"], marked_range=otio.opentime.TimeRange(
                otio.opentime.RationalTime(p["start"] * rate, rate),
                otio.opentime.RationalTime(0, rate)),
            metadata={"footage_tool": tag}))
        video.append(clip)
        on_screen = p["dur"] / p["speed"]
        mine = p.get("track", "A1")
        for n, tr in audio.items():
            if n == mine and info.get("has_audio") and p["speed"] == 1.0:
                a = clip.clone()
                a.markers[:] = []
                tr.append(a)
            else:
                tr.append(gap(on_screen, rate))
    otio.adapters.write_to_file(tl, str(out))


def pick_timelapse(pr: Project, query: str, clips: list[dict], allc: list[dict],
                   segs=None) -> dict:
    """The time-lapse that was running while the matching work was filmed (by clock time,
    never by name)."""
    tls = [(c, timelapse_span(c)) for c in allc]
    tls = [(c, s) for c, s in tls if s]
    if not tls:
        raise SystemExit("No time-lapse found in this project. (A time-lapse is a clip with no "
                         "sound whose real-time span is much longer than its length.)")
    if segs is None:
        segs = candidates(pr, query, [c for c in clips if not timelapse_span(c)])

    def covered(span):
        a, b, _ = span
        tot = 0.0
        for s in segs:
            t0 = real_start(s["info"]) or 0
            tot += max(0.0, min(b, t0 + s["end"]) - max(a, t0 + s["start"]))
        return tot
    best, span = max(tls, key=lambda cs: covered(cs[1]))
    if covered(span) <= 0:
        raise SystemExit("No time-lapse was running while the matching work was filmed.")
    return best


TOOL_KINDS = {
    "drill": re.compile(r"\b(drill\w*|pilot hole\w*|pre-?drill\w*|bor(e|ing))\b", re.I),
    "saw": re.compile(r"\b(saw\w*|cut\w*|circular|mitre|miter|jigsaw)\b", re.I),
    "grind": re.compile(r"\b(grind\w*|angle grinder|cut-?off)\b", re.I),
    "sand": re.compile(r"\b(sand\w*|orbital)\b", re.I),
}


def tool_kinds(text: str) -> set[str]:
    return {k for k, rx in TOOL_KINDS.items() if rx.search(text)}


SCREW_WORDS = re.compile(r"\b(screw\w*|fasten\w*|impact driver|driv(e|es|ing) (in )?screws)\b", re.I)
DRILL_WORDS = re.compile(r"\b(drill\w*|pilot hole\w*|pre-?drill\w*|bor(e|ing))\b", re.I)


def sound_refs(pr: Project) -> dict:
    """Example sounds marked with `ft hits --mark`, by kind: {kind: [{file, t, emb}]}."""
    return read_json(pr.dir / ("sound_refs-lite.json" if pr.engine == "lite" else "sound_refs.json")) or {}


def _load_hits(pr: Project, info: dict, compute: bool = True):
    """(bursts, fingerprints) for one clip, worked out once (hits.json + hits_emb.npy)."""
    from . import hits
    d = pr.clip_dir(info["id"])
    suffix = "-lite" if pr.engine == "lite" else ""
    version = hits.VERSION if suffix else hits.FULL_VERSION
    path = d / f"hits{suffix}.json"
    cache = read_json(path)
    embf = d / f"hits_emb{suffix}.npy"
    if cache and cache.get("v") == version and embf.exists():
        return cache["bursts"], np.load(embf)
    if not compute:
        return None, None
    print(f"  listening for tool sounds: {info['file']}")
    bursts, emb = hits.find(d / "audio.wav", pr.engine)
    if emb is not None:                                 # don't cache the no-model fallback
        np.save(embf, emb)
        write_json(path, {"v": version, "bursts": bursts})
    return bursts, emb


def _fits(text: str, kind: str) -> bool:
    """Gemini's description doesn't contradict the tool asked for. A drill example may
    have no tool named; a saw (etc.) example must be described as one."""
    seen = tool_kinds(text)
    return (not seen or kind in seen) if kind == "drill" else kind in seen


def auto_refs(pr: Project, kind: str, clips: list[dict]) -> tuple[np.ndarray | None, list[str]]:
    """Example sounds of `kind`, found without anyone marking them: sure hits by the plain
    loud-and-high-pitched test whose description fits. Taken from these clips, plus any
    other clip in the project already listened to. Marked examples (sound_refs.json) win."""
    from . import hits
    marked = sound_refs(pr).get(kind)
    if marked:
        return np.array([r["emb"] for r in marked], dtype=np.float32), ["(marked by hand)"]
    ids = {c["id"] for c in clips}
    pool = clips + [c for c in pr.indexed() if c["id"] not in ids]
    refs, where = [], []
    for info in pool:
        if not info.get("has_audio") or timelapse_span(info):
            continue
        bursts, emb = _load_hits(pr, info, compute=info["id"] in ids)
        if emb is None or len(emb) != len(bursts):
            continue
        segs = _segments(pr, info)
        for k, h in enumerate(bursts):
            if not hits.is_seed(h):
                continue
            text = " ".join(s["text"] for s in segs if s["start"] <= h["start"] < s["end"])
            if _fits(text, kind):
                refs.append(emb[k])
                m, sec = divmod(h["start"], 60)
                where.append(f"{info['file']} {int(m)}:{sec:04.1f}")
    return (np.array(refs, dtype=np.float32) if refs else None), where


def hit_bursts(pr: Project, info: dict, kind: str | None = None,
               refs: np.ndarray | None = None) -> list[dict]:
    """Loud moments for one clip. With example sounds, each gets 'like' (how alike to the
    closest example) and 'like_cut' (the pass mark)."""
    from . import hits
    bursts, emb = _load_hits(pr, info)
    if kind and refs is None:
        refs, _ = auto_refs(pr, kind, [info])
    if refs is not None and len(refs) and emb is not None and len(emb) == len(bursts):
        sim = hits.like(emb, refs)
        cut = hits.like_cut(refs, sim)
        for b_, v in zip(bursts, sim):
            b_["like"], b_["like_cut"] = round(float(v), 3), round(cut, 3)
    return bursts


def hit_embeddings(pr: Project, info: dict):
    f = pr.clip_dir(info["id"]) / "hits_emb.npy"
    return np.load(f) if f.exists() else None


def drill_hits(pr: Project, query: str, clips: list[dict], cut: float, total: float | None,
               include_screws: bool = False) -> tuple[list[dict], list[str]]:
    """One short cut per drill burst start: the bit going in, with its own sound."""
    from . import hits
    pre = 0.1                                       # a hair before the bite
    rows = []
    want = tool_kinds(query)
    kind = next(iter(sorted(want)), "drill")
    for info in clips:                      # listen to every clip first, so examples pool
        if not timelapse_span(info) and info.get("has_audio"):
            _load_hits(pr, info)
    refs, where = auto_refs(pr, kind, clips)
    notes_ex = ([f"Matched against {len(where)} sure {kind} sound(s) as examples."]
                if refs is not None else
                [f"No sure {kind} sounds to use as examples; went by the sound model alone."])
    for info in clips:
        if timelapse_span(info) or not info.get("has_audio"):
            continue
        bursts = hit_bursts(pr, info, kind, refs if refs is not None else np.zeros((0, 1)))
        segs = _segments(pr, info)
        t0 = real_start(info) or 0.0
        for b in bursts:
            if b["end"] - b["start"] < 0.5 or not b["clean_start"] or not hits.is_tool(b):
                continue
            if b.get("like") is None and want and b["kind"] in TOOL_KINDS and b["kind"] not in want:
                continue      # it sounds like a saw, and the request is for drilling
            text = " ".join(s["text"] for s in segs if s["start"] <= b["start"] < s["end"])
            seen = tool_kinds(text)
            if want and seen and not (want & seen):
                continue      # described as sawing, and the request is for drilling
            screw_words = bool(SCREW_WORDS.search(text)) and not DRILL_WORDS.search(text)
            screwing = b["impact"] or screw_words
            if screwing and not include_screws:
                continue
            sig = signals(pr, info)
            k = int(b["start"] / STEP)
            shk = np.array(sig["shake"][k:k + 3] or [0])
            foc = np.array(sig["focus"][k:k + 3] or [0])
            med_f = float(np.median(sig["focus"]) or 1)
            score = b["strength"] / 20 + 0.3 * min(1.5, float(foc.mean()) / med_f) - 0.3 * float(shk.mean())
            if b.get("like") is not None:
                score += 5 * (b["like"] - b["like_cut"])
            rows.append({"info": info, "start": max(0.0, b["start"] - pre), "dur": cut,
                         "speed": 1.0, "kind": "hit", "score": round(score, 2),
                         "real": t0 + b["start"], "screwing": screwing,
                         "why": (f"{b['like']:.2f} like your examples" if b.get("like") is not None
                                 else f"sounds like {b['kind']}"
                                 + (f" ({b['tool']:.0%})" if b.get("tool") is not None else ""))
                                + (", described as screwing"
                                                           if screw_words else "")})
    # the same moment heard by two cameras: keep the better one
    rows.sort(key=lambda r: -r["score"])
    kept = []
    for r in rows:
        if all(abs(r["real"] - k["real"]) > 1.5 for k in kept):
            kept.append(r)
    notes = notes_ex
    if total:
        n = max(1, int(round(total / cut)))
        if len(kept) > n:                           # spread across the job, best in each part
            kept.sort(key=lambda r: r["real"])
            edges = np.quantile([r["real"] for r in kept], np.linspace(0, 1, n + 1))
            edges[-1] += 1e-6
            pick = []
            for k in range(n):
                inbin = [r for r in kept if edges[k] <= r["real"] < edges[k + 1] and r not in pick]
                if inbin:
                    pick.append(max(inbin, key=lambda r: r["score"]))
            kept = pick
        elif len(kept) < n:
            notes.append(f"Found {len(kept)} drill hits; that makes {len(kept) * cut:.1f} s, "
                         f"short of {total:.0f} s.")
    kept.sort(key=lambda r: r["real"])
    if not include_screws:
        notes.append("Screwing (impact-driver rhythm, or described as screwing) left out; "
                     "add --with-screws to include it.")
    return kept, notes


def tool_cuts(pr, query, clips, total, segs=None, exclude=None, after=None):
    """A TOOLCUTS line: short cuts that each start as a tool bites, with its own sound, from
    the footage that matched the line (Gemini-checked when there is a check). Which tool
    comes from the line's words (drill, saw, grind, sand); none named = any tool."""
    if segs is not None:
        ids = {s["info"]["id"] for s in segs}
        pool = [c for c in clips if c["id"] in ids]
    else:
        pool = [c for c in clips if not timelapse_span(c)]
    tool_cut = cut_setting(pr, "tool_cut", TOOL_CUT)
    rows, notes = drill_hits(pr, query, pool, tool_cut, None)
    exclude = exclude or []
    rows = [r for r in rows if not any(e[0] == r["info"]["id"] and r["start"] < e[2]
                                       and r["start"] + r["dur"] > e[1] for e in exclude)]
    n = max(1, int(round(total / tool_cut)))
    if segs is not None:
        inside = [r for r in rows if any(s["info"]["id"] == r["info"]["id"]
                                         and s["start"] <= r["start"] < s["end"] for s in segs)]
        if len(inside) >= max(1, n // 2) or not rows:
            rows = inside
        else:
            notes.append("few tool sounds in the matched stretches, so other parts of the "
                         "same clips are used too")
    if after is not None:
        later = [r for r in rows if r["real"] >= after]
        if len(later) >= max(1, n // 2):
            rows = later
    if not rows:
        pieces, more = work_montage(pr, query, clips, total, cut_setting(pr, "montage_cut", 1.5),
                                    "trim", segs, exclude, after)
        return pieces, ["no clear tool sounds in this footage, so it's a normal montage"] + more
    if len(rows) > n:                    # spread across the job, best in each part
        rows.sort(key=lambda r: r["real"])
        edges = np.quantile([r["real"] for r in rows], np.linspace(0, 1, n + 1))
        edges[-1] += 1e-6
        pick = []
        for k in range(n):
            inbin = [r for r in rows if edges[k] <= r["real"] < edges[k + 1]]
            if inbin:
                pick.append(max(inbin, key=lambda r: r["score"]))
        rows = pick
    elif len(rows) < n:
        notes.append(f"found {len(rows)} tool cuts, {len(rows) * tool_cut:.0f}s of the {total:.0f}s")
    rows.sort(key=lambda r: r["real"])
    for r in rows:
        r["kind"] = "cut"
    notes.append(f"{len(rows)} tool cuts")
    return rows, notes


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "montage"


def run(pr: Project, query: str, clips_glob: str | None, total: float, cut: float,
        style: str, timelapse: str | None, inserts: int, insert_len: float,
        no_render: bool = False, include_screws: bool = False) -> None:
    allc = pr.indexed()
    clips = [c for c in allc if not clips_glob or fnmatch.fnmatch(c["file"].lower(),
                                                                   clips_glob.lower())]
    if not clips:
        raise SystemExit(f"No indexed clips match {clips_glob!r}.")
    if timelapse:
        if timelapse == "auto":
            tl = pick_timelapse(pr, query, clips, allc)
        else:
            tls = [c for c in allc if fnmatch.fnmatch(c["file"].lower(), timelapse.lower())]
            if not tls:
                raise SystemExit(f"No indexed clip matches the time-lapse {timelapse!r}.")
            tl = tls[0]
        print(f"Time-lapse: {tl['file']}")
        pieces, notes = timelapse_with_inserts(pr, query, clips, tl, total, inserts,
                                               insert_len)
        kind = "timelapse-inserts"
    elif style in ("hits", "toolcuts"):
        pieces, notes = drill_hits(pr, query, clips, cut, total, include_screws)
        kind = "hits"
    else:
        pieces, notes = work_montage(pr, query, clips, total, cut, style)
        kind = f"montage-{style}"
    if not pieces:
        raise SystemExit("Nothing found to cut. " + " ".join(notes))
    out_dir = pr.dir / "exports"
    out_dir.mkdir(exist_ok=True)
    base = out_dir / f"{slug(query)}-{kind}"
    n = 2
    while any(base.with_suffix(ext).exists() for ext in (".mp4", ".otio", ".json")):
        base = out_dir / f"{slug(query)}-{kind}-{n}"      # keep earlier versions
        n += 1
    print(f"\n{'#':>2}  {'clip':30s} {'from':>7s} {'source':>6s} {'speed':>5s} {'on screen':>9s}  "
          f"{'filmed':8s} kind")
    t = 0.0
    for k, p in enumerate(pieces, 1):
        out_len = p["dur"] / p["speed"]
        when = f"{datetime.fromtimestamp(p['real']):%H:%M:%S}" if p.get("real") else ""
        extra = f"  ({'screwing, ' if p.get('screwing') else ''}{p['why']})" if p.get("why") else ""
        print(f"{k:>2}  {p['info']['file'][:30]:30s} {p['start']:6.1f}s {p['dur']:5.1f}s "
              f"{p['speed']:4.1f}x {t:5.1f}-{t + out_len:4.1f}  {when:8s} {p['kind']}{extra}")
        t += out_len
    for n in notes:
        print("Note:", n)
    print(f"Total {t:.1f} s")
    try:
        write_otio(pieces, base.with_suffix(".otio"), base.name, query)
    except ImportError:
        print("(.otio timeline skipped: run  .\\.venv\\Scripts\\python.exe -m pip install "
              "opentimelineio  to get it)")
    write_json(base.with_suffix(".json"), [{**{k: v for k, v in p.items() if k != "info"},
                                            "clip": p["info"]["id"], "file": p["info"]["file"]}
                                           for p in pieces])
    print(f"\nTimeline: {base.with_suffix('.otio')}")
    if not no_render:
        print("Rendering 1080p MP4 from the original files...")
        render_mp4(pieces, base.with_suffix(".mp4"), pr.cfg["index"].get("gpu_decode", True))
        print(f"Video:    {base.with_suffix('.mp4')}")
