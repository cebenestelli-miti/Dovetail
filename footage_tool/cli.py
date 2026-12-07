"""Command line:  ft ui | ft run | ft vision gemini | ft script | ft montage | ft status (ft -h for all)"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

from .project import BACKENDS, Project


def cmd_check(pr: Project, a) -> None:
    from . import media

    def line(ok, what, hint=""):
        print(f"  [{'ok' if ok else '--'}] {what}" + (f"   -> {hint}" if hint and not ok else ""))
    print("Checking setup\n")
    ff = bool(shutil.which("ffmpeg"))
    line(ff, "FFmpeg", "winget install Gyan.FFmpeg, then open a new PowerShell window")
    if ff:
        line(media.has_cuda_decode(), "FFmpeg GPU decoding (NVDEC)", "update the NVIDIA driver")
        line(media.has_nvenc(), "FFmpeg GPU encoding (NVENC)", "falls back to CPU encoding")
    try:
        if pr.engine == "lite":
            raise ImportError
        import torch
        cuda = torch.cuda.is_available()
        line(cuda, f"PyTorch {torch.__version__} sees the GPU"
             + (f" ({torch.cuda.get_device_name(0)})" if cuda else ""), "re-run setup.ps1")
    except ImportError:
        if pr.engine == "full":
            line(False, "PyTorch", "re-run setup.ps1")
    for mod in (("open_clip", "faster_whisper", "sentence_transformers") if pr.engine == "full" else ()) + ("fastapi", "google.genai"):
        try:
            __import__(mod)
            line(True, mod)
        except ImportError:
            line(False, mod, "re-run setup.ps1")
    if pr.engine == "full":
        from .vision_qwen import check
        q = check(pr.cfg)
        line(q == "ok", f"Ollama + {pr.cfg['qwen']['model']}", q)
    from .engine import api_key
    key = bool(api_key())
    line(key, "Gemini key set (key itself not shown)", 'setx GEMINI_API_KEY "your-key"')
    try:
        files = pr.source_files()
        gb = sum(f.stat().st_size for f in files) / 1e9
        line(bool(files), f"Footage: {len(files)} clips, {gb:.1f} GB in {pr.footage}",
             "copy clips into the footage folder")
    except SystemExit as e:
        line(False, "Footage folder", str(e))
    sl = pr.shotlist_path()
    print(f"  [{'ok' if sl else '  '}] Shot list {'found: ' + str(sl) if sl else '(optional) not found'}")


def cmd_index(pr, a):
    from .indexer import index_all
    index_all(pr, limit=a.limit, redo=a.redo, recheck_rotation=a.recheck_rotation)


def cmd_vision(pr, a):
    if pr.engine == "lite" and a.backend != "gemini":
        raise SystemExit("Select Full to use local vision models.")
    if a.backend == "clip":
        from .vision_clip import run
        run(pr, redo=a.redo, limit=a.limit)
    elif a.backend in ("qwen", "qwen3"):
        from .vision_qwen import run
        run(pr, redo=a.redo, limit=a.limit, name=a.backend)
    else:
        from . import vision_gemini as g
        if a.collect:
            g.collect(pr, wait=a.wait)
            return
        batch = True if a.batch else False if a.now else None
        if a.estimate:
            clips = [i for i in pr.indexed() if a.redo or not pr.read_log(i["id"], "gemini")]
            use_batch = batch if batch is not None else bool(pr.cfg["gemini"].get("batch"))
            e = g.estimate(pr, clips[: a.limit or None], use_batch, a.include_junk)
            print(f"{e['clips']} clips, {e['minutes']} min of footage. Would send "
                  f"{e['sent_minutes']} min from {e['sent']} clips ({e['trimmed']} trimmed); "
                  f"{e['talk']} talking-head from transcript, {e['junk']} junk skipped.")
            from .money import fmt
            print(f"~{e['input_tokens']:,} tokens, about {fmt(e['usd'])}"
                  f"{' (Batch, half price)' if use_batch else ''}")
            return
        only = None
        if getattr(a, "clips", None):
            import fnmatch
            only = [i["id"] for i in pr.indexed()
                    if fnmatch.fnmatch(i["file"].lower(), a.clips.lower())]
            if not only:
                raise SystemExit(f"No indexed clip matches {a.clips!r}.")
        g.run(pr, redo=a.redo, limit=a.limit, yes=a.yes, batch=batch, only=only,
              include_junk=a.include_junk)


def cmd_run(pr, a):
    """Everyday use: index new footage, then describe it (Gemini, or Qwen if local only)."""
    from .indexer import index_all
    index_all(pr, limit=a.limit)
    if pr.cfg["project"].get("local_only"):
        from . import vision_qwen
        print("\nProject is local only: describing with Qwen on this laptop.")
        vision_qwen.run(pr, limit=a.limit)
    else:
        from . import vision_gemini
        vision_gemini.run(pr, limit=a.limit, yes=a.yes, batch=False if a.now else None)
    print("\nDone.  .\\ft status  shows what's indexed and the Gemini spend.")


def cmd_precheck(pr, a):
    from . import precheck
    if a.redo:
        clips = pr.indexed()
        for n, i in enumerate(clips, 1):
            print(f"  checking {n}/{len(clips)}  {i['file']}", flush=True)
            precheck.analyze(pr, i, redo=True)
        print()
    precheck.report(pr)


def cmd_montage(pr, a):
    from .montage import run
    run(pr, a.request, a.clips, a.total, a.cut, a.style, a.timelapse, a.inserts,
        a.insert_len, no_render=a.no_render, include_screws=a.with_screws)


def _clock(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def cmd_shots(pr, a):
    """Everything the index knows about each clip, as text (or JSON) to hand to any AI,
    e.g. to update a script to match what was actually filmed."""
    import json
    from .project import read_json
    clips = [c for c in pr.indexed()
             if not a.clips or __import__("fnmatch").fnmatch(c["file"].lower(), a.clips.lower())]
    data = []
    for info in clips:
        log = pr.read_log(info["id"], "gemini") or pr.read_log(info["id"], "qwen") or {}
        tr = (read_json(pr.clip_dir(info["id"]) / "transcript.json") or {}).get("segments", [])
        data.append({
            "clip": info["file"], "recorded": info.get("created"),
            "duration_s": round(info["duration"], 1),
            "summary": ", ".join(v for v in [log.get("name"), log.get("setting"),
                                             log.get("framing") and f"mostly {log['framing']}"] if v),
            "shots": [{"start_s": round(x["start"], 1), "end_s": round(x["end"], 1),
                       "action": x.get("action", ""), "description": x.get("description", ""),
                       **({"framing": x["framing"]} if x.get("framing") else {})}
                      for x in log.get("segments", [])],
            **({"speech": [{"start_s": round(x["start"], 1), "text": x["text"].strip()}
                           for x in tr if x.get("text", "").strip()]} if a.speech else {}),
        })
    if a.json:
        text = json.dumps({"project": pr.name, "clips": data}, indent=1, ensure_ascii=False)
    else:
        lines = [f"Footage for project {pr.name}: {len(data)} clips, in filming order.",
                 "Times are minutes:seconds into each clip.", ""]
        for c in data:
            when = (c["recorded"] or "")[:16].replace("T", " ")
            lines.append(f"## {c['clip']}  ({_clock(c['duration_s'])} long{', filmed ' + when if when else ''})")
            if c["summary"]:
                lines.append(c["summary"])
            for x in c["shots"]:
                frame = f" [{x['framing']}]" if x.get("framing") else ""
                desc = f" - {x['description']}" if x["description"] else ""
                lines.append(f"- {_clock(x['start_s'])}-{_clock(x['end_s'])} {x['action']}{frame}{desc}")
            if not c["shots"]:
                lines.append("- (not described yet: run ft run)")
            for x in c.get("speech", []):
                lines.append(f'  said at {_clock(x["start_s"])}: "{x["text"]}"')
            lines.append("")
        text = "\n".join(lines)
    out = pr.dir / ("shots.json" if a.json else "shots.txt")
    out.write_text(text, encoding="utf-8")
    print(f"Saved {out}  ({len(data)} clips, about {len(text) // 4:,} tokens)")
    if a.copy:
        try:
            import subprocess
            subprocess.run(["clip"], input=text.encode("utf-16-le"), check=True)
            print("Copied to the clipboard: paste it into any AI.")
        except Exception as e:                                   # noqa: BLE001
            print(f"Couldn't copy to the clipboard ({e}); open the file instead.")


def cmd_ui(pr, a):
    from .ui import serve
    serve(pr, port=a.port, open_browser=not a.no_browser)


def cmd_script(pr, a):
    from pathlib import Path
    from .project import ROOT
    if a.instructions:
        doc = (ROOT / "SCRIPT_FORMAT.md").read_text(encoding="utf-8")
        import re
        m = re.search(r"\(copy everything between the lines\)\s*\n-{20,}\n(.*?)\n-{20,}", doc, re.S)
        text = m.group(1).strip() if m else doc
        print(text)
        try:
            import subprocess
            subprocess.run(["clip"], input=text.encode("utf-16-le"), check=True)
            print("\n(Copied to the clipboard: paste it into any AI, then your script.)")
        except Exception:                                        # noqa: BLE001
            pass
        return
    if not a.file:
        raise SystemExit("Give the script file, e.g.  .\\ft script my-script.txt  "
                         "(or  .\\ft script --instructions  for the AI instruction)")
    f = Path(a.file)
    if not f.exists():
        raise SystemExit(f"Script not found: {f}")
    from .scriptcut import run
    run(pr, f, a.clips, no_render=a.no_render)


def _mmss(v: str) -> float:
    parts = [float(p) for p in v.strip().split(":")]
    return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0]


def _mark(pr, info, times: list[str], kind: str) -> None:
    """Save the loud moments nearest these times as examples of `kind`."""
    from .montage import hit_bursts, hit_embeddings, sound_refs
    from .project import write_json
    bs = hit_bursts(pr, info)
    emb = hit_embeddings(pr, info)
    if emb is None:
        raise SystemExit("The sound model isn't available, so examples can't be marked.")
    refs = sound_refs(pr)
    for tv in times:
        t = _mmss(tv)
        k = min(range(len(bs)), key=lambda i: abs(bs[i]["start"] - t), default=None)
        if k is None or abs(bs[k]["start"] - t) > 2:
            print(f"  {tv}: no loud moment within 2 s, skipped")
            continue
        m, sec = divmod(bs[k]["start"], 60)
        refs.setdefault(kind, []).append({"file": info["file"], "t": bs[k]["start"],
                                          "emb": [round(float(v), 5) for v in emb[k]]})
        print(f"  marked {int(m)}:{sec:04.1f} as a {kind} example")
    write_json(pr.dir / ("sound_refs-lite.json" if pr.engine == "lite" else "sound_refs.json"), refs)
    print(f"  {len(refs.get(kind, []))} {kind} example(s) saved for this project")


def cmd_hits(pr, a):
    """What the tool-sound finder hears in each clip, before making a video of it."""
    import fnmatch
    from collections import Counter
    import numpy as np
    from . import hits
    from .montage import hit_bursts
    if a.unmark:
        from .montage import sound_refs
        from .project import write_json
        refs = sound_refs(pr)
        refs.pop(a.kind, None)
        write_json(pr.dir / ("sound_refs-lite.json" if pr.engine == "lite" else "sound_refs.json"), refs)
        print(f"Forgot the {a.kind} examples.")
        return
    clips = [c for c in pr.indexed() if fnmatch.fnmatch(c["file"].lower(), a.clips.lower())]
    if not clips:
        raise SystemExit(f"No indexed clips match {a.clips!r}.")
    for info in clips:
        if not info.get("has_audio"):
            print(f"{info['file']}: no sound")
            continue
        if a.why:
            if pr.engine == "lite":
                print("Sound model explanations require Full mode.")
                continue
            a0, a1 = (_mmss(v) for v in a.why.split("-"))
            print(f"{info['file']}, {a.why}: what the sound model thinks each loud moment is")
            hits.explain(pr.clip_dir(info["id"]) / "audio.wav", a0, a1)
            continue
        if a.redo:
            (pr.clip_dir(info["id"]) / ("hits-lite.json" if pr.engine == "lite" else "hits.json")).unlink(missing_ok=True)
        if a.mark:
            _mark(pr, info, a.mark, a.kind)
        from .montage import auto_refs, _load_hits
        _load_hits(pr, info)
        refs, where = auto_refs(pr, a.kind, [info])
        bs = hit_bursts(pr, info, a.kind, refs if refs is not None else np.zeros((0, 1)))
        tools = [b for b in bs if hits.is_tool(b)]
        if refs is not None:
            print(f"\n{info['file']}: {len(tools)} {a.kind} hits found "
                  f"(sound like the {len(where)} sure ones; pass mark {bs[0]['like_cut']:.2f})")
            print("  sure ones used as examples: " + ", ".join(w.split(" ")[-1] for w in where[:12])
                  + (" ..." if len(where) > 12 else ""))
        else:
            print(f"\n{info['file']}: no sure {a.kind} sounds to learn from; "
                  f"{len(tools)} by the sound model alone")
            print("  " + ", ".join(f"{k} {n}" for k, n in Counter(b["kind"] for b in tools).most_common()))
        if a.list:
            for b in bs:
                mark = ("SURE" if hits.is_seed(b) else "TOOL") if hits.is_tool(b) else "    "
                sure = f"{b['tool']:.0%}" if b.get("tool") is not None else "-"
                talk = f"{b['talk']:.0%}" if b.get("talk") is not None else "-"
                m, sec = divmod(b["start"], 60)
                lk = f"  like {b['like']:.2f}" if b.get("like") is not None else ""
                print(f"  {mark} {int(m):3d}:{sec:04.1f}  {b['end'] - b['start']:4.1f}s  "
                      f"{b['kind']:6s} tool {sure:>4} talk {talk:>4}{lk}"
                      f"{'  impact' if b['impact'] else ''}{'' if b['clean_start'] else '  (no quiet before)'}")


def cmd_rotate(pr, a):
    """Turn clips by hand when the automatic check gets one wrong."""
    import fnmatch
    from .project import read_json, write_json
    if a.check:
        return check_rotation(pr, a.clips or "*", a.with_model)
    if not a.clips:
        raise SystemExit("Say which clip, e.g.  .\\ft rotate \"fit end caps*\" --by 90")
    hits = [i for i in pr.indexed() if fnmatch.fnmatch(i["file"].lower(), a.clips.lower())]
    if not hits:
        raise SystemExit(f"No indexed clip matches {a.clips!r}.")
    path = pr.dir / "rotation_overrides.json"
    ov = read_json(path) or {}
    for i in hits:
        if a.by is None:
            ov.pop(i["id"], None)
            print(f"  {i['file']}: back to automatic")
        else:
            ov[i["id"]] = int(a.by) % 360 if int(a.by) % 360 <= 180 else int(a.by) % 360 - 360
            print(f"  {i['file']}: will be turned {ov[i['id']]} degrees anticlockwise")
        d = pr.clip_dir(i["id"])
        info = read_json(d / "info.json")
        info["indexed"] = False
        info["note"] = "re-index: rotated by hand"
        write_json(d / "info.json", info)
    write_json(path, ov)
    print("Re-indexing those clips now...")
    from .indexer import index_all
    index_all(pr, only={i["id"] for i in hits})
    print("If a clip changed shape, its old answers were set aside. Run  .\\ft run --now  to "
          "describe it again.")


def check_rotation(pr, pattern, model):
    """Dry run: what the which-way-up check would decide, without changing anything.
    Frames here are already shown the way the index has them, so 'as is' means the
    index agrees with the model."""
    import fnmatch
    from . import orientation
    order = (model,) if model else None
    print("Asking about each clip (nothing is changed)...\n")
    for i in pr.indexed():
        if not fnmatch.fnmatch(i["file"].lower(), pattern.lower()):
            continue
        frames = sorted(pr.clip_dir(i["id"]).joinpath("frames").glob("*.jpg"))
        dc = orientation.decide(pr, frames, 0, i["id"], order)
        verdict = ("can't tell" if dc["by"] == "unsure" else "looks right" if dc["turn"] == 0
                   else f"would turn {dc['turn']}\u00b0")
        print(f"  {i['file'][:34]:34s} {verdict:22s} ({dc['by']})")


def cmd_status(pr, a):
    files = pr.source_files()
    idx = pr.indexed()
    print(f"Project '{pr.name}': {len(files)} clips in footage, {len(idx)} indexed, "
          f"{sum(i['duration'] for i in idx) / 60:.1f} min")
    for b in BACKENDS:
        print(f"  {b:7s} {sum(1 for i in idx if pr.read_log(i['id'], b))} logged")
    from .project import read_json
    s = read_json(pr.dir / "gemini_spend.json")
    if s:
        from .money import fmt
        print(f"  Gemini spent: {fmt(s['spent_usd'], 3)} of {fmt(pr.cfg['gemini']['budget_usd'])}")
    unsure = [i for i in idx if (i.get("rotation_check") or {}).get("by") == "unsure"
              and i.get("rotation_override") is None]
    if unsure:
        print("  (!) Check which way up (the tool couldn't tell): "
              + ", ".join(i["file"] for i in unsure) + "   ->  .\\ft rotate \"<name>\" --by 90")
    bad = [i for i in idx if not i.get("timing_ok", True)]
    if bad:
        print(f"  (!) {len(bad)} proxies differ in length from the original: "
              + ", ".join(i["file"] for i in bad[:5]))


def cmd_models(pr: Project, a) -> None:
    from . import models
    if a.fetch:
        models.fetch()
        return
    st = models.status()
    print(f"NVIDIA card: {st['gpu'] or 'none found'}")
    print(f"Local models installed: {'yes' if st['installed'] else 'no'}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ft", description="Dovetail")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="check the setup")
    s = sub.add_parser("models", help="local AI models (Full mode)")
    s.add_argument("--fetch", action="store_true", help="download the model files now")
    s = sub.add_parser("run", help="everyday: index new footage, then describe it")
    s.add_argument("--limit", type=int, help="only the first N clips")
    s.add_argument("--now", action="store_true", help="skip Batch mode this time (full price, "
                                                      "answers straight away)")
    s.add_argument("--yes", action="store_true", help="don't ask before sending to Gemini")
    s = sub.add_parser("index", help="FFmpeg pass, quality scores, speech")
    s.add_argument("--limit", type=int)
    s.add_argument("--redo", action="store_true")
    s.add_argument("--recheck-rotation", action="store_true",
                   help="re-check which way up clips from apps with unreliable rotation tags are")
    s = sub.add_parser("vision", help="run one option")
    s.add_argument("backend", choices=BACKENDS)
    s.add_argument("--limit", type=int)
    s.add_argument("--redo", action="store_true")
    s.add_argument("--estimate", action="store_true", help="Gemini: show cost only")
    s.add_argument("--yes", action="store_true")
    s.add_argument("--batch", action="store_true", help="Gemini: one overnight job, half price")
    s.add_argument("--now", action="store_true", help="Gemini: skip Batch mode this time")
    s.add_argument("--collect", action="store_true", help="Gemini: fetch a finished batch")
    s.add_argument("--wait", action="store_true", help="with --collect: wait until it's done")
    s.add_argument("--include-junk", action="store_true", help="Gemini: send junk clips too")
    s.add_argument("--clips", help="Gemini: only clips whose file name matches, e.g. \"test flutes*\"")
    s = sub.add_parser("precheck", help="what would be sent to Gemini, trimmed or skipped")
    s.add_argument("--redo", action="store_true")
    s = sub.add_parser("montage", help="work montage or time-lapse with inserts")
    s.add_argument("request", help='what the montage is of, e.g. "drilling and screwing the mould"')
    s.add_argument("--clips", help="limit to clips whose file name matches (default: all clips, "
                                    "chosen by content)")
    s.add_argument("--total", type=float, default=20, help="total length in seconds")
    s.add_argument("--cut", type=float, default=1.5, help="seconds on screen per cut")
    s.add_argument("--style", choices=["trim", "speed", "mixed", "hits", "toolcuts"], default="mixed",
                   help="trim = real speed, speed = sped up 3x, mixed = alternate, "
                        "hits = just the drill going in, with its sound")
    s.add_argument("--with-screws", action="store_true", help="hits: include screwing too")
    s.add_argument("--timelapse", nargs="?", const="auto",
                   help="use a time-lapse as the backbone (found automatically by recording "
                        "time; or give a file name pattern)")
    s.add_argument("--inserts", type=int, default=3, help="real-speed inserts (time-lapse)")
    s.add_argument("--insert-len", type=float, default=2.0, help="seconds per insert")
    s.add_argument("--no-render", action="store_true", help="timeline only, skip the MP4")
    s = sub.add_parser("ui", help="open the Dovetail in your browser (Library and Script)")
    s.add_argument("--port", type=int, default=8766)
    s.add_argument("--no-browser", action="store_true", help="don't open the browser")
    s = sub.add_parser("script", help="a script in, a rough cut out (see SCRIPT_FORMAT.md)")
    s.add_argument("file", nargs="?", help="the script, as a .txt file")
    s.add_argument("--clips", help="only search clips whose file name matches")
    s.add_argument("--no-render", action="store_true", help="timeline and cut list only, no MP4")
    s.add_argument("--instructions", action="store_true",
                   help="show and copy the instruction to give any AI that writes or "
                        "converts the script")
    s = sub.add_parser("shots", help="what every clip shows, as text for any AI (e.g. to update a script)")
    s.add_argument("clips", nargs="?", help='limit to some clips, e.g. "install*"')
    s.add_argument("--copy", action="store_true", help="also copy it to the clipboard")
    s.add_argument("--speech", action="store_true", help="include what was said (Whisper)")
    s.add_argument("--json", action="store_true", help="JSON instead of plain text")
    s = sub.add_parser("hits", help="what tool sounds it hears in a clip (for --style hits)")
    s.add_argument("clips", nargs="?", default="*", help='which clip(s), e.g. "install all flutes 2*"')
    s.add_argument("--list", action="store_true", help="show every loud moment and its verdict")
    s.add_argument("--redo", action="store_true", help="listen again")
    s.add_argument("--mark", nargs="+", metavar="TIME",
                   help=argparse.SUPPRESS)
    s.add_argument("--as", dest="kind", default="drill",
                   help="what the marked examples are (default drill; e.g. saw, grind)")
    s.add_argument("--unmark", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--why", help='show the sound model\'s guesses for a time range, e.g. 28:30-29:30')
    s = sub.add_parser("rotate", help="turn a clip that's sideways or upside down")
    s.add_argument("clips", nargs="?", help='which clip(s), e.g. "fit end caps*"')
    s.add_argument("--check", action="store_true",
                   help="dry run: show what the which-way-up check thinks of each clip")
    s.add_argument("--with", dest="with_model", choices=["qwen", "gemini"],
                   help="with --check: ask only this model")
    s.add_argument("--by", type=int, help="degrees anticlockwise: 90, -90 (= clockwise) or 180. "
                                          "Leave out to go back to automatic.")
    sub.add_parser("status", help="what's done so far")
    a = p.parse_args(argv)
    pr = Project()
    try:
        {"check": cmd_check, "run": cmd_run, "index": cmd_index, "vision": cmd_vision,
         "precheck": cmd_precheck, "montage": cmd_montage, "rotate": cmd_rotate, "hits": cmd_hits, "shots": cmd_shots, "script": cmd_script, "ui": cmd_ui, "status": cmd_status, "models": cmd_models}[a.cmd](pr, a)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to carry on where it left off.")
        sys.exit(1)

    except Exception as e:
        from .engine import redact
        print(f"Stopped: {type(e).__name__}: {redact(e)}")
        sys.exit(1)
