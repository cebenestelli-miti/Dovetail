"""Gemini Flash. Sends a 480p copy only, once per clip, with a hard budget.

Before anything is sent, free local pre-checks (precheck.py) skip junk clips, describe
talking-head clips from the transcript, and cut long idle stretches. Batch mode sends
everything as one overnight job at half price."""
from __future__ import annotations

import json
import os
import threading
import time

from . import precheck
from .money import fmt
from .logschema import RESPONSE_SCHEMA, background, make_log, prompt
from .project import Progress, Project, read_json, write_json

TOKENS_PER_FRAME_LOW = 70       # per video frame at low media resolution (approx)
TOKENS_PER_SEC_AUDIO = 25
OUTPUT_ALLOWANCE = 2500         # tokens reserved per clip for the answer + thinking
TRIM_NOTE = ("\nQuiet stretches where nothing happened were cut out of this video, so it "
             "may jump. Give times as they appear in this video.")


class Ledger:
    """Running spend for this project, checked before every request."""

    def __init__(self, pr: Project):
        self.path = pr.dir / "gemini_spend.json"
        self.d = read_json(self.path) or {"spent_usd": 0.0, "requests": []}

    @property
    def spent(self) -> float:
        with self._lock:
            self.d = read_json(self.path) or self.d
            return self.d["spent_usd"]

    _lock = threading.RLock()

    def add(self, clip: str, usd: float, usage: dict) -> None:
        with self._lock:
            self.d = read_json(self.path) or self.d
            self.d["spent_usd"] = round(self.d["spent_usd"] + usd, 6)
            self.d["requests"].append({"clip": clip, "usd": round(usd, 6), "usage": usage,
                                       "at": time.strftime("%Y-%m-%d %H:%M:%S")})
            write_json(self.path, self.d)


def _prices(cfg, batch=False):
    g = cfg["gemini"]
    f = 0.5 if batch else 1.0
    return f * g["price_input_per_m"] / 1e6, f * g["price_output_per_m"] / 1e6


def plan(pr: Project, clips: list[dict], include_junk: bool = False) -> list[dict]:
    """What happens to each clip: send whole, send trimmed, describe locally, or skip."""
    out = []
    cfg = pr.cfg
    if include_junk:
        cfg = {**cfg, "precheck": {**cfg.get("precheck", {}), "junk": False}}
    for c in clips:
        p = {**precheck.analyze(pr, c), **precheck.decide(precheck.analyze(pr, c), cfg)}
        action = p["send"]
        secs = (0.0 if action.startswith("skip") else
                sum(b - a for a, b in p["keep"]) if action == "trim" else c["duration"])
        out.append({"info": c, "pre": p, "action": action, "seconds": secs})
    return out


def estimate(pr: Project, clips: list[dict], batch: bool = False,
             include_junk: bool = False) -> dict:
    fps = float(pr.cfg["gemini"].get("fps", 1))
    pin, pout = _prices(pr.cfg, batch)
    pl = plan(pr, clips, include_junk)
    send = [x for x in pl if not x["action"].startswith("skip")]
    tok = sum(x["seconds"] * (TOKENS_PER_FRAME_LOW * fps
                              + (TOKENS_PER_SEC_AUDIO if x["info"].get("has_audio") else 0)) + 600
              for x in send)
    usd = tok * pin + len(send) * OUTPUT_ALLOWANCE * pout
    return {"clips": len(clips), "sent": len(send),
            "junk": sum(x["action"] == "skip-junk" for x in pl),
            "talk": sum(x["action"] == "skip-talk" for x in pl),
            "trimmed": sum(x["action"] == "trim" for x in pl),
            "minutes": round(sum(c["duration"] for c in clips) / 60, 1),
            "sent_minutes": round(sum(x["seconds"] for x in send) / 60, 1),
            "input_tokens": int(tok), "usd": round(usd, 3)}


def _client():
    from .engine import api_key
    if not api_key():
        raise SystemExit("No Gemini key. Run in PowerShell:  setx GEMINI_API_KEY \"your-key\"  "
                         "then open a new window.")
    from google import genai
    try:
        return genai.Client(api_key=api_key())
    except Exception:
        raise RuntimeError("Could not start Gemini client.") from None


def _config(types, g, thinking=True, as_dict=False, lite=False):
    schema = RESPONSE_SCHEMA
    if lite:
        schema = {**schema, "properties": {**schema["properties"], "transcript": {
            "type": "array", "items": {"type": "object", "properties": {
                "start": {"type": "number"}, "end": {"type": "number"}, "text": {"type": "string"}},
                "required": ["start", "end", "text"]}}},
            "required": schema["required"] + ["transcript"]}

    res = {"low": "MEDIA_RESOLUTION_LOW", "medium": "MEDIA_RESOLUTION_MEDIUM",
           "high": "MEDIA_RESOLUTION_HIGH"}[g.get("media_resolution", "low")]
    kw = dict(response_mime_type="application/json", response_json_schema=schema,
              media_resolution=res, temperature=0)
    if thinking:
        kw["thinking_config"] = {"thinking_level": "low"}
    return kw if as_dict else types.GenerateContentConfig(**kw)


def _finish(pr, led, x, raw: dict, usage: dict, usd: float, t0: float, model: str,
            batch: bool) -> dict:
    """Turn Gemini's answer into the shared log, with times mapped back if trimmed."""
    info, keep = x["info"], x["pre"]["keep"]
    if x["action"] == "trim":
        for s in raw.get("segments") or []:
            try:
                s["start"] = precheck.to_original(float(s["start"]), keep)
                s["end"] = precheck.to_original(float(s["end"]), keep)
            except (TypeError, ValueError, KeyError):
                pass
    if "transcript" in raw:
        target = pr.clip_dir(info["id"]) / "transcript.json"
        if not target.exists():
            segments = []
            for s in raw["transcript"]:
                try:
                    a, b = float(s["start"]), float(s["end"])
                    if x["action"] == "trim":
                        a, b = precheck.to_original(a, keep), precheck.to_original(b, keep)
                    a, b = max(0, a), min(info["duration"], b)
                    text = s["text"].strip()
                    if b > a and text:
                        segments.append({"start": round(a, 2), "end": round(b, 2), "text": text})
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
            write_json(target, {"source": "gemini", "segments": segments})
    first = not pr.read_log(info["id"], "gemini")       # described for the first time
    log = make_log(info, "gemini", raw, time.time() - t0, model=model, cost_usd=round(usd, 5),
                   usage=usage, batch=batch, sent=x["action"],
                   described=keep if x["action"] == "trim" else [[0.0, info["duration"]]])
    pr.write_log(info["id"], "gemini", log)
    if first and log.get("name"):
        from .library import rename_to_description
        rename_to_description(pr, info, log["name"])
    return log


def _segments_wanted(seconds: float) -> int:
    """Fewest segments a sensible answer has: about one per two minutes past the first."""
    return 1 if seconds < 180 else int(seconds // 120)


def _prepare(pr, client, types, g, x):
    """Upload what Gemini should see for one clip and build its request contents."""
    info = x["info"]
    d = pr.clip_dir(info["id"])
    path = (precheck.make_trimmed(pr, info, x["pre"]["keep"]) if x["action"] == "trim"
            else d / "proxy.mp4")
    f = client.files.upload(file=str(path))
    if x["action"] == "trim":
        path.unlink(missing_ok=True)           # only needed for the upload
    while f.state and f.state.name == "PROCESSING":
        time.sleep(2)
        f = client.files.get(name=f.name)
    if f.state and f.state.name == "FAILED":
        raise RuntimeError("Google could not process the file")
    text = prompt(info.get("has_audio", False)) + (
        f"\nThe clip is {x['seconds']:.1f} s long." + (TRIM_NOTE if x["action"] == "trim" else "")
        + background(pr.script_text()))
    if pr.engine == "lite":
        text += "\nTranscribe only audible speech verbatim in transcript: start/end seconds in the uploaded clip, text. Empty list if no speech. Do not infer speech from the background script."
    part = types.Part(file_data=types.FileData(file_uri=f.uri, mime_type=f.mime_type),
                      video_metadata=types.VideoMetadata(fps=float(g.get("fps", 1))))
    contents = [types.Content(role="user", parts=[part, types.Part(text=text)])]
    return f, contents


def run(pr: Project, redo: bool = False, limit: int | None = None, yes: bool = False,
        only: list[str] | None = None, batch: bool | None = None,
        include_junk: bool = False) -> None:
    if pr.cfg["project"].get("local_only"):
        raise SystemExit("This project is set to local only; Gemini is switched off for it.")
    g = pr.cfg["gemini"]
    batch = bool(g.get("batch", False)) if batch is None else batch
    if (batch or pr.engine == "lite") and _pending_batch(pr):
        print("A batch is already waiting. Collecting it instead of sending a new one.")
        return collect(pr)
    clips = [i for i in pr.indexed() if (redo or not pr.read_log(i["id"], "gemini"))
             and (only is None or i["id"] in only)][: limit or None]
    if not clips:
        print("Gemini: nothing to do.")
        return
    print("Pre-checking clips (free, local)...")
    pl = plan(pr, clips, include_junk)
    est = estimate(pr, clips, batch, include_junk)
    led = Ledger(pr)
    left = g["budget_usd"] - led.spent

    # Talking-head clips: described from the transcript, nothing sent.
    for x in pl:
        if x["action"] == "skip-talk":
            pr.write_log(x["info"]["id"], "gemini", precheck.talk_log(pr, x["info"], x["pre"]))
        elif x["action"] == "skip-junk":
            print(f"  probably junk, not sent: {x['info']['file']} "
                  f"({', '.join(x['pre']['junk'])})")
    send = [x for x in pl if not x["action"].startswith("skip")]
    print(f"\nGemini {g['model']} {'(Batch, half price)' if batch else ''}: {est['minutes']} min "
          f"of footage in {est['clips']} clips.\n  Sending {est['sent_minutes']} min from "
          f"{est['sent']} clips ({est['trimmed']} trimmed). Not sent: {est['talk']} talking-head "
          f"(from transcript), {est['junk']} junk.")
    print(f"Estimated cost: {fmt(est['usd'])}   Spent so far: {fmt(led.spent)}   "
          f"Budget left: {fmt(left)}")
    if not send:
        return
    if est["usd"] > left:
        print("The estimate is over the budget left. It will stop when the budget runs out.")
    if not yes and input("Send these clips to Gemini? Type yes: ").strip().lower() != "yes":
        print("Cancelled; nothing sent.")
        return
    from google.genai import types
    client = _client()
    if batch:
        return _submit_batch(pr, client, types, g, send, led)

    pin, pout = _prices(pr.cfg)
    prog = Progress("gemini", len(send))
    stop = threading.Event()
    reserve = [0.0]                       # worst-case cost of requests still in flight

    def one(x):
        if stop.is_set():
            return
        info = x["info"]
        t0 = time.time()
        f, held = None, 0.0
        try:
            f, contents = _prepare(pr, client, types, g, x)
            counted = client.models.count_tokens(model=g["model"], contents=contents).total_tokens
            worst = counted * pin + OUTPUT_ALLOWANCE * pout
            with Ledger._lock:              # the budget counts what's already in flight
                if stop.is_set() or led.spent + reserve[0] + worst > g["budget_usd"]:
                    if not stop.is_set():
                        print(f"\nBudget stop: next clip could cost {fmt(worst, 3)}, "
                              f"{fmt(g['budget_usd'] - led.spent, 3)} left. Raise the spending "
                              "limit in Settings to continue.")
                    stop.set()
                    return
                reserve[0] += worst
                held = worst
            try:
                r = client.models.generate_content(model=g["model"], contents=contents,
                                                   config=_config(types, g, True, lite=pr.engine == "lite"))
            except Exception as e:
                if "thinking" not in str(e).lower():
                    raise
                r = client.models.generate_content(model=g["model"], contents=contents,
                                                   config=_config(types, g, False, lite=pr.engine == "lite"))
            um = r.usage_metadata
            usage = {"input": um.prompt_token_count or 0,
                     "output": (um.candidates_token_count or 0) + (um.thoughts_token_count or 0),
                     "counted_before": counted}
            usd = usage["input"] * pin + usage["output"] * pout
            with Ledger._lock:
                led.add(info["id"], usd, {**usage, "purpose": "description", "engine": pr.engine})
                reserve[0] -= held
                held = 0.0
            raw = json.loads(r.text)
            # Sometimes Gemini lumps a long clip into one or two segments, which makes it
            # unfindable by step. Ask once more, firmly, and keep the more detailed answer.
            n, want = len(raw.get("segments") or []), _segments_wanted(x["seconds"])
            if n < want:
                print(f"  {info['file']}: only {n} segment(s) for {x['seconds'] / 60:.1f} min; "
                      "asking again for more detail")
                again = contents + [types.Content(role="model", parts=[types.Part(text=r.text)]),
                                    types.Content(role="user", parts=[types.Part(text=(
                    f"That has only {n} segment(s) for {x['seconds'] / 60:.1f} minutes of "
                    "footage. Describe it again, starting a new segment every time the "
                    "activity, the step of the work, or the conversation changes, usually "
                    "every 10 to 60 seconds. Say when people stop to talk, joke or argue."))])]
                retry_count = client.models.count_tokens(model=g["model"], contents=again).total_tokens
                retry_worst = retry_count * pin + OUTPUT_ALLOWANCE * pout
                with Ledger._lock:
                    if led.spent + reserve[0] + retry_worst > g["budget_usd"]:
                        retry_worst = 0
                    reserve[0] += retry_worst
                    held = retry_worst
                if not held:
                    _finish(pr, led, x, raw, usage, usd, t0, g["model"], False)
                    prog.step(f"{info['file']}: kept first answer (budget limit)")
                    return
                r2 = client.models.generate_content(model=g["model"], contents=again,
                                                    config=_config(types, g, True, lite=pr.engine == "lite"))
                u2 = r2.usage_metadata
                usage = {"input": u2.prompt_token_count or 0,
                         "output": (u2.candidates_token_count or 0)
                         + (u2.thoughts_token_count or 0), "counted_before": counted,
                         "retry": True}
                usd = usage["input"] * pin + usage["output"] * pout
                with Ledger._lock:
                    led.add(info["id"], usd, {**usage, "purpose": "description", "engine": pr.engine})
                    reserve[0] -= held
                    held = 0.0
                raw2 = json.loads(r2.text)
                if len(raw2.get("segments") or []) > n:
                    raw = raw2
            with Ledger._lock:
                reserve[0] -= held
                held = 0.0
            log = _finish(pr, led, x, raw, usage, usd, t0, g["model"], False)
            note = f", {x['seconds'] / 60:.1f} of {info['duration'] / 60:.1f} min" \
                if x["action"] == "trim" else ""
            prog.step(f"{info['file']} -> {log['name']}  ({fmt(usd, 4)}{note}, "
                      f"total {fmt(led.spent, 3)})")
        except Exception as e:
            prog.step(f"{info['file']} FAILED: {type(e).__name__}")
        finally:
            if held:
                with Ledger._lock:
                    reserve[0] -= held
            if f is not None:
                try:
                    client.files.delete(name=f.name)
                except Exception:
                    pass

    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, int(g.get("parallel", 4)))   # clips sent at once (same cost, faster)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, send))
    print(f"Gemini spend for this project: {fmt(led.spent, 3)} of {fmt(g['budget_usd'])}")


# ---- Batch mode: one job, half price, answers within hours -------------
def _batch_path(pr):
    return pr.dir / "gemini_batch.json"


def _pending_batch(pr) -> dict | None:
    b = read_json(_batch_path(pr))
    return b if b and not b.get("collected") else None


def _submit_batch(pr, client, types, g, send, led):
    pin, pout = _prices(pr.cfg, batch=True)
    reqs, items, worst_total = [], {}, 0.0
    prog = Progress("upload", len(send))
    for x in send:
        info = x["info"]
        try:
            f, contents = _prepare(pr, client, types, g, x)
            counted = client.models.count_tokens(model=g["model"], contents=contents).total_tokens
        except Exception as e:
            prog.step(f"{info['file']} FAILED: {type(e).__name__}")
            continue
        worst = counted * pin + OUTPUT_ALLOWANCE * pout
        if led.spent + worst_total + worst > g["budget_usd"]:
            print(f"\nBudget stop at {info['file']}: the rest stays unsent. Raise budget_usd "
                  "to include it next time.")
            client.files.delete(name=f.name)
            break
        worst_total += worst
        reqs.append(types.InlinedRequest(contents=contents, metadata={"clip": info["id"]},
                                         config=_config(types, g, True, as_dict=True, lite=pr.engine == "lite")))
        items[info["id"]] = {"file": f.name, "action": x["action"], "counted": counted,
                             "keep": x["pre"]["keep"]}
        prog.step(f"{info['file']}  ({counted:,} tokens)")
    if not reqs:
        print("Nothing to send.")
        return
    job = client.batches.create(model=g["model"], src=reqs,
                                config={"display_name": f"footage-tool {pr.name}"})
    write_json(_batch_path(pr), {"job": job.name, "model": g["model"], "items": items,
                                 "submitted": time.strftime("%Y-%m-%d %H:%M"),
                                 "worst_usd": round(worst_total, 4), "engine": pr.engine, "collected": False})
    print(f"\nBatch sent: {len(reqs)} clips, at most {fmt(worst_total)}. Google usually "
          "finishes within a few hours (up to 24).")
    print("This window can wait for it, or close it and run later:  .\\ft vision gemini --collect")
    try:
        return collect(pr, wait=True)
    except KeyboardInterrupt:
        print("\nStopped waiting. The batch keeps going at Google. Collect it later with:  "
              ".\\ft vision gemini --collect")


def collect(pr: Project, wait: bool = False) -> None:
    b = _pending_batch(pr)
    if not b:
        print("No batch waiting.")
        return
    client = _client()
    done_states = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED",
                   "JOB_STATE_EXPIRED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
    while True:
        job = client.batches.get(name=b["job"])
        state = job.state.name if job.state else "?"
        if state in done_states:
            break
        if not wait:
            print(f"Batch still running ({state.replace('JOB_STATE_', '').lower()}), sent "
                  f"{b['submitted']}. Try again later.")
            return
        print(f"  {time.strftime('%H:%M')}  batch {state.replace('JOB_STATE_', '').lower()}; "
              "checking again in 2 min (Ctrl+C to stop waiting; it keeps going at Google)")
        time.sleep(120)

    led = Ledger(pr)
    pin, pout = _prices(pr.cfg, batch=True)
    index = {i["id"]: i for i in pr.indexed()}
    got = 0
    responses = (job.dest.inlined_responses if job.dest else None) or []
    for r in responses:
        cid = (r.metadata or {}).get("clip")
        it = b["items"].get(cid)
        info = index.get(cid)
        if not it or not info:
            continue
        if r.error or not r.response:
            print(f"  {info['file']}: failed at Google (API error)")
            continue
        um = r.response.usage_metadata
        usage = {"input": um.prompt_token_count or 0,
                 "output": (um.candidates_token_count or 0) + (um.thoughts_token_count or 0),
                 "counted_before": it["counted"]}
        usd = usage["input"] * pin + usage["output"] * pout
        led.add(cid, usd, {**usage, "purpose": "description", "engine": b.get("engine", pr.engine)})
        x = {"info": info, "action": it["action"], "pre": {"keep": it["keep"]},
             "engine": b.get("engine", "full")}
        try:
            log = _finish(pr, led, x, json.loads(r.response.text), usage, usd, time.time(),
                          b["model"], True)
            got += 1
            print(f"  {info['file']} -> {log['name']}  ({fmt(usd, 4)})")
        except Exception as e:
            print(f"  {info['file']}: could not read the answer ({type(e).__name__})")
    for it in b["items"].values():
        try:
            client.files.delete(name=it["file"])
        except Exception:
            pass
    b["collected"] = True
    b["state"] = state
    write_json(_batch_path(pr), b)
    print(f"Batch {state.replace('JOB_STATE_', '').lower()}: {got} of {len(b['items'])} clips "
          f"logged. Gemini spend for this project: {fmt(led.spent, 3)}")
