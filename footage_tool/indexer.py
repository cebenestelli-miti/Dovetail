"""Step 1a: run every clip through FFmpeg once, measure quality, transcribe speech."""
from __future__ import annotations

import time
import traceback
from pathlib import Path

from . import media, quality
from .project import Progress, Project, read_json, write_json


def index_all(pr: Project, limit: int | None = None, redo: bool = False,
              recheck_rotation: bool = False, only: set[str] | None = None) -> None:
    """Index new clips. With only, just those clip ids (e.g. after turning one), leaving the
    rest alone, so it can run while processing goes on."""
    if pr.engine == "lite" and pr.cfg["project"].get("local_only"):
        raise SystemExit("Lite needs Gemini. Select Full for local-only projects.")
    cfg = pr.cfg["index"]
    gpu = bool(cfg.get("gpu_decode", True))
    fps = float(cfg.get("frames_per_second", 2))
    files = pr.source_files()[: limit or None]
    print(f"{len(files)} clips in {pr.footage}  |  GPU decode: {gpu and media.has_cuda_decode()}"
          f"  |  NVENC: {media.has_nvenc()}")
    prog = Progress("index", len(files))
    failed = []
    from .library import id_for, known_ids
    by_path, by_size = known_ids(pr)
    jobs = [(src, *id_for(src, by_path, by_size)) for src in files]   # ids first, in order
    if only is not None:
        jobs = [j for j in jobs if j[1] in only]
        prog.total = len(jobs)

    def one(src, cid, moved):
        d = pr.clip_dir(cid)
        info = read_json(d / "info.json") or {}
        if moved or (info.get("source") and str(Path(info["source"])).lower() != str(src).lower()):
            info.update(source=str(src), file=src.name)    # renamed or moved: same clip
            write_json(d / "info.json", info)
        unchecked = (recheck_rotation and info.get("indexed") and info.get("tag_rotation", 1)
                     and ((info.get("rotation_check") or {}).get("by") not in
                          ("gemini", "qwen", "unsure")
                          or (info.get("rotation_check") or {}).get("v") != 2)
                     and info.get("rotation_check", {}).get("by") != "hand"
                     and not (read_json(pr.dir / "rotation_overrides.json") or {}).get(cid)
                     and any(a.lower() in (info.get("software") or "").lower()
                             for a in media.IGNORE_ROTATION_FROM))
        if info.get("indexed") and not redo and not unchecked:
            prog.step(f"{src.name} (done before)")
            return
        t0 = time.time()
        try:
            info = {"id": cid, "source": str(src), "file": src.name, **media.probe(src)}
            ov = (read_json(pr.dir / "rotation_overrides.json") or {}).get(cid)
            if ov is not None:              # turned by hand with  ft rotate
                info.update(rotation_override=ov, ignore_rotation=False, rotation=ov)
                w, h = info["coded_size"]
                if abs(ov) % 180 == 90:
                    w, h = h, w
                info["width"], info["height"] = w, h
            if info["duration"] < 0.3:
                raise RuntimeError("clip too short to use")
            proxy = d / "proxy.mp4"
            ph = int(cfg.get("proxy_height", 480))
            media.make_proxy(src, proxy, info, ph, gpu)
            pd = media.proxy_duration(proxy)
            info["proxy_duration"] = pd
            info["timing_ok"] = abs(pd - info["duration"]) < max(0.5, 0.01 * info["duration"])
            pinfo = {**info, "width": media._even(info["width"] * ph / info["height"]),
                     "height": media._even(ph), "hdr": False}
            times = media.extract_frames(proxy, d / "frames", fps)
            if info.get("ignore_rotation") and info.get("rotation_override") is None:
                # The app's rotation tag can't be trusted: ask which way up the picture is.
                from .orientation import decide
                dc = decide(pr, sorted((d / "frames").glob("*.jpg")), info["tag_rotation"], cid)
                info["rotation_check"] = dc
                if dc["turn"]:
                    turn = dc["turn"]
                    info.update(rotation_override=turn, ignore_rotation=False, rotation=turn)
                    w, h = info["coded_size"]
                    info["width"], info["height"] = (h, w) if abs(turn) % 180 == 90 else (w, h)
                    media.make_proxy(src, proxy, info, ph, gpu)
                    info["proxy_duration"] = media.proxy_duration(proxy)
                    pinfo = {**info, "width": media._even(info["width"] * ph / info["height"]),
                             "height": media._even(ph), "hdr": False}
                    times = media.extract_frames(proxy, d / "frames", fps)
                if dc["by"] == "unsure":
                    print("    which way up: can't tell, kept as it is. Check it; if it's "
                          "sideways use  .\\ft rotate \"<name>\" --by 90")
                else:
                    turned = f"turned {dc['turn']}{chr(176)}" if dc["turn"] else "as stored"
                    print(f"    which way up: {turned} (decided by {dc['by']})")
            info["frame_times"] = times
            if info["has_audio"]:
                media.extract_audio(src, d / "audio.wav", gpu)
            q = {"focus_exposure": quality.focus_exposure(src, info, fps, gpu),
                 "shake": quality.shake(proxy, pinfo),
                 "loudness": quality.loudness(d / "audio.wav")}
            write_json(d / "quality.json", q)
            info["quality"] = quality.summary(q)
            quality.contact_sheet(sorted((d / "frames").glob("*.jpg")), times, d / "sheet.jpg")
            old = read_json(d / "info.json") or {}
            turned = ("width" in old and (old.get("width"), old.get("height"))
                      != (info["width"], info["height"]))
            if turned and (d / "logs").exists():
                import shutil
                stash = d / "logs_before_reindex"
                shutil.rmtree(stash, ignore_errors=True)
                (d / "logs").rename(stash)      # those answers came from a sideways picture
            for stale in ("signals.json", "precheck.json", "precheck-lite.json", "clip_embeddings.npy"):
                (d / stale).unlink(missing_ok=True)
            info["index_seconds"] = round(time.time() - t0, 1)
            info["indexed"] = True
            info["engine"] = pr.engine
            write_json(d / "info.json", info)
            note = "" if info["timing_ok"] else "  (!) proxy length differs from original"
            prog.step(src.name + note)
        except Exception as e:  # keep going; report at the end
            failed.append((src.name, str(e)))
            write_json(d / "info.json", {"id": cid, "source": str(src), "file": src.name,
                                         "indexed": False, "error": str(e),
                                         "trace": traceback.format_exc()[-1500:]})
            prog.step(f"{src.name} FAILED: {e}")

    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, int(cfg.get("workers", 3)))      # clips worked on at once
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda j: one(*j), jobs))
    if failed:
        print(f"\n{len(failed)} clip(s) failed (others are fine):")
        for n, e in failed:
            print(f"  {n}: {e[:200]}")
    meta = read_json(pr.dir / "project.json") or {}
    if not meta.get("engine"):
        meta["engine"] = pr.engine if not any(i.get("engine", "full") != pr.engine for i in pr.indexed()) else "full"
    meta["last_engine"] = pr.engine
    write_json(pr.dir / "project.json", meta)
    if only is None:                   # turning a clip doesn't change what's said in it
        transcribe_all(pr, redo=redo)


def transcribe_all(pr: Project, redo: bool = False) -> None:
    if pr.engine == "lite":
        return
    todo = [i for i in pr.indexed() if i.get("has_audio")
            and (redo or not (Path(pr.clip_dir(i["id"])) / "transcript.json").exists())]
    if not todo:
        return
    _cuda_dlls()
    from faster_whisper import WhisperModel
    wc = pr.cfg["whisper"]

    def load(gpu):
        if gpu:
            return WhisperModel(wc["model"], device="cuda", compute_type="float16")
        return WhisperModel(wc["model"], device="cpu", compute_type="int8")
    try:
        model, gpu = load(True), True
    except Exception:
        model, gpu = load(False), False
    print(f"\nTranscribing {len(todo)} clips with Whisper {wc['model']} on "
          f"{'GPU' if gpu else 'CPU (slow)'}")
    prog = Progress("speech", len(todo))

    def transcribe(m, wav):
        # Hand Whisper the samples directly (our WAV is already 16 kHz mono), so it
        # never needs its own audio decoder (PyAV), which breaks between versions.
        import wave

        import numpy as np
        with wave.open(wav) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if audio.size < 1600:
            return []
        segs, _ = m.transcribe(audio, language=wc.get("language") or None,
                               vad_filter=True, beam_size=5)
        return [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
                for s in segs if s.no_speech_prob < 0.7 and s.text.strip()]
    for info in todo:
        d = pr.clip_dir(info["id"])
        t0 = time.time()
        try:
            out = transcribe(model, str(d / "audio.wav"))
        except Exception as e:  # usually missing CUDA libraries: carry on on the CPU
            if not gpu:
                raise
            print(f"  GPU speech failed ({str(e)[:80]}); switching to CPU")
            model, gpu = load(False), False
            out = transcribe(model, str(d / "audio.wav"))
        write_json(d / "transcript.json", {"segments": out,
                                           "seconds": round(time.time() - t0, 1)})
        prog.step(f"{info['file']}  ({len(out)} lines)")
    del model
    _free_gpu()


def _free_gpu():
    try:
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def _cuda_dlls():
    """On Windows, let faster-whisper use the CUDA libraries that ship inside PyTorch."""
    import os
    import sys
    if sys.platform != "win32":
        return
    try:
        import torch
        lib = Path(torch.__file__).parent / "lib"
        os.add_dll_directory(str(lib))
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass
