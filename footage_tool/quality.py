"""Measured (not described) quality: focus, exposure, shake, loudness, contact sheet."""
from __future__ import annotations

import wave
from pathlib import Path

import cv2
import numpy as np

from . import media


def focus_exposure(src: Path, info: dict, fps: float, gpu: bool) -> dict:
    """From the ORIGINAL file. Focus = variance of the Laplacian (higher = sharper),
    on the whole frame and the centre. Only meaningful compared between takes."""
    t, f_all, f_mid, mean, hi, lo = [], [], [], [], [], []
    for ts, g in media.gray_frames(src, info, fps, 1280, gpu):
        h, w = g.shape
        mid = g[h // 5: h - h // 5, w // 5: w - w // 5]
        t.append(round(ts, 2))
        f_all.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        f_mid.append(float(cv2.Laplacian(mid, cv2.CV_64F).var()))
        mean.append(float(g.mean()))
        hi.append(float((g >= 250).mean()))
        lo.append(float((g <= 5).mean()))
    return {"t": t, "focus": _r(f_all), "focus_centre": _r(f_mid),
            "brightness": _r(mean), "clipped_high": _r(hi, 4), "clipped_low": _r(lo, 4)}


def shake(proxy: Path, info_proxy: dict, fps: float = 10) -> dict:
    """Global frame-to-frame motion from the proxy (exact same timing as the original).
    shake = jitter left after smoothing the camera path; motion = overall movement."""
    prev, dx, dy, t = None, [], [], []
    win = None
    for ts, g in media.gray_frames(proxy, info_proxy, fps, 320, False):
        f = g.astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(f.shape[::-1], cv2.CV_32F)
        if prev is not None:
            (x, y), _ = cv2.phaseCorrelate(prev, f, win)
            dx.append(x)
            dy.append(y)
            t.append(round(ts, 2))
        prev = f
    if len(dx) < 3:
        return {"t": t, "shake": [0.0] * len(t), "motion": [0.0] * len(t), "fps": fps}
    d = np.stack([dx, dy], 1)
    k = min(5, len(dx)) | 1 if len(dx) < 5 else 5    # very short clips: a shorter window
    k = min(k, len(dx))
    smooth = np.stack([np.convolve(d[:, i], np.ones(k) / k, mode="same") for i in range(2)], 1)
    jitter = np.linalg.norm(d - smooth, axis=1)
    motion = np.linalg.norm(smooth, axis=1)
    return {"t": t, "shake": _r(jitter, 3), "motion": _r(motion, 3), "fps": fps}


def loudness(wav: Path, hop_s: float = 0.25) -> dict:
    """RMS level in dBFS every 0.25 s (used later for tool-sound montages)."""
    try:
        with wave.open(str(wav)) as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    except (FileNotFoundError, wave.Error):
        return {"hop": hop_s, "db": []}
    hop = int(sr * hop_s)
    n = len(x) // hop
    if n == 0:
        return {"hop": hop_s, "db": []}
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10)
    return {"hop": hop_s, "db": _r(20 * np.log10(rms), 1)}


def summary(q: dict) -> dict:
    """One-line numbers per clip for the library and take ranking."""
    fe, sh = q.get("focus_exposure", {}), q.get("shake", {})

    def med(a):
        return round(float(np.median(a)), 2) if a else None

    def p90(a):
        return round(float(np.percentile(a, 90)), 2) if a else None
    return {"focus": med(fe.get("focus_centre")), "brightness": med(fe.get("brightness")),
            "clipped_high": med(fe.get("clipped_high")), "shake": p90(sh.get("shake")),
            "motion": med(sh.get("motion"))}


def contact_sheet(frames: list[Path], times: list[float], out: Path, n: int = 12) -> None:
    if not frames:
        return
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int)
    tiles = []
    for i in idx:
        im = cv2.imread(str(frames[i]))
        if im is None:
            continue
        im = cv2.resize(im, (int(im.shape[1] * 180 / im.shape[0]), 180))
        cv2.putText(im, f"{times[i]:.1f}s", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, f"{times[i]:.1f}s", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    if not tiles:
        return
    cols = 4 if tiles[0].shape[1] > tiles[0].shape[0] else 6
    tw = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 2, 2, 2, 2 + tw - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    blank = np.zeros_like(tiles[0])
    while len(tiles) % cols:
        tiles.append(blank)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def _r(a, nd=2):
    return [round(float(v), nd) for v in a]
