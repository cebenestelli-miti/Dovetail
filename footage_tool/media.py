"""Everything that touches FFmpeg. Originals are only ever read."""
from __future__ import annotations

import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}
IGNORE_ROTATION_FROM = ["Blackmagic Cam"]   # apps whose rotation tag is wrong


def _exe(name: str) -> str:
    p = shutil.which(name)
    if not p:
        raise SystemExit(f"{name} not found. Install FFmpeg (winget install Gyan.FFmpeg) "
                         "and open a new PowerShell window.")
    return p


def run(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")


@lru_cache
def has_cuda_decode() -> bool:
    try:
        return "cuda" in run([_exe("ffmpeg"), "-hide_banner", "-hwaccels"]).stdout
    except Exception:
        return False


@lru_cache
def has_nvenc() -> bool:
    r = run([_exe("ffmpeg"), "-hide_banner", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
             "-c:v", "h264_nvenc", "-f", "null", "-"])
    return r.returncode == 0


# ---- probe -------------------------------------------------------------
def _rate(s: str | None) -> float:
    try:
        a, b = (s or "0/1").split("/")
        return float(a) / float(b) if float(b) else 0.0
    except ValueError:
        return 0.0


def probe(src: Path) -> dict:
    r = run([_exe("ffprobe"), "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", str(src)])
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-400:])
    d = json.loads(r.stdout)
    fmt = d.get("format", {})
    v = next((s for s in d["streams"] if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    if v is None:
        raise RuntimeError("no video stream")
    a = next((s for s in d["streams"] if s.get("codec_type") == "audio"), None)

    tags = {k.lower(): val for k, val in (fmt.get("tags") or {}).items()}
    software = tags.get("com.apple.quicktime.software") or tags.get("software") or ""

    # Rotation, always as degrees ANTICLOCKWISE (the display-matrix convention). The old
    # "rotate" tag means clockwise, so it is flipped to match.
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"])))
    rot = rot or -int(v.get("tags", {}).get("rotate", 0) or 0)
    # Some apps tag upright footage as rotated (Blackmagic Camera on Android writes
    # rotate=90 on landscape clips). For those, ignore the tag: the picture is upright.
    ignore_rot = bool(rot) and any(s.lower() in software.lower() for s in IGNORE_ROTATION_FROM)
    tag_rot = rot
    if ignore_rot:
        rot = 0
    w, h = int(v["width"]), int(v["height"])
    coded = (w, h)
    if abs(rot) % 180 == 90:
        w, h = h, w

    created = (tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
               or v.get("tags", {}).get("creation_time"))
    avg, real = _rate(v.get("avg_frame_rate")), _rate(v.get("r_frame_rate"))
    duration = float(v.get("duration") or fmt.get("duration") or 0)
    return {
        "duration": duration,
        "start_time": float(v.get("start_time") or 0),
        "width": w, "height": h, "rotation": rot,
        "fps": round(avg or real, 3),
        "vfr": bool(avg and real and abs(avg - real) > 0.5),
        "codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"),
        "transfer": v.get("color_transfer"),
        "hdr": v.get("color_transfer") in HDR_TRANSFERS,
        "has_audio": a is not None,
        "created": created,
        "camera": tags.get("com.apple.quicktime.model") or tags.get("encoder") or "",
        "software": software,
        "ignore_rotation": ignore_rot,
        "tag_rotation": tag_rot,
        "coded_size": list(coded),
        "size_bytes": int(fmt.get("size") or src.stat().st_size),
    }


# ---- decoding helpers ------------------------------------------------
def _input(src: Path, gpu: bool, info: dict | None = None) -> list[str]:
    a = [_exe("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if gpu and has_cuda_decode():
        a += ["-hwaccel", "cuda"]
    a += rotation_args(info)
    return a + ["-i", str(src)]


def rotation_args(info: dict | None) -> list[str]:
    """Input options that make FFmpeg show the clip the right way up."""
    if not info:
        return []
    ov = info.get("rotation_override")
    if ov is not None:                      # set by hand with  ft rotate
        if not has_display_rotation():
            raise RuntimeError("turning a clip by hand needs FFmpeg 7 or newer")
        return ["-display_rotation:v:0", str(int(ov))]
    if info.get("ignore_rotation"):
        # FFmpeg 7+: override the rotation to 0. Older: switch auto-rotate off.
        return ["-display_rotation:v:0", "0"] if has_display_rotation() else ["-noautorotate"]
    return []


@lru_cache
def has_display_rotation() -> bool:
    return "display_rotation" in run([_exe("ffmpeg"), "-hide_banner", "-h", "full"]).stdout


def _tonemap(info: dict) -> str:
    if not info.get("hdr"):
        return ""
    return (",zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv")


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def _try(builders, label: str) -> None:
    """Run the first command that succeeds (GPU+tonemap, then simpler fallbacks)."""
    err = ""
    for args in builders:
        r = run(args)
        if r.returncode == 0:
            return
        err = r.stderr.strip()[-500:]
    raise RuntimeError(f"{label} failed: {err}")


# ---- outputs -----------------------------------------------------------
def make_proxy(src: Path, dst: Path, info: dict, height: int, gpu: bool) -> None:
    """480p H.264 copy with the original's timing kept (VFR passthrough)."""
    w = _even(info["width"] * height / info["height"])
    enc = (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "30"] if has_nvenc()
           else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"])
    keep_upright = (["-metadata:s:v:0", "rotate=0"]
                    if info.get("ignore_rotation") and info.get("rotation_override") is None
                    and not has_display_rotation() else [])
    tail = keep_upright + ["-fps_mode", "passthrough", "-map", "0:v:0", "-map", "0:a:0?",
            "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart",
            "-map_metadata", "-1", "-y", str(dst)]

    def cmd(use_gpu, tm, e):
        vf = f"scale={w}:{_even(height)}:flags=bicubic{tm},format=yuv420p"
        return _input(src, use_gpu, info) + ["-vf", vf] + e + tail

    tm = _tonemap(info)
    x264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"]
    _try([cmd(gpu, tm, enc), cmd(False, tm, enc), cmd(False, "", x264)], "proxy")


def extract_frames(proxy: Path, out_dir: Path, fps: float) -> list[float]:
    """JPEG stills from the proxy. Returns each frame's time in seconds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    _try([_input(proxy, False) + ["-vf", f"fps={fps}", "-q:v", "4", "-y",
                                  str(out_dir / "%05d.jpg")]], "frames")
    n = len(list(out_dir.glob("*.jpg")))
    return [round(i / fps, 3) for i in range(n)]


def extract_audio(src: Path, wav: Path, gpu: bool) -> None:
    _try([_input(src, False) + ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                                "-y", str(wav)]], "audio")


def gray_frames(src: Path, info: dict, fps: float, max_w: int, gpu: bool, hdr_ok=True):
    """Yield (time, grey uint8 frame) decoded straight from a file, nothing written."""
    tw = min(max_w, info["width"])
    tw = _even(tw)
    th = _even(info["height"] * tw / info["width"])
    vf = f"fps={fps},scale={tw}:{th}:flags=area,format=gray"
    args = _input(src, gpu, info) + ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    size = tw * th
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    i = 0
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield i / fps, np.frombuffer(buf, np.uint8).reshape(th, tw)
            i += 1
    finally:
        p.stdout.close()
        p.wait()
        if i == 0 and gpu:  # GPU decode refused this file: retry on CPU
            yield from gray_frames(src, info, fps, max_w, False)


def proxy_duration(proxy: Path) -> float:
    r = run([_exe("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=duration:format=duration", "-of", "json", str(proxy)])
    d = json.loads(r.stdout or "{}")
    s = (d.get("streams") or [{}])[0].get("duration") or d.get("format", {}).get("duration")
    return float(s or 0)
