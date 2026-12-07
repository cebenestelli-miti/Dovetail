"""Tool hits: the moment a tool bites, found from the sound. Local and free.

1. Candidates: a sound that jumps well above the room's background (measured over the
   10 s around it, so a noisy day doesn't hide quiet work) and lasts a moment.
2. Each candidate's first second goes to a small sound-recognition model (AST, trained
   on Google's AudioSet), which says drill / saw / grinder / sander / hammer / speech...
   Pitch alone can't do this: from across a room a drill-driver is a low hum.
The burst's START is the bit biting in; pulling out comes at the end, so it's skipped.
An impact driver (screwing) is a rapid rat-a-tat, seen as a 15-60 Hz rhythm."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

HOP = 0.02          # seconds per analysis step
MIN_BURST = 0.35    # shortest burst that counts
MERGE_GAP = 0.25    # bursts closer than this are one burst
QUIET_BEFORE = 0.3  # a real start has this much non-tool sound before it
ABOVE_ROOM = 8      # dB above the background around it
MIN_TOOL = 0.15     # sound model: at least this sure it's a tool
VERSION = 4
FULL_VERSION = 3
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"

# AudioSet label -> our tool kind (labels matched case-insensitively, by substring)
KINDS = {
    "drill": ["drill"],
    "saw": ["sawing", "chainsaw", "saw"],
    "grind": ["grind", "filing (rasp)"],
    "sand": ["sanding"],
    "hammer": ["hammer", "jackhammer"],
    "tool": ["power tool", "tools"],
}
NOT_TOOL = ["speech", "conversation", "laughter", "music", "vehicle", "wind"]
IMPACT_RHYTHM = 0.2    # clean tests: drill 0.07, impact 0.8; real rooms blur it, so weaker cases go by Gemini's description


def _load(wav: Path):
    try:
        with wave.open(str(wav)) as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return x, sr
    except (FileNotFoundError, wave.Error):
        return None, 0


def _frames(x, sr):
    hop, win = int(HOP * sr), int(2 * HOP * sr)
    n = max(0, (len(x) - win) // hop)
    w = np.hanning(win)
    f = np.fft.rfftfreq(win, 1 / sr)
    hi, band = f > 3000, f > 80
    db = np.empty(n)
    hf = np.empty(n)
    for k in range(n):
        c = x[k * hop:k * hop + win]
        F = np.abs(np.fft.rfft(c * w)) ** 2
        db[k] = 10 * np.log10(np.mean(c ** 2) + 1e-10)
        hf[k] = F[hi].sum() / (F[band].sum() + 1e-12)
    return db, hf


def _runs(flags):
    out, start = [], None
    for k, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = k
        elif not f and start is not None:
            out.append([start, k])
            start = None
    return out


def _rhythm(x, sr, t0, t1) -> float:
    """How strongly the loudness pulses 15-60 times a second (impact driver blows)."""
    seg = np.abs(x[int(t0 * sr):int(t1 * sr)])
    if len(seg) < sr // 4:
        return 0.0
    blk = sr // 1000                                       # 1 ms envelope
    env = seg[: len(seg) // blk * blk].reshape(-1, blk).mean(1)
    env = env - np.convolve(env, np.ones(50) / 50, mode="same")   # drop slow swells
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    return float(ac[16:67].max())                          # lags 16-66 ms = 15-60 Hz


def _candidates(db: np.ndarray):
    """Frame ranges that stand ABOVE_ROOM dB over the nearby background for MIN_BURST+."""
    blk = int(1 / HOP)
    nb = max(1, len(db) // blk)
    per_s = db[: nb * blk].reshape(nb, blk).mean(1) if len(db) >= blk else np.array([db.mean()])
    bg_s = np.array([np.percentile(per_s[max(0, i - 5):i + 6], 20) for i in range(nb)])
    bg = np.repeat(bg_s, blk)
    bg = np.pad(bg, (0, max(0, len(db) - len(bg))), mode="edge")[: len(db)]
    loud = db > bg + ABOVE_ROOM
    loud = np.convolve(loud.astype(float), np.ones(5) / 5, mode="same") > 0.5
    merged = []
    for a, b in _runs(loud):
        if merged and (a - merged[-1][1]) * HOP < MERGE_GAP:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [[a, b] for a, b in merged if (b - a) * HOP >= MIN_BURST], loud, bg


_model = None


def _load_model():
    """The sound model, loaded once. None if it can't be had (then pitch is the fallback)."""
    global _model
    if _model is None:
        try:
            import torch
            from transformers import ASTFeatureExtractor, ASTForAudioClassification
            fe = ASTFeatureExtractor.from_pretrained(AST_MODEL)
            m = ASTForAudioClassification.from_pretrained(AST_MODEL).eval()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = m.to(dev)
            labels = {i: l.lower() for i, l in m.config.id2label.items()}
            groups = {k: [i for i, l in labels.items() if any(w in l for w in ws)]
                      for k, ws in KINDS.items()}
            groups["drill"] = [i for i in groups["drill"] if "dental" not in labels[i]]
            groups["saw"] = [i for i in groups["saw"] if "seesaw" not in labels[i]]
            other = [i for i, l in labels.items() if any(w in l for w in NOT_TOOL)]
            _model = (torch, fe, m, dev, groups, other)
        except Exception as e:                                   # noqa: BLE001
            print(f"  (sound model unavailable, using pitch instead: {e})")
            _model = False
    return _model or None


def _snip(x, sr, t0: float, t1: float, level: bool) -> np.ndarray:
    c = x[int(t0 * sr):int(t1 * sr)].astype(np.float32)
    if level:                                   # distant sound turned up to a normal level
        c = c * (0.1 / (np.sqrt(np.mean(c ** 2)) + 1e-6))
        c = np.clip(c, -1, 1)
    return np.tile(c, int(np.ceil(4 * sr / max(1, len(c)))))[: 4 * sr]   # loop to 4 s


def _probs(x, sr, spans: list[tuple[float, float]], level: bool, quiet: bool = False,
           embed: bool = False):
    """Sound-model guesses for each span; with embed=True also its sound fingerprint."""
    mdl = _load_model()
    if mdl is None:
        return (None, None) if embed else None
    torch, fe, m, dev, _, _ = mdl
    rows, embs = [], []
    if spans and not quiet:
        print(f"    checking {len(spans)} loud moments with the sound model...", flush=True)
    for k in range(0, len(spans), 16):
        if k and k % 160 == 0 and not quiet:
            print(f"    {k}/{len(spans)}", flush=True)
        chunk = [_snip(x, sr, a, b, level) for a, b in spans[k:k + 16]]
        inp = fe(chunk, sampling_rate=sr, return_tensors="pt").to(dev)
        with torch.no_grad():
            pooled = m.audio_spectrogram_transformer(**inp).pooler_output
            rows.extend(torch.sigmoid(m.classifier(pooled)).cpu().numpy())
            if embed:
                e = torch.nn.functional.normalize(pooled, dim=-1)
                embs.extend(e.cpu().numpy().astype(np.float32))
    return (rows, np.array(embs)) if embed else rows


def explain(wav: Path, t_from: float, t_to: float) -> None:
    """Print the sound model's top guesses for each loud moment in a time range, three ways."""
    x, sr = _load(wav)
    db, _ = _frames(x, sr)
    runs, _, _ = _candidates(db)
    spans = [(a * HOP + HOP, b * HOP + HOP) for a, b in runs]
    spans = [s for s in spans if t_from <= s[0] <= t_to]
    mdl = _load_model()
    if mdl is None or not spans:
        print("  nothing to check" if mdl else "  sound model unavailable")
        return
    labels = mdl[2].config.id2label
    ways = {"as recorded, 1 s": [(a, a + 1) for a, _ in spans],
            "turned up, 1 s": [(a, a + 1) for a, _ in spans],
            "turned up, whole sound": [(a, min(b, a + 4)) for a, b in spans]}
    res = {w: _probs(x, sr, sp, level=(w != "as recorded, 1 s"), quiet=True) for w, sp in ways.items()}
    for i, (a, b) in enumerate(spans):
        m_, s_ = divmod(a, 60)
        print(f"\n  {int(m_)}:{s_:04.1f} ({b - a:.1f} s)")
        for w in ways:
            row = res[w][i]
            top = np.argsort(row)[::-1][:4]
            print(f"    {w:24s} " + ", ".join(f"{labels[j]} {row[j]:.0%}" for j in top))


def _classify(x, sr, spans: list[tuple[float, float]]):
    """What each sound is, from up to 4 s of it turned up to a normal level:
    ([{'kind', 'tool', 'talk'}], fingerprints)."""
    mdl = _load_model()
    if mdl is None:
        return [], None
    _, _, _, _, groups, other = mdl
    out = []
    p, emb = _probs(x, sr, [(a, min(b, a + 4)) for a, b in spans], level=True, embed=True)
    for row in p:
        score = {g: float(row[ix].max()) if ix else 0.0 for g, ix in groups.items()}
        tool = max(score.values())
        best = max((g for g in score if g != "tool"), key=lambda g: score[g])
        kind = best if score[best] >= 0.6 * tool and score[best] > 0.05 else "tool"
        out.append({"kind": kind, "tool": round(tool, 2),
                    "talk": round(float(row[other].max()) if other else 0.0, 2)})
    return out, emb


def spectral_fingerprints(x, sr, spans):
    rows = []
    win = max(32, int(sr * .032))
    edges = np.geomspace(60, sr / 2, 33)
    freq = np.fft.rfftfreq(win, 1 / sr)
    for a, b in spans:
        z = x[int(a * sr):int(min(b, a + 4) * sr)]
        z = np.pad(z, (0, max(0, win - len(z))))
        frames = np.lib.stride_tricks.sliding_window_view(z, win)[::max(1, win // 2)]
        power = (np.abs(np.fft.rfft(frames * np.hanning(win))) ** 2).mean(0)
        bands = np.array([power[(freq >= lo) & (freq < hi)].sum()
                          for lo, hi in zip(edges[:-1], edges[1:])])
        v = np.log1p(bands / (bands.max() + 1e-12) * 100)
        rows.append(v / max(np.linalg.norm(v), 1e-12))
    return np.asarray(rows, dtype=np.float32).reshape(-1, 32)

def find(wav: Path, mode="full"):
    """Every loud moment in a clip: start, end, strength, what the sound model thinks it
    is, whether it has the impact-driver rhythm; plus each one's sound fingerprint."""
    x, sr = _load(wav)
    if x is None or len(x) < sr:
        return [], None
    db, hf = _frames(x, sr)
    if len(db) == 0:
        return [], None
    runs, loud, bg = _candidates(db)
    out = []
    for a, b in runs:
        before = loud[max(0, a - int(QUIET_BEFORE / HOP)):a]
        t0, t1 = a * HOP + HOP, b * HOP + HOP
        out.append({"start": round(t0, 2), "end": round(t1, 2),
                    "clean_start": bool(len(before) == 0 or not before.any()),
                    "strength": round(float((db[a:a + int(0.5 / HOP)] - bg[a:a + int(0.5 / HOP)]).mean()), 1),
                    "pitch": round(float(hf[a:b].mean()), 2),
                    "rhythm": round(_rhythm(x, sr, t0, min(t1, t0 + 1.0)), 2)})
    spans = [(h["start"], h["end"]) for h in out]
    labels, emb = ([], spectral_fingerprints(x, sr, spans)) if mode == "lite" else _classify(x, sr, spans)
    for k, h in enumerate(out):
        h.update(labels[k] if labels else {"kind": "tool", "tool": None, "talk": None})
        h["impact"] = h["rhythm"] >= IMPACT_RHYTHM
    return out, emb                         # every candidate; is_tool() decides


def is_tool(h: dict) -> bool:
    """A tool, not talk or a bump. With examples marked, by likeness to them; otherwise the
    sound model's own labels; without the model, pitch."""
    if h.get("like") is not None:
        return h["like"] >= h["like_cut"]
    if h.get("tool") is None:
        return h["pitch"] > 0.12
    return h["tool"] >= MIN_TOOL and h["tool"] >= 0.7 * h["talk"]


# ---- find more like this --------------------------------------------------------
LIKE_MARGIN = 0.03   # a match is at most this much less alike than the examples are to each other


def like(emb: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """How alike each sound is to the closest example (cosine, 1 = identical)."""
    return (emb @ refs.T).max(1) if len(refs) and len(emb) else np.zeros(len(emb))


SEED_PITCH = 0.12    # sure examples: clearly high-pitched (drill whine)...
SEED_LOUD = 10       # ...and this many dB above the room


def is_seed(h: dict) -> bool:
    """A sure hit by the plain loud-and-high-pitched test: used as an example sound."""
    return (h["end"] - h["start"] >= 0.5 and h["clean_start"] and not h["impact"]
            and h["pitch"] > SEED_PITCH and h["strength"] >= SEED_LOUD)


def like_cut(refs: np.ndarray, all_like: np.ndarray) -> float:
    """Where a match starts. Several examples: about as alike as most examples are to
    their nearest other example. One example: well above the clip's typical loud moment."""
    if len(refs) >= 2:
        sims = refs @ refs.T
        np.fill_diagonal(sims, -1)
        nearest = sims.max(1)                 # each example vs its closest other example
        return float(np.percentile(nearest, 20)) - LIKE_MARGIN
    return float(all_like.mean() + 2 * all_like.std()) if len(all_like) else 1.0
