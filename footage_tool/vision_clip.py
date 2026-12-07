"""Option A: CLIP. Fast and free; describes by picking from vocab.txt."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .logschema import make_log
from .project import ROOT, Progress, Project

FRAMING_PROMPTS = {
    "close-up": "a close-up photo of hands or a tool",
    "medium": "a medium shot photo of a person working",
    "wide": "a wide shot photo of a whole work area or site",
    "screen": "a screen recording of a computer screen",
}


def load_vocab(path: Path = ROOT / "vocab.txt") -> dict[str, list[str]]:
    out, cur = {"actions": [], "objects": []}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1]
            out.setdefault(cur, [])
        elif cur:
            out[cur].append(line)
    return out


class Clip:
    def __init__(self, cfg: dict):
        import open_clip
        import torch
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        c = cfg["clip"]
        self.model, _, self.pre = open_clip.create_model_and_transforms(
            c["model"], pretrained=c["pretrained"], device=self.dev,
            precision="fp16" if self.dev == "cuda" else "fp32")
        self.model.eval()
        self.tok = open_clip.get_tokenizer(c["model"])
        self.tag = f"{c['model']}/{c['pretrained']}"

    def text(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            e = self.model.encode_text(self.tok(texts).to(self.dev)).float()
        e = e / e.norm(dim=-1, keepdim=True)
        return e.cpu().numpy()

    def images(self, paths: list[Path], batch: int = 32) -> np.ndarray:
        from PIL import Image
        out = []
        for i in range(0, len(paths), batch):
            ims = [self.pre(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]
            x = self.torch.stack(ims).to(self.dev)
            if self.dev == "cuda":
                x = x.half()
            with self.torch.no_grad():
                e = self.model.encode_image(x).float()
            out.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def segment(emb: np.ndarray, times: list[float], min_len: float = 2.0,
            thresh: float = 0.82) -> list[tuple[int, int]]:
    """Split where the picture changes: similarity between neighbouring frames drops."""
    n = len(emb)
    if n <= 2:
        return [(0, n)]
    sim = (emb[1:] * emb[:-1]).sum(1)
    cuts, start = [], 0
    for i, s in enumerate(sim, start=1):
        if s < thresh and times[i] - times[start] >= min_len:
            cuts.append((start, i))
            start = i
    cuts.append((start, n))
    if len(cuts) > 1 and times[-1] - times[cuts[-1][0]] < min_len:  # fold a short tail
        a, _ = cuts.pop()
        cuts[-1] = (cuts[-1][0], n)
    return cuts


def run(pr: Project, redo: bool = False, limit: int | None = None) -> None:
    clips = [i for i in pr.indexed() if redo or not pr.read_log(i["id"], "clip")][: limit or None]
    if not clips:
        print("CLIP: nothing to do.")
        return
    t_load = time.time()
    m = Clip(pr.cfg)
    vocab = load_vocab()
    A, O = vocab["actions"], vocab["objects"]
    ea = m.text([f"a photo of someone {a}" if not a.startswith("a ") else f"a photo of {a}"
                 for a in A])
    eo = m.text([f"a photo of a {o}" for o in O])
    ef = m.text(list(FRAMING_PROMPTS.values()))
    fkeys = list(FRAMING_PROMPTS)
    print(f"CLIP {m.tag} on {m.dev.upper()} (loaded in {time.time() - t_load:.0f}s)")
    prog = Progress("clip", len(clips))
    for info in clips:
        t0 = time.time()
        d = pr.clip_dir(info["id"])
        frames = sorted((d / "frames").glob("*.jpg"))
        times = info["frame_times"][: len(frames)]
        if not frames:
            prog.step(f"{info['file']} (no frames)")
            continue
        emb = m.images(frames)
        np.save(d / "clip_embeddings.npy", emb.astype(np.float16))
        raw_segs, votes = [], {}
        for a, b in segment(emb, times):
            v = emb[a:b].mean(0)
            v /= np.linalg.norm(v)
            sa, so, sf = ea @ v, eo @ v, ef @ v
            act = A[int(sa.argmax())]
            objs = [O[j] for j in np.argsort(-so)[:3] if so[j] > so.max() - 0.03]
            fr = fkeys[int(sf.argmax())]
            s0 = times[a]
            s1 = times[b] if b < len(times) else info["duration"]
            raw_segs.append({"start": s0, "end": s1, "action": act, "objects": objs,
                             "framing": fr, "description": f"{fr} shot: {act}, with "
                             f"{', '.join(objs)}", "score": round(float(sa.max()), 3)})
            votes[act] = votes.get(act, 0) + (s1 - s0)
        name = max(votes, key=votes.get)
        main_fr = max(fkeys, key=lambda k: sum(s["end"] - s["start"] for s in raw_segs
                                                 if s["framing"] == k))
        log = make_log(info, "clip", {"name": name, "framing": main_fr, "segments": raw_segs,
                                      "quality_notes": ""}, time.time() - t0, model=m.tag,
                       cost_usd=0.0)
        for s, r in zip(log["segments"], raw_segs):
            s["score"] = r["score"]
        pr.write_log(info["id"], "clip", log)
        prog.step(f"{info['file']} -> {log['name']}")
    del m
    from .indexer import _free_gpu
    _free_gpu()
