"""Shot-list parsing and matching (the step-3 matcher, used here only to score options).

CLIP matches the line text against the pictures directly (that is what CLIP is for).
Qwen and Gemini logs are text, so both go through the same local text matcher."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .logschema import log_text

TEXT_MODEL = "sentence-transformers/all-mpnet-base-v2"


def parse_shotlist(path: Path) -> list[dict]:
    lines, section = [], ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        if not raw[:1].isspace() and raw.strip().isupper():
            section = raw.strip()
            continue
        text = re.split(r"\s+[–—-]\s+", raw.strip(), maxsplit=1)[0].strip(" -•*\"")
        if text:
            lines.append({"n": len(lines) + 1, "section": section, "text": text,
                          "raw": raw.strip()})
    return lines


class TextMatcher:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(TEXT_MODEL)

    def enc(self, texts):
        return self.m.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def match_logs(logs: dict[str, dict], lines: list[dict], tm: TextMatcher) -> dict[str, dict]:
    """clip id -> best shot-list line for one text backend."""
    L = tm.enc([l["text"] for l in lines])
    out = {}
    for cid, log in logs.items():
        T = tm.enc(log_text(log))
        s = (T @ L.T).max(0)
        j = int(s.argmax())
        out[cid] = {"line": lines[j]["n"], "score": round(float(s[j]), 3)}
    return out


def match_clip(emb_by_clip: dict[str, np.ndarray], lines: list[dict], clip_model) -> dict:
    L = clip_model.text([f"a photo of someone {l['text'].lower()}" for l in lines])
    out = {}
    for cid, E in emb_by_clip.items():
        s = (E.astype(np.float32) @ L.T).max(0)
        j = int(s.argmax())
        out[cid] = {"line": lines[j]["n"], "score": round(float(s[j]), 3)}
    return out
