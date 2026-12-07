"""Project-local Gemini vectors, keyed by model and exact text."""
import hashlib
import threading
import numpy as np
from .vision_gemini import Ledger, _client

MODEL = "gemini-embedding-001"
PRICE = .15 / 1e6
LOCK = threading.RLock()

def encode(pr, texts):
    if pr.cfg["project"].get("local_only"):
        raise ValueError("Lite cannot embed local-only footage.")
    keys = [hashlib.sha256((MODEL + "|" + t).encode()).hexdigest() for t in texts]
    path = pr.dir / "embeddings.npz"
    with LOCK:
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                cache = dict(f)
        else:
            cache = {}
        todo = {k: t for k, t in zip(keys, texts) if k not in cache}
        if todo:
            client = _client()
            led = Ledger(pr)
            pairs = list(todo.items())
            for i in range(0, len(pairs), 64):
                batch = pairs[i:i+64]
                # count_tokens uses the embedding model, not a generation model.
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=8) as pool:
                    n = sum(pool.map(lambda item: client.models.count_tokens(
                        model=MODEL, contents=item[1]).total_tokens, batch))
                cost = n * PRICE
                if led.spent + cost > pr.cfg["gemini"]["budget_usd"]:
                    raise RuntimeError("Gemini budget reached")
                result = client.models.embed_content(model=MODEL, contents=[t for _, t in batch])
                led.add("embeddings", cost, {"input": n, "purpose": "embedding", "model": MODEL,
                                             "token_source": "count_tokens"})
                if len(result.embeddings) != len(batch):
                    raise RuntimeError("Incomplete embedding response")
                for (k, _), row in zip(batch, result.embeddings):
                    v = np.asarray(row.values, dtype=np.float32)
                    cache[k] = v / max(np.linalg.norm(v), 1e-12)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **cache)
                tmp.replace(path)
        return np.stack([cache[k] for k in keys])
