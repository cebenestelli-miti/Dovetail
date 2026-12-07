"""Regression checks runnable with the Lite requirements only."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from footage_tool import engine, hits, precheck
from footage_tool.project import read_json, write_json
from footage_tool.vision_gemini import Ledger, _finish, _config
from footage_tool.embeddings import encode

class LiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.pr = SimpleNamespace(dir=root, engine="lite",
            cfg={"project": {}, "gemini": {"budget_usd": 5},
                 "library": {"rename_clips": False}},
            clip_dir=lambda cid: root / cid,
            read_log=lambda *a: None, write_log=lambda *a: None)
        (root / "clip").mkdir()

    def test_trimmed_transcript_and_preserve(self):
        info = {"id":"clip", "duration":20, "source":"clip.mp4"}
        x = {"info":info, "pre":{"keep":[[0,5],[10,20]]}, "action":"trim"}
        raw = {"name":"Clip", "segments":[], "transcript":[
               {"start":6, "end":8, "text":"hello"}]}
        _finish(self.pr, Ledger(self.pr), x, raw, {}, 0, 0, "test", False)
        path = self.pr.clip_dir("clip") / "transcript.json"
        self.assertEqual(read_json(path), {"source":"gemini","segments":[
            {"start":11.0,"end":13.0,"text":"hello"}]})
        write_json(path, {"source":"whisper","segments":[]})
        _finish(self.pr, Ledger(self.pr), x, raw, {}, 0, 0, "test", False)
        self.assertEqual(read_json(path)["source"], "whisper")

    def test_mode_schema(self):
        from google.genai import types
        g = {"media_resolution":"low"}
        self.assertNotIn("transcript", _config(types,g,as_dict=True)["response_json_schema"]["properties"])
        self.assertIn("transcript", _config(types,g,as_dict=True,lite=True)["response_json_schema"]["required"])

    def test_ledger_does_not_lose_updates(self):
        a,b = Ledger(self.pr),Ledger(self.pr)
        a.add("a",.01,{})
        b.add("b",.02,{})
        self.assertAlmostEqual(a.spent,.03)
        self.assertEqual(len(read_json(a.path)["requests"]),2)

    def test_spectral_normalization(self):
        sr=16000
        t=np.arange(sr)/sr
        x=np.sin(2*np.pi*1200*t).astype(np.float32)
        rows=hits.spectral_fingerprints(x,sr,[(0,.5),(.5,1)])
        self.assertEqual(rows.shape,(2,32))
        np.testing.assert_allclose(np.linalg.norm(rows,axis=1),1,atol=1e-6)
        self.assertGreater(float(rows[0]@rows[1]),.99)
        self.assertNotIn("torch",sys.modules)

    def test_embedding_cache(self):
        class Models:
            def __init__(self): self.calls=0
            def count_tokens(self,**kw): return SimpleNamespace(total_tokens=10)
            def embed_content(self,**kw):
                self.calls+=1
                return SimpleNamespace(embeddings=[SimpleNamespace(values=[3,4]) for _ in kw["contents"]])
        m=Models()
        with patch("footage_tool.embeddings._client",return_value=SimpleNamespace(models=m)):
            a=encode(self.pr,["a","b","a"])
            b=encode(self.pr,["b","a"])
        self.assertEqual(m.calls,1)
        np.testing.assert_allclose(a[1],b[0])
        self.assertEqual(len(read_json(self.pr.dir/"gemini_spend.json")["requests"]),1)

if __name__ == "__main__":
    unittest.main()
