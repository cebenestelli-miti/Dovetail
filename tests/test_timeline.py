"""Regression tests for individual timeline cuts and exact exports."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from footage_tool import scriptcut, timeline
from footage_tool.project import write_json, read_json

class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.text="MONTAGE: First shot\nSecond shot"
        self.items=scriptcut.parse(self.text)
        scriptcut.plan_lengths(self.items)
        self.infos=[{"id":"a","file":"a.mp4","source":str(self.root/"a.mp4"),"duration":100,"created":None},
                    {"id":"b","file":"b.mp4","source":str(self.root/"b.mp4"),"duration":100,"created":None}]
        self.pr=SimpleNamespace(dir=self.root, engine="lite",cfg={},indexed=lambda:self.infos)
        def cut(cid, st, dur):
            return {"clip":cid,"file":cid+".mp4","start":st,"dur":dur,"speed":1.0,"kind":"shot","clip_len":100}
        def row(it,cuts):
            r={k:it[k] for k in ("n","step","chapter","at","len","vo","suggested","style","kind","tags","raw")}
            r.update(key=scriptcut.line_key(it),shot=it["text"],used="sample",status="yes",verdict="yes",
                     notes=[],matched="",match=.8,how=it["style"],spans=[],pieces=len(cuts),cuts=cuts,
                     on_screen=sum(c["dur"] for c in cuts),keep_sound=True,thumb={"clip":cuts[0]["clip"],"t":cuts[0]["start"]},starts_at=0)
            return r
        self.rows=[row(self.items[0],[cut("a",0,2),cut("a",10,2),cut("a",20,2)]),row(self.items[1],[cut("b",1,4)])]
        result={"rows":copy.deepcopy(self.rows)}
        timeline.refresh_result(result)
        write_json(self.root/"last_match.json", {"text":self.text,"result":result})
    def test_delete_undo_redo_and_last_cut(self):
        r=self.rows[0]
        edit=timeline.apply(self.pr,"delete",1,r["key"],1,r["cuts"][1])
        self.assertEqual([c["start"] for c in edit["result"]["rows"][0]["cuts"]],[0,20])
        self.assertEqual(edit["result"]["rows"][1]["cuts"],self.rows[1]["cuts"])
        self.assertEqual(edit["result"]["total"],8)
        self.assertTrue(timeline.history(self.pr)["can_undo"])
        restored=timeline.apply(self.pr,"undo")
        self.assertEqual(restored["result"]["rows"][0]["cuts"],r["cuts"])
        timeline.apply(self.pr,"redo")
        for _ in range(2):
            current=read_json(self.root/"last_match.json")["result"]["rows"][0]
            timeline.apply(self.pr,"delete",1,r["key"],0,current["cuts"][0])
        current=read_json(self.root/"last_match.json")["result"]["rows"][0]
        self.assertEqual(current["status"],"removed")
        self.assertEqual(current["on_screen"],0)
        self.assertEqual(timeline.state(self.pr)["edits"][timeline.identity(1,r["key"])],[])
        self.assertEqual(timeline.apply(self.pr,"undo")["result"]["rows"][0]["pieces"],1)
    def test_frozen_export_never_rematches(self):
        r=self.rows[0]
        timeline.apply(self.pr,"delete",1,r["key"],1,r["cuts"][1])
        saved=read_json(self.root/"last_match.json")["result"]["rows"]
        with patch.object(scriptcut,"_units",return_value=[]), patch.object(scriptcut,"shortlist",side_effect=AssertionError("must not match")):
            plan=scriptcut.plan(self.pr,self.text,quiet=True,frozen_rows=saved)
        self.assertEqual([(p["info"]["id"],p["start"]) for p in plan["pieces"]],[("a",0),("a",20),("b",1)])
        self.assertEqual(plan["total"],8)
    def test_deleted_line_stays_deleted_on_rematch(self):
        for _ in range(3):
            row=read_json(self.root/"last_match.json")["result"]["rows"][0]
            timeline.apply(self.pr,"delete",1,row["key"],0,row["cuts"][0])
        with patch.object(scriptcut,"_units",return_value=[]):
            plan=scriptcut.plan(self.pr,self.text,quiet=True,only_line=1,frozen_rows=read_json(self.root/"last_match.json")["result"]["rows"])
        self.assertEqual(plan["pieces"],[])
        self.assertEqual(plan["rows"][0]["status"],"removed")

if __name__=="__main__":
    unittest.main()
