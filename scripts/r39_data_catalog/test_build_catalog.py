import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock
import build_catalog as catalog

class CatalogTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(catalog.norm("က  ခ\u200b"), catalog.norm("ကခ"))
        self.assertEqual(catalog.norm("e\u0301"), catalog.norm("é"))
    def test_groups(self):
        g = catalog.Groups()
        g.link("b", "c")
        g.link("a", "b")
        self.assertEqual(g.root("a"), g.root("c"))
    def test_metadata_only(self):
        line = json.dumps({"id": "x", "role": "cal", "source": "private"})
        self.assertEqual(catalog.metadata_field(line, "role"), "cal")
        self.assertIsNone(catalog.metadata_field(line, "missing"))
    def test_hash(self):
        self.assertEqual(catalog.digest(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    def test_catalog_preserves_roles_and_teacher_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            legacy, stage, teachers = root/"legacy", root/"stage", root/"teachers"
            snapshot = legacy/"d03-v2/rows.jsonl"
            snapshot.parent.mkdir(parents=True)
            rows = [
                {"id":"f","role":"fit","kind":"pair","track":"FT","direction":"zh-my",
                 "source":"source-one","target":"target-one","family":"f","group":"f"},
                {"id":"secret","role":"cal","source":"protected","group":"secret","family":"secret"}
            ]
            snapshot.write_text("".join(json.dumps(r)+"\n" for r in rows))
            shard = stage/"wave01/part.jsonl"
            shard.parent.mkdir(parents=True)
            shard.write_text("\n".join(json.dumps(r) for r in [
                {"id":"secret","direction":"zh-my","source":"protected","target":"hidden"},
                {"id":"new","direction":"zh-my","source":"source-one","target":"new-target","track":"B2"}
            ]))
            folder = teachers/"candidate"
            folder.mkdir(parents=True)
            h = catalog.digest(b"teacher-target")
            (folder/"arbitrary.json").write_text(json.dumps({"id":"f","text":"teacher-target","text_sha256":h}))
            setpath = teachers/"K01B/gemini-v1.set.json"
            setpath.parent.mkdir(parents=True)
            setpath.write_text(json.dumps({"candidates_directory":str(folder),
                "rows":[{"id":"f","direction":"zh-my","text_sha256":h,"decision":"ACCEPT"}]}))
            out = root/"out"
            original_hash = catalog.file_hash
            def hash_for_test(path):
                if path == snapshot:
                    return "564bc2b7c668e6492250c337fcbf1f7fad03f2a4190d115518e2a363ebf10c48"
                return original_hash(path)
            argv = ["catalog","--legacy",str(legacy),"--stage",str(stage),
                    "--teacher-root",str(teachers),"--output",str(out)]
            with mock.patch.object(sys,"argv",argv), mock.patch.object(catalog,"file_hash",hash_for_test):
                catalog.main()
            data = [json.loads(l) for l in (out/"records.jsonl").read_text().splitlines()]
            self.assertEqual({r["id"] for r in data},{"f","new"})
            self.assertFalse(any(r["release_ready"] for r in data))
            f = next(r for r in data if r["id"]=="f")
            self.assertTrue(any(c["text"]=="teacher-target" and c["verdict"]=="ACCEPT" for c in f["candidates"]))
            self.assertEqual(len({r["catalog_group"] for r in data}),1)
            self.assertEqual(next(r for r in data if r["id"]=="new")["role"],"unassigned")

if __name__ == "__main__":
    unittest.main()

