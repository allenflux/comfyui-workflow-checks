"""Offline self-tests for the fixtures and runner. No ComfyUI service is used."""
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zlib

import check

ROOT = Path(__file__).resolve().parent


def sample_png():
    def chunk(tag, body):
        return (struct.pack(">I", len(body)) + tag + body
                + struct.pack(">I", zlib.crc32(tag + body)))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"\x00\x33\x66\x99")) + chunk(b"IEND", b""))


class Workflows(unittest.TestCase):
    def test_catalog_and_graphs(self):
        cases = check.json_file(ROOT / "cases.json")
        files = {p.name for p in (ROOT / "workflows").glob("*.json")}
        self.assertTrue(cases)
        self.assertEqual({c["file"] for c in cases}, files)
        self.assertEqual(len({c["file"][:3] for c in cases}), len(cases))
        for case in cases:
            with self.subTest(file=case["file"]):
                self.assertRegex(case["file"], r"^[0-9]{3}-[a-z0-9-]+\.json$")
                self.assertTrue(case["package"])
                graph = check.json_file(ROOT / "workflows" / case["file"])
                self.assertTrue(check.validate_graph(case, graph))
                spec = case["expect"]
                if spec["kind"] == "image":
                    self.assertGreater(spec["width"], 0)
                    self.assertGreater(spec["height"], 0)
                else:
                    self.assertEqual(spec["kind"], "text")
                    self.assertTrue(spec["contains"])
                edges = {}
                for key, node in graph.items():
                    self.assertTrue(key.isdecimal())
                    edges[key] = set()
                    for value in node["inputs"].values():
                        if not isinstance(value, list):
                            continue
                        self.assertEqual(len(value), 2)
                        self.assertIn(value[0], graph)
                        self.assertIs(type(value[1]), int)
                        self.assertGreaterEqual(value[1], 0)
                        edges[key].add(value[0])
                done = set()
                while edges:
                    ready = {k for k, parents in edges.items() if parents <= done}
                    self.assertTrue(ready, "cycle in workflow")
                    done.update(ready)
                    for k in ready:
                        del edges[k]

    def test_disconnected_target(self):
        case = dict(output="2", target="1", expect={"kind": "text"})
        graph = {"1": dict(class_type="Example", inputs={}),
                 "2": dict(class_type="PreviewAny", inputs={"source": "constant"})}
        with self.assertRaisesRegex(ValueError, "disconnected_graph"):
            check.validate_graph(case, graph)


class Runner(unittest.TestCase):
    def test_provider_and_missing(self):
        inventory = {"expected": ["Example"]}
        for provider, result in ((None, "missing"), ("other", "provider_conflict"),
                                 ("expected", "pass")):
            info = {} if not provider else {"Example": {"python_module": "custom_nodes." + provider}}
            self.assertEqual(check.check_catalog(info, inventory)[0]["result"], result)

    def test_png_assertions(self):
        raw = sample_png()
        check.check_png(raw, {"width": 1, "height": 1})
        with self.assertRaisesRegex(ValueError, "unexpected_size"):
            check.check_png(raw, {"width": 1, "height": 2})
        with self.assertRaisesRegex(ValueError, "bad_png_crc"):
            check.check_png(raw[:-1] + bytes([raw[-1] ^ 1]), {})

    def test_no_insecure_token(self):
        with patch.dict(os.environ, {"COMFY_API_TOKEN": "unit-test-only"}):
            with self.assertRaises(ValueError):
                check.API("http://example.invalid", 1)

    def test_cookie_and_user_agent(self):
        self.assertEqual(check.API("http://127.0.0.1:8188", 1).headers["User-Agent"],
                         "ComfyUI-Workflow-Checks/1.0")
        with patch.dict(os.environ, {"COMFY_COOKIE": "CF_Authorization=jwt-token"}):
            with self.assertRaises(ValueError):
                check.API("http://example.invalid", 1)
        with patch.dict(os.environ, {"COMFY_COOKIE": "bad\ncookie"}):
            with self.assertRaises(ValueError):
                check.API("https://example.invalid", 1)
        with patch.dict(os.environ, {"COMFY_COOKIE": "jwt-token"}):
            self.assertEqual(check.API("https://example.invalid", 1).headers["Cookie"],
                             "CF_Authorization=jwt-token")
        with patch.dict(os.environ, {"COMFY_COOKIE": "Cookie: CF_AppSession=1; CF_Authorization=2"}):
            self.assertEqual(check.API("https://example.invalid", 1).headers["Cookie"],
                             "CF_AppSession=1; CF_Authorization=2")

    def test_busy_and_cached(self):
        class LocalAPI:
            busy = True
            cached = ["1"]

            def pending(self):
                return self.busy

            def call(self, path, body=None):
                if path == "/prompt":
                    return {"prompt_id": "local"}
                if path != "/history/local":
                    raise AssertionError(path)
                return {"local": {
                    "status": {"status_str": "success", "completed": True,
                               "messages": [["execution_cached", {"nodes": self.cached}]]},
                    "outputs": {"2": {"text": ["42"]}}
                }}

        api = LocalAPI()
        case = dict(target="1", output="2", expect={"kind": "text", "contains": "42"})
        self.assertEqual(check.execute(api, case, {}, 1), "busy")
        api.busy = False
        self.assertEqual(check.execute(api, case, {}, 1), "cached")
        api.cached = []
        self.assertEqual(check.execute(api, case, {}, 1), "pass")

    def test_reports_and_exit_code(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            output = Path(work)
            for result, expected in (("pass", 0), ("cached", 1), ("busy", 1),
                                     ("stopped", 1), ("missing", 1)):
                rows = [dict(name="example", result=result)]
                self.assertEqual(check.summarize(rows, output, [], "local"), expected)
                report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(report["counts"], {result: 1})
                suite = ET.parse(output / "junit.xml").getroot()
                self.assertEqual(suite.get("tests"), "1")
                self.assertEqual(suite.get("failures"), "1" if result == "missing" else "0")
                self.assertEqual(suite.get("skipped"), "1" if result in {"busy", "cached", "stopped"} else "0")


if __name__ == "__main__":
    unittest.main()
