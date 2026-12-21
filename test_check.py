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
        mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 600
        check.check_video(mp4, {"format": "mp4", "min_bytes": 512})
        with self.assertRaisesRegex(ValueError, "not_mp4"):
            check.check_video(b"x" * 600, {"format": "mp4", "min_bytes": 512})
        with self.assertRaisesRegex(ValueError, "video_too_small"):
            check.check_video(b"\x00\x00\x00\x18ftypmp42", {"format": "mp4", "min_bytes": 512})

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

    def test_generate_random_png(self):
        p1 = check.generate_random_png(96, 64, seed=101)
        p2 = check.generate_random_png(96, 64, seed=202)
        check.check_png(p1, {"width": 96, "height": 64})
        check.check_png(p2, {"width": 96, "height": 64})
        self.assertNotEqual(p1, p2)
        with self.assertRaises(ValueError):
            check.generate_random_png(0, 64, seed=1)

    def test_randomize_image_graph(self):
        class FakeUploadAPI:
            timeout = 10
            def __init__(self):
                self.uploads = []
            def upload_image(self, raw_bytes, filename, image_type="input", overwrite=True):
                check.check_png(raw_bytes, {})
                self.uploads.append((filename, image_type, overwrite))
                return {"name": filename, "subfolder": "", "type": image_type}

        api = FakeUploadAPI()
        info = {"LoadImage": {}, "RepeatImageBatch": {}, "ImageScale": {}}
        cases = {c["file"][:3]: c for c in check.json_file(ROOT / "cases.json")}

        # batch_size == 1 (056)
        c56 = cases["056"]
        g56 = check.json_file(ROOT / "workflows" / c56["file"])
        m56 = check.randomize_image_graph(api, info, g56, seed=42, uploaded_cache={})
        self.assertEqual(m56["1"]["class_type"], "LoadImage")
        self.assertEqual(check.validate_graph(c56, m56), "ImageResizeKJv2")

        # batch_size > 1 (104)
        c104 = cases["104"]
        g104 = check.json_file(ROOT / "workflows" / c104["file"])
        m104 = check.randomize_image_graph(api, info, g104, seed=43, uploaded_cache={})
        self.assertEqual(m104["1"]["class_type"], "RepeatImageBatch")
        self.assertEqual(m104["1"]["inputs"]["amount"], 2)
        self.assertEqual(check.validate_graph(c104, m104), "VHS_DuplicateImages")

        # External --image-url uses ImageScale to enforce target dimensions
        with patch.object(check, "fetch_image_from_url", return_value=(sample_png(), ".png")):
            m56_url = check.randomize_image_graph(api, info, g56, seed=44, uploaded_cache={},
                                                  image_url="https://example.invalid/pic.png")
        self.assertEqual(m56_url["1"]["class_type"], "ImageScale")
        self.assertEqual(m56_url["1"]["inputs"]["width"], 64)
        self.assertEqual(m56_url["1"]["inputs"]["height"], 64)
        self.assertEqual(check.validate_graph(c56, m56_url), "ImageResizeKJv2")

    def test_check_extensions_offline(self):
        class FakeExtAPI:
            def call(self, path, body=None, binary=False):
                if path == "/extensions":
                    return ["/extensions/core/app.js", "/extensions/custom_ok/ok.js", "/extensions/custom_cdn/bad.js"]
                if path == "/extensions/custom_ok/ok.js":
                    return b"console.log('local only');"
                if path == "/extensions/custom_cdn/bad.js":
                    return b"import 'https://cdn.jsdelivr.net/npm/three@0.162/build/three.module.js';"
                raise AssertionError(path)

        rows = check.check_extensions_offline(FakeExtAPI())
        by_name = {r["name"]: r for r in rows}
        self.assertNotIn("/extensions/core/app.js", by_name)
        self.assertEqual(by_name["/extensions/custom_ok/ok.js"]["result"], "pass")
        self.assertEqual(by_name["/extensions/custom_cdn/bad.js"]["result"], "external_cdn_reference")

    def test_local_facefusion_inventory_and_templates(self):
        inv = check.load_inventory_file(ROOT / "inventories" / "deployment-r3.json")
        ids = [node for nodes in inv.values() for node in nodes]
        self.assertEqual((len(inv), len(ids), len(set(ids))), (169, 4700, 4700))
        self.assertNotIn("FacefusionAPINode", ids)
        self.assertIn("FaceFusionNode", inv["comfyui-facefusion-node-offline"])
        for kind, target in (("image", "target_image"), ("video", "target_video_path")):
            graph = check.json_file(ROOT / "examples" / f"FaceFusion-{kind}.api.json")
            self.assertEqual(graph["3"]["class_type"], "FaceFusionNode")
            inputs = graph["3"]["inputs"]
            self.assertEqual(inputs["source_image"], ["1", 0])
            self.assertIn(target, inputs)
            self.assertNotIn("server_endpoint", inputs)
            self.assertEqual(inputs["encryption_key"], "")

    def test_offline_172_inventory(self):
        old = check.load_inventory_file(ROOT / "inventories" / "offline-172.json")
        self.assertEqual(len(old), 172)
        self.assertEqual(sum(bool(ids) for ids in old.values()), 168)

    def test_offline_174_inventory(self):
        inv_path = ROOT / "inventories" / "offline-174.json"
        dep_path = ROOT / "inventories" / "deployment-170.json"
        inv = check.load_inventory_file(inv_path)
        dep = check.load_inventory_file(dep_path)
        for path, inventory, count, total in ((inv_path, inv, 174, 4891), (dep_path, dep, 171, 4892)):
            metadata = check.json_file(path)
            self.assertEqual(metadata["package_count"], count)
            self.assertEqual(metadata["total_class_types"], total)
            self.assertEqual(len(metadata["packages"]), count)
            self.assertEqual(len(inventory), count)
            ids = [node for classes in inventory.values() for node in classes]
            self.assertEqual((len(ids), len(set(ids))), (total, total))
            self.assertNotIn("SplitImageChannels", ids)
        self.assertEqual({name for name, ids in inv.items() if not ids}, {
            "comfyui-api-tools-offline", "comfyui-model-manager-offline",
            "comfyui-to-python-extension-offline", "zzz-cloudm2m-fix-offline",
        })
        expected = {name: ids for name, ids in inv.items() if ids}
        self.assertEqual(len(expected), 170)
        self.assertNotIn("websocket_image_save", inv)
        self.assertEqual(dep, {**expected, "websocket_image_save": ["SaveImageWebsocket"]})
        for inventory in (inv, dep):
            self.assertNotIn("comfyui-painteri2v-offline", inventory)
            owners = {node: name for name, ids in inventory.items() for node in ids}
            for node, owner in {
                "PainterI2V": "comfyui-painternodes-offline",
                "SimpleGenImageInterface": "comfyui-extra-api-offline",
                "KJSplitImageChannels": "comfyui-kjnodes-offline",
                "LaMaInpainting": "comfyui-mixlab-nodes-offline",
                "RES4LYFConditioningMultiply": "res4lyf-offline",
                "WanBlockSwapLocal": "comfyui-wanblockswap-offline",
                "Color": "comfyui-hakuimg-offline",
                "SDXLPromptStyler": "sdxl-prompt-styler-offline",
                "CM_FloatToInt JK": "comfyui-jakeupgrade-offline",
                "CM_IntToFloat JK": "comfyui-jakeupgrade-offline",
                "SAM3Segment": "comfyui-rmbg-offline",
                "Audio To Text (mtb)": "comfy-mtb-offline",
                "Load Whisper (mtb)": "comfy-mtb-offline",
                "DWPreprocessor": "comfyui-controlnet-aux-offline",
                "FacefusionAPINode": "comfyui-facefusionapi-node-offline",
                "SchedulerMonitorNode": "scheduler-monitor-offline",
            }.items():
                self.assertEqual(owners.get(node), owner, node)
        for case in check.json_file(ROOT / "cases.json"):
            pkg = case["package"]
            self.assertIn(pkg, dep)
            graph = check.json_file(ROOT / "workflows" / case["file"])
            cls = graph[case["target"]]["class_type"]
            self.assertIn(cls, dep[pkg], f"{pkg} missing target {cls} in deployment-170.json")

    def test_deployment_catalog_checks_core_module(self):
        dep = check.load_inventory_file(ROOT / "inventories" / "deployment-170.json")
        info = {node: {"python_module": "custom_nodes." + provider}
                for provider, classes in dep.items() for node in classes}
        info["SplitImageChannels"] = {"python_module": "comfy_extras.nodes_compositing"}
        for module, expected in (("custom_nodes.websocket_image_save", "pass"),
                                 ("custom_nodes.other", "provider_conflict"), (None, "missing")):
            if module:
                info["SaveImageWebsocket"] = {"python_module": module}
            else:
                del info["SaveImageWebsocket"]
            rows = check.check_catalog(info, dep)
            self.assertEqual(sum(row["expected"] for row in rows), 4892)
            self.assertEqual(len(rows), 171)
            for row in rows:
                self.assertEqual(row["result"], expected if row["name"] == "websocket_image_save" else "pass")

    def test_legacy_node_previews(self):
        path = ROOT / "examples" / "legacy-nodes"
        for stem, linked, motion in (("PainterI2V", 4, 1.15), ("PainterI2V-linked", 7, 1.2)):
            graph = check.json_file(path / (stem + ".api.json"))
            case = dict(target="183", output="152", expect={"kind": "image"})
            self.assertEqual(check.validate_graph(case, graph), "PainterI2V")
            inputs = graph["183"]["inputs"]
            self.assertEqual(inputs["motion_amplitude"], motion)
            self.assertEqual(sum(isinstance(v, list) for v in inputs.values()), linked)
            self.assertEqual(graph["133"]["inputs"]["samples"], ["183", 2])
        graph = check.json_file(path / "SimpleGenImageInterface.api.json")
        self.assertEqual(graph["22"]["class_type"], "SimpleGenImageInterface")
        self.assertEqual(graph["23"]["inputs"]["images"], ["22", 11])
        self.assertEqual(graph["24"]["inputs"]["mask"], ["22", 12])
        self.assertEqual(graph["26"]["inputs"]["source"], ["22", 1])

    def test_audit_all_nodes_schema(self):
        ok_info = {
            "NodeA": {"python_module": "nodes", "input": {"required": {}}, "output": ["IMAGE"]},
            "NodeB": {"python_module": "custom_nodes.pkg_a", "input": {"required": {}}, "output": []},
        }
        res = check.audit_all_nodes_schema(ok_info)
        self.assertEqual(res["result"], "pass")
        self.assertEqual(res["total_nodes"], 2)
        self.assertEqual(res["custom_nodes"], 1)
        bad_info = {"Broken": {"python_module": "", "input": None, "output": "bad"}}
        bad = check.audit_all_nodes_schema(bad_info)
        self.assertEqual(bad["result"], "schema_defect")
        self.assertGreaterEqual(bad["defect_count"], 2)


if __name__ == "__main__":
    unittest.main()
