import copy
from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import check
import reliability as suite


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.root = check.files()
        self.index = {c["file"][:3]: (c, check.json_file(self.root/"workflows"/c["file"]))
                      for c in check.json_file(self.root/"cases.json")}
        self.api = Mock()
        self.api.pending.return_value = 0

    def test_negative_and_recovery(self):
        saved = copy.deepcopy(self.index)
        steps = list(suite.scenarios(self.index))
        self.assertEqual(len(set(s[0] for s in steps)), 13)
        for j, (name, case, graph, (_, node)) in enumerate(steps):
            ref = case["file"][:3]
            with self.subTest(name=name):
                self.assertNotEqual(graph[node], saved[ref][1][node])
                c, g = suite.recovery(self.index, ref, j+400)
                self.assertEqual(c["package"], case["package"])
                self.assertNotEqual(g, graph)
                self.assertNotEqual(g, self.index[ref][1])
                check.validate_graph(c, g)
        self.assertEqual(saved, self.index)

    def test_validation_requires_expected_code(self):
        _, case, graph, expected = next(suite.scenarios(self.index))
        info = {graph[case["target"]]["class_type"]: {"python_module": "custom_nodes."+case["package"]}}
        for kind, result in [(expected[0], "rejected"), ("required_input_missing", "http_400")]:
            body = {"error": {"type": "prompt_outputs_failed_validation"},
                    "node_errors": {"1": {"errors": [{"type": kind}]}}}
            self.api.call.side_effect = HTTPError("", 400, "", {}, BytesIO(json.dumps(body).encode()))
            self.assertEqual(suite.execute(self.api, info, case, graph, expected)[0], result)

    @patch("reliability.time.sleep")
    def test_runtime_error_classification(self, _sleep):
        _, case, graph, expected = list(suite.scenarios(self.index))[8]
        info = {graph[case["target"]]["class_type"]: {"python_module": "custom_nodes."+case["package"]}}
        for node, msg, result in [("1", "empty sigma list", "rejected"),
                                 ("2", "empty sigma list", "node_execution"),
                                 ("1", "CUDA out of memory", "memory_error")]:
            err = dict(node_id=node, exception_type="ValueError", exception_message=msg)
            self.api.call.side_effect = [{"prompt_id": "p"}, {"p": {"status": {
                "messages": [["execution_error", err]]}}}]
            self.assertEqual(suite.execute(self.api, info, case, graph, expected)[0], result)

    def test_soak_is_bounded(self):
        saved = copy.deepcopy(self.index)
        runs = list(suite.variations(self.index, 50, 7654))
        self.assertEqual(len(runs), 300)
        self.assertEqual(len(set(json.dumps(g) for _, _, g in runs)), 300)
        for _, case, graph in runs:
            check.validate_graph(case, graph)
            if case["file"].startswith("149"):
                a = graph["1"]["inputs"]
                self.assertEqual(a["batch_size"], case["expect"]["count"])
                self.assertLessEqual(a["width"]*a["height"]*a["batch_size"], 1024*576*2)
        self.assertEqual(self.index, saved)

    def test_vae_shapes(self):
        with self.assertRaisesRegex(RuntimeError, "missing_vae"):
            list(suite.vae_cases(self.root, {}, 1, 0))
        info = {"VAELoader": {"input": {"required": {"vae_name": [["ae.safetensors"]]}}},
                "Apply CLAHE": {"python_module": "custom_nodes.comfyui-off-suite-offline"}}
        rows = list(suite.vae_cases(self.root, info, 100, 999982))
        self.assertEqual(len(rows), 400)
        for _, _, case, graph in rows:
            self.assertEqual(check.validate_graph(case, graph), "ImageScaleDownBy")
            a = graph["1"]["inputs"]
            self.assertTrue(0 <= a["color"] <= 0xffffff)
            for key in ["width", "height"]:
                self.assertEqual(a[key]//2, case["expect"][key])
            self.assertEqual(a["batch_size"], case["expect"]["count"])

    def test_stop_before_next_submission(self):
        m = suite.Monitor(self.api, True)
        base = dict(gpu_free=12*2**30, ram_free=8*2**30, current=2**30, limit=10*2**30, sec=0,
                    pid1_start="1", events=dict(oom=0, oom_kill=0, max=0, high=0))
        m.samples = [base]
        m.ready()
        for change in [dict(pid1_start="2"), dict(gpu_free=512), dict(ram_free=1024),
                       dict(current=9*2**30), dict(events=dict(base["events"], oom=1)),
                       dict(sec=-30)]:
            m.samples = [base, dict(base, **change)]
            with self.assertRaises(RuntimeError):
                m.ready()
        m.samples = [base]
        self.api.pending.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "busy"):
            m.ready()

    @patch("reliability.time.sleep")
    def test_oom_guard_scenarios_and_classification(self, _sleep):
        info = {
            "ImageResizeKJv2": {"python_module": "custom_nodes.comfyui-kjnodes-offline"},
            "VHS_DuplicateImages": {"python_module": "custom_nodes.comfyui-videohelpersuite-offline"},
            "TransitionMask+": {"python_module": "custom_nodes.comfyui-essentials-offline"},
            "MaskExpandBatch+": {"python_module": "custom_nodes.comfyui-essentials-offline"},
        }
        items = list(suite.oom_guard_scenarios(self.index, info))
        self.assertEqual(len(items), 5)
        for j, (name, rec_ref, case, graph, expected) in enumerate(items):
            with self.subTest(name=name):
                rec_case, rec_graph = suite.recovery(self.index, rec_ref, 500 + j)
                check.validate_graph(rec_case, rec_graph)
                if rec_case["expect"]["kind"] == "text":
                    self.assertNotIn("count", rec_case["expect"])
                err = dict(node_id=expected[1], exception_type="RAMPressureInterrupt",
                           exception_message="ImageResizeKJv2 needs 393216.0 MiB, available budget is 100000.0 MiB")
                self.api.call.side_effect = [{"prompt_id": "p"}, {"p": {"status": {
                    "messages": [["execution_error", err]]}}}]
                self.assertEqual(suite.execute(self.api, info, case, graph, expected)[0], "rejected")

    @patch("reliability.time.sleep")
    def test_local_facefusion_contract(self, _sleep):
        info = {"FaceFusionNode": {"python_module": "custom_nodes.comfyui-facefusion-node-offline"},
                "EmptyImage": {}}
        (name, case, graph, expected), = suite.config_contract_scenarios(info)
        self.assertEqual(name, "facefusion_missing_target")
        self.assertEqual(set(graph), {"1", "3"})
        self.assertEqual(graph["3"]["inputs"]["source_image"], ["1", 0])
        self.assertFalse({"target_image", "target_video_path", "server_endpoint"} & graph["3"]["inputs"].keys())
        for message, result in [("请连接 target_image 或指定 target_video_path", "rejected"),
                                ("缺少本地模型", "unexpected_contract_error")]:
            err = dict(node_id="3", exception_type="ValueError", exception_message=message)
            self.api.call.side_effect = [{"prompt_id": "p"}, {"p": {"status": {
                "messages": [["execution_error", err]]}}}]
            self.assertEqual(suite.execute(self.api, info, case, graph, expected)[0], result)

    @patch("reliability.time.sleep")
    def test_config_contract_scenarios(self, _sleep):
        info = {
            "PreviewAny": {},
            "Simple String": {},
            "DreaminaSeedanceTextToVideo": {"python_module": "custom_nodes.comfyui-dreamina-seedance-offline"},
            "FacefusionAPINode": {
                "python_module": "custom_nodes.comfyui-facefusionapi-node-offline",
                "input": {"required": {"server_endpoint": ["STRING", {"default": ""}]}},
            },
            "AutomaticSpeakerSeparation": {"python_module": "custom_nodes.comfyui-speaker-separation-offline"},
        }
        items = list(suite.config_contract_scenarios(info))
        names = [x[0] for x in items]
        self.assertIn("dreamina_missing_base_url", names)
        self.assertIn("speaker_sep_empty_media", names)
        # A legacy API-only deployment must never be called, even with an empty endpoint.
        self.assertNotIn("facefusionapi_missing_endpoint", names)
        name, case, graph, expected = items[0]
        err = dict(node_id=expected[1], exception_type="ValueError",
                   exception_message="缺少配置 DREAMINA_BASE_URL")
        self.api.call.side_effect = [{"prompt_id": "p"}, {"p": {"status": {
            "messages": [["execution_error", err]]}}}]
        self.assertEqual(suite.execute(self.api, info, case, graph, expected)[0], "rejected")

    def test_extended_soak_profile_and_vae_any_clahe(self):
        runs = list(suite.variations(self.index, 2, 1234, profile="extended"))
        self.assertEqual(len(runs), 16)
        for _, case, graph in runs:
            check.validate_graph(case, graph)
        info = {"VAELoader": {"input": {"required": {"vae_name": [["ae.safetensors"]]}}},
                "Apply CLAHE": {"python_module": "custom_nodes.other-pack"}}
        rows = list(suite.vae_cases(self.root, info, 1, 7, clahe_package="any"))
        self.assertEqual(len(rows), 4)

    def test_heavy_video_cases_discovery_and_graphs(self):
        with self.assertRaisesRegex(RuntimeError, "missing_heavy_models"):
            suite.heavy_video_cases({}, 42)
        info = {
            "UNETLoader": {"input": {"required": {"unet_name": [["FLUX1/flux1-dev-fp8.safetensors"]]}}},
            "DualCLIPLoader": {"input": {"required": {"clip_name1": [["t5xxl_fp8_e4m3fn_scaled.safetensors", "clip_l.safetensors"]]}}},
            "VAELoader": {"input": {"required": {"vae_name": [["ae.safetensors", "wan_2.1_vae.safetensors"]]}}},
            "UnetLoaderGGUF": {"python_module": "custom_nodes.comfyui-gguf-offline",
                               "input": {"required": {"unet_name": [["Wan2.1_gguf/wan2.1-t2v-14b-Q5_0.gguf"]]}}},
            "CLIPLoader": {"input": {"required": {"clip_name": [["umt5_xxl_fp8_e4m3fn_scaled.safetensors"]]}}},
            "CLIPTextEncode": {}, "FluxGuidance": {}, "EmptySD3LatentImage": {},
            "KSampler": {}, "VAEDecode": {}, "PreviewImage": {},
            "ModelSamplingSD3": {}, "EmptyHunyuanLatentVideo": {},
            "TeaCache": {}, "WanBlockSwapLocal": {},
            "VHS_VideoCombine": {"python_module": "custom_nodes.comfyui-videohelpersuite-offline"},
        }
        items = suite.heavy_video_cases(info, 123, frame_ladder=(17, 33))
        self.assertEqual([x[0] for x in items], [
            "flux_t2i_initial", "wan21_t2v_17f", "wan21_t2v_33f", "flux_t2i_return_swap"
        ])
        self.assertIn("11", items[2][2])  # WanBlockSwapLocal chained on 33f
        self.assertIn("11", items[3][2])  # TeaCache chained on return swap
        for name, case, graph in items:
            with self.subTest(name=name):
                check.validate_graph(case, graph)

    def test_facefusion_video_case_variants(self):
        with self.assertRaisesRegex(RuntimeError, "missing_facefusion_node"):
            suite.build_facefusion_video_case(self.root, {}, "t", 1)
        info = {
            "FaceFusionNode": {"python_module": "custom_nodes.comfyui-facefusion-node-offline"},
            "LoadImage": {},
            "RepeatImageBatch": {},
        }
        # 1. Multi-frame real face swapper + enhancer variant
        _, c1, g1 = suite.build_facefusion_video_case(
            self.root, info, "swap24", 42, frames=24,
            source_image_name="_wf_ff_src.png", target_image_name="_wf_ff_tgt.png",
            enable_swapper=True, enable_enhancer=True,
        )
        self.assertEqual(check.validate_graph(c1, g1), "FaceFusionNode")
        self.assertEqual(g1["2"]["class_type"], "RepeatImageBatch")
        self.assertEqual(g1["2"]["inputs"]["amount"], 24)
        self.assertTrue(g1["3"]["inputs"]["face_swapper"])
        self.assertTrue(g1["3"]["inputs"]["face_enhancer"])

        # 2. Fallback enhancer-only multi-frame video variant (no portraits)
        _, c2, g2 = suite.build_facefusion_video_case(self.root, info, "enh12", 43, frames=12)
        self.assertEqual(check.validate_graph(c2, g2), "FaceFusionNode")
        self.assertEqual(g2["2"]["inputs"]["batch_size"], 12)
        self.assertFalse(g2["3"]["inputs"]["face_swapper"])
        self.assertTrue(g2["3"]["inputs"]["face_enhancer"])


if __name__ == "__main__":
    unittest.main()
