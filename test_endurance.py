"""Offline unit tests for endurance.py restart detection and mixed-workload planning."""
from io import BytesIO
import types
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError

import check
import endurance as end


class EnduranceTests(unittest.TestCase):
    def test_restart_detector_both_signals(self):
        api = Mock()
        det = end.RestartDetector(api)
        det.rolling_prompt_id = "pid-12345678"
        det.temp_canary_file = "ComfyUI_temp_canary.png"

        # Healthy: history present + temp file returns PNG bytes
        api.call.side_effect = [{"pid-12345678": {"status": {"completed": True}}}, b"\x89PNG"]
        restarted, reasons = det.check_alive()
        self.assertFalse(restarted)
        self.assertEqual(reasons, [])

        # Restarted: history wiped + temp file 404
        api.call.side_effect = [{}, HTTPError("", 404, "Not Found", {}, BytesIO(b""))]
        restarted, reasons = det.check_alive()
        self.assertTrue(restarted)
        self.assertEqual(len(reasons), 2)
        self.assertTrue(any(r.startswith("history_wiped:") for r in reasons))
        self.assertTrue(any(r.startswith("temp_wiped:") for r in reasons))

    def test_build_cycle_plan_mixes_workloads(self):
        root = check.files()
        cases = check.json_file(root / "cases.json")
        index = {c["file"][:3]: (c, check.json_file(root / "workflows" / c["file"])) for c in cases}
        info = {
            "ImageResizeKJv2": {"python_module": "custom_nodes.comfyui-kjnodes-offline"},
            "VHS_DuplicateImages": {"python_module": "custom_nodes.comfyui-videohelpersuite-offline"},
            "TransitionMask+": {"python_module": "custom_nodes.comfyui-essentials-offline"},
            "MaskExpandBatch+": {"python_module": "custom_nodes.comfyui-essentials-offline"},
            "AutomaticSpeakerSeparation": {"python_module": "custom_nodes.comfyui-speaker-separation-offline"},
            "PreviewAny": {},
            "UNETLoader": {"input": {"required": {"unet_name": [["flux1-dev-fp8.safetensors"]]}}},
            "DualCLIPLoader": {"input": {"required": {"clip_name1": [["t5xxl_fp8_e4m3fn_scaled.safetensors", "clip_l.safetensors"]]}}},
            "VAELoader": {"input": {"required": {"vae_name": [["ae.safetensors", "wan_2.1_vae.safetensors"]]}}},
            "UnetLoaderGGUF": {"python_module": "custom_nodes.comfyui-gguf-offline",
                               "input": {"required": {"unet_name": [["Wan2.1_gguf/wan2.1-t2v-14b-Q5_0.gguf"]]}}},
            "CLIPLoader": {"input": {"required": {"clip_name": [["umt5_xxl_fp8_e4m3fn_scaled.safetensors"]]}}},
            "CLIPTextEncode": {}, "FluxGuidance": {}, "EmptySD3LatentImage": {},
            "KSampler": {}, "VAEDecode": {}, "PreviewImage": {},
            "ModelSamplingSD3": {}, "EmptyHunyuanLatentVideo": {},
            "VHS_VideoCombine": {"python_module": "custom_nodes.comfyui-videohelpersuite-offline"},
            "Apply CLAHE": {"python_module": "custom_nodes.comfyui-off-suite-offline"},
            "FaceFusionNode": {"python_module": "custom_nodes.comfyui-facefusion-node-offline"},
            "LoadImage": {},
            "RepeatImageBatch": {},
        }
        opts = types.SimpleNamespace(
            standard_per_cycle=6, include_extremes=True, include_vae=True,
            heavy_every_cycles=2, heavy_frames="17,33", heavy_timeout=300,
            facefusion_every_cycles=2, face_frames="24,36", face_video_path=None,
        )
        plan1 = end.build_cycle_plan(1, root, cases, index, info, 100, opts)
        groups1 = {g for g, *_ in plan1}
        self.assertEqual(groups1, {"standard", "soak", "oom_guard", "negative", "config_contract", "recovery", "vae"})

        plan2 = end.build_cycle_plan(2, root, cases, index, info, 100, opts, ff_assets=("s.png", "t.png", True))
        groups2 = {g for g, *_ in plan2}
        self.assertIn("heavy_video", groups2)
        self.assertIn("facefusion_video", groups2)


if __name__ == "__main__":
    unittest.main()
