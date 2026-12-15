"""Bounded API soak and negative tests. No model management or queue deletion."""
import argparse
import collections
import copy
import json
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError
from urllib.parse import quote
from uuid import uuid4
import check


def scenarios(index):
    # All dimensions remain small, including when a malformed graph is accepted.
    edits = [
        ("invalid_integer", "005", "1", "a", "bad", 'invalid_input_type'),
        ("invalid_operator", "005", "1", "op", "not_an_op", 'value_not_in_list'),
        ("invalid_link", "005", "2", "source", ["9999", 0], 'exception_during_validation'),
        ("missing_input", "005", "1", "a", None, 'required_input_missing'),
        ("zero_width", "149", "1", "width", 0, 'value_smaller_than_min'),
        ("negative_batch", "149", "1", "batch_size", -1, 'value_smaller_than_min'),
        ("negative_threshold", "164", "2", "low_threshold", -1, 'value_smaller_than_min'),
        ("invalid_crop_direction", "165", "2", "crop_direction", "unknown", 'value_not_in_list'),
        ("empty_sigmas", "136", "1", "custom_sigmas", "", "sigma"),
        ("invalid_float", "139", "2", "Number", "not-a-number", "float"),
        ("empty_dialogue", "144", "1", "script", "", 'custom_validation_failed'),
        ("malformed_cues", "156", "1", "cues_json", "[", "cues"),
        ("outside_image", "175", "2", "x", 96, "crop"),
    ]
    for name, ref, node, field, value, reason in edits:
        case, src = index[ref]
        graph = copy.deepcopy(src)
        args = graph[node]["inputs"]
        if value is None:
            del args[field]
        else:
            args[field] = value
        yield name, case, graph, (reason, node)


def variations(index, rounds, seed, profile="standard"):
    refs = ("149", "164", "101", "171", "175", "005")
    if profile == "extended":
        refs = refs + ("056", "104")
    for turn in range(rounds):
        for ref in refs:
            if ref not in index:
                continue
            original, src = index[ref]
            case, graph = copy.deepcopy((original, src))
            args = graph["1"]["inputs"]
            if ref == "005":
                args["a"] = (seed + turn) % 500000 + 10
                case["expect"]["contains"] = str(args["a"] * args["b"])
            else:
                args["color"] = (seed + 65537 * turn + int(ref)) & 0xffffff
                if ref == "149":
                    width, height, batch = ((96,64,1), (320,192,2), (640,384,3), (1024,576,2))[turn % 4]
                    args.update(width=width, height=height, batch_size=batch)
                    case["expect"].update(width=width, height=height, count=batch)
                elif ref == "056":
                    width, height = ((128, 96), (256, 192), (512, 384), (384, 256))[turn % 4]
                    graph[case["target"]]["inputs"].update(width=width, height=height)
                    case["expect"].update(width=width, height=height)
                elif ref == "104":
                    mult = (2, 3, 4, 2)[turn % 4]
                    graph[case["target"]]["inputs"]["multiply_by"] = mult
                    case["expect"]["contains"] = str(args["batch_size"] * mult)
            yield turn + 1, case, graph


def oom_guard_scenarios(index, info):
    """Build real oversized-tensor boundary cases that must be rejected by _offline_memory preflight.

    Inputs themselves are tiny (~0.75-3 MiB); only the target node's requested output exceeds
    host RAM/VRAM (96-512 GiB) so a working preflight guard rejects cleanly in milliseconds
    without allocating or triggering the container OOM killer.
    """
    candidates = [
        (
            "kj_resize_cpu_oom",
            "056",
            "comfyui-kjnodes-offline",
            "ImageResizeKJv2",
            {
                "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 64, "color": 123456}},
                "2": {"class_type": "ImageResizeKJv2", "inputs": {
                    "image": ["1", 0], "width": 16384, "height": 16384,
                    "upscale_method": "bilinear", "keep_proportion": "stretch",
                    "pad_color": "0, 0, 0", "crop_position": "center", "divisible_by": 2, "device": "cpu",
                }},
                "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}},
            },
            "2",
        ),
        (
            "kj_resize_gpu_oom",
            "056",
            "comfyui-kjnodes-offline",
            "ImageResizeKJv2",
            {
                "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 16, "color": 234567}},
                "2": {"class_type": "ImageResizeKJv2", "inputs": {
                    "image": ["1", 0], "width": 16384, "height": 16384,
                    "upscale_method": "bilinear", "keep_proportion": "stretch",
                    "pad_color": "0, 0, 0", "crop_position": "center", "divisible_by": 2, "device": "gpu",
                }},
                "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}},
            },
            "2",
        ),
        (
            "vhs_duplicate_oom",
            "104",
            "comfyui-videohelpersuite-offline",
            "VHS_DuplicateImages",
            {
                "1": {"class_type": "EmptyImage", "inputs": {"width": 512, "height": 512, "batch_size": 1, "color": 345678}},
                "2": {"class_type": "VHS_DuplicateImages", "inputs": {"images": ["1", 0], "multiply_by": 100000}},
                "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}},
            },
            "2",
        ),
        (
            "essentials_transition_mask_oom",
            "022",
            "comfyui-essentials-offline",
            "TransitionMask+",
            {
                "1": {"class_type": "TransitionMask+", "inputs": {
                    "width": 8192, "height": 8192, "frames": 1000,
                    "start_frame": 0, "end_frame": 1000,
                    "transition_type": "horizontal slide", "timing_function": "linear",
                }},
                "2": {"class_type": "MaskToImage", "inputs": {"mask": ["1", 0]}},
                "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}},
            },
            "1",
        ),
        (
            "essentials_mask_expand_oom",
            "022",
            "comfyui-essentials-offline",
            "MaskExpandBatch+",
            {
                "1": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": 512, "height": 512}},
                "2": {"class_type": "MaskExpandBatch+", "inputs": {"mask": ["1", 0], "size": 500000, "method": "repeat all"}},
                "3": {"class_type": "MaskToImage", "inputs": {"mask": ["2", 0]}},
                "4": {"class_type": "PreviewImage", "inputs": {"images": ["3", 0]}},
            },
            "2",
        ),
    ]
    for name, recovery_ref, package, cls_name, graph, target_id in candidates:
        if cls_name not in info:
            continue
        if recovery_ref not in index:
            continue
        case = dict(file=f"{recovery_ref}-{name}.json", package=package, target=target_id,
                    output=str(max(int(k) for k in graph)), expect=dict(kind="image", width=64, height=64))
        yield name, recovery_ref, case, graph, ("oom_guard", target_id)


def config_contract_scenarios(info):
    """Build safe missing-config / validation contract tests for sanitized offline API/service nodes.

    Never sends real external network traffic: nodes that fall back to server env vars are only
    invoked when their /object_info default is empty or via an explicit non-env input flag.
    """
    if "DreaminaSeedanceTextToVideo" in info:
        graph = {
            "1": {"class_type": "Simple String", "inputs": {"string": "contract test"}} if "Simple String" in info else None,
            "2": {"class_type": "DreaminaSeedanceTextToVideo", "inputs": {
                "prompt": ["1", 0] if "Simple String" in info else "contract test",
                "base_url": "",
                "aspect_ratio": "16:9",
                "duration": 5,
                "resolution": "720p",
                "generate_audio": False,
                "camera_fixed": False,
                "seed": 1,
                "poll_interval": 3.0,
                "max_wait_time": 60,
                "use_env_url": False,
            }},
            "3": {"class_type": "PreviewAny", "inputs": {"source": ["2", 3]}},
        }
        if graph["1"] is None:
            del graph["1"]
        if "PreviewAny" in info:
            case = dict(file="901-dreamina-missing-config.json", package="comfyui-dreamina-seedance-offline",
                        target="2", output="3", expect=dict(kind="text", contains="DREAMINA"))
            yield "dreamina_missing_base_url", case, graph, ("config_contract", "2", r"DREAMINA_BASE_URL|base_url")

    if "FaceFusionNode" in info and "EmptyImage" in info:
        # Validate locally before the native worker starts. No media files or inference.
        graph = check.json_file(Path(__file__).resolve().parent / "examples" / "FaceFusion-image.api.json")
        graph["1"] = {"class_type": "EmptyImage",
                      "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0}}
        del graph["2"]
        del graph["3"]["inputs"]["target_image"]
        case = dict(file="902-facefusion-missing-target.json", package="comfyui-facefusion-node-offline",
                    target="3", output="3", expect=dict(kind="text", contains="target_image"))
        yield "facefusion_missing_target", case, graph, (
            "config_contract", "3", r"target_image.*target_video_path|requires a target image or a target video")

    if "AutomaticSpeakerSeparation" in info and "PreviewAny" in info:
        graph = {
            "1": {"class_type": "AutomaticSpeakerSeparation", "inputs": {"media_file": ""}},
            "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 2]}},
        }
        case = dict(file="903-speaker-sep-empty-input.json", package="comfyui-speaker-separation-offline",
                    target="1", output="2", expect=dict(kind="text", contains="音频"))
        yield "speaker_sep_empty_media", case, graph, ("config_contract", "1", r"请提供音频或视频文件|media_file")


def recovery(index, ref, seed):
    """Rerun the affected workflow with a valid, fresh input."""
    case, graph = copy.deepcopy(index[ref])
    a = graph["1"]["inputs"]
    if ref == "005":
        a["a"] = seed % 500000 + 1
        case["expect"]["contains"] = str(a["a"] * a["b"])
    elif ref == "136":
        a["custom_sigmas"] = a["custom_sigmas"].replace("0.975", str(.91 + (seed % 50000) / 1e6))
    elif ref == "139":
        value = seed % 800 + 11
        graph["2"]["inputs"]["Number"] = str(value + .25)
        case["expect"]["contains"] = str(-7 * (value + .25))
    elif ref == "144":
        a["script"] += f"\nNarrator|Line {seed}|EN|1.0"
    elif ref == "156":
        cues = json.loads(a["cues_json"])
        cues[0]["text"] += "-" + str(seed)
        a["cues_json"] = json.dumps(cues)
        case["expect"]["contains"] = cues[0]["text"]
    else:
        a["color"] = seed & 0xffffff
        if case["expect"]["kind"] == "image":
            case["expect"]["count"] = a["batch_size"]
    return case, graph


def _combo_options(info, node_name, field):
    req = info.get(node_name, {}).get("input", {}).get("required", {}).get(field)
    if not req:
        return []
    if isinstance(req[0], list):
        return req[0]
    if req[0] == "COMBO" and len(req) > 1 and isinstance(req[1], dict):
        return req[1].get("options", [])
    return []


def _pick_model(options, preferences):
    if not options:
        return None
    opt_set = set(options)
    for pref in preferences:
        if pref in opt_set:
            return pref
    lower_opts = [(o.lower(), o) for o in options]
    for pref in preferences:
        needle = pref.lower()
        for lo, orig in lower_opts:
            if needle in lo:
                return orig
    return None


def heavy_video_cases(info, seed, frame_ladder=(17, 33), flux_steps=4, wan_steps=3):
    """Build real heavy-model & video-generation end-to-end workflows (FLUX.1 12B <-> Wan2.1 14B).

    Dynamically discovers mounted weights from /object_info so the suite adapts across Pods:
      1. heavy_flux_t2i: FLUX.1-dev 12B FP8 + DualCLIP (T5-XXL + CLIP-L) + AE -> PNG assertion
      2. heavy_wan21_t2v_<N>f: Cross-model switch to Wan2.1 14B GGUF + UMT5-XXL + Wan VAE
         + VHS_VideoCombine H.264 MP4 encoding -> MP4 header & size assertion (frame ladder)
      3. heavy_flux_return: Reverse cross-model switch back to FLUX.1-dev 12B -> PNG assertion
    """
    cases_out = []

    # 1. Discover FLUX.1-dev components
    unets = _combo_options(info, "UNETLoader", "unet_name")
    clips = _combo_options(info, "DualCLIPLoader", "clip_name1")
    vaes = _combo_options(info, "VAELoader", "vae_name")
    flux_unet = _pick_model(unets, ["flux1-dev-fp8.safetensors", "FLUX1/flux1-dev-fp8.safetensors", "nvfp4/flux1-dev-nvfp4.safetensors", "flux1-dev"])
    flux_t5 = _pick_model(clips, ["t5xxl_fp8_e4m3fn_scaled.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "t5/t5xxl_fp8_e4m3fn.safetensors"])
    flux_clip_l = _pick_model(clips, ["clip_l.safetensors"])
    flux_vae = _pick_model(vaes, ["ae.safetensors", "FLUX1/ae.safetensors"])
    has_flux = all([flux_unet, flux_t5, flux_clip_l, flux_vae]) and all(
        n in info for n in ("UNETLoader", "DualCLIPLoader", "VAELoader", "CLIPTextEncode",
                            "FluxGuidance", "EmptySD3LatentImage", "KSampler", "VAEDecode", "PreviewImage")
    )

    def make_flux(name, run_seed, w=512, h=512, use_teacache=False):
        wdtype = "fp8_e4m3fn" if "fp8" in flux_unet.lower() else "default"
        model_ref = ["1", 0]
        graph = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": flux_unet, "weight_dtype": wdtype}},
            "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": flux_t5, "clip_name2": flux_clip_l, "type": "flux"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": flux_vae}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": f"cinematic studio still life, sharp lighting, seed {run_seed}"}},
            "5": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["4", 0], "guidance": 3.5}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
            "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        }
        if use_teacache and "TeaCache" in info:
            graph["11"] = {"class_type": "TeaCache", "inputs": {
                "model": ["1", 0], "model_type": "flux", "rel_l1_thresh": 0.4,
                "start_percent": 0.0, "end_percent": 1.0, "cache_device": "cuda",
            }}
            model_ref = ["11", 0]
        graph["8"] = {"class_type": "KSampler", "inputs": {
            "model": model_ref, "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
            "seed": run_seed, "steps": flux_steps, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        }}
        graph["9"] = {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}}
        graph["10"] = {"class_type": "PreviewImage", "inputs": {"images": ["9", 0]}}
        case = dict(file=f"heavy-{name}.json", package="core", target="8", output="10",
                    expect=dict(kind="image", width=w, height=h, count=1))
        return name, case, graph

    # 2. Discover Wan2.1 14B T2V video components
    gguf_unets = _combo_options(info, "UnetLoaderGGUF", "unet_name")
    wan_clips = _combo_options(info, "CLIPLoader", "clip_name")
    wan_gguf = _pick_model(gguf_unets, ["Wan2.1_gguf/wan2.1-t2v-14b-Q5_0.gguf", "wan2.1-t2v-14b", "wan2.1_t2v"])
    wan_clip = _pick_model(wan_clips, ["umt5_xxl_fp8_e4m3fn_scaled.safetensors", "umt5-xxl-enc-fp8_e4m3fn.safetensors", "umt5"])
    wan_vae = _pick_model(vaes, ["wan_2.1_vae.safetensors", "Wan2_1_VAE_bf16.safetensors"])
    has_wan = all([wan_gguf, wan_clip, wan_vae]) and all(
        n in info for n in ("UnetLoaderGGUF", "CLIPLoader", "VAELoader", "ModelSamplingSD3",
                            "CLIPTextEncode", "EmptyHunyuanLatentVideo", "KSampler", "VAEDecode", "VHS_VideoCombine")
    )

    def make_wan(name, run_seed, w, h, frames, use_blockswap=False):
        gguf_mod = info.get("UnetLoaderGGUF", {}).get("python_module", "")
        pkg = gguf_mod.split("custom_nodes.", 1)[1] if gguf_mod.startswith("custom_nodes.") else "core"
        model_ref = ["2", 0]
        graph = {
            "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": wan_gguf}},
            "2": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
            "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": wan_clip, "type": "wan"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": wan_vae}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": f"ocean waves moving gently under sunset light, smooth motion, seed {run_seed}"}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "blurry, static, distorted"}},
            "7": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": w, "height": h, "length": frames, "batch_size": 1}},
        }
        if use_blockswap and "WanBlockSwapLocal" in info:
            graph["11"] = {"class_type": "WanBlockSwapLocal", "inputs": {
                "model": ["2", 0], "blocks_to_swap": 10,
                "offload_img_emb": False, "offload_txt_emb": False, "use_non_blocking": False,
            }}
            model_ref = ["11", 0]
        graph["8"] = {"class_type": "KSampler", "inputs": {
            "model": model_ref, "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
            "seed": run_seed, "steps": wan_steps, "cfg": 5.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        }}
        graph["9"] = {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}}
        graph["10"] = {"class_type": "VHS_VideoCombine", "inputs": {
            "images": ["9", 0], "frame_rate": 16.0, "loop_count": 0,
            "filename_prefix": f"wf_check_{name}", "format": "video/h264-mp4",
            "pingpong": False, "save_output": False,
        }}
        case = dict(file=f"heavy-{name}.json", package="core", target="8", output="10",
                    expect=dict(kind="video", format="mp4", min_bytes=1024))
        return name, case, graph

    if has_flux:
        cases_out.append(make_flux("flux_t2i_initial", seed + 11, 512, 512, use_teacache=False))
    if has_wan:
        for idx_f, frames in enumerate(frame_ladder):
            w, h = (480, 320) if frames <= 17 else (512, 320)
            cases_out.append(make_wan(f"wan21_t2v_{frames}f", seed + 101 + idx_f, w, h, frames,
                                      use_blockswap=(idx_f > 0)))
    if has_flux and has_wan:
        # Bidirectional heavy swap back from Wan2.1 14B -> FLUX.1 12B (with TeaCache acceleration if installed)
        cases_out.append(make_flux("flux_t2i_return_swap", seed + 211, 512, 512, use_teacache=True))
    if not cases_out:
        raise RuntimeError("missing_heavy_models")
    return cases_out


def build_facefusion_video_case(
    root, info, name, seed, frames=24, width=384, height=384,
    source_image_name=None, target_image_name=None, target_video_path=None,
    enable_swapper=False, enable_enhancer=True,
):
    """Build a multi-frame CUDA FaceFusionNode video workload from the canonical example template."""
    if "FaceFusionNode" not in info:
        raise RuntimeError("missing_facefusion_node")
    graph = check.json_file(root / "examples" / "FaceFusion-smoke-video.api.json")
    ff = graph["3"]["inputs"]
    ff["filename_prefix"] = f"FFMix_{name}_{seed}"
    ff["subfolder"] = "FaceFusionChecks"
    ff["execution_provider"] = "cuda"
    ff["execution_thread_count"] = 4
    ff["face_swapper"] = bool(enable_swapper)
    ff["face_enhancer"] = bool(enable_enhancer)
    ff["fps"] = 24.0

    if target_video_path and source_image_name and "LoadImage" in info:
        graph["1"] = {"class_type": "LoadImage", "inputs": {"image": source_image_name}}
        del graph["2"]
        ff.pop("target_image", None)
        ff["target_video_path"] = target_video_path
    elif source_image_name and target_image_name and "LoadImage" in info and "RepeatImageBatch" in info:
        graph["1"] = {"class_type": "LoadImage", "inputs": {"image": source_image_name}}
        graph["4"] = {"class_type": "LoadImage", "inputs": {"image": target_image_name}}
        graph["2"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["4", 0], "amount": int(frames)}}
        ff["target_image"] = ["2", 0]
    else:
        graph["1"]["inputs"].update(width=width, height=height, batch_size=1, color=seed & 0xffffff)
        graph["2"]["inputs"].update(width=width, height=height, batch_size=int(frames), color=(seed * 31 + 17) & 0xffffff)
        ff["face_swapper"] = False
        ff["face_enhancer"] = True

    ff_mod = info.get("FaceFusionNode", {}).get("python_module", "")
    pkg = ff_mod.split("custom_nodes.", 1)[1] if ff_mod.startswith("custom_nodes.") else "comfyui-facefusion-node-offline"
    case = dict(
        file=f"ff-{name}.json",
        package=pkg,
        target="3",
        output="3",
        output_class="FaceFusionNode",
        allow_self_output=True,
        expect=dict(kind="video", format="mp4", min_bytes=512, allow_subfolder=True, allow_output_type=True),
    )
    return name, case, graph


def prepare_face_portraits(api, info, seed, face_source_url=None, timeout=180):
    """Prepare real human face source/target PNGs in ComfyUI input/ for full face_swapper+enhancer stress.

    1. If `face_source_url` is provided, downloads and uploads it as source/target.
    2. Else if FLUX.1-dev is mounted, generates two distinct crisp 512x512 studio portraits on the fly
       so scrfd detects faces on 100% of frames and runs full hyperswap + gfpgan CUDA video swap.
    3. Otherwise returns (None, None, False) so caller falls back to enhancer-only multi-frame video.
    """
    if "LoadImage" not in info:
        return None, None, False
    if face_source_url:
        raw, ext = check.fetch_image_from_url(face_source_url, timeout=api.timeout)
        r1 = api.upload_image(raw, f"_wf_ff_src{ext}", image_type="input", overwrite=True)
        r2 = api.upload_image(raw, f"_wf_ff_tgt{ext}", image_type="input", overwrite=True)
        return r1["name"], r2["name"], True

    unets = _combo_options(info, "UNETLoader", "unet_name")
    clips = _combo_options(info, "DualCLIPLoader", "clip_name1")
    vaes = _combo_options(info, "VAELoader", "vae_name")
    flux_unet = _pick_model(unets, ["flux1-dev-fp8.safetensors", "FLUX1/flux1-dev-fp8.safetensors", "nvfp4/flux1-dev-nvfp4.safetensors", "flux1-dev"])
    flux_t5 = _pick_model(clips, ["t5xxl_fp8_e4m3fn_scaled.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "t5/t5xxl_fp8_e4m3fn.safetensors"])
    flux_clip_l = _pick_model(clips, ["clip_l.safetensors"])
    flux_vae = _pick_model(vaes, ["ae.safetensors", "FLUX1/ae.safetensors"])
    if not (all([flux_unet, flux_t5, flux_clip_l, flux_vae]) and all(
        n in info for n in ("UNETLoader", "DualCLIPLoader", "VAELoader", "CLIPTextEncode",
                            "FluxGuidance", "EmptySD3LatentImage", "KSampler", "VAEDecode", "PreviewImage")
    )):
        return None, None, False

    wdtype = "fp8_e4m3fn" if "fp8" in flux_unet.lower() else "default"
    prompts = [
        ("_wf_ff_src.png", "close-up front-facing studio headshot portrait of a young woman looking straight at camera, clear face, sharp focus, plain neutral background", seed + 101),
        ("_wf_ff_tgt.png", "close-up front-facing studio headshot portrait of a young man looking straight at camera, clear face, sharp focus, plain neutral background", seed + 202),
    ]
    uploaded = []
    for fname, prompt_text, pseed in prompts:
        graph = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": flux_unet, "weight_dtype": wdtype}},
            "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": flux_t5, "clip_name2": flux_clip_l, "type": "flux"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": flux_vae}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt_text}},
            "5": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["4", 0], "guidance": 3.5}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
            "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
            "8": {"class_type": "KSampler", "inputs": {
                "model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
                "seed": pseed, "steps": 6, "cfg": 1.0,
                "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
            }},
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
            "10": {"class_type": "PreviewImage", "inputs": {"images": ["9", 0]}},
        }
        resp = api.call("/prompt", {"client_id": str(uuid4()), "prompt": graph})
        pid = resp.get("prompt_id")
        if not pid:
            return None, None, False
        deadline = time.monotonic() + timeout
        img_bytes = None
        while time.monotonic() < deadline:
            time.sleep(0.3)
            rec = api.call("/history/" + quote(pid, safe="")).get(pid)
            if not rec:
                continue
            status = rec.get("status", {})
            if not status.get("completed") or status.get("status_str") != "success":
                return None, None, False
            imgs = rec.get("outputs", {}).get("10", {}).get("images", [])
            if not imgs:
                return None, None, False
            q = check.parse.urlencode({"filename": imgs[0]["filename"], "type": imgs[0].get("type", "temp")})
            img_bytes = api.call("/view?" + q, binary=True)
            break
        if not img_bytes:
            return None, None, False
        up = api.upload_image(img_bytes, fname, image_type="input", overwrite=True)
        uploaded.append(up["name"])
    return uploaded[0], uploaded[1], True


def vae_cases(root, info, rounds, seed, clahe_package="custom_nodes.comfyui-off-suite-offline"):
    graph = check.json_file(root/"examples"/"vae-roundtrip.json")
    name = graph["3"]["inputs"]["vae_name"]
    if name not in info.get("VAELoader", {}).get("input", {}).get("required", {}).get("vae_name", [[]])[0]:
        raise RuntimeError("missing_vae")
    if clahe_package == "any":
        if "Apply CLAHE" not in info:
            raise RuntimeError("missing_clahe")
    elif info.get("Apply CLAHE", {}).get("python_module") != clahe_package:
        raise RuntimeError("clahe_provider_conflict")
    for n in range(4 * rounds):
        w, h, b = ((256,192,1), (512,384,1), (768,512,1), (512,384,2))[n % 4]
        g = copy.deepcopy(graph)
        g["1"]["inputs"].update(width=w, height=h, batch_size=b, color=(seed+171123*n) & 0xffffff)
        case = dict(file="vae-roundtrip.json", package="comfyui-art-venture-offline",
                    target="6", output="7", expect=dict(kind="image", width=w//2, height=h//2, count=b))
        yield n // 4 + 1, f"vae-{n+1}-{w}x{h}x{b}", case, g


class Monitor:
    def __init__(self, api, local):
        self.api, self.local = api, local
        self.samples = []
        self.start = time.monotonic()
        self.stop = threading.Event()

    def sample(self):
        s = self.api.call("/system_stats")
        gpu = next((d for d in s["devices"] if d.get("type") == "cuda"), None)
        if not gpu:
            raise RuntimeError("cuda_required")
        self.version = s["system"].get("comfyui_version")
        m = dict(sec=round(time.monotonic()-self.start, 3), gpu_free=gpu["vram_free"],
                 gpu_total=gpu["vram_total"], ram_free=s["system"]["ram_free"],
                 ram_total=s["system"].get("ram_total"),
                 torch_reserved=gpu.get("torch_vram_total"))
        if self.local:
            root = Path("/sys/fs/cgroup")
            m["current"] = int((root/"memory.current").read_text())
            m["limit"] = int((root/"memory.max").read_text())
            m["events"] = {k:int(v) for k,v in (x.split() for x in (root/"memory.events").read_text().splitlines())}
            m["pid1_rss"] = int(re.search(r"VmRSS:\s+(\d+)", Path("/proc/1/status").read_text())[1])*1024
            m["pid1_start"] = Path("/proc/1/stat").read_text().split()[21]
        self.samples.append(m)
        return m

    def watch(self):
        while not self.stop.wait(.5):
            try:
                self.sample()
            except Exception:
                self.stop.set()

    def ready(self, min_gpu_free_gib=8.0, min_ram_free_gib=3.0):
        if self.stop.is_set() or not self.samples or time.monotonic()-self.start-self.samples[-1]["sec"] > 10:
            raise RuntimeError("sampler_unavailable")
        m = self.samples[-1]
        if m["gpu_free"] < min_gpu_free_gib * 2**30 or m["ram_free"] < min_ram_free_gib * 2**30:
            raise RuntimeError("insufficient_headroom")
        if self.local:
            first = self.samples[0]
            if m["current"] > m["limit"] * .75 or m["limit"]-m["current"] < 4 * 2**30:
                raise RuntimeError("cgroup_pressure")
            if m["pid1_start"] != first["pid1_start"] or any(m["events"][k] != first["events"][k] for k in ("oom", "oom_kill", "max", "high")):
                raise RuntimeError("memory_event_or_restart")
        if self.api.pending():
            raise RuntimeError("busy")


def execute(api, info, case, graph, expected=None, timeout=75):
    cls = check.validate_graph(case, graph) if expected is None else graph[case["target"]]["class_type"]
    if cls not in info:
        return "missing", ""
    if case.get("package") != "core" and info[cls].get("python_module") != "custom_nodes." + case["package"]:
        return "provider_conflict", ""
    try:
        response = api.call("/prompt", {"client_id": str(uuid4()), "prompt":graph})
    except HTTPError as exc:
        if exc.code != 400:
            raise
        error = json.loads(exc.read(1024*1024))
        kinds = {e.get("type") for v in error.get("node_errors", {}).values() for e in v.get("errors", [])}
        if (expected and kinds == {expected[0]} and
                error.get("error", {}).get("type") == "prompt_outputs_failed_validation"):
            return "rejected", expected[0]
        return "http_400", "unexpected_validation_error"
    prompt_id = response.get("prompt_id")
    if not prompt_id or response.get("node_errors"):
        return "invalid_submission", ""
    deadline = time.monotonic() + timeout
    while time.monotonic()<deadline:
        time.sleep(.15)
        record = api.call("/history/"+quote(prompt_id, safe="")).get(prompt_id)
        if not record:
            continue
        status = record["status"]
        for tag, data in status.get("messages",[]):
            if tag != "execution_error":
                continue
            msg = data.get("exception_message","")
            kind = str(data.get("exception_type","")).split(".")[-1]
            if not re.fullmatch(r"[A-Za-z_][a-zA-Z_0-9]{0,48}", kind):
                kind = "Exception"
            patterns = dict(sigma="empty sigma list", float="invalid value provided for float",
                            cues="invalid_request|json|cues", crop="invalid crop dimensions",
                            oom_guard=r"out of memory|outofmemory|RAMPressureInterrupt|MemoryBudgetExceeded|available.*budget|needs .* MiB")
            node = str(data.get("node_id"))
            if expected and expected[0] == "oom_guard":
                if node == expected[1] and re.search(patterns["oom_guard"], kind + " " + msg, re.I):
                    return "rejected", f"oom_guard:{kind}:{node}"
                return "unexpected_oom_error", kind + ":" + (node if node in graph else "?")
            if expected and expected[0] == "config_contract":
                pat = expected[2] if len(expected) > 2 else r"未配置|missing|empty"
                if node == expected[1] and re.search(pat, msg, re.I):
                    return "rejected", f"config_contract:{kind}:{node}"
                return "unexpected_contract_error", kind + ":" + (node if node in graph else "?")
            if re.search(r"out of memory|outofmemory|RAMPressureInterrupt|MemoryBudgetExceeded", kind+" "+msg, re.I):
                return "memory_error",kind
            hit = (expected and expected[0] in patterns and node == expected[1]
                   and re.search(patterns[expected[0]], msg, re.I))
            return ("rejected" if hit else check.classify(msg)), kind + ":" + (node if node in graph else "?")
        if not status.get("completed") or status.get("status_str") != "success":
            return "execution_error",""
        if expected:
            return "unexpected_accept",""
        try:
            check.check_output(api, case, record)
            if "count" in case["expect"] and len(record["outputs"][case["output"]]["images"]) != case["expect"]["count"]:
                return "batch_count",""
        except ValueError as exc:
            return "bad_output",str(exc)[:55]
        cached = {str(n) for tag, d in status["messages"] if tag=="execution_cached" for n in d["nodes"]}
        return ("cached" if case["target"] in cached else "pass"), ""
    return "timeout",""


def settle_after_free(monitor, max_wait=15.0, interval=1.0, stable_gib=0.15):
    """Poll /system_stats after /free until GPU unload + Python gc.collect() stabilize."""
    deadline = time.monotonic() + max_wait
    prev = monitor.sample()
    stable_hits = 0
    while time.monotonic() < deadline:
        time.sleep(interval)
        cur = monitor.sample()
        ram_delta = abs(cur["ram_free"] - prev["ram_free"]) / 2**30
        vram_delta = abs(cur["gpu_free"] - prev["gpu_free"]) / 2**30
        if ram_delta <= stable_gib and vram_delta <= stable_gib:
            stable_hits += 1
            if stable_hits >= 2:
                return cur
        else:
            stable_hits = 0
        prev = cur
    return prev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8188")
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--mode", choices=["smoke","negative","soak","vae","oom_guard","config_contract","heavy_video","facefusion_mix"], required=True)
    p.add_argument("--rounds", type=int, default=6, choices=range(1,101), metavar="1..100")
    p.add_argument("--heavy-frames", default="17,33",
                   help="Comma-separated frame counts for Wan2.1 video ladder in heavy_video mode (e.g. 17,33)")
    p.add_argument("--face-frames", default="24,36",
                   help="Comma-separated frame counts for FaceFusionNode video jobs in facefusion_mix mode (e.g. 24,36)")
    p.add_argument("--face-source-url", default=None,
                   help="Optional HTTP(S) portrait URL for facefusion_mix (if omitted, auto-generates real portraits via FLUX.1 when mounted)")
    p.add_argument("--face-video-path", default=None,
                   help="Optional server-local target MP4 path for FaceFusionNode in facefusion_mix mode")
    p.add_argument("--heavy-timeout", type=int, default=300,
                   help="Per-stage execution timeout in seconds for heavy_video / facefusion_mix mode")
    p.add_argument("--soak-profile", choices=["standard", "extended"], default="standard",
                   help="Soak workload mix: standard (6 core cases) or extended (adds KJNodes resize + VHS frame batch)")
    p.add_argument("--random-images", action="store_true",
                   help="Replace EmptyImage inputs in soak/smoke with freshly generated textured PNGs uploaded via /upload/image")
    p.add_argument("--image-url", default=None,
                   help="Optional HTTP(S) image URL to use with --random-images instead of procedural PNGs")
    p.add_argument("--max-ram-drop-gib", type=float, default=2.0,
                   help="Post-soak RAM leak threshold in GiB after cache free (0 to disable)")
    p.add_argument("--max-vram-drop-gib", type=float, default=1.5,
                   help="Post-soak VRAM leak threshold in GiB after cache free (0 to disable)")
    p.add_argument("--clahe-package", default="custom_nodes.comfyui-off-suite-offline",
                   help="Expected python_module for Apply CLAHE in vae mode, or 'any' to accept any registered provider")
    p.add_argument("--local-cgroup", action="store_true", help="Linux cgroup v2 in the same container as the server")
    opts = p.parse_args()
    if opts.local_cgroup and opts.url != "http://127.0.0.1:8188":
        p.error("Local cgroup mode requires the default loopback endpoint")
    opts.reports.mkdir(parents=True, exist_ok=False)
    root = check.files()
    api = check.API(opts.url, 20)
    monitor = Monitor(check.API(opts.url,20),opts.local_cgroup)
    cases = check.json_file(root/"cases.json")
    index = {x["file"][:3]:(x,check.json_file(root/"workflows"/x["file"])) for x in cases}
    records = []
    watch = threading.Thread(target=monitor.watch,daemon=True)
    seed = int(time.time()*1000)%999983
    stop = None
    leak_summary = {}
    def run(group, name, c, graph, expected=None, turn=0, timeout=75, min_gpu_free_gib=8.0):
        monitor.ready(min_gpu_free_gib=min_gpu_free_gib)
        start = time.monotonic()
        result, note = execute(api, info, c, graph, expected, timeout=timeout)
        duration = round(time.monotonic()-start,3)
        row = dict(group=group,name=name,case=c["file"][:3],result=result,note=note,seconds=duration,
                   turn=turn,sec=round(time.monotonic()-monitor.start,3))
        records.append(row)
        if result not in ("pass","rejected"):
            print(name, result, note,flush=True)
        if result in ("memory_error","timeout"):
            raise RuntimeError(result)
        if len(records)%20==0:
            print("completed",len(records),flush=True)
        return result
    try:
        if opts.mode in ("heavy_video", "facefusion_mix") and not api.pending():
            api.free_cache(unload_models=True, settle_seconds=2.0)
        monitor.sample()
        monitor.ready()
        watch.start()
        info = api.call("/object_info")
        if opts.mode == "vae":
            for turn, name, case, graph in vae_cases(root, info, opts.rounds, seed, clahe_package=opts.clahe_package):
                if run("vae", name, case, graph, turn=turn) != "pass":
                    raise RuntimeError("vae_case_failed")
                time.sleep(.45)
        if opts.mode=="smoke":
            uploaded_cache = {}
            for num, (case,graph) in index.items():
                run_graph = check.randomize_image_graph(api, info, graph, seed + int(num) * 997,
                                                        uploaded_cache=uploaded_cache, image_url=opts.image_url) if opts.random_images else graph
                run("smoke",num,case,run_graph)
        if opts.mode=="negative":
            for j,(name,c,g,expected) in enumerate(scenarios(index)):
                run("negative", name,c,g,expected)
                recover, graph = recovery(index, c["file"][:3], seed+j)
                if run("recovery",name+"_recovery",recover,graph)!="pass":
                    raise RuntimeError("recovery_failed")
        if opts.mode=="oom_guard":
            guard_cases = list(oom_guard_scenarios(index, info))
            if not guard_cases:
                raise RuntimeError("no_oom_guard_targets_installed")
            for j, (name, recovery_ref, c, g, expected) in enumerate(guard_cases):
                res = run("oom_guard", name, c, g, expected)
                if res != "rejected":
                    raise RuntimeError(f"oom_guard_not_rejected:{name}:{res}")
                recover, rgraph = recovery(index, recovery_ref, seed + 100 + j)
                if run("recovery", name + "_recovery", recover, rgraph) != "pass":
                    raise RuntimeError(f"oom_guard_recovery_failed:{name}")
        if opts.mode=="config_contract":
            contract_cases = list(config_contract_scenarios(info))
            if not contract_cases:
                print("config_contract: no eligible unconfigured sanitized nodes installed; skipping", flush=True)
            for j, (name, c, g, expected) in enumerate(contract_cases):
                res = run("config_contract", name, c, g, expected)
                if res != "rejected":
                    raise RuntimeError(f"config_contract_not_rejected:{name}:{res}")
                recover, rgraph = recovery(index, "005", seed + 200 + j)
                if run("recovery", name + "_recovery", recover, rgraph) != "pass":
                    raise RuntimeError(f"config_contract_recovery_failed:{name}")
        if opts.mode=="soak":
            api.free_cache(unload_models=False)
            baseline = monitor.sample()
            for idx_i, (turn, c, g) in enumerate(variations(index, opts.rounds, seed, profile=opts.soak_profile)):
                run_graph = (check.randomize_image_graph(api, info, g, seed + idx_i * 7919,
                                                         uploaded_cache=None, image_url=opts.image_url)
                             if opts.random_images else g)
                if run("soak", str(turn)+"-"+c["file"][:3], c, run_graph, turn=turn) != "pass":
                    raise RuntimeError("soak_case_failed")
                time.sleep(.35)
            api.free_cache(unload_models=False, settle_seconds=1.5)
            after = settle_after_free(monitor, max_wait=10.0)
            ram_drop_gib = round((baseline["ram_free"] - after["ram_free"]) / 2**30, 3)
            vram_drop_gib = round((baseline["gpu_free"] - after["gpu_free"]) / 2**30, 3)
            leak_summary = dict(ram_drop_gib=ram_drop_gib, vram_drop_gib=vram_drop_gib,
                                max_ram_drop_gib=opts.max_ram_drop_gib, max_vram_drop_gib=opts.max_vram_drop_gib)
            print("LEAK_CHECK", leak_summary, flush=True)
            if opts.max_ram_drop_gib > 0 and ram_drop_gib > opts.max_ram_drop_gib:
                raise RuntimeError(f"ram_leak_suspected_{ram_drop_gib}GiB")
            if opts.max_vram_drop_gib > 0 and vram_drop_gib > opts.max_vram_drop_gib:
                raise RuntimeError(f"vram_leak_suspected_{vram_drop_gib}GiB")
        if opts.mode=="heavy_video":
            frame_ladder = tuple(int(x.strip()) for x in opts.heavy_frames.split(",") if x.strip())
            api.free_cache(unload_models=True, settle_seconds=2.0)
            baseline = monitor.sample()
            hv_cases = heavy_video_cases(info, seed, frame_ladder=frame_ladder)
            for idx_h, (name, c, g) in enumerate(hv_cases, 1):
                print(f"[heavy_video {idx_h}/{len(hv_cases)}] starting {name} ...", flush=True)
                res = run("heavy_video", name, c, g, turn=idx_h,
                          timeout=opts.heavy_timeout, min_gpu_free_gib=1.0)
                print(f"[heavy_video {idx_h}/{len(hv_cases)}] {name} -> {res} ({records[-1]['seconds']}s)", flush=True)
                if res != "pass":
                    raise RuntimeError(f"heavy_video_failed:{name}:{res}")
            api.free_cache(unload_models=True, settle_seconds=2.0)
            after = settle_after_free(monitor, max_wait=15.0)
            peak_vram_used = max((s["gpu_total"] - s["gpu_free"]) for s in monitor.samples) / 2**30
            peak_ram_used = max(((s.get("ram_total") or 0) - s["ram_free"]) for s in monitor.samples if s.get("ram_total")) / 2**30 if any(s.get("ram_total") for s in monitor.samples) else None
            ram_drop_gib = round((baseline["ram_free"] - after["ram_free"]) / 2**30, 3)
            vram_drop_gib = round((baseline["gpu_free"] - after["gpu_free"]) / 2**30, 3)
            leak_summary = dict(
                peak_vram_used_gib=round(peak_vram_used, 2),
                peak_ram_used_gib=round(peak_ram_used, 2) if peak_ram_used is not None else None,
                ram_drop_gib=ram_drop_gib,
                vram_drop_gib=vram_drop_gib,
                max_ram_drop_gib=opts.max_ram_drop_gib,
                max_vram_drop_gib=opts.max_vram_drop_gib,
            )
            print("HEAVY_VIDEO_MEMORY", leak_summary, flush=True)
            if opts.max_ram_drop_gib > 0 and ram_drop_gib > opts.max_ram_drop_gib:
                raise RuntimeError(f"ram_leak_suspected_{ram_drop_gib}GiB")
            if opts.max_vram_drop_gib > 0 and vram_drop_gib > opts.max_vram_drop_gib:
                raise RuntimeError(f"vram_leak_suspected_{vram_drop_gib}GiB")
        if opts.mode == "facefusion_mix":
            if "FaceFusionNode" not in info:
                raise RuntimeError("missing_facefusion_node")
            ff_frames = [int(x.strip()) for x in opts.face_frames.split(",") if x.strip()] or [24, 36]
            # Arm a temp-file restart canary to catch silent K8s Pod OOM-kill restarts mid-run
            canary_graph = {
                "1": {"class_type": "EmptyImage", "inputs": {"width": 32, "height": 32, "batch_size": 1, "color": seed & 0xffffff}},
                "2": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}},
            }
            c_resp = api.call("/prompt", {"client_id": str(uuid4()), "prompt": canary_graph})
            canary_pid = c_resp.get("prompt_id")
            canary_file = None
            if canary_pid:
                c_dl = time.monotonic() + 30
                while time.monotonic() < c_dl:
                    time.sleep(0.2)
                    c_rec = api.call("/history/" + quote(canary_pid, safe="")).get(canary_pid)
                    if c_rec:
                        imgs = c_rec.get("outputs", {}).get("2", {}).get("images", [])
                        if imgs:
                            canary_file = imgs[0]["filename"]
                        break

            def _assert_no_pod_restart(stage_label):
                if canary_file:
                    try:
                        api.call("/view?" + check.parse.urlencode({"filename": canary_file, "type": "temp"}), binary=True)
                    except HTTPError as exc:
                        if exc.code == 404:
                            raise RuntimeError(f"pod_restart_detected_after_{stage_label}")
                        raise
                if canary_pid:
                    rec = api.call("/history/" + quote(canary_pid, safe=""))
                    if canary_pid not in rec:
                        raise RuntimeError(f"pod_restart_detected_after_{stage_label}")

            src_name, tgt_name, has_real_faces = prepare_face_portraits(
                api, info, seed, face_source_url=opts.face_source_url, timeout=opts.heavy_timeout
            )
            print(
                f"[facefusion_mix] portraits ready: real_faces={has_real_faces} src={src_name} tgt={tgt_name} frames={ff_frames}",
                flush=True,
            )
            api.free_cache(unload_models=True, settle_seconds=2.0)
            baseline = monitor.sample()
            oom_list = list(oom_guard_scenarios(index, info))
            try:
                hv_pool = heavy_video_cases(info, seed, frame_ladder=(17,))
            except RuntimeError:
                hv_pool = []

            for r_idx in range(1, opts.rounds + 1):
                # 1. FaceFusion CUDA Video Job A (first frame tier)
                f1 = ff_frames[0]
                fname1, fc1, fg1 = build_facefusion_video_case(
                    root, info, f"r{r_idx}_vidA_{f1}f", seed + r_idx * 101,
                    frames=f1, source_image_name=src_name, target_image_name=tgt_name,
                    target_video_path=opts.face_video_path,
                    enable_swapper=has_real_faces, enable_enhancer=True,
                )
                print(f"[facefusion_mix R{r_idx}/{opts.rounds}] 1/4 {fname1} ...", flush=True)
                if run("facefusion", fname1, fc1, fg1, turn=r_idx, timeout=opts.heavy_timeout, min_gpu_free_gib=1.0) != "pass":
                    raise RuntimeError(f"facefusion_failed:{fname1}")
                _assert_no_pod_restart(fname1)

                # 2. Immediately alternate to heavy PyTorch workload (Wan2.1 14B or FLUX.1 12B, NO /free!)
                if hv_pool:
                    hname, hc, hg = copy.deepcopy(hv_pool[(r_idx - 1) % len(hv_pool)])
                    # Perturb seed so every round executes fresh
                    if "8" in hg and "seed" in hg["8"].get("inputs", {}):
                        hg["8"]["inputs"]["seed"] = seed + r_idx * 7919
                    print(f"[facefusion_mix R{r_idx}/{opts.rounds}] 2/4 heavy_alt:{hname} ...", flush=True)
                    if run("heavy_alt", f"r{r_idx}_{hname}", hc, hg, turn=r_idx, timeout=opts.heavy_timeout, min_gpu_free_gib=1.0) != "pass":
                        raise RuntimeError(f"heavy_alt_failed:{hname}")
                    _assert_no_pod_restart(hname)

                # 3. Mixed other tasks (soak image/video batch + 1 OOM guard + recovery, NO /free!)
                for _, sc, sg in list(variations(index, 1, seed + r_idx * 313, profile="extended"))[:4]:
                    if run("mixed_other", f"r{r_idx}_{sc['file'][:3]}", sc, sg, turn=r_idx, timeout=90, min_gpu_free_gib=1.0) != "pass":
                        raise RuntimeError(f"mixed_other_failed:{sc['file'][:3]}")
                if oom_list:
                    oname, rec_ref, oc, og, oexp = oom_list[(r_idx - 1) % len(oom_list)]
                    if run("oom_guard", f"r{r_idx}_{oname}", oc, og, oexp, turn=r_idx, timeout=60, min_gpu_free_gib=1.0) != "rejected":
                        raise RuntimeError(f"oom_guard_failed:{oname}")
                    rc_case, rc_graph = recovery(index, rec_ref, seed + r_idx * 509)
                    if run("recovery", f"r{r_idx}_{oname}_rec", rc_case, rc_graph, turn=r_idx, timeout=90, min_gpu_free_gib=1.0) != "pass":
                        raise RuntimeError(f"recovery_failed:{oname}")
                _assert_no_pod_restart(f"mixed_r{r_idx}")

                # 4. Heavier FaceFusion CUDA Video Job B right on top of resident PyTorch VRAM (NO /free!)
                f2 = ff_frames[-1]
                fname2, fc2, fg2 = build_facefusion_video_case(
                    root, info, f"r{r_idx}_vidB_{f2}f", seed + r_idx * 919,
                    frames=f2, source_image_name=src_name, target_image_name=tgt_name,
                    target_video_path=opts.face_video_path,
                    enable_swapper=has_real_faces, enable_enhancer=True,
                )
                print(f"[facefusion_mix R{r_idx}/{opts.rounds}] 4/4 {fname2} (under resident VRAM pressure) ...", flush=True)
                if run("facefusion", fname2, fc2, fg2, turn=r_idx, timeout=opts.heavy_timeout, min_gpu_free_gib=1.0) != "pass":
                    raise RuntimeError(f"facefusion_failed:{fname2}")
                _assert_no_pod_restart(fname2)

            api.free_cache(unload_models=True, settle_seconds=2.0)
            after = settle_after_free(monitor, max_wait=20.0)
            peak_vram_used = max((s["gpu_total"] - s["gpu_free"]) for s in monitor.samples) / 2**30
            peak_ram_used = max(((s.get("ram_total") or 0) - s["ram_free"]) for s in monitor.samples if s.get("ram_total")) / 2**30 if any(s.get("ram_total") for s in monitor.samples) else None
            ram_drop_gib = round((baseline["ram_free"] - after["ram_free"]) / 2**30, 3)
            vram_drop_gib = round((baseline["gpu_free"] - after["gpu_free"]) / 2**30, 3)
            leak_summary = dict(
                real_faces=has_real_faces,
                peak_vram_used_gib=round(peak_vram_used, 2),
                peak_ram_used_gib=round(peak_ram_used, 2) if peak_ram_used is not None else None,
                ram_drop_gib=ram_drop_gib,
                vram_drop_gib=vram_drop_gib,
                max_ram_drop_gib=opts.max_ram_drop_gib,
                max_vram_drop_gib=opts.max_vram_drop_gib,
            )
            print("FACEFUSION_MIX_MEMORY", leak_summary, flush=True)
            if opts.max_ram_drop_gib > 0 and ram_drop_gib > opts.max_ram_drop_gib:
                raise RuntimeError(f"ram_leak_suspected_{ram_drop_gib}GiB")
            if opts.max_vram_drop_gib > 0 and vram_drop_gib > opts.max_vram_drop_gib:
                raise RuntimeError(f"vram_leak_suspected_{vram_drop_gib}GiB")
        monitor.sample()
        monitor.ready()
    except Exception as exc:
        stop = str(exc) if type(exc) is RuntimeError else type(exc).__name__
    finally:
        if opts.mode in ("heavy_video", "facefusion_mix"):
            try:
                if not api.pending():
                    api.free_cache(unload_models=True, settle_seconds=1.0)
            except Exception:
                pass
        monitor.stop.set()
        if watch.is_alive():
            watch.join(22)
        results=dict(mode=opts.mode,seed=seed,records=records,samples=monitor.samples,leak=leak_summary,stop=stop)
        (opts.reports/"metrics.json").write_text(json.dumps(results,indent=1)+"\n")
    print("RUN",opts.mode,len(records),dict(collections.Counter(r["result"] for r in records)),stop)
    print("samples",len(monitor.samples),"elapsed",round(time.monotonic() - monitor.start, 3))
    for key in ("pid1_rss","current","gpu_free","torch_reserved"):
        vals=[s[key] for s in monitor.samples if s.get(key)!=None]
        if vals:
            print(key,"start/min/max/end MiB",*[round(k/2**20,1) for k in (vals[0],min(vals),max(vals),vals[-1])])
    rows=[dict(r,result="pass" if r["result"]=="rejected" else r["result"]) for r in records]
    if stop:
        rows.append(dict(name="run",result=stop))
    return check.summarize(rows,opts.reports,[],getattr(monitor, "version", None))


if __name__=="__main__":
    raise SystemExit(main())
