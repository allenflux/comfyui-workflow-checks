"""Long-running continuous mixed-workload endurance runner with remote Pod restart detection.

Designed for 8-10+ hour (custom duration) unattended stress tests over HTTP(S):
- Mixes all 109 synthetic workflows (with procedural random textured PNGs), high-churn image/video
  soak batches, extreme OOM preflight guards, malformed negative inputs, sanitized config contracts,
  real VAE roundtrips, and heavy 12B/14B cross-model video generation (FLUX.1 <-> Wan2.1 + MP4).
- Does NOT call POST /free during the run by default, letting real memory pressure, cache churn,
  and automatic model eviction build up authentically.
- Detects silent ComfyUI process / K8s Pod restarts via three independent signals:
    1. Rolling /history/{prev_prompt_id} disappearance (in-memory history wiped on restart).
    2. Persistent temp/ PNG canary disappearing with HTTP 404 (temp dir wiped on startup).
    3. Transport outages (HTTP 502/503/504, ConnectionError, Timeout) with automatic recovery wait.
"""
import argparse
import collections
import copy
import datetime
import json
import os
from pathlib import Path
import signal
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from uuid import uuid4

import check
import reliability as rel


def utc_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_auth_error(exc):
    return isinstance(exc, HTTPError) and exc.code in (302, 401, 403)


def is_outage_error(exc):
    if isinstance(exc, HTTPError):
        return exc.code in (500, 502, 503, 504)
    return isinstance(exc, (URLError, TimeoutError, ConnectionError, OSError))


def send_webhook(webhook_url, title, text):
    if not webhook_url:
        return
    try:
        from urllib import request
        payload = json.dumps({
            "msg_type": "text",
            "content": {"text": f"{title}: {text}"},
            "text": f"{title}: {text}",
            "title": title,
        }, ensure_ascii=False).encode("utf-8")
        req = request.Request(webhook_url, data=payload,
                              headers={"Content-Type": "application/json"}, method="POST")
        with request.urlopen(req, timeout=10):
            pass
    except Exception:
        pass


class RestartDetector:
    """Detect ComfyUI process / Pod restarts remotely over HTTP(S)."""

    def __init__(self, api):
        self.api = api
        self.rolling_prompt_id = None
        self.temp_canary_file = None
        self.restarts = []

    def arm_temp_canary(self, seed):
        """Generate one small temp PNG via PreviewImage to act as a startup-wipe canary."""
        graph = {
            "1": {"class_type": "EmptyImage", "inputs": {
                "width": 32, "height": 32, "batch_size": 1, "color": seed & 0xffffff,
            }},
            "2": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}},
        }
        resp = self.api.call("/prompt", {"client_id": str(uuid4()), "prompt": graph})
        pid = resp.get("prompt_id")
        if not pid:
            return False
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            time.sleep(0.2)
            rec = self.api.call("/history/" + quote(pid, safe="")).get(pid)
            if not rec:
                continue
            imgs = rec.get("outputs", {}).get("2", {}).get("images", [])
            if imgs:
                self.temp_canary_file = imgs[0]["filename"]
                self.rolling_prompt_id = pid
                return True
            return False
        return False

    def note_prompt_id(self, pid):
        if pid:
            self.rolling_prompt_id = pid

    def check_alive(self):
        """Return (restarted: bool, reasons: list[str]). Raises on auth/transport error."""
        reasons = []
        if self.rolling_prompt_id:
            rec = self.api.call("/history/" + quote(self.rolling_prompt_id, safe=""))
            if self.rolling_prompt_id not in rec:
                reasons.append(f"history_wiped:{self.rolling_prompt_id[:8]}")
        if self.temp_canary_file:
            query = urlencode({"filename": self.temp_canary_file, "type": "temp"})
            try:
                self.api.call("/view?" + query, binary=True)
            except HTTPError as exc:
                if exc.code == 404:
                    reasons.append(f"temp_wiped:{self.temp_canary_file}")
                else:
                    raise
        return bool(reasons), reasons


def sample_stats(api):
    s = api.call("/system_stats")
    gpu = next((d for d in s.get("devices", []) if d.get("type") == "cuda"), None)
    sys_info = s.get("system", {})
    ram_total = sys_info.get("ram_total") or 0
    ram_free = sys_info.get("ram_free") or 0
    gpu_total = gpu["vram_total"] if gpu else 0
    gpu_free = gpu["vram_free"] if gpu else 0
    torch_res = gpu.get("torch_vram_total", 0) if gpu else 0
    return {
        "comfyui_version": sys_info.get("comfyui_version", "unknown"),
        "ram_total_gib": round(ram_total / 2**30, 2),
        "ram_free_gib": round(ram_free / 2**30, 2),
        "ram_used_gib": round((ram_total - ram_free) / 2**30, 2) if ram_total else 0.0,
        "vram_total_gib": round(gpu_total / 2**30, 2),
        "vram_free_gib": round(gpu_free / 2**30, 2),
        "vram_used_gib": round((gpu_total - gpu_free) / 2**30, 2) if gpu_total else 0.0,
        "torch_reserved_gib": round(torch_res / 2**30, 2),
    }


def wait_for_pod_recovery(api, max_wait=300.0):
    """Poll /system_stats until ComfyUI comes back online after an outage."""
    started = time.monotonic()
    while time.monotonic() - started < max_wait:
        time.sleep(3.0)
        try:
            stats = sample_stats(api)
            return True, round(time.monotonic() - started, 1), stats
        except Exception as exc:
            if is_auth_error(exc):
                raise
    return False, round(time.monotonic() - started, 1), None


def submit_and_track(api, info, case, graph, detector, expected=None, timeout=90):
    """Execute one graph, updating detector's rolling prompt_id when submitted."""
    cls = check.validate_graph(case, graph) if expected is None else graph[case["target"]]["class_type"]
    if cls not in info:
        return "missing", ""
    if case.get("package") != "core" and info[cls].get("python_module") != "custom_nodes." + case["package"]:
        return "provider_conflict", ""
    try:
        response = api.call("/prompt", {"client_id": str(uuid4()), "prompt": graph})
    except HTTPError as exc:
        if exc.code != 400:
            raise
        err = json.loads(exc.read(1024 * 1024))
        kinds = {e.get("type") for v in err.get("node_errors", {}).values() for e in v.get("errors", [])}
        if expected and kinds == {expected[0]} and err.get("error", {}).get("type") == "prompt_outputs_failed_validation":
            return "rejected", expected[0]
        return "http_400", "unexpected_validation_error"
    prompt_id = response.get("prompt_id")
    if not prompt_id or response.get("node_errors"):
        return "invalid_submission", ""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(0.2)
        record = api.call("/history/" + quote(prompt_id, safe="")).get(prompt_id)
        if not record:
            continue
        detector.note_prompt_id(prompt_id)
        status = record["status"]
        for tag, data in status.get("messages", []):
            if tag != "execution_error":
                continue
            msg = data.get("exception_message", "")
            kind = str(data.get("exception_type", "")).split(".")[-1] or "Exception"
            node = str(data.get("node_id"))
            if expected and expected[0] == "oom_guard":
                import re
                if node == expected[1] and re.search(
                    r"out of memory|outofmemory|RAMPressureInterrupt|MemoryBudgetExceeded|available.*budget|needs .* MiB",
                    kind + " " + msg, re.I,
                ):
                    return "rejected", f"oom_guard:{kind}"
                return "unexpected_oom_error", f"{kind}:{node}"
            if expected and expected[0] == "config_contract":
                import re
                pat = expected[2] if len(expected) > 2 else r"未配置|missing|empty"
                if node == expected[1] and re.search(pat, msg, re.I):
                    return "rejected", f"config_contract:{kind}"
                return "unexpected_contract_error", f"{kind}:{node}"
            if expected:
                import re
                patterns = dict(sigma="empty sigma list", float="invalid value provided for float",
                                cues="invalid_request|json|cues", crop="invalid crop dimensions")
                if expected[0] in patterns and node == expected[1] and re.search(patterns[expected[0]], msg, re.I):
                    return "rejected", f"negative:{kind}"
            return check.classify(msg), f"{kind}:{node}"
        if not status.get("completed") or status.get("status_str") != "success":
            return "execution_error", ""
        if expected:
            return "unexpected_accept", ""
        try:
            check.check_output(api, case, record)
            if "count" in case["expect"] and len(record["outputs"][case["output"]]["images"]) != case["expect"]["count"]:
                return "batch_count", ""
        except ValueError as exc:
            return "bad_output", str(exc)[:55]
        cached = {str(n) for tag, d in status.get("messages", []) if tag == "execution_cached" for n in d.get("nodes", [])}
        return ("cached" if case["target"] in cached else "pass"), ""
    return "timeout", ""


def perturb_static_sources(graph, seed):
    """Perturb benign pixel/mask values on non-EmptyImage visual sources so they never hit cache."""
    mutated = copy.deepcopy(graph)
    for nid, node in mutated.items():
        ct = node.get("class_type")
        inp = node.get("inputs", {})
        if ct == "SolidMask" and isinstance(inp.get("value"), (int, float)):
            inp["value"] = round(((seed + int(nid) * 17) % 90 + 5) / 100.0, 2)
        elif ct == "ImageConstant":
            if "red" in inp:
                inp["red"] = round(((seed + 11) % 250) / 255.0, 3)
            if "green" in inp:
                inp["green"] = round(((seed + 37) % 250) / 255.0, 3)
        elif ct == "SolidColorImage" and "color" in inp and isinstance(inp["color"], str) and inp["color"].startswith("#"):
            inp["color"] = f"#{(seed + int(nid) * 65537) & 0xffffff:06x}"
    return mutated


def build_cycle_plan(cycle_idx, root, cases, index, info, seed, opts, ff_assets=None):
    """Build one mixed-workload cycle combining standard, soak, extreme, VAE, FaceFusion, and heavy_video."""
    items = []  # (group, name, case, graph, expected, timeout)

    # 1. Round-robin slice across all 109 workflows
    n_std = opts.standard_per_cycle
    if n_std > 0 and cases:
        offset = ((cycle_idx - 1) * n_std) % len(cases)
        for k in range(min(n_std, len(cases))):
            c = cases[(offset + k) % len(cases)]
            g = copy.deepcopy(index[c["file"][:3]][1])
            items.append(("standard", c["file"][:3], copy.deepcopy(c), g, None, 90))

    # 2. High-churn soak extended batch (1 round = 8 varied workloads)
    for _, sc, sg in rel.variations(index, 1, seed + cycle_idx * 997, profile="extended"):
        items.append(("soak", f"c{cycle_idx}-{sc['file'][:3]}", sc, sg, None, 90))

    # 3. Extreme edge cases (rotating OOM guard + malformed negative + config contract + recoveries)
    if opts.include_extremes:
        oom_list = list(rel.oom_guard_scenarios(index, info))
        if oom_list:
            name, rec_ref, c, g, exp = oom_list[(cycle_idx - 1) % len(oom_list)]
            items.append(("oom_guard", name, c, g, exp, 60))
            rc, rg = rel.recovery(index, rec_ref, seed + cycle_idx * 31)
            items.append(("recovery", f"{name}_rec", rc, rg, None, 90))

        neg_list = list(rel.scenarios(index))
        for k in range(2):
            name, c, g, exp = neg_list[((cycle_idx - 1) * 2 + k) % len(neg_list)]
            items.append(("negative", name, c, g, exp, 60))
            rc, rg = rel.recovery(index, c["file"][:3], seed + cycle_idx * 53 + k)
            items.append(("recovery", f"{name}_rec", rc, rg, None, 90))

        cc_list = list(rel.config_contract_scenarios(info))
        if cc_list:
            name, c, g, exp = cc_list[(cycle_idx - 1) % len(cc_list)]
            items.append(("config_contract", name, c, g, exp, 60))
            rc, rg = rel.recovery(index, "005", seed + cycle_idx * 71)
            items.append(("recovery", f"{name}_rec", rc, rg, None, 90))

    # 4. Real VAE roundtrip (on odd cycles when ae.safetensors is present)
    if opts.include_vae and cycle_idx % 2 == 1:
        try:
            for _, vname, vc, vg in rel.vae_cases(root, info, 1, seed + cycle_idx * 131, clahe_package="any"):
                items.append(("vae", vname, vc, vg, None, 120))
                break  # 1 varied VAE case per odd cycle to keep cadence lively
        except RuntimeError:
            pass

    # 5. Heavy 12B/14B cross-model + video generation (every N cycles, NO /free between stages!)
    if opts.heavy_every_cycles > 0 and cycle_idx % opts.heavy_every_cycles == 0:
        frames = tuple(int(x.strip()) for x in opts.heavy_frames.split(",") if x.strip())
        try:
            for hname, hc, hg in rel.heavy_video_cases(info, seed + cycle_idx * 257, frame_ladder=frames):
                items.append(("heavy_video", hname, hc, hg, None, opts.heavy_timeout))
        except RuntimeError:
            pass

    # 6. Heavy local FaceFusion CUDA video swap + enhancer alternating with other workloads!
    ff_every = getattr(opts, "facefusion_every_cycles", 0)
    if ff_every > 0 and cycle_idx % ff_every == 0 and "FaceFusionNode" in info:
        ff_frames = [int(x.strip()) for x in getattr(opts, "face_frames", "24,36").split(",") if x.strip()] or [24, 36]
        frames_choice = ff_frames[(cycle_idx // ff_every - 1) % len(ff_frames)]
        src_name, tgt_name, has_real = ff_assets if ff_assets else (None, None, False)
        try:
            fname, fc, fg = rel.build_facefusion_video_case(
                root, info, f"c{cycle_idx}_{frames_choice}f", seed + cycle_idx * 389,
                frames=frames_choice, source_image_name=src_name, target_image_name=tgt_name,
                target_video_path=getattr(opts, "face_video_path", None),
                enable_swapper=has_real, enable_enhancer=True,
            )
            items.append(("facefusion_video", fname, fc, fg, None, opts.heavy_timeout))
        except RuntimeError:
            pass

    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=os.getenv("COMFY_URL", "http://127.0.0.1:8188"))
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--duration-hours", type=float, default=9.0,
                   help="Total continuous run duration in hours (e.g. 0.05 for 3 min dry-run, 8-10 for overnight)")
    p.add_argument("--standard-per-cycle", type=int, default=12,
                   help="Number of round-robin standard workflows per cycle (0..109)")
    p.add_argument("--heavy-every-cycles", type=int, default=2,
                   help="Run heavy_video (FLUX 12B <-> Wan2.1 14B) every N cycles (0 to disable)")
    p.add_argument("--heavy-frames", default="17,33",
                   help="Comma-separated Wan2.1 frame ladder in heavy_video cycles")
    p.add_argument("--facefusion-every-cycles", type=int, default=2,
                   help="Run heavy local FaceFusion CUDA video swap/enhance every N cycles (0 to disable)")
    p.add_argument("--face-frames", default="24,36",
                   help="Comma-separated FaceFusion video frame counts to alternate (e.g. 24,36)")
    p.add_argument("--face-source-url", default=None,
                   help="Optional portrait URL for FaceFusion video swaps (else auto-generated via FLUX.1)")
    p.add_argument("--face-video-path", default=None,
                   help="Optional server-local MP4 path for FaceFusionNode")
    p.add_argument("--heavy-timeout", type=int, default=360)
    p.add_argument("--no-extremes", dest="include_extremes", action="store_false", default=True)
    p.add_argument("--no-vae", dest="include_vae", action="store_false", default=True)
    p.add_argument("--random-images", action="store_true", default=True)
    p.add_argument("--no-random-images", dest="random_images", action="store_false")
    p.add_argument("--image-url", default=None)
    p.add_argument("--free-every-cycles", type=int, default=0,
                   help="Optional periodic POST /free every N cycles (0 = NEVER call /free during run)")
    p.add_argument("--stop-on-restart", action="store_true",
                   help="Abort immediately on first detected Pod restart instead of continuing to count all restarts")
    p.add_argument("--cycle-pause", type=float, default=2.0,
                   help="Short pause in seconds between cycles")
    p.add_argument("--webhook-url", default=os.getenv("ALERT_WEBHOOK_URL", "").strip() or None)
    opts = p.parse_args()

    if opts.duration_hours <= 0 or opts.duration_hours > 48:
        p.error("--duration-hours must be between 0 and 48")

    opts.reports.mkdir(parents=True, exist_ok=True)
    timeline_path = opts.reports / "endurance_timeline.jsonl"

    stop_requested = False

    def _handle_sig(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[{utc_iso()}] [SIGNAL] Received stop signal, finishing current step and writing summary...", flush=True)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    root = check.files()
    cases = check.json_file(root / "cases.json")
    index = {c["file"][:3]: (c, check.json_file(root / "workflows" / c["file"])) for c in cases}
    api = check.API(opts.url, 30)
    detector = RestartDetector(api)

    t0 = time.monotonic()
    deadline = t0 + opts.duration_hours * 3600.0
    seed = int(time.time() * 1000) % 999983

    baseline = sample_stats(api)
    info = api.call("/object_info")
    detector.arm_temp_canary(seed)
    ff_assets = (None, None, False)
    if opts.facefusion_every_cycles > 0 and "FaceFusionNode" in info:
        try:
            ff_assets = rel.prepare_face_portraits(
                api, info, seed, face_source_url=opts.face_source_url, timeout=opts.heavy_timeout
            )
            print(f"[{utc_iso()}] [FACEFUSION_ASSETS] real_faces={ff_assets[2]} src={ff_assets[0]} tgt={ff_assets[1]}", flush=True)
        except Exception as exc:
            print(f"[{utc_iso()}] [FACEFUSION_ASSETS_FALLBACK] {type(exc).__name__}: {exc}", flush=True)
    print(
        f"[{utc_iso()}] [ENDURANCE START] duration={opts.duration_hours}h | version={baseline['comfyui_version']} "
        f"| baseline RAM={baseline['ram_used_gib']}/{baseline['ram_total_gib']} GiB "
        f"| VRAM={baseline['vram_used_gib']}/{baseline['vram_total_gib']} GiB "
        f"| canary_temp={detector.temp_canary_file} | free_every={opts.free_every_cycles}",
        flush=True,
    )

    counts = collections.Counter()
    group_counts = collections.defaultdict(collections.Counter)
    errors = []
    restarts = []
    outages = []
    recent_steps = collections.deque(maxlen=10)
    recent_heartbeats = collections.deque(maxlen=5)
    peak_ram = baseline["ram_used_gib"]
    peak_vram = baseline["vram_used_gib"]
    peak_torch = baseline["torch_reserved_gib"]
    cycle_idx = 0
    stop_reason = None

    with timeline_path.open("a", encoding="utf-8") as tl:
        while time.monotonic() < deadline and not stop_requested:
            cycle_idx += 1
            c_start = time.monotonic()
            plan = build_cycle_plan(cycle_idx, root, cases, index, info, seed, opts, ff_assets=ff_assets)
            c_ok = c_cached = c_err = 0
            uploaded_cache = {}

            for group, name, case, graph, expected, step_timeout in plan:
                if time.monotonic() >= deadline or stop_requested:
                    break
                recent_steps.append(dict(ts=utc_iso(), cycle=cycle_idx, group=group, name=name))
                run_graph = graph
                try:
                    if opts.random_images and expected is None and group in ("standard", "soak"):
                        step_seed = seed + cycle_idx * 7919 + (c_ok + c_cached) * 31
                        run_graph = perturb_static_sources(run_graph, step_seed)
                        run_graph = check.randomize_image_graph(
                            api, info, run_graph,
                            seed=step_seed,
                            uploaded_cache=uploaded_cache,
                            image_url=opts.image_url,
                        )
                    res, note = submit_and_track(api, info, case, run_graph, detector, expected=expected, timeout=step_timeout)
                    counts[res] += 1
                    group_counts[group][res] += 1
                    if res in ("pass", "rejected"):
                        c_ok += 1
                    elif res == "cached":
                        c_cached += 1
                    else:
                        c_err += 1
                        ev = dict(ts=utc_iso(), cycle=cycle_idx, group=group, name=name, result=res, note=note)
                        errors.append(ev)
                        print(f"[{utc_iso()}] [STEP_FAIL] cycle={cycle_idx} {group}/{name} -> {res} {note}", flush=True)
                except Exception as exc:
                    if is_auth_error(exc):
                        stop_reason = f"auth_expired_http_{exc.code}"
                        print(f"[{utc_iso()}] [AUTH_EXPIRED] HTTP {exc.code} during {group}/{name}", flush=True)
                        send_webhook(opts.webhook_url, "[ENDURANCE AUTH EXPIRED]", stop_reason)
                        stop_requested = True
                        break
                    if is_outage_error(exc):
                        out_ts = utc_iso()
                        print(f"[{utc_iso()}] [OUTAGE] cycle={cycle_idx} {group}/{name} hit {type(exc).__name__}: {exc}. Waiting for Pod recovery...", flush=True)
                        recovered, down_s, _ = wait_for_pod_recovery(api, max_wait=300.0)
                        outages.append(dict(ts=out_ts, cycle=cycle_idx, step=f"{group}/{name}", error=f"{type(exc).__name__}:{exc}", recovered=recovered, down_seconds=down_s))
                        if not recovered:
                            stop_reason = "pod_unrecoverable_outage"
                            send_webhook(opts.webhook_url, "[POD UNRECOVERABLE]", f"Pod down >300s at cycle {cycle_idx}")
                            stop_requested = True
                            break
                        # Refresh /object_info after outage and check restart immediately
                        info = api.call("/object_info")
                        restarted, reasons = detector.check_alive()
                        if restarted:
                            rev = dict(
                                ts=utc_iso(), cycle=cycle_idx, trigger=f"outage:{group}/{name}",
                                down_seconds=down_s, reasons=reasons,
                                recent_steps=list(recent_steps), recent_heartbeats=list(recent_heartbeats),
                            )
                            restarts.append(rev)
                            print(f"[{utc_iso()}] [POD_RESTART_DETECTED] #{len(restarts)} trigger={group}/{name} reasons={reasons} down={down_s}s", flush=True)
                            send_webhook(opts.webhook_url, "[POD RESTART DETECTED]", f"Restart #{len(restarts)} at cycle {cycle_idx} ({group}/{name}, {reasons}, down {down_s}s)")
                            detector.arm_temp_canary(seed + cycle_idx)
                            if opts.stop_on_restart:
                                stop_reason = f"pod_restart_detected_during_{group}_{name}"
                                stop_requested = True
                                break
                    else:
                        c_err += 1
                        counts["exception"] += 1
                        errors.append(dict(ts=utc_iso(), cycle=cycle_idx, group=group, name=name, result=type(exc).__name__, note=str(exc)[:120]))
                        print(f"[{utc_iso()}] [EXCEPTION] cycle={cycle_idx} {group}/{name}: {type(exc).__name__}: {exc}", flush=True)

            if stop_requested:
                break

            # End-of-cycle silent Pod restart check + memory heartbeat
            try:
                if opts.free_every_cycles > 0 and cycle_idx % opts.free_every_cycles == 0:
                    api.free_cache(unload_models=False, settle_seconds=1.5)
                restarted, reasons = detector.check_alive()
                if restarted:
                    rev = dict(
                        ts=utc_iso(), cycle=cycle_idx, trigger="silent_canary_check",
                        down_seconds=0.0, reasons=reasons,
                        recent_steps=list(recent_steps), recent_heartbeats=list(recent_heartbeats),
                    )
                    restarts.append(rev)
                    print(f"[{utc_iso()}] [POD_RESTART_DETECTED] #{len(restarts)} SILENT reasons={reasons} last_step={recent_steps[-1] if recent_steps else None}", flush=True)
                    send_webhook(opts.webhook_url, "[POD RESTART DETECTED]", f"Silent restart #{len(restarts)} at cycle {cycle_idx} ({reasons})")
                    info = api.call("/object_info")
                    detector.arm_temp_canary(seed + cycle_idx + 1000)
                    if opts.stop_on_restart:
                        stop_reason = "pod_restart_detected_silent"
                        break
                st = sample_stats(api)
                peak_ram = max(peak_ram, st["ram_used_gib"])
                peak_vram = max(peak_vram, st["vram_used_gib"])
                peak_torch = max(peak_torch, st["torch_reserved_gib"])
                elapsed_h = round((time.monotonic() - t0) / 3600.0, 3)
                hb = {
                    "ts": utc_iso(),
                    "cycle": cycle_idx,
                    "elapsed_h": elapsed_h,
                    "cycle_s": round(time.monotonic() - c_start, 1),
                    "ok": c_ok,
                    "cached": c_cached,
                    "err": c_err,
                    "restarts": len(restarts),
                    "outages": len(outages),
                    **st,
                }
                tl.write(json.dumps(hb, ensure_ascii=False) + "\n")
                tl.flush()
                recent_heartbeats.append(hb)
                print(
                    f"[{hb['ts']}] [CYCLE {cycle_idx}] elapsed={elapsed_h:.2f}/{opts.duration_hours}h "
                    f"| ok={c_ok} cached={c_cached} err={c_err} | RAM={st['ram_used_gib']:.2f}GiB (peak {peak_ram:.2f}) "
                    f"| VRAM={st['vram_used_gib']:.2f}GiB (peak {peak_vram:.2f}) "
                    f"| restarts={len(restarts)} outages={len(outages)}",
                    flush=True,
                )
            except Exception as exc:
                if is_auth_error(exc):
                    stop_reason = f"auth_expired_http_{exc.code}"
                    break
                print(f"[{utc_iso()}] [HEARTBEAT_WARN] {type(exc).__name__}: {exc}", flush=True)

            if opts.cycle_pause > 0 and time.monotonic() < deadline and not stop_requested:
                time.sleep(opts.cycle_pause)

    # Final telemetry & report
    elapsed_total_s = round(time.monotonic() - t0, 1)
    try:
        final_stats = sample_stats(api)
    except Exception:
        final_stats = {}

    summary = {
        "mode": "endurance",
        "duration_target_hours": opts.duration_hours,
        "elapsed_seconds": elapsed_total_s,
        "elapsed_hours": round(elapsed_total_s / 3600.0, 3),
        "cycles_completed": cycle_idx,
        "pod_restarts_count": len(restarts),
        "pod_restarts": restarts,
        "outages_count": len(outages),
        "outages": outages,
        "counts": dict(counts),
        "group_counts": {k: dict(v) for k, v in group_counts.items()},
        "error_count": len(errors),
        "errors_sample": errors[:100],
        "baseline": baseline,
        "final": final_stats,
        "peaks": {
            "peak_ram_used_gib": round(peak_ram, 2),
            "peak_vram_used_gib": round(peak_vram, 2),
            "peak_torch_reserved_gib": round(peak_torch, 2),
        },
        "stop_reason": stop_reason,
    }
    (opts.reports / "endurance_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    rows = [
        dict(group="endurance", name="pod_zero_restarts",
             result="pass" if len(restarts) == 0 else f"pod_restarted_{len(restarts)}_times",
             seconds=elapsed_total_s),
        dict(group="endurance", name="zero_unrecovered_outage",
             result="pass" if stop_reason is None else stop_reason,
             seconds=0.0),
        dict(group="endurance", name=f"cycles_{cycle_idx}_prompts_{sum(counts.values())}",
             result="pass" if len(errors) == 0 else f"step_errors_{len(errors)}",
             seconds=elapsed_total_s),
    ]
    print(
        f"\n[ENDURANCE DONE] elapsed={summary['elapsed_hours']}h | cycles={cycle_idx} "
        f"| prompts={sum(counts.values())} | restarts={len(restarts)} | outages={len(outages)} "
        f"| errors={len(errors)} | peak_ram={peak_ram:.2f}GiB | peak_vram={peak_vram:.2f}GiB "
        f"| stop={stop_reason}",
        flush=True,
    )
    return check.summarize(rows, opts.reports, [], baseline.get("comfyui_version"))


if __name__ == "__main__":
    raise SystemExit(main())
