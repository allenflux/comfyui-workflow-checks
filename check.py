"""Exercise ComfyUI via its HTTP API with bounded, serial synthetic workflows."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import sys
import time
from urllib import error, parse, request
from uuid import uuid4
import xml.etree.ElementTree as ET
import zipfile
import zlib


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def files():
    if sys.argv[0].endswith(".pyz"):
        return zipfile.Path(sys.argv[0])
    return Path(__file__).resolve().parent


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


class API:
    def __init__(self, base, timeout):
        url = parse.urlsplit(base)
        if (url.scheme not in ("http", "https") or not url.hostname or
                url.username is not None or url.query or url.fragment):
            raise ValueError("Expected a ComfyUI base URL without embedded credentials")
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.opener = request.build_opener(NoRedirect())
        self.headers = {"Accept": "application/json", "User-Agent": "ComfyUI-Workflow-Checks/1.0"}
        token = os.environ.get("COMFY_API_TOKEN")
        if token:
            if url.scheme != "https" and url.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("Use TLS when sending a token")
            self.headers["Authorization"] = "Bearer " + token
        cookie = os.environ.get("COMFY_COOKIE", "").strip()
        if cookie:
            if "\r" in cookie or "\n" in cookie:
                raise ValueError("Invalid cookie header")
            if url.scheme != "https" and url.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("Use TLS when sending a cookie")
            if cookie.lower().startswith("cookie:"):
                cookie = cookie[7:].strip()
            if "=" not in cookie:
                cookie = "CF_Authorization=" + cookie
            self.headers["Cookie"] = cookie
        cf_id = os.environ.get("CF_ACCESS_CLIENT_ID", "").strip()
        cf_secret = os.environ.get("CF_ACCESS_CLIENT_SECRET", "").strip()
        if cf_id or cf_secret:
            if not (cf_id and cf_secret) or any(c in cf_id + cf_secret for c in ("\r", "\n")):
                raise ValueError("Invalid CF Access service token")
            if url.scheme != "https" and url.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("Use TLS when sending a service token")
            self.headers["CF-Access-Client-Id"] = cf_id
            self.headers["CF-Access-Client-Secret"] = cf_secret

    def call(self, path, body=None, binary=False):
        req = request.Request(self.base + path, headers=self.headers)
        if body is not None:
            req.data = json.dumps(body).encode()
            req.add_header("Content-Type", "application/json")
        with self.opener.open(req, timeout=self.timeout) as resp:
            data = resp.read(64 * 1024 * 1024 + 1)
        if len(data) > 64 * 1024 * 1024:
            raise ValueError("response_too_large")
        return data if binary else json.loads(data)

    def pending(self):
        return int(self.call("/prompt")["exec_info"]["queue_remaining"])

    def free_cache(self, unload_models=False, settle_seconds=0.6):
        """Request ComfyUI to reset its execution cache (and optionally unload models)."""
        self.call("/free", {"unload_models": bool(unload_models), "free_memory": True}, binary=True)
        if settle_seconds > 0:
            time.sleep(settle_seconds)

    def interrupt(self):
        """Send an interrupt signal for the currently executing ComfyUI prompt."""
        self.call("/interrupt", {}, binary=True)

    def upload_image(self, raw_bytes, filename, image_type="input", overwrite=True):
        """Upload an image via multipart/form-data to ComfyUI /upload/image."""
        if not filename or "/" in filename or "\\" in filename:
            raise ValueError("invalid_upload_filename")
        boundary = "----ComfyWfCheck" + uuid4().hex
        ext = Path(filename).suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/webp" if ext == ".webp" else "image/png"
        parts = [
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode("utf-8") + raw_bytes + b"\r\n",
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="type"\r\n\r\n'
                f"{image_type}\r\n"
            ).encode("utf-8"),
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
                f"{'true' if overwrite else 'false'}\r\n"
            ).encode("utf-8"),
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(parts)
        headers = dict(self.headers)
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        req = request.Request(self.base + "/upload/image", data=body, headers=headers, method="POST")
        with self.opener.open(req, timeout=self.timeout) as resp:
            data = resp.read(1024 * 1024)
        return json.loads(data)


EXTERNAL_CDN_RE = re.compile(
    r"https?://(?:cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com|"
    r"fonts\.googleapis\.com|fonts\.gstatic\.com|esm\.sh|cdn\.skypack\.dev|"
    r"ajax\.googleapis\.com)/[^\s'\"`<>)]+",
    re.IGNORECASE,
)


def generate_random_png(width, height, seed=None):
    """Generate a valid textured RGB PNG (gradients + geometric shapes + noise) using stdlib only."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0 or width * height > 4096 * 4096:
        raise ValueError("invalid_generated_image_size")
    rng = random.Random(seed)
    r0, g0, b0 = rng.randint(10, 220), rng.randint(10, 220), rng.randint(10, 220)
    dr = rng.choice((-1, 1)) * rng.randint(1, 5)
    dg = rng.choice((-1, 1)) * rng.randint(1, 5)
    db = rng.choice((-1, 1)) * rng.randint(1, 5)
    cell = rng.choice((4, 8, 12, 16))
    # Pre-generate a few random colored rectangles for real edges and color variance
    rects = []
    for _ in range(5):
        x1 = rng.randint(0, max(0, width - 1))
        y1 = rng.randint(0, max(0, height - 1))
        x2 = min(width, x1 + rng.randint(max(2, width // 8), max(3, width // 2)))
        y2 = min(height, y1 + rng.randint(max(2, height // 8), max(3, height // 2)))
        rects.append((x1, y1, x2, y2, rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)))

    stride = width * 3
    raw = bytearray((stride + 1) * height)
    # Build base horizontal gradient + checkerboard strip once per 2*cell rows for speed
    x_r = bytes(((r0 + x * dr) & 255) for x in range(width))
    x_g = bytes(((g0 + x * dg) & 255) for x in range(width))
    x_b = bytes(((b0 + x * db) & 255) for x in range(width))
    noise_pool = rng.randbytes(max(256, stride))

    for y in range(height):
        row_off = y * (stride + 1)
        raw[row_off] = 0  # PNG filter type 0 (None)
        cy = (y // cell) & 1
        y_shift = (y * 3) & 255
        n_off = (y * 17) % max(1, len(noise_pool) - stride + 1)
        idx = row_off + 1
        for x in range(width):
            chk = 40 if (((x // cell) & 1) ^ cy) else 0
            nv = noise_pool[n_off + (x * 3) % stride] & 31
            raw[idx] = (x_r[x] + y_shift + chk + nv) & 255
            raw[idx + 1] = (x_g[x] + (y_shift >> 1) + (chk ^ 40) + nv) & 255
            raw[idx + 2] = (x_b[x] + ((255 - y_shift) >> 1) + chk) & 255
            idx += 3

    for x1, y1, x2, y2, cr, cg, cb in rects:
        if x2 <= x1 or y2 <= y1:
            continue
        span = bytes((cr, cg, cb)) * (x2 - x1)
        for y in range(y1, y2):
            start = y * (stride + 1) + 1 + x1 * 3
            raw[start:start + len(span)] = span

    def chunk(tag, body):
        return (struct.pack(">I", len(body)) + tag + body
                + struct.pack(">I", zlib.crc32(tag + body) & 0xffffffff))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=1))
        + chunk(b"IEND", b"")
    )


def fetch_image_from_url(url, timeout=20):
    """Fetch a PNG/JPEG/WebP image from an external HTTP(S) URL (e.g. a storage relay)."""
    parsed = parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
        raise ValueError("invalid_image_url")
    req = request.Request(url, headers={"User-Agent": "ComfyUI-Workflow-Checks/1.0"})
    opener = request.build_opener()
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024 or len(raw) < 12:
        raise ValueError("invalid_remote_image_size")
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return raw, ".png"
    if raw[:3] == b"\xff\xd8\xff":
        return raw, ".jpg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return raw, ".webp"
    raise ValueError("unsupported_remote_image_format")


def randomize_image_graph(api, info, graph, seed, uploaded_cache=None, image_url=None):
    """Replace EmptyImage source nodes with freshly uploaded random textured PNGs (or image_url).

    Preserves exact (width, height, batch_size) when generating procedural PNGs and overwrites
    fixed temporary filenames so disk usage on the ComfyUI host stays bounded.
    """
    mutated = json.loads(json.dumps(graph))
    can_load = "LoadImage" in info
    can_repeat = "RepeatImageBatch" in info
    next_id = max((int(k) for k in mutated if k.isdecimal()), default=0) + 1
    cache = uploaded_cache if uploaded_cache is not None else {}

    for node_id in sorted(list(mutated.keys())):
        node = mutated[node_id]
        if node.get("class_type") != "EmptyImage":
            continue
        inp = node.get("inputs", {})
        width = int(inp.get("width", 64))
        height = int(inp.get("height", 64))
        batch = int(inp.get("batch_size", 1))
        if not can_load or (batch > 1 and not can_repeat):
            inp["color"] = (seed + int(node_id) * 65537) & 0xffffff
            continue

        if image_url:
            cache_key = ("url", image_url)
            if cache_key not in cache:
                raw, ext = fetch_image_from_url(image_url, timeout=api.timeout)
                resp = api.upload_image(raw, f"_wf_check_url{ext}", image_type="input", overwrite=True)
                cache[cache_key] = resp["name"]
            uploaded_name = cache[cache_key]
            use_scale = "ImageScale" in info
        else:
            cache_key = ("proc", width, height)
            if cache_key not in cache:
                png = generate_random_png(width, height, seed=seed ^ (width * 131 + height * 17))
                resp = api.upload_image(png, f"_wf_check_rand_{width}x{height}.png", image_type="input", overwrite=True)
                cache[cache_key] = resp["name"]
            uploaded_name = cache[cache_key]
            use_scale = False

        if not use_scale and batch == 1:
            mutated[node_id] = {"class_type": "LoadImage", "inputs": {"image": uploaded_name}}
        elif use_scale and batch == 1:
            load_id = str(next_id)
            next_id += 1
            mutated[load_id] = {"class_type": "LoadImage", "inputs": {"image": uploaded_name}}
            mutated[node_id] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": [load_id, 0],
                    "upscale_method": "bilinear",
                    "width": width,
                    "height": height,
                    "crop": "center",
                },
            }
        elif not use_scale and batch > 1:
            src_id = str(next_id)
            next_id += 1
            mutated[src_id] = {"class_type": "LoadImage", "inputs": {"image": uploaded_name}}
            mutated[node_id] = {
                "class_type": "RepeatImageBatch",
                "inputs": {"image": [src_id, 0], "amount": batch},
            }
        else:
            load_id = str(next_id)
            scale_id = str(next_id + 1)
            next_id += 2
            mutated[load_id] = {"class_type": "LoadImage", "inputs": {"image": uploaded_name}}
            mutated[scale_id] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": [load_id, 0],
                    "upscale_method": "bilinear",
                    "width": width,
                    "height": height,
                    "crop": "center",
                },
            }
            mutated[node_id] = {
                "class_type": "RepeatImageBatch",
                "inputs": {"image": [scale_id, 0], "amount": batch},
            }
    return mutated


def check_extensions_offline(api, max_files=200):
    """Audit /extensions JS/CSS assets for HTTP 200 availability and absence of external CDN URLs.

    Pass max_files=0 to audit every single non-core extension file without truncation.
    """
    exts = api.call("/extensions")
    if not isinstance(exts, list):
        raise ValueError("invalid_extensions_response")
    # Prioritize custom node extensions over built-in /extensions/core/*
    custom = [p for p in exts if isinstance(p, str) and not p.startswith("/extensions/core/")]
    selected = custom if max_files <= 0 else custom[:max_files]
    rows = []
    for path in selected:
        start = time.monotonic()
        if not path.startswith("/"):
            path = "/" + path
        try:
            raw = api.call(path, binary=True)
            text = raw.decode("utf-8", errors="ignore")
            matches = sorted(set(EXTERNAL_CDN_RE.findall(text)))
            if matches:
                rows.append(dict(
                    group="extension",
                    name=path,
                    result="external_cdn_reference",
                    seconds=round(time.monotonic() - start, 3),
                    cdn_urls=matches[:5],
                ))
            else:
                rows.append(dict(
                    group="extension",
                    name=path,
                    result="pass",
                    seconds=round(time.monotonic() - start, 3),
                ))
        except error.HTTPError as exc:
            rows.append(dict(
                group="extension",
                name=path,
                result=f"http_{exc.code}",
                seconds=round(time.monotonic() - start, 3),
            ))
        except Exception as exc:
            rows.append(dict(
                group="extension",
                name=path,
                result=type(exc).__name__,
                seconds=round(time.monotonic() - start, 3),
            ))
    return rows


def check_png(raw, spec):
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not_png")
    index, pixels, size = 8, False, None
    while index + 12 <= len(raw):
        length, tag = struct.unpack_from(">I4s", raw, index)
        body = raw[index + 8:index + 8 + length]
        crc, = struct.unpack_from(">I", raw, index + 8 + length)
        if zlib.crc32(tag + body) != crc:
            raise ValueError("bad_png_crc")
        if tag == b"IHDR":
            size = struct.unpack_from(">II", body)
        if tag == b"IDAT" and length:
            pixels = True
        if tag == b"IEND" and size and pixels:
            if "width" in spec and size != (spec["width"], spec["height"]):
                raise ValueError("unexpected_size")
            return
        index += 12 + length
    raise ValueError("incomplete_png")


def check_video(raw, spec):
    """Verify a non-empty MP4/WebM/GIF video payload returned from /view."""
    min_bytes = int(spec.get("min_bytes", 512))
    if len(raw) < min_bytes:
        raise ValueError("video_too_small")
    fmt = spec.get("format", "mp4")
    if fmt == "mp4" and b"ftyp" not in raw[:64]:
        raise ValueError("not_mp4")
    elif fmt == "gif" and raw[:6] not in (b"GIF87a", b"GIF89a"):
        raise ValueError("not_gif")


def validate_graph(case, graph):
    target = case["target"]
    output = case["output"]
    assert_type = case.get("output_class") or {"text": "PreviewAny", "image": "PreviewImage", "video": "VHS_VideoCombine"}[case["expect"]["kind"]]
    if graph[output]["class_type"] != assert_type:
        raise ValueError("incorrect_output_node")
    seen, pending = set(), [output]
    while pending:
        k = pending.pop()
        if k not in seen:
            seen.add(k)
            for value in graph[k]["inputs"].values():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in graph:
                    pending.append(value[0])
    allow_self = bool(case.get("allow_self_output"))
    if target not in seen or (not allow_self and target == output) or set(graph) != seen:
        raise ValueError("disconnected_graph")
    return graph[target]["class_type"]


def _safe_artifact_query(item, allow_subfolder=False, allow_output_type=False):
    allowed_types = ("temp", "output") if allow_output_type else ("temp",)
    ftype = item.get("type", "")
    fname = item.get("filename", "")
    sub = item.get("subfolder", "") or ""
    if ftype not in allowed_types or not fname or "/" in fname or "\\" in fname or ".." in fname:
        raise ValueError("unexpected_artifact")
    if sub:
        if not allow_subfolder or ".." in sub or sub.startswith("/") or "\\" in sub:
            raise ValueError("unexpected_artifact")
    params = {"filename": fname, "type": ftype}
    if sub:
        params["subfolder"] = sub
    return parse.urlencode(params)


def check_output(api, case, entry):
    spec = case["expect"]
    data = entry["outputs"].get(case["output"], {})
    allow_sub = bool(spec.get("allow_subfolder"))
    allow_out = bool(spec.get("allow_output_type"))
    if spec["kind"] == "image":
        images = data.get("images", [])
        if not images or len(images) > 24:
            raise ValueError("invalid_image_count")
        for image in images:
            query = _safe_artifact_query(image, allow_subfolder=allow_sub, allow_output_type=allow_out)
            check_png(api.call("/view?" + query, binary=True), spec)
    elif spec["kind"] == "text":
        texts = data.get("text", [])
        if not texts or not any(spec["contains"] in str(t) for t in texts):
            raise ValueError("text_mismatch")
    elif spec["kind"] == "video":
        items = data.get("gifs") or data.get("videos") or []
        if not items:
            raise ValueError("missing_video_output")
        query = _safe_artifact_query(items[0], allow_subfolder=allow_sub, allow_output_type=True)
        check_video(api.call("/view?" + query, binary=True), spec)
    else:
        raise ValueError("unknown_assertion")


def classify(msg):
    if "out of memory" in msg.lower():
        return "out_of_memory"
    mod = re.search(r"No module named ['\"]([a-zA-Z0-9_.-]+)", msg)
    if mod:
        return "missing_module_" + mod[1]
    for needle, reason in [("mediapipe", "mediapipe"), ("nvidia-vfx", "vfx"),
                           ("no such file", "missing_file"), ("权重", "weights"),
                           ("模型", "model"), ("缺少", "missing_dependency")]:
        if needle in msg.lower():
            return reason
    return "node_execution"


def execute(api, case, graph, seconds):
    if api.pending():
        return "busy"
    submitted = api.call("/prompt", {"prompt": graph, "client_id": str(uuid4())})
    prompt_id = submitted.get("prompt_id")
    if not prompt_id or submitted.get("node_errors"):
        return "rejected"
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        record = api.call("/history/" + parse.quote(prompt_id, safe="")).get(prompt_id)
        if not record:
            time.sleep(.35)
            continue
        status = record["status"]
        if not status.get("completed") or status.get("status_str") != "success":
            for tag, info in status.get("messages", []):
                if tag == "execution_error":
                    return classify(info.get("exception_message", ""))
            return "execution_error"
        check_output(api, case, record)
        cached = {str(node) for tag, info in status.get("messages", [])
                  if tag == "execution_cached" for node in info.get("nodes", [])}
        return "cached" if case["target"] in cached else "pass"
    return "timeout"


def summarize(cases, reports, catalog, api_version):
    reports.mkdir(parents=True, exist_ok=True)
    counts = dict(collections.Counter(x["result"] for x in cases))
    data = {"version": api_version, "counts": counts, "results": cases, "packages": catalog}
    (reports / "summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    suite = ET.Element("testsuite", name="comfyui")
    failed = skipped = 0
    for row in cases + catalog:
        case = ET.SubElement(suite, "testcase", name=row["name"], classname=row.get("group", "workflow"),
                             time=str(row.get("seconds", 0)))
        result = row["result"]
        if result in ("busy", "stopped", "cached"):
            ET.SubElement(case, "skipped", message=result)
            skipped += 1
        elif result != "pass":
            ET.SubElement(case, "failure", message=result)
            failed += 1
    suite.attrib.update(tests=str(len(suite)), failures=str(failed), skipped=str(skipped))
    ET.ElementTree(suite).write(reports / "junit.xml", encoding="utf-8", xml_declaration=True)
    print("RESULT", counts, "registry checks", len(catalog), "failures", failed, "skips", skipped)
    return int(bool(failed or skipped))


def check_catalog(info, packages):
    rows = []
    for name, ids in packages.items():
        if not ids:
            continue
        missing = [key for key in ids if key not in info]
        other = [key for key in ids if key in info and info[key].get("python_module") != "custom_nodes." + name]
        result = "missing" if missing else "provider_conflict" if other else "pass"
        rows.append(dict(group="registration", name=name, result=result, expected=len(ids),
                         missing=missing, other_provider=other))
    return rows


def audit_all_nodes_schema(info):
    """Audit structural schema integrity across ALL registered nodes in /object_info."""
    defects = []
    custom_nodes = 0
    for cls, meta in sorted(info.items()):
        if not isinstance(meta, dict):
            defects.append(f"{cls}:not_dict")
            continue
        mod = meta.get("python_module")
        if not isinstance(mod, str) or not mod.strip():
            defects.append(f"{cls}:missing_python_module")
        elif mod.startswith("custom_nodes."):
            custom_nodes += 1
        inp = meta.get("input")
        if not isinstance(inp, dict):
            defects.append(f"{cls}:invalid_input_schema")
        out = meta.get("output")
        if not isinstance(out, list):
            defects.append(f"{cls}:invalid_output_schema")
    return dict(
        group="schema_audit",
        name=f"all_nodes_schema_audit_{len(info)}",
        result="pass" if not defects else "schema_defect",
        total_nodes=len(info),
        custom_nodes=custom_nodes,
        defect_count=len(defects),
        defects=defects[:20],
        seconds=0.0,
    )


def load_inventory_file(path):
    """Load an inventory JSON in either {'packages': [{'name', 'class_types'}]} or {pkg: [...]} form."""
    raw = json_file(path)
    if isinstance(raw, dict) and isinstance(raw.get("packages"), list):
        return {p["name"]: p.get("class_types", []) for p in raw["packages"]}
    if isinstance(raw, dict):
        return {k: v for k, v in raw.items() if isinstance(v, list)}
    raise ValueError("invalid_inventory_format")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("COMFY_URL", "http://127.0.0.1:8188"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--inventory", type=Path, help="Optional deployment inventory JSON")
    parser.add_argument("--only", help="Comma-separated three-digit case numbers")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--registration-only", action="store_true")
    parser.add_argument("--bust-cache", action="store_true",
                        help="Call POST /free before running workflows to clear ComfyUI execution cache")
    parser.add_argument("--random-images", action="store_true",
                        help="Replace EmptyImage sources with freshly generated textured PNGs uploaded to /upload/image")
    parser.add_argument("--image-seed", type=int, default=None,
                        help="Optional deterministic seed for --random-images")
    parser.add_argument("--image-url", default=os.getenv("COMFY_RANDOM_IMAGE_URL", "").strip() or None,
                        help="Optional HTTP(S) image URL (e.g. storage relay) to feed --random-images instead of procedural PNGs")
    parser.add_argument("--check-extensions", action="store_true",
                        help="Verify frontend /extensions JS/CSS assets load with HTTP 200 and contain no external CDN links")
    parser.add_argument("--max-extensions", type=int, default=200,
                        help="Maximum custom /extensions files to scan (0 = scan all files)")
    parser.add_argument("--audit-all-nodes", action="store_true",
                        help="Audit schema integrity across all registered nodes in /object_info")
    args = parser.parse_args()
    root = files()
    cases = json_file(root / "cases.json")
    if args.only:
        selected = set(args.only.split(","))
        cases = [c for c in cases if c["file"][:3] in selected]
        if not cases or set(c["file"][:3] for c in cases) != selected:
            parser.error("No matching case for one or more IDs")
    inventory = {}
    if args.inventory:
        inventory = load_inventory_file(args.inventory)
    elif (root / "inventory.json").is_file():
        inventory = load_inventory_file(root / "inventory.json")
    api = API(args.url, min(args.timeout, 30))
    rows, catalog, version = [], [], None
    image_seed = args.image_seed if args.image_seed is not None else int(time.time() * 1000) % 2147483647
    uploaded_cache = {}
    try:
        stats = api.call("/system_stats")
        version = stats["system"].get("comfyui_version", "unknown")
        if args.require_cuda and not any(d.get("type") == "cuda" for d in stats["devices"]):
            raise ValueError("cuda_required")
        info = api.call("/object_info")
        print("API", version, len(info), hashlib.sha256(json.dumps(sorted(info)).encode()).hexdigest()[:16])
        if not inventory:
            for c in cases:
                graph = json_file(root/"workflows"/c["file"])
                inventory.setdefault(c["package"], []).append(validate_graph(c, graph))
        catalog = check_catalog(info, inventory)
        print("CHECK", collections.Counter(x["result"] for x in catalog), flush=True)
        if args.audit_all_nodes:
            schema_row = audit_all_nodes_schema(info)
            print("SCHEMA_AUDIT", schema_row["result"], "total=", schema_row["total_nodes"],
                  "custom=", schema_row["custom_nodes"], "defects=", schema_row["defect_count"], flush=True)
            rows.append(schema_row)
        if args.check_extensions:
            ext_rows = check_extensions_offline(api, max_files=args.max_extensions)
            print("EXTENSIONS", len(ext_rows), collections.Counter(x["result"] for x in ext_rows), flush=True)
            rows.extend(ext_rows)
        if args.bust_cache and not args.registration_only:
            if api.pending():
                print("BUST_CACHE skipped (server busy)", flush=True)
            else:
                api.free_cache(unload_models=False)
                print("BUST_CACHE cleared execution cache", flush=True)
        if args.random_images and not args.registration_only:
            print("RANDOM_IMAGES enabled seed=", image_seed,
                  "source=", ("url" if args.image_url else "procedural"), flush=True)
    except Exception as exc:
        rows.append(dict(name="connection", result="cuda_required" if str(exc) == "cuda_required" else type(exc).__name__))
        return summarize(rows, args.reports, [], version)
    stop = False
    for c in ([] if args.registration_only else cases):
        start = time.monotonic()
        filename = c["file"]
        result = "stopped"
        try:
            graph = json_file(root/"workflows"/filename)
            cls = validate_graph(c, graph)
            if not all(n["class_type"] in info for n in graph.values()):
                result = "missing"
            elif info[cls].get("python_module") != "custom_nodes." + c["package"]:
                result = "provider_conflict"
            elif not stop:
                run_graph = graph
                if args.random_images:
                    run_graph = randomize_image_graph(
                        api, info, graph,
                        seed=image_seed + int(filename[:3]) * 997,
                        uploaded_cache=uploaded_cache,
                        image_url=args.image_url,
                    )
                result = execute(api, c, run_graph, args.timeout)
        except error.HTTPError as exc:
            result = f"http_{exc.code}"
        except ValueError as exc:
            result = str(exc) if re.fullmatch("[a-z_]+", str(exc)) else "invalid_response"
        except Exception as exc:
            result = type(exc).__name__
            stop = True
        if result in {"timeout", "busy", "out_of_memory", "http_429", "http_503"}:
            stop = True
        print(filename[:3], result, flush=True)
        rows.append(dict(name=filename, result=result, seconds=round(time.monotonic()-start,3)))
    return summarize(rows, args.reports, catalog, version)


if __name__ == "__main__":
    sys.exit(main())
