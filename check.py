"""Exercise ComfyUI via its HTTP API with bounded, serial synthetic workflows."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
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


def validate_graph(case, graph):
    target = case["target"]
    output = case["output"]
    assert_type = {"text": "PreviewAny", "image": "PreviewImage"}[case["expect"]["kind"]]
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
    if target not in seen or target == output or set(graph) != seen:
        raise ValueError("disconnected_graph")
    return graph[target]["class_type"]


def check_output(api, case, entry):
    spec = case["expect"]
    data = entry["outputs"].get(case["output"], {})
    if spec["kind"] == "image":
        images = data.get("images", [])
        if not images or len(images) > 24:
            raise ValueError("invalid_image_count")
        for image in images:
            if (image["type"] != "temp" or "/" in image["filename"] or
                    "\\" in image["filename"] or image.get("subfolder", "")):
                raise ValueError("unexpected_artifact")
            query = parse.urlencode({"filename": image["filename"], "type": "temp"})
            check_png(api.call("/view?" + query, binary=True), spec)
    elif spec["kind"] == "text":
        texts = data.get("text", [])
        if not texts or not any(spec["contains"] in str(t) for t in texts):
            raise ValueError("text_mismatch")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("COMFY_URL", "http://127.0.0.1:8188"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--inventory", type=Path, help="Optional deployment inventory JSON")
    parser.add_argument("--only", help="Comma-separated three-digit case numbers")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--registration-only", action="store_true")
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
        inventory = {p["name"]: p["class_types"] for p in json_file(args.inventory)["packages"]}
    elif (root / "inventory.json").is_file():
        inventory = json_file(root / "inventory.json")
    api = API(args.url, min(args.timeout, 30))
    rows, catalog, version = [], [], None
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
                result = execute(api, c, graph, args.timeout)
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
