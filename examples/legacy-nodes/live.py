"""Exercise legacy node IDs on an idle ComfyUI server with temporary previews."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import time
from urllib import error, parse
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import check

OWNERS = {
    "SimpleGenImageInterface": ("comfyui-extra-api-offline", 13),
    "PainterI2V": ("comfyui-painternodes-offline", 3),
}
CASES = (
    ("SimpleGenImageInterface", "22", {"23": 1, "25": 1}),
    ("PainterI2V", "183", {"152": 5}),
    ("PainterI2V-linked", "183", {"152": 5}),
)


def verify_graphs(info):
    for kind, (slug, count) in OWNERS.items():
        item = info[kind]
        if item.get("python_module") != "custom_nodes." + slug or len(item["output"]) != count:
            raise ValueError(f"Unexpected provider or output count for {kind}")
    for stem, target, previews in CASES:
        graph = check.json_file(HERE / (stem + ".api.json"))
        for item in graph.values():
            kind = item["class_type"]
            if kind not in info:
                raise ValueError(f"Missing node {kind}")
            required = info[kind]["input"]["required"]
            for key, definition in required.items():
                value = item["inputs"][key]
                if isinstance(value, list):
                    source, slot = value
                    if slot < 0 or slot >= len(info[graph[source]["class_type"]]["output"]):
                        raise ValueError(f"Invalid slot feeding {kind}.{key}")
                elif isinstance(definition[0], list) and value not in definition[0]:
                    raise ValueError(f"Missing choice for {kind}.{key}: {value}")
        if graph[target]["class_type"] not in OWNERS:
            raise ValueError(f"Unexpected target for {stem}")
        for key in previews:
            if graph[key]["class_type"] != "PreviewImage":
                raise ValueError("Expected temporary preview output")
    models = info["SimpleGenImageInterface"]["input"]["required"]["model"][0]
    if not any(m != "none" for m in models):
        raise ValueError("Place a checkpoint in models/checkpoints before testing")


def run_case(api, stem, target, previews, timeout):
    graph = check.json_file(HERE / (stem + ".api.json"))
    if target == "22":
        graph[target]["inputs"]["seed"] = secrets.randbits(30)
    else:
        graph["97"]["inputs"]["color"] = secrets.randbits(24)
    if api.pending():
        raise RuntimeError("Queue busy. No further prompts submitted.")
    started = time.monotonic()
    try:
        resp = api.call("/prompt", {"prompt": graph, "client_id": str(uuid4())})
    except error.HTTPError as exc:
        raw = exc.read(32768)
        try:
            keys = sorted(json.loads(raw).get("node_errors", {}))
        except (ValueError, AttributeError):
            keys = []
        raise RuntimeError(f"{stem} HTTP {exc.code}, rejected nodes {keys}") from None
    pid = resp.get("prompt_id")
    if not pid or resp.get("node_errors"):
        raise RuntimeError(f"{stem} was rejected")
    while time.monotonic() - started < timeout:
        record = api.call("/history/" + parse.quote(pid, safe="")).get(pid)
        if not record:
            time.sleep(0.5)
            continue
        status = record["status"]
        for tag, data in status.get("messages", []):
            if tag == "execution_error":
                raise RuntimeError(f"{stem} failed at node {data.get('node_id')} ({data.get('exception_type')})")
            if tag == "execution_cached" and target in map(str, data.get("nodes", [])):
                raise RuntimeError(f"{stem} target was cached")
        if not status.get("completed") or status.get("status_str") != "success":
            raise RuntimeError(f"{stem} did not complete")
        for node, count in previews.items():
            if len(record["outputs"][node]["images"]) != count:
                raise ValueError(f"Wrong image count for {stem}/{node}")
            check.check_output(api, {"output": node, "expect": {"kind": "image", "width": 96, "height": 64}}, record)
        if target == "22":
            check.check_output(api, {"output": "26", "expect": {"kind": "text", "contains": "A blue tile"}}, record)
        return {"case": stem, "target": target, "pngs": sum(previews.values()), "result": "pass",
                "seconds": round(time.monotonic() - started, 3)}
    raise TimeoutError(f"{stem} timed out. The server job was left undisturbed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("COMFY_URL", "http://127.0.0.1:8188"))
    parser.add_argument("--run", action="store_true", help="Submit all three graphs to the idle test server")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    api = check.API(args.url, min(args.timeout, 30))
    info = api.call("/object_info")
    verify_graphs(info)
    print("PASS providers, ports and model choices", flush=True)
    result = {"providers": {k: info[k]["python_module"] for k in OWNERS}, "cases": []}
    if args.run:
        for spec in CASES:
            row = run_case(api, *spec, args.timeout)
            result["cases"].append(row)
            print(json.dumps(row), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
