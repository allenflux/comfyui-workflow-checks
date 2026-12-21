"""Run an isolated CPU regression for two legacy ComfyUI node registrations.

The real ComfyUI loader, validator and executor run in-process. No server or
Registry connection is required. All fixtures and route handlers are local.
"""

import argparse
import ast
import asyncio
import base64
import hashlib
import importlib.util
import io
import json
import os
import secrets
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

PAINTER = "PainterI2V"
INTERFACE = "SimpleGenImageInterface"
PINS = {
    "painternodes": (
        "comfyui-painternodes-offline-1.4.11.zip",
        "324b1b1de265a99c54905f18f366a8af6da1378c29e32d67d668e10fd2fe63b5",
    ),
    "painteri2v": (
        "comfyui-painteri2v-offline-1.0.3.zip",
        "483a33797200babdafeaeed8b7d5cdab7e6068c3e12451eb4f0246f44591d826",
    ),
    "extra-api": (
        "comfyui-extra-api-offline-0.1.3.zip",
        "95e335e5c4ac97099a81974241225a5215311d4d5c79822017ef85d03064c627",
    ),
    "api-tools": (
        "comfyui-api-tools-offline-1.1.8.zip",
        "cd2dc837bda41fc26c08456033ae87307849a03e4816d5bab234b5692a224801",
    ),
    "candidate": (
        "comfyui-api-tools-offline-1.1.9.zip",
        "e794b475d2992bac1d63336bafb692872e40e965b048d7cc0b6d3207b75ef1ba",
    ),
}
artifacts = {}
report = {}


def options():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument(
        "--comfy-root",
        type=Path,
        required=True,
        help="ComfyUI checkout with nodes.py and execution.py",
    )
    arg.add_argument(
        "--archives",
        type=Path,
        required=True,
        help="Offline directory with the five pinned ZIP files",
    )
    arg.add_argument("--report", type=Path, help="Result file, written on success")
    arg.add_argument("--api-first", action="store_true", help="Load API Tools before Extra API")
    arg.add_argument(
        "--wan-vae", type=Path, help="Optional local Wan VAE for a small real encode on CPU"
    )
    args = arg.parse_args()
    if not __debug__:
        arg.error(
            "Python optimization disables the regression assertions. Remove -O or PYTHONOPTIMIZE."
        )
    if (
        not (args.comfy_root / "nodes.py").is_file()
        or not (args.comfy_root / "execution.py").is_file()
    ):
        arg.error("--comfy-root must contain nodes.py and execution.py")
    if args.wan_vae and (not args.wan_vae.is_file() or args.wan_vae.suffix != ".safetensors"):
        arg.error("--wan-vae must be a local .safetensors file")
    if args.report and (args.report.suffix != ".json" or args.report.is_symlink()):
        arg.error("--report must be a JSON file and cannot be a symbolic link")
    return args


def verify_pins(directory):
    """Load exactly the verified bytes even if the shared artifact directory later changes."""
    hashes = {}
    for key, (name, expected) in PINS.items():
        p = directory / name
        if not p.is_file():
            raise SystemExit(f"Missing archive: {name}")
        with p.open("rb") as f:
            data = f.read(2 * 1024 * 1024 + 1)
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}")
        hashes[name] = actual
        artifacts[key] = data
    report["archives"] = hashes


def archive_file(key):
    return zipfile.ZipFile(io.BytesIO(artifacts[key]))


def readzip(key, path):
    with archive_file(key) as z:
        return z.read(path)


def signature(k, node):
    d = json.loads(readzip(k, "comfy-nodes.json"))
    entry = next(v for v in d["nodes"] if v["id"] == node)
    return {a: b for a, b in entry["schema"].items() if a != "python_module"}


def check_archives():
    a, b = signature("painteri2v", PAINTER), signature("painternodes", PAINTER)
    assert a == b
    assert signature("api-tools", INTERFACE) == signature("extra-api", INTERFACE)
    first, second = [
        next(
            x
            for x in ast.parse(readzip(k, f)).body
            if isinstance(x, ast.ClassDef) and x.name == PAINTER
        )
        for k, f in [("painteri2v", "nodes.py"), ("painternodes", "PainterI2V.py")]
    ]
    for method in ["define_schema", "execute"]:
        assert (
            len(
                {
                    ast.dump(next(f for f in cls.body if getattr(f, "name", None) == method))
                    for cls in [first, second]
                }
            )
            == 1
        )
    assert readzip("painteri2v", "_offline_memory.py") == readzip(
        "painternodes", "_offline_memory.py"
    )
    with archive_file("api-tools") as old:
        for path in old.namelist():
            if path.endswith(".py") and path not in ("__init__.py", "nodes.py"):
                assert old.read(path) == readzip("candidate", path), path
    with archive_file("candidate") as new:
        assert json.loads(new.read("comfy-nodes.json"))["nodes"] == []
    report["schema_equivalent"] = [PAINTER, INTERFACE]
    report["painter_execution_equivalent"] = True
    report["unmodified_api_helpers"] = True


def unpack(key, dest):
    dest.mkdir(parents=True, exist_ok=False)
    with archive_file(key) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            assert (
                not Path(name).is_absolute() and ".." not in Path(name).parts and "\\" not in name
            )
        archive.extractall(dest)
    return dest


async def main(tmp, args):
    for key in list(os.environ):
        if key.startswith(("COMFY", "HF_", "TRANSFORMERS", "XDG_")) or any(
            s in key for s in ["TOKEN", "SECRET", "KEY", "PASSWORD"]
        ):
            del os.environ[key]
    os.environ.update(
        HOME=str(tmp), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"
    )
    sys.path.insert(0, str(args.comfy_root.resolve()))
    sys.dont_write_bytecode = True
    sys.argv = ["legacy_probe.py"]
    import comfy.cli_args

    comfy.cli_args.args.cpu = True
    comfy.cli_args.args.base_directory = str(tmp)
    comfy.cli_args.args.offline = True
    # The ComfyUI core imports execution while initializing its node definitions.
    import nodes  # isort: skip
    import server  # isort: skip

    import comfyui_version
    import execution
    import folder_paths
    import torch
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request
    from PIL import Image

    torch.set_num_threads(2)
    report["runtime"] = {
        "comfy": comfyui_version.__version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": "cpu",
    }
    checkpoint = tmp / "models" / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    for name in ("a.safetensors", "z.safetensors"):
        (checkpoint / name).touch()
    assert folder_paths.get_folder_paths("checkpoints") == [str(checkpoint)]

    def stub_server():
        obj = SimpleNamespace(
            routes=web.RouteTableDef(),
            client_id=None,
            last_node_id=None,
            send_sync=lambda *a, **k: None,
        )
        server.PromptServer.instance = obj
        return obj

    def routes_of(server, prefix):
        return sorted(
            (r.method, r.path) for r in server.routes if getattr(r, "path", "").startswith(prefix)
        )

    async def load(key, sub):
        name = "comfyui-" + ("api-tools" if key == "candidate" else key) + "-offline"
        folder = unpack(key, tmp / sub / name)
        assert await nodes.load_custom_node(str(folder)), key

    original = stub_server()
    before = dict(nodes.NODE_CLASS_MAPPINGS)
    await load("painteri2v", "old")
    await load("api-tools", "old")
    old_p = nodes.NODE_CLASS_MAPPINGS[PAINTER]
    old_api = nodes.NODE_CLASS_MAPPINGS[INTERFACE]
    oldroutes = routes_of(original, "/api-tools/")
    assert len(oldroutes) == 11
    assert not set(before) & {INTERFACE, PAINTER}
    for k in [INTERFACE, PAINTER]:
        del nodes.NODE_CLASS_MAPPINGS[k]
        nodes.NODE_DISPLAY_NAME_MAPPINGS.pop(k, None)
    srv = stub_server()
    order = ["candidate", "extra-api"] if args.api_first else ["extra-api", "candidate"]
    order.append("painternodes")
    for key in order:
        prev = nodes.NODE_CLASS_MAPPINGS.copy()
        displays = nodes.NODE_DISPLAY_NAME_MAPPINGS.copy()
        await load(key, "target")
        if key == "candidate":
            assert (
                prev == nodes.NODE_CLASS_MAPPINGS and displays == nodes.NODE_DISPLAY_NAME_MAPPINGS
            )
    painter = nodes.NODE_CLASS_MAPPINGS[PAINTER]
    picker = nodes.NODE_CLASS_MAPPINGS[INTERFACE]
    report["owner"] = {
        k: nodes.NODE_CLASS_MAPPINGS[k].RELATIVE_PYTHON_MODULE for k in [PAINTER, INTERFACE]
    }
    assert report["owner"] == {
        PAINTER: "custom_nodes.comfyui-painternodes-offline",
        INTERFACE: "custom_nodes.comfyui-extra-api-offline",
    }
    painter_ids = {
        x["id"] for x in json.loads(readzip("painternodes", "comfy-nodes.json"))["nodes"]
    }
    assert all(
        nodes.NODE_CLASS_MAPPINGS[k].RELATIVE_PYTHON_MODULE == report["owner"][PAINTER]
        for k in painter_ids
    )
    report["painter_indexed_nodes"] = len(painter_ids)
    report["missing_optional_modules"] = [
        x for x in ["pynvml", "soundfile"] if importlib.util.find_spec(x) is None
    ]
    assert oldroutes == routes_of(srv, "/api-tools/")
    report["api_tools_routes"] = oldroutes
    report["extra_api_routes"] = len(routes_of(srv, "/comfyapi/"))
    assert report["extra_api_routes"] == 8
    path = "/api-tools/v1/models"
    route = next(r for r in srv.routes if getattr(r, "path", "") == path and r.method == "GET")
    checks = []
    test_token = secrets.token_hex(24)
    for token, headers, code in [
        ("", {}, 503),
        (test_token, {}, 401),
        (test_token, {"X-ComfyUI-API-Tools-Token": test_token}, 200),
    ]:
        os.environ["COMFYUI_API_TOOLS_ADMIN_TOKEN"] = token
        res = await route.handler(make_mocked_request("GET", path, headers=headers))
        assert res.status == code
        if code == 200:
            assert "checkpoints" in json.loads(res.body)["result"]["folders"]
        checks.append(code)
    report["models_endpoint"] = checks
    del os.environ["COMFYUI_API_TOOLS_ADMIN_TOKEN"]

    # Execute prompts with the production prompt validator/executor. Sink nodes retain
    # all output slots for inspection, without saving files or starting a web server.
    class TinyVAE:
        def encode(self, x):
            # 4:1 temporal stride and 8:1 spatial stride with 16 output channels.
            z = x[::4, ::8, ::8, :3].permute(3, 0, 1, 2)
            return z.repeat(6, 1, 1, 1)[:16].unsqueeze(0)

    fixture = (
        [[torch.zeros((1, 2, 3)), {}]],
        [[torch.ones((1, 2, 3)), {}]],
        TinyVAE(),
        torch.linspace(0, 1, 64 * 96 * 3).reshape(1, 64, 96, 3),
        832,
        480,
        81,
    )

    class Source:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "VAE", "IMAGE", "INT", "INT", "INT")
        FUNCTION = "get"

        def get(self):
            return fixture

    nodes.NODE_CLASS_MAPPINGS["LegacySource"] = Source

    async def graph(node_id, kind, inputs, outtypes, with_source=False):
        results = []

        class Sink:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {f"slot{i}": (t,) for i, t in enumerate(outtypes)}}

            RETURN_TYPES = ()
            FUNCTION = "collect"
            OUTPUT_NODE = True

            def collect(self, **slots):
                results.append(tuple(slots[f"slot{i}"] for i in range(len(outtypes))))
                return ()

        nodes.NODE_CLASS_MAPPINGS["LegacySink"] = Sink
        prompt = {
            node_id: {"class_type": kind, "inputs": inputs},
            "900": {
                "class_type": "LegacySink",
                "inputs": {f"slot{i}": [node_id, i] for i in range(len(outtypes))},
            },
        }
        if with_source:
            prompt["999"] = {"class_type": "LegacySource", "inputs": {}}
        prompt = json.loads(json.dumps(prompt))
        valid = await execution.validate_prompt("legacy-test", prompt, None)
        assert valid[0], valid[1:]
        executor = execution.PromptExecutor(srv, cache_args={"ram": 0, "ram_inactive": 0})
        await executor.execute_async(prompt, "legacy-test", execute_outputs=valid[2])
        assert executor.success and len(results) == 1, executor.status_messages[-1][0]
        return results[0]

    for wf in ["workflows.json", "对比测试工作流2025-11-9.json"]:
        obj = json.loads(readzip("painteri2v", wf))
        node = next(n for n in obj["nodes"] if n["type"] == PAINTER)
        assert node["id"] == 183
        canonical = signature("painteri2v", PAINTER)
        assert [p["type"] for p in node["outputs"]] == canonical["output"]
        params = dict(
            zip(
                ["width", "height", "length", "batch_size", "motion_amplitude"],
                node["widgets_values"],
                strict=True,
            )
        )
        kwargs = dict(params)
        labels = ["positive", "negative", "vae", "start_image", "width", "height", "length"]
        for port in node["inputs"]:
            if port["link"] is None:
                continue
            name = port["name"]
            i = labels.index(name)
            assert Source.RETURN_TYPES[i] == port["type"]
            if name in params:
                link = next(edge for edge in obj["links"] if edge[0] == port["link"])
                val = next(n for n in obj["nodes"] if n["id"] == link[1])["widgets_values"][0]
                assert val == fixture[i] == params[name]
            params[name] = ["999", i]
            kwargs[name] = fixture[i]
        for i, output in enumerate(node["outputs"]):
            for link_id in output["links"]:
                link = next(edge for edge in obj["links"] if edge[0] == link_id)
                assert link[1:3] == [node["id"], i] and link[5] == canonical["output"][i]
                dest = next(n for n in obj["nodes"] if n["id"] == link[3])
                assert dest["inputs"][link[4]]["type"] == link[5]
        with torch.inference_mode():
            old = old_p.execute(**kwargs).result
            cur = await graph(str(node["id"]), node["type"], params, canonical["output"], True)
            torch.testing.assert_close(cur, old, rtol=0, atol=0)
            assert list(cur[2]["samples"].shape) == [1, 16, 21, 60, 104]
            assert cur[0][0][1]["concat_mask"][0, 0, 0].sum().item() == 0
            assert cur[0][0][1]["concat_mask"][0, 0, 1:].min().item() == 1
            report["workflows"].append(
                {
                    "source": wf,
                    "id": node["id"],
                    "type": node["type"],
                    "widgets": node["widgets_values"],
                    "linked_inputs": sum(type(i) == list for i in params.values()),
                    "outputs_exact": 3,
                    "output_links": sum(len(o["links"]) for o in node["outputs"]),
                }
            )
        del old, cur
    with torch.inference_mode():
        for amp in [1.0, 1.8]:
            inputs = {
                "positive": fixture[0],
                "negative": fixture[1],
                "vae": fixture[2],
                "batch_size": 2,
                "width": 96,
                "height": 64,
                "length": 5,
                "clip_vision_output": torch.ones((1, 2, 3)),
                "motion_amplitude": amp,
                "start_image": fixture[3] if amp == 1 else None,
            }
            torch.testing.assert_close(
                old_p.execute(**inputs).result, painter.execute(**inputs).result, rtol=0, atol=0
            )
    report["painter_optional_paths"] = 2
    if args.wan_vae:
        import comfy.sd
        import comfy.utils

        assert args.wan_vae.suffix == ".safetensors"
        with torch.inference_mode():
            real_vae = comfy.sd.VAE(
                sd=comfy.utils.load_torch_file(str(args.wan_vae), safe_load=True),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            fixture = (*fixture[:2], real_vae, fixture[3], 96, 64, 5)
            params = {
                "positive": ["999", 0],
                "negative": ["999", 1],
                "vae": ["999", 2],
                "start_image": ["999", 3],
                "width": ["999", 4],
                "height": ["999", 5],
                "length": ["999", 6],
                "batch_size": 1,
                "motion_amplitude": 1.15,
            }
            values = {
                name: (fixture[v[1]] if isinstance(v, list) else v) for name, v in params.items()
            }
            old = old_p.execute(**values).result
            cur = await graph("183", PAINTER, params, canonical["output"], True)
            torch.testing.assert_close(cur, old, rtol=0, atol=0)
            assert list(cur[0][0][1]["concat_latent_image"].shape) == [1, 16, 2, 8, 12]
            assert torch.isfinite(cur[0][0][1]["concat_latent_image"]).all()
            report["real_vae"] = {
                "profile": "Wan VAE",
                "dimensions": [96, 64, 5],
                "outputs_exact": 3,
            }
    assert (
        picker.INPUT_TYPES() == old_api.INPUT_TYPES()
        and picker.RETURN_NAMES == old_api.RETURN_NAMES
        and picker.RETURN_TYPES == old_api.RETURN_TYPES
    )
    p = {
        "model": "z.safetensors",
        "prompt": "a cedar tree",
        "negative_prompt": "blur",
        "width": 832,
        "height": 480,
        "seed": 41,
        "steps": 20,
        "cfg": 7.5,
        "sampler_name": "euler",
        "scheduler": "normal",
        "denoise": 0.75,
        "img2img_base64": "",
    }
    assert list(p) == list(signature("api-tools", INTERFACE)["input"]["required"])
    try:
        old_api().execute(**p)
    except TypeError as e:
        assert "extract_image" in str(e)
        report["legacy_api_tools_execution_bug"] = str(e)
    else:
        report["legacy_api_tools_execution_bug"] = False
    for label, mode, color, model in [
        ("empty", None, None, "none"),
        ("rgb", "RGB", (12, 95, 240), "z.safetensors"),
        ("rgba", "RGBA", (53, 20, 205, 50), "a.safetensors"),
    ]:
        d = dict(p, model=model)
        if mode:
            buf = io.BytesIO()
            Image.new(mode, (80, 48), color).save(buf, format="PNG")
            d["img2img_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        values = await graph("22", INTERFACE, d, old_api.RETURN_TYPES)
        assert values[:11] == (
            ("a.safetensors" if model == "none" else model),
            *list(d.values())[1:11],
        )
        img, mask = values[11:]
        assert tuple(img.shape) == ((1, 48, 80, 3) if mode else (1, 64, 64, 3))
        assert tuple(mask.shape) == ((1, 48, 80) if mode == "RGBA" else (1, 64, 64))
        expected = torch.tensor(color[:3] if mode else [255, 255, 255]) / 255.0
        torch.testing.assert_close(img, expected.expand_as(img), rtol=0, atol=0)
        torch.testing.assert_close(
            mask, torch.full_like(mask, (1 - 50 / 255) if mode == "RGBA" else 0)
        )
        report["interface"].append(
            {"mode": label, "model": values[0], "checked_slots": len(values)}
        )
    for label, changes, exc, msg in [
        ("missing model", {"model": "missing.safetensors"}, FileNotFoundError, "checkpoints"),
        ("non-base64", {"img2img_base64": "!!!"}, ValueError, "img2img_base64"),
        ("non-image", {"img2img_base64": "YWJj"}, ValueError, "img2img_base64"),
        ("oversize", {"img2img_base64": "A" * (16 * 1024 * 1024 + 1)}, ValueError, "16 MiB"),
    ]:
        try:
            picker().execute(**(p | changes))
        except exc as error:
            assert msg in str(error)
        else:
            raise AssertionError(label)
        report["negative_cases"].append(label)
    for f in checkpoint.glob("*.safetensors"):
        f.rename(f.with_suffix(".test"))
    try:
        picker().execute(**(p | {"model": "none"}))
    except FileNotFoundError as e:
        assert "checkpoints" in str(e)
    else:
        raise AssertionError("empty folder")
    report["negative_cases"].append("empty checkpoint directory")
    for f in checkpoint.glob("*.test"):
        f.rename(f.with_suffix(".safetensors"))
    assert (await graph("22", INTERFACE, p, old_api.RETURN_TYPES))[0] == "z.safetensors"
    report["recovery"] = True


if __name__ == "__main__":
    args = options()
    verify_pins(args.archives)
    report.update(
        api_first=args.api_first,
        workflows=[],
        interface=[],
        negative_cases=[],
        fixtures=[
            "Original-size fragments with synthetic VAE and conditioning, no sampling",
            "Temporary checkpoint filenames, no checkpoint loading",
            "Synthetic prompts from the legacy API schema",
            "In-process aiohttp handlers and test requests",
        ],
    )
    check_archives()
    with tempfile.TemporaryDirectory(prefix="legacy-reg-") as temp:
        asyncio.run(main(Path(temp), args))
    report["passed"] = True
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
