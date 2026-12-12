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


def variations(index, rounds, seed):
    for turn in range(rounds):
        for ref in ("149", "164", "101", "171", "175", "005"):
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
            yield turn + 1, case, graph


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
        case["expect"]["count"] = a["batch_size"]
    return case, graph


def vae_cases(root, info, rounds, seed):
    graph = check.json_file(root/"examples"/"vae-roundtrip.json")
    name = graph["3"]["inputs"]["vae_name"]
    if name not in info.get("VAELoader", {}).get("input", {}).get("required", {}).get("vae_name", [[]])[0]:
        raise RuntimeError("missing_vae")
    if info.get("Apply CLAHE", {}).get("python_module") != "custom_nodes.comfyui-off-suite-offline":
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

    def ready(self):
        if self.stop.is_set() or not self.samples or time.monotonic()-self.start-self.samples[-1]["sec"] > 10:
            raise RuntimeError("sampler_unavailable")
        m = self.samples[-1]
        if m["gpu_free"] < 8 * 2**30 or m["ram_free"] < 3 * 2**30:
            raise RuntimeError("insufficient_headroom")
        if self.local:
            first = self.samples[0]
            if m["current"] > m["limit"] * .75 or m["limit"]-m["current"] < 4 * 2**30:
                raise RuntimeError("cgroup_pressure")
            if m["pid1_start"] != first["pid1_start"] or any(m["events"][k] != first["events"][k] for k in ("oom", "oom_kill", "max", "high")):
                raise RuntimeError("memory_event_or_restart")
        if self.api.pending():
            raise RuntimeError("busy")


def execute(api, info, case, graph, expected=None):
    cls = check.validate_graph(case, graph) if expected is None else graph[case["target"]]["class_type"]
    if cls not in info:
        return "missing", ""
    if info[cls].get("python_module") != "custom_nodes." + case["package"]:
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
    deadline = time.monotonic()+75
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
                            cues="invalid_request|json|cues", crop="invalid crop dimensions")
            if re.search(r"out of memory|outofmemory|RAMPressureInterrupt",kind+" "+msg,re.I):
                return "memory_error",kind
            node = str(data.get("node_id"))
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8188")
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--mode", choices=["smoke","negative","soak","vae"], required=True)
    p.add_argument("--rounds", type=int, default=6, choices=range(1,101), metavar="1..100")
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
    def run(group, name, c, graph, expected=None, turn=0):
        monitor.ready()
        start = time.monotonic()
        result, note = execute(api,info,c,graph,expected)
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
        monitor.sample()
        monitor.ready()
        watch.start()
        info = api.call("/object_info")
        if opts.mode == "vae":
            for turn, name, case, graph in vae_cases(root, info, opts.rounds, seed):
                if run("vae", name, case, graph, turn=turn) != "pass":
                    raise RuntimeError("vae_case_failed")
                time.sleep(.45)
        if opts.mode=="smoke":
            for num, (case,graph) in index.items():
                run("smoke",num,case,graph)
        if opts.mode=="negative":
            for j,(name,c,g,expected) in enumerate(scenarios(index)):
                run("negative", name,c,g,expected)
                recover, graph = recovery(index, c["file"][:3], seed+j)
                if run("recovery",name+"_recovery",recover,graph)!="pass":
                    raise RuntimeError("recovery_failed")
        if opts.mode=="soak":
            for turn,c,g in variations(index,opts.rounds,seed):
                if run("soak",str(turn)+"-"+c["file"][:3],c,g,turn=turn)!="pass":
                    raise RuntimeError("soak_case_failed")
                time.sleep(.35)
            time.sleep(8)
        monitor.sample()
        monitor.ready()
    except Exception as exc:
        stop = str(exc) if type(exc) is RuntimeError else type(exc).__name__
    finally:
        monitor.stop.set()
        if watch.is_alive():
            watch.join(22)
        results=dict(mode=opts.mode,seed=seed,records=records,samples=monitor.samples,stop=stop)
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
