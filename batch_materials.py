"""Queue a list of materials through the Flux texture -> PBR workflow.

Pure standard library; talks to a running ComfyUI over its HTTP API, so it can
run from a farm job, a Houdini shelf tool, or a terminal.

Material list (text file, one per line, '#' comments):
    name | material description | seed (optional) | size (optional) | PBR overrides (optional)
    brick_wall    | weathered red brick wall with grey mortar | 1234 | | height_invert=true
    forest_floor  | forest floor with moss, pine needles and small stones
    rusted_metal  | rusted painted steel plate with flaking blue paint | 7 | 1024 | roughness_base=0.7

PBR overrides are space-separated key=value pairs for any input of the
"PBR Maps From Texture" node (true/false, numbers, OpenGL/DirectX).

usage:
    python batch_materials.py materials.txt [--server 127.0.0.1:8188]
           [--workflow workflows/flux_texture_to_pbr_api.json]
"""
import argparse
import json
import os
import time
import urllib.request
import uuid
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))


def post(server, path, payload):
    req = urllib.request.Request(f"http://{server}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def get(server, path):
    with urllib.request.urlopen(f"http://{server}{path}", timeout=60) as r:
        return json.loads(r.read())


def parse(path):
    jobs = []
    for line in open(path, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        name, desc = parts[0], parts[1]
        seed = int(parts[2]) if len(parts) > 2 and parts[2] else zlib.crc32(name.encode()) % 2 ** 31   # stable across runs
        size = int(parts[3]) if len(parts) > 3 and parts[3] else None
        over = {}
        for kv in (parts[4].split() if len(parts) > 4 else []):
            k, v = kv.split("=", 1)
            over[k] = {"true": True, "false": False}.get(v.lower(), v)
            if isinstance(over[k], str):
                try:
                    over[k] = float(v)
                except ValueError:
                    pass
        jobs.append((name, desc, seed, size, over))
    return jobs


def build(template, name, desc, seed, size, over):
    w = json.loads(json.dumps(template))
    w["4"]["inputs"]["material"] = desc
    w["11"]["inputs"]["noise_seed"] = seed
    w["34"]["inputs"]["name"] = name
    if size:
        for k in ("9", "12"):
            w[k]["inputs"]["width"] = size
            w[k]["inputs"]["height"] = size
    for k, v in over.items():
        if k not in w["32"]["inputs"]:
            raise SystemExit(f"{name}: unknown PBR setting '{k}'")
        w["32"]["inputs"][k] = v
    for k, node in w.items():
        if node["class_type"] == "SaveImage":
            node["inputs"]["filename_prefix"] = node["inputs"]["filename_prefix"].replace("brick", name)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("materials")
    ap.add_argument("--server", default="127.0.0.1:8188")
    ap.add_argument("--workflow", default=os.path.join(HERE, "workflows", "flux_texture_to_pbr_api.json"))
    a = ap.parse_args()
    template = json.load(open(a.workflow))
    client = uuid.uuid4().hex
    queued = []
    for name, desc, seed, size, over in parse(a.materials):
        r = post(a.server, "/prompt", {"prompt": build(template, name, desc, seed, size, over),
                                       "client_id": client})
        queued.append((name, r["prompt_id"], time.time()))
        print(f"queued {name:20s} seed {seed}  {r['prompt_id']}")
    t0 = time.time()
    for name, pid, _ in queued:
        while True:
            h = get(a.server, f"/history/{pid}")
            if pid in h:
                st = h[pid]["status"]
                msg = "ok" if st.get("completed") else "FAILED " + str(st.get("messages", ""))[-300:]
                print(f"{name:20s} {msg}  ({time.time() - t0:.0f}s since start)")
                break
            time.sleep(2)
    print(f"done: {len(queued)} materials in {time.time() - t0:.0f}s -> ComfyUI output/textures/<name>/")


if __name__ == "__main__":
    main()
