#!/usr/bin/env python
"""构建 GSBlender 固定 20 个 PLY 测试资产。

数据来源
--------
* objects (10) : Gaussian Splat Objects Dataset（``splatset`` 包，免审批）。
                 原始文件是 32 字节/splat 的 ``.splat``，下载后转成标准 3DGS PLY。
* scenes (10)  : spatialverse/InteriorGS（gated 仓库），压缩 PLY 解压成标准 3DGS PLY，
                 同时保留 labels / structure / occupancy 标注。

并发是三层的：资产级（``--workers``）、单文件分块（``hf_xet`` 的多 range 拉取），
``splatset`` 走公开 CDN 不需要 token。

用法::

    set HF_TOKEN=hf_xxx        # 只有 InteriorGS 需要
    python scripts/download_ply_assets.py --root data/assets/ply

资产与预览图都不入库，``data/`` 已在 .gitignore 中忽略。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OBJECTS = [
    ("01_typewriter", "typewriter_generated"),
    ("02_folding_camera", "folding_camera_generated"),
    ("03_gramophone", "gramophone_generated"),
    ("04_vintage_motorcycle", "vintage_motorcycle_generated"),
    ("05_brass_microscope", "brass_microscope_generated"),
    ("06_cavalry_helmet", "cavalry_helmet_generated"),
    ("07_windsor_chair", "windsor_chair_generated"),
    ("08_tractor", "tractor_generated"),
    ("09_toy_accordion", "toy_accordion_generated"),
    ("10_strongbox", "strongbox_generated"),
]
SCENES = [
    ("11_interiorgs_0001_839920", "0001_839920"),
    ("12_interiorgs_0002_839955", "0002_839955"),
    ("13_interiorgs_0334_840467", "0334_840467"),
    ("14_interiorgs_0377_840223", "0377_840223"),
    ("15_interiorgs_0249_840835", "0249_840835"),
    ("16_interiorgs_0157_840072", "0157_840072"),
    ("17_interiorgs_0041_839887", "0041_839887"),
    ("18_interiorgs_0522_840461", "0522_840461"),
    ("19_interiorgs_0091_839959", "0091_839959"),
    ("20_interiorgs_0074_839938", "0074_839938"),
]
REPO = "spatialverse/InteriorGS"
SH_C0 = 0.28209479177387814
DT = {"float": "<f4", "float32": "<f4", "uchar": "u1", "uint8": "u1", "uint": "<u4", "uint32": "<u4"}
LOCK = threading.Lock()
OUT_FIELDS = (
    ["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
    + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
)


def log(m):
    with LOCK:
        print(m, flush=True)


# --- .splat -> PLY ---------------------------------------------------------
SPLAT_DT = np.dtype([("p", "<f4", (3,)), ("s", "<f4", (3,)), ("c", "u1", (4,)), ("r", "u1", (4,))])


def splat_to_ply(src: Path, dst: Path) -> int:
    raw = np.fromfile(src, dtype=SPLAT_DT)
    xyz = raw["p"].astype(np.float32)
    scl = np.log(np.maximum(raw["s"].astype(np.float32), 1e-30)).astype(np.float32)
    rgb = raw["c"][:, :3].astype(np.float32) / 255.0
    a = np.clip(raw["c"][:, 3].astype(np.float32) / 255.0, 1e-6, 1 - 1e-6)
    op = np.log(a / (1 - a)).astype(np.float32)
    rot = (raw["r"].astype(np.float32) - 128.0) / 128.0
    n = np.linalg.norm(rot, axis=1, keepdims=True)
    rot = np.divide(rot, n, out=rot, where=n > 1e-6).astype(np.float32)
    out = np.empty(raw.size, dtype=[(k, "<f4") for k in OUT_FIELDS])
    out["x"], out["y"], out["z"] = xyz.T
    for i in range(3):
        out[f"f_dc_{i}"] = (rgb[:, i] - 0.5) / SH_C0
    out["opacity"] = op
    out["scale_0"], out["scale_1"], out["scale_2"] = scl.T
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = rot.T
    dst.parent.mkdir(parents=True, exist_ok=True)
    hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {raw.size}"]
    hdr += [f"property float {k}" for k in OUT_FIELDS] + ["end_header"]
    with dst.open("wb") as f:
        f.write(("\n".join(hdr) + "\n").encode("ascii"))
        f.write(out.tobytes())
    return int(raw.size)


# --- splatset --------------------------------------------------------------
def fetch_object(asset_id: str, obj_id: str, root: Path) -> str:
    import splatset

    dest = root / "splatset-objects" / asset_id
    dest.mkdir(parents=True, exist_ok=True)
    lod = "100k" if splatset.lods_of(obj_id) else None
    src = Path(splatset.path(obj_id, lod=lod, verify=True))
    (dest / "src").mkdir(exist_ok=True)
    copy = dest / "src" / f"{obj_id}.splat"
    copy.write_bytes(src.read_bytes())
    rec = splatset.find(ids=[obj_id])
    if rec:
        (dest / f"{obj_id}.meta.json").write_text(json.dumps(rec[0], ensure_ascii=False, indent=2), "utf-8")
    n = splat_to_ply(copy, dest / f"{obj_id}.ply")
    return f"{asset_id}: {n} splats"


# --- InteriorGS ------------------------------------------------------------
def read_header(f):
    assert f.readline().strip() == b"ply"
    assert f.readline().strip() == b"format binary_little_endian 1.0"
    els, cur = {}, None
    while True:
        line = f.readline()
        parts = line.split()
        if not parts or parts[0] == b"comment":
            continue
        if parts[0] == b"element":
            cur = parts[1].decode().strip()
            els[cur] = (int(parts[2]), [])
        elif parts[0] == b"property":
            els[cur][1].append((parts[2].decode().strip(), parts[1].decode().strip()))
        elif parts[0] == b"end_header":
            return els
        else:
            raise ValueError(f"未知头部指令 {line!r}")


def read_el(f, props, n):
    dt = np.dtype([(k, DT[t]) for k, t in props])
    return np.frombuffer(f.read(dt.itemsize * n), dt, n)


def unorm(u, shift, bits):
    return ((u >> shift) & ((1 << bits) - 1)).astype(np.float32) / np.float32((1 << bits) - 1)


def lerp(a, b, t):
    return a * (1 - t) + b * t


def decompress(src: Path, dst: Path) -> int:
    with src.open("rb") as f:
        els = read_header(f)
        nc, cp = els["chunk"]
        nv, vp = els["vertex"]
        chunk = read_el(f, cp, nc)
        v = read_el(f, vp, nv)
        sh, shn = None, []
        if "sh" in els:
            ns, sp = els["sh"]
            sh, shn = read_el(f, sp, ns), [k for k, _ in sp]
    ci = np.repeat(np.arange(nc), 256)[:nv]
    ch = {k: chunk[k][ci] for k, _ in cp}
    xyz = np.empty((nv, 3), np.float32)
    scl = np.empty((nv, 3), np.float32)
    for ax, nm in enumerate("xyz"):
        bits = 11 - ax % 2
        xyz[:, ax] = lerp(ch[f"min_{nm}"], ch[f"max_{nm}"], unorm(v["packed_position"], 21 - 10 * ax, bits))
        scl[:, ax] = lerp(
            ch[f"min_scale_{nm}"], ch[f"max_scale_{nm}"], unorm(v["packed_scale"], 21 - 10 * ax, bits)
        )
    pc = v["packed_color"]
    r, g, b, alpha = (unorm(pc, 24 - 8 * i, 8) for i in range(4))
    if "min_r" in ch:
        r, g, b = lerp(ch["min_r"], ch["max_r"], r), lerp(ch["min_g"], ch["max_g"], g), lerp(ch["min_b"], ch["max_b"], b)
    with np.errstate(divide="ignore"):
        op = -np.log(1.0 / np.maximum(alpha, 1e-7) - 1.0)
    pr = v["packed_rotation"]
    a_ = (unorm(pr, 20, 10) - 0.5) * np.float32(1.0 / (np.sqrt(2) * 0.5))
    b_ = (unorm(pr, 10, 10) - 0.5) * np.float32(1.0 / (np.sqrt(2) * 0.5))
    c_ = (unorm(pr, 0, 10) - 0.5) * np.float32(1.0 / (np.sqrt(2) * 0.5))
    m = np.sqrt(np.maximum(0.0, 1.0 - (a_ * a_ + b_ * b_ + c_ * c_)))
    rot = np.empty((nv, 4), np.float32)
    rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3] = a_, -c_, m, b_
    rest = np.zeros((nv, 45), np.float32)
    if sh is not None:
        raw = np.stack([sh[k] for k in shn], 1).astype(np.float32)
        t = (raw + 0.5) / 256.0
        t[raw == 0] = 0.0
        t[raw == 255] = 1.0
        rest[:, : raw.shape[1]] = (t - 0.5) * 8.0
    out = np.empty(nv, dtype=[(k, "<f4") for k in OUT_FIELDS])
    out["x"], out["y"], out["z"] = xyz.T
    out["f_dc_0"], out["f_dc_1"], out["f_dc_2"] = (r - 0.5) / SH_C0, (g - 0.5) / SH_C0, (b - 0.5) / SH_C0
    for i in range(45):
        out[f"f_rest_{i}"] = rest[:, i]
    out["opacity"] = op
    out["scale_0"], out["scale_1"], out["scale_2"] = scl.T
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = rot.T
    hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {nv}"]
    hdr += [f"property float {k}" for k in OUT_FIELDS] + ["end_header"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        f.write(("\n".join(hdr) + "\n").encode("ascii"))
        f.write(out.tobytes())
    return int(nv)


def fetch_scene(asset_id: str, scene: str, root: Path, token: str) -> str:
    from huggingface_hub import hf_hub_download

    dest = root / "interiorgs-scenes" / asset_id
    files = [f"{scene}/3dgs_compressed.ply", f"{scene}/labels.json", f"{scene}/structure.json", f"{scene}/occupancy.json"]
    for rel in files:
        hf_hub_download(REPO, rel, repo_type="dataset", local_dir=str(dest), token=token, cache_dir=str(dest / ".hf"))
    comp = dest / scene / "3dgs_compressed.ply"
    n = decompress(comp, dest / scene / "3dgs.ply")
    return f"{asset_id}: {n} splats"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("缺少 HF_TOKEN", file=sys.stderr)
        return 2
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "16")
    started = time.time()
    tasks = [(lambda a, o: fetch_object(a, o, args.root),) + (a, o) for a, o in OBJECTS]
    tasks += [(lambda a, s: fetch_scene(a, s, args.root, token),) + (a, s) for a, s in SCENES]

    def run(t):
        fn, a, b = t
        t0 = time.time()
        try:
            r = fn(a, b)
            log(f"[ok  ] {r}  ({time.time() - t0:.1f}s)")
            return True
        except Exception as e:
            log(f"[FAIL] {a}: {type(e).__name__}: {str(e)[:150]}")
            return False

    with ThreadPoolExecutor(args.workers) as ex:
        oks = list(ex.map(run, tasks))
    log(f"\n{sum(oks)}/{len(tasks)} ok, {time.time() - started:.0f}s")
    return 0 if all(oks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
