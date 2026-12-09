#!/usr/bin/env python
"""为 20 个 PLY 资产生成预览图与总览联系表。

* 物体：使用每个 splatset 物体自带的官方缩略图（studio 光下的真实渲染）。
* 场景：用正交俯视 z 缓冲渲染 4 个旋转视角再拼成一张图。InteriorGS 的点云较稀疏，
  这个渲染只用于肉眼确认资产完整、布局合理，不是正式外观渲染。

用法::

    python scripts/render_asset_previews.py --root data/assets/ply --out data/assets/previews

预览图不入库，``data/`` 在 .gitignore 中忽略。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SH_C0 = 0.28209479177387814
THUMB_BASE = "https://raw.githubusercontent.com/marcelpadilla/splats/main/data"
TILE = 384
ORDER = [
    "01_typewriter", "02_folding_camera", "03_gramophone", "04_vintage_motorcycle",
    "05_brass_microscope", "06_cavalry_helmet", "07_windsor_chair", "08_tractor",
    "09_toy_accordion", "10_strongbox",
    "11_interiorgs_0001_839920", "12_interiorgs_0002_839955", "13_interiorgs_0334_840467",
    "14_interiorgs_0377_840223", "15_interiorgs_0249_840835", "16_interiorgs_0157_840072",
    "17_interiorgs_0041_839887", "18_interiorgs_0522_840461", "19_interiorgs_0091_839959",
    "20_interiorgs_0074_839938",
]

FIELDS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2"]
FIELDS += [f"rot_{i}" for i in range(4)]


def load(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        while True:
            line = f.readline()
            if line.startswith(b"end_header"):
                break
        rows = np.fromfile(f, dtype=[(k, "<f4") for k in FIELDS])
    return {k: rows[k] for k in FIELDS}


def render_scene(g: dict[str, np.ndarray], views: int = 4) -> Image.Image:
    xyz = np.stack([g["x"], g["y"], g["z"]], 1).astype(np.float64)
    rgb = np.clip(np.stack([g[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float64) * SH_C0 + 0.5, 0, 1)
    ok = np.isfinite(xyz).all(1)
    xyz, rgb = xyz[ok], rgb[ok]

    # 主体取景：0.5 m 体素里点数最多的前 90%
    vox = np.floor(xyz / 0.5).astype(np.int64)
    _, inv, cnt = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
    keep_vox = np.argsort(-cnt)
    keep_vox = keep_vox[np.cumsum(cnt[np.argsort(-cnt)]) <= 0.9 * cnt.sum()]
    keep = np.isin(inv, keep_vox)
    if keep.sum() > 1000:
        xyz, rgb = xyz[keep], rgb[keep]

    center = np.median(xyz, 0)
    xyz = xyz - center
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    lo, hi = np.percentile(xyz[:, 2], [1, 99])
    span = float(np.max(np.ptp(xyz[:, :2], 0))) + 1e-6
    tiles = []
    for k in range(views):
        yaw = 2 * np.pi * k / views + np.pi / 4
        c, s = np.cos(yaw), np.sin(yaw)
        u = ((c * xyz[:, 0] - s * xyz[:, 1]) / span * 0.96 + 0.5) * TILE
        v = (0.5 - (s * xyz[:, 0] + c * xyz[:, 1]) / span * 0.96) * TILE
        ui, vi = u.astype(np.int32), v.astype(np.int32)
        inside = (ui >= 0) & (ui < TILE) & (vi >= 0) & (vi < TILE)
        ztop = np.full((TILE, TILE), np.nan)
        ltop = np.full((TILE, TILE), np.nan)
        ztop[vi[inside], ui[inside]] = xyz[inside, 2]
        ltop[vi[inside], ui[inside]] = lum[inside]
        shade = np.clip((ztop - lo) / max(hi - lo, 1e-6), 0, 1)
        gray = np.nan_to_num(ltop, nan=1.0) * (0.45 + 0.55 * np.nan_to_num(shade, nan=0.0))
        img = np.where(np.isnan(ztop), 0.94, gray)
        tiles.append((np.clip(np.repeat(img[..., None], 3, 2), 0, 1) * 255).astype(np.uint8))
    canvas = Image.new("RGB", (TILE, TILE))
    half = TILE // 2
    for i, t in enumerate(tiles):
        canvas.paste(Image.fromarray(t).resize((half, half), Image.LANCZOS), ((i % 2) * half, (i // 2) * half))
    return canvas


def find_ply(root: Path, asset_id: str) -> Path | None:
    cands = [p for p in root.rglob(f"{asset_id}/**/*.ply") if "_compressed" not in p.name]
    return cands[0] if cands else None


def tile(asset_id: str, root: Path) -> Image.Image:
    ply = find_ply(root, asset_id)
    if ply is None:
        img = Image.new("RGB", (TILE, TILE), (220, 220, 220))
        ImageDraw.Draw(img).text((12, 12), "missing", fill=(140, 0, 0))
        return img
    meta = next(iter(ply.parent.glob("*.meta.json")), None)
    if meta is not None:
        thumb = json.loads(meta.read_text("utf-8")).get("thumbnail")
        try:
            with urllib.request.urlopen(f"{THUMB_BASE}/{thumb}", timeout=60) as r:  # noqa: S310
                return Image.open(io.BytesIO(r.read())).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
        except Exception as err:  # noqa: BLE001
            print(f"[warn] {asset_id} 缩略图失败 {type(err).__name__}")
    return render_scene(load(ply))


def contact_sheet(items: list[tuple[str, Image.Image]], out: Path, cols: int = 4) -> None:
    pad, label = 8, 26
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TILE + pad * (cols + 1), rows * (TILE + label) + pad * (rows + 1)), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i, (name, img) in enumerate(items):
        x = pad + (i % cols) * (TILE + pad)
        y = pad + (i // cols) * (TILE + label + pad)
        sheet.paste(img, (x, y))
        d.text((x + 4, y + TILE + 5), name, fill=(20, 20, 20), font=font)
    sheet.save(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def work(aid: str) -> tuple[str, Image.Image]:
        img = tile(aid, args.root)
        img.save(args.out / f"{aid}.png")
        return aid, img

    with ThreadPoolExecutor(args.workers) as ex:
        items = list(ex.map(work, ORDER))
    contact_sheet(items, args.out / "contact_sheet.png")
    print(f"{len(items)} tiles -> {args.out}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HTTPS_PROXY", os.environ.get("HTTPS_PROXY", ""))
    raise SystemExit(main())
