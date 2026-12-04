"""生成仓库内的 demo 资产（``demo_vase`` / ``demo_table``）到数据集目录。

用途：在没有下载正式数据集的情况下，也能跑通「Runner → Evaluator → Report → Replay」闭环。

用法::

    python scripts/generate_demo_data.py                 # 生成 demo 资产
    python scripts/generate_demo_data.py --scan          # 扫描目录并更新 asset_library.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from gsblender_benchmark.core.demo_assets import make_table_asset, make_vase_asset  # noqa: E402
from gsblender_benchmark.core.gaussian import GaussianAsset, save_asset_npz  # noqa: E402
from gsblender_benchmark.utils import write_json_atomic  # noqa: E402


def generate(root: Path) -> list[Path]:
    written = []
    targets = [
        (make_vase_asset(), root / "benchmark/datasets/synthetic/3dgs/demo_vase/asset.npz"),
        (make_table_asset(), root / "benchmark/datasets/synthetic/2dgs/demo_table/asset.npz"),
    ]
    for asset, path in targets:
        save_asset_npz(asset, path)
        meta = {
            **{k: v for k, v in asset.metadata.to_dict().items() if k not in ("path", "hash")},
            "num_gaussians": int(asset.count),
        }
        write_json_atomic(path.with_suffix(".meta.json"), meta)
        written.append(path)
        print(f"wrote {path.relative_to(root)} ({asset.count} gaussians)")
    return written


def scan(root: Path) -> dict:
    library_path = root / "benchmark/datasets/asset_library.json"
    data = json.loads(library_path.read_text(encoding="utf-8"))
    known = {entry["asset_id"] for entry in data["assets"]}
    data["assets"] = [e for e in data["assets"] if not e["asset_id"].startswith("REPLACE_ME")]
    known = {e["asset_id"] for e in data["assets"]}
    for npz in sorted((root / "benchmark/datasets").rglob("*.npz")):
        asset_id = npz.parent.name
        if asset_id in known:
            continue
        with np.load(npz, allow_pickle=False) as arrays:
            has_normal = "normal" in arrays.files
        rep = "2DGS" if has_normal else "3DGS"
        data["assets"].append(
            {
                "asset_id": asset_id,
                "representation": rep,
                "path": npz.relative_to(root).as_posix(),
                "tags": ["scanned"],
                "license": "TBD",
            }
        )
        known.add(asset_id)
        print(f"registered {asset_id} ({rep})")
    write_json_atomic(library_path, data)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--scan", action="store_true", help="扫描数据集目录并更新 asset_library.json")
    parser.add_argument("--no-generate", action="store_true", help="只扫描，不重新生成 demo 资产")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    if not args.no_generate:
        generate(root)
    if args.scan:
        scan(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def _unused(asset: GaussianAsset) -> np.ndarray:  # pragma: no cover
    return np.zeros(0)
