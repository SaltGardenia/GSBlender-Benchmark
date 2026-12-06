"""生成生产 Benchmark 的合成资产（P01–P16 主资产 + 隐藏故障变体 + P15 参考图）。

所有资产都是「已知退化/已知结构」的合成数据，因此 GT 是精确的：
组件标签、层级/连接图、Pivot、材料区域、PBR 参数、扫描伪影与可见性。

用法::

    python scripts/generate_production_data.py                  # 主资产 + 全部变体 + 参考图
    python scripts/generate_production_data.py --no-variants    # 只生成主资产
    python scripts/generate_production_data.py --scan           # 同时更新 asset_library.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.core.gaussian import save_asset_npz  # noqa: E402
from gsblender_benchmark.core.production_assets import (  # noqa: E402
    ASSET_SPECS,
    build_asset,
    build_variant,
)
from gsblender_benchmark.core.reference import make_reference_image, save_reference_image  # noqa: E402
from gsblender_benchmark.utils import write_json_atomic  # noqa: E402

#: 只有「扫描类」资产才注入 noisy / incomplete / adversarial 退化。
VARIANT_MATRIX = {
    "prod_drill": ("noisy", "ambiguous", "corrupted", "adversarial"),
    "prod_chair": ("corrupted",),
    "prod_pump": ("corrupted",),
    "prod_lamp_scan": ("noisy", "incomplete", "adversarial"),
    "prod_kettle": ("noisy", "corrupted"),
    "prod_headphones": ("ambiguous",),
    "prod_coffee": ("ambiguous", "corrupted"),
}

REFERENCE_MATERIALS = {
    "prod_headphones_ref": {
        "shell_l": "chrome",
        "shell_r": "chrome",
        "headband": "shell_white",
        "pad_l": "leather",
        "pad_r": "leather",
    }
}


def _dataset_dir(root: Path, asset_id: str) -> Path:
    return root / "benchmark/datasets/synthetic/3dgs" / asset_id


def _write(asset, root: Path, asset_id: str) -> Path:
    path = _dataset_dir(root, asset_id) / "asset.npz"
    save_asset_npz(asset, path)
    write_json_atomic(
        path.with_suffix(".meta.json"),
        {**{k: v for k, v in asset.metadata.to_dict().items() if k in ("asset_id", "representation", "renderer", "tags")}, "num_gaussians": int(asset.count)},
    )
    return path


def generate(root: Path, *, variants: bool = True) -> list[Path]:
    written: list[Path] = []
    for asset_id, spec in ASSET_SPECS.items():
        asset = build_asset(asset_id)
        written.append(_write(asset, root, asset_id))
        print(f"wrote {asset_id:22s} spec={spec.spec_id} n={asset.count}")
        if variants:
            for variant in VARIANT_MATRIX.get(asset_id, ()):
                variant_id, variant_asset = build_variant(asset_id, variant)
                written.append(_write(variant_asset, root, variant_id))
                print(f"  variant {variant:12s} {variant_id:28s} n={variant_asset.count}")
    for asset_id, overrides in REFERENCE_MATERIALS.items():
        asset = build_asset(asset_id)
        image = make_reference_image(asset, material_overrides=overrides)
        path = save_reference_image(image, _dataset_dir(root, asset_id) / "reference.npz")
        written.append(path)
        print(f"wrote {path.relative_to(root)}")
    return written


def scan(root: Path) -> dict:
    """把生成的资产登记进 asset_library.json（幂等）。"""
    library_path = root / "benchmark/datasets/asset_library.json"
    data = json.loads(library_path.read_text(encoding="utf-8"))
    entries = {entry["asset_id"]: entry for entry in data["assets"]}
    spec_of = {asset_id: spec.spec_id for asset_id, spec in ASSET_SPECS.items()}
    for npz in sorted((root / "benchmark/datasets/synthetic/3dgs").glob("*/asset.npz")):
        asset_id = npz.parent.name
        base, _, variant = asset_id.partition("__")
        if base not in spec_of:
            continue
        entry = entries.get(asset_id, {})
        entry.update(
            {
                "asset_id": asset_id,
                "representation": "3DGS",
                "kind": "synthetic",
                "path": npz.relative_to(root).as_posix(),
                "renderer": "numpy",
                "spec_id": spec_of[base],
                "variant": variant or "clean",
                "tags": sorted({*(entry.get("tags") or []), "production", spec_of[base].lower(), variant or "clean"}),
                "license": "CC BY 4.0 (synthetic, generated in-repo)",
                "notes": "由 scripts/generate_production_data.py 生成，可随时重建",
            }
        )
        entries[asset_id] = entry
    # 稳定排序：主资产在前，变体跟随其后
    order = {asset_id: i for i, asset_id in enumerate([*ASSET_SPECS, *spec_of])}
    data["assets"] = sorted(entries.values(), key=lambda e: (order.get(str(e["asset_id"]).partition("__")[0], 10_000), str(e["asset_id"])))
    write_json_atomic(library_path, data)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--no-variants", action="store_true")
    parser.add_argument("--scan", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    generate(root, variants=not args.no_variants)
    if args.scan:
        scan(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
