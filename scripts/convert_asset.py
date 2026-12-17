"""资产格式转换：Benchmark npz ↔ GSBlender npz。

示例::

    python scripts/convert_asset.py --input benchmark/datasets/synthetic/3dgs/prod_lamp_scan/asset.npz \
        --output runs/assets/prod_lamp_scan/asset.npz --to gsblender --sidecar

    python scripts/convert_asset.py --input runs/assets/prod_lamp_scan/asset.npz \
        --output runs/roundtrip.npz --to benchmark --sidecar runs/assets/prod_lamp_scan/asset.gsblender.regions.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.core.exchange import (  # noqa: E402
    export_external_asset,
    load_external_asset,
)
from gsblender_benchmark.core.gaussian import GaussianAsset, save_asset_npz  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--to", choices=["benchmark", "gsblender"], required=True)
    parser.add_argument("--sidecar", default=None)
    parser.add_argument("--include-gt", action="store_true", help="仅 benchmark 导出时有效")
    args = parser.parse_args(argv)

    if args.to == "gsblender":
        asset = GaussianAsset.from_npz(args.input)
        result = export_external_asset(asset, args.output, sidecar=True, include_gt=args.include_gt)
    else:
        asset = load_external_asset(args.input, sidecar=args.sidecar)
        save_asset_npz(asset, args.output, include_gt=args.include_gt)
        result = {"path": args.output, "gaussian_count": asset.count, "arrays": asset.array_names}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
