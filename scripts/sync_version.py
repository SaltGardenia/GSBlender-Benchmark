"""发布前把 ``version.txt`` 写入包内 ``_version.txt``，保证 wheel 安装后版本号正确。

release-please 只更新根目录的 ``version.txt``；构建前运行本脚本同步。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src" / "gsblender_benchmark" / "_version.txt"


def main() -> int:
    source = ROOT / "version.txt"
    if not source.is_file():
        print(f"error: {source} not found", file=sys.stderr)
        return 1
    version = source.read_text(encoding="utf-8").strip()
    TARGET.write_text(version + "\n", encoding="utf-8")
    print(f"synced version {version} -> {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
