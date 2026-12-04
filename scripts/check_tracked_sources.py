"""自检：源码目录里的文件必须都已纳入 git。

背景：``.gitignore`` 中形如 ``reports/``、``runs/`` 的规则会匹配任意层级的同名目录，
曾把源码包 ``src/gsblender_benchmark/reports`` 排除在仓库之外：CI 看不到它，
本地 ``ruff`` / ``pytest`` 也检查不到它。本脚本用 ``git ls-files`` 与磁盘对比，
发现「在磁盘上但未被跟踪」的源码文件就失败。

用法::

    python scripts/check_tracked_sources.py [--root .]

"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SOURCE_DIRS = ("src", "tests", "scripts", "examples")
IGNORED_SUFFIXES = (".pyc", ".pyo")
IGNORED_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
#: 目录名后缀（``pip install -e`` 的 ``*.egg-info`` 是构建产物，不属于源码）。
IGNORED_DIR_SUFFIXES = (".egg-info",)


def _is_ignored(path: Path) -> bool:
    if path.suffix in IGNORED_SUFFIXES:
        return True
    return any(part in IGNORED_DIRS or part.endswith(IGNORED_DIR_SUFFIXES) for part in path.parts)


def tracked_files(root: Path) -> set[str]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    return {p for p in out.split("\0") if p}


def untracked_sources(root: Path) -> list[str]:
    tracked = tracked_files(root)
    missing: list[str] = []
    for directory in SOURCE_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or _is_ignored(path):
                continue
            rel = path.relative_to(root).as_posix()
            if rel not in tracked:
                missing.append(rel)
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    missing = untracked_sources(root)
    if not missing:
        print("ok: all source files are tracked by git")
        return 0
    print("error: source files on disk but not tracked by git:", file=sys.stderr)
    for rel in missing:
        print(f"  {rel}", file=sys.stderr)
    print(
        "\n检查 .gitignore 是否存在误伤源码目录的规则（建议用 `/dir/` 限定仓库根目录），"
        "然后 `git add -f <path>` 重新入库。",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
