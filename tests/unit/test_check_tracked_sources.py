"""``scripts/check_tracked_sources.py`` 的单元测试。

这个脚本用于在 CI 中检查「源码目录里的文件是否都已入库」，它曾把
``pip install -e`` 生成的 ``*.egg-info`` 误判为未入库文件，因此这里把它当作
普通函数来测。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_tracked_sources import _is_ignored, main, untracked_sources


def _write(path: Path, text: str = "x = 1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_is_ignored_for_build_artifacts():
    assert _is_ignored(Path("src/pkg/__pycache__/m.cpython-312.pyc"))
    assert _is_ignored(Path("src/gsblender_benchmark.egg-info/PKG-INFO"))
    assert _is_ignored(Path("tests/.pytest_cache/v/cache/lastfailed"))
    assert not _is_ignored(Path("src/gsblender_benchmark/reports/metrics.py"))
    assert not _is_ignored(Path("src/gsblender_benchmark/egg_information.py"))


def test_untracked_sources_reports_missing_file(tmp_path: Path):
    repo = tmp_path / "repo"
    # 模拟一个最小 git 仓库：只跟踪 a.py，b.py 在磁盘上但未入库
    import subprocess

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    _write(repo / "src" / "pkg" / "a.py")
    subprocess.run(["git", "-C", str(repo), "add", "src/pkg/a.py"], check=True)
    _write(repo / "src" / "pkg" / "b.py")

    missing = untracked_sources(repo)
    assert missing == ["src/pkg/b.py"]

    # 未入库的构建产物不算问题
    _write(repo / "src" / "pkg.egg-info" / "PKG-INFO", "meta\n")
    assert untracked_sources(repo) == ["src/pkg/b.py"]


def test_main_exit_codes(tmp_path: Path, capsys):
    import subprocess

    repo = tmp_path / "ok"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    _write(repo / "src" / "a.py")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    assert main(["--root", str(repo)]) == 0
    assert "tracked" in capsys.readouterr().out

    _write(repo / "src" / "b.py")
    assert main(["--root", str(repo)]) == 1
    assert "src/b.py" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["metrics.py", "generator.py", "__init__.py"])
def test_repo_reports_package_is_tracked(repo_root: Path, name: str):
    """回归：reports 包曾因 .gitignore 规则未入库。"""
    from scripts.check_tracked_sources import tracked_files

    rel = f"src/gsblender_benchmark/reports/{name}"
    assert (repo_root / rel).is_file()
    assert rel in tracked_files(repo_root)
    # 且它不会被当成需要忽略的构建产物
    assert not _is_ignored(repo_root / rel)
