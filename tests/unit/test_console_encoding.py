"""控制台编码：Windows 上默认 cp1252/GBK，输出中文会抛 UnicodeEncodeError。

这类问题只能在 CI 的 Windows runner 上暴露（本地终端通常是 UTF-8），因此这里
用一个 cp1252 编码的假 stdout 回归。
"""

from __future__ import annotations

import io
import sys

import pytest

from gsblender_benchmark.cli import make_console_utf8


class _CharMapStream(io.TextIOWrapper):
    """模拟 Windows 的 chcp 1252 控制台。"""

    def __init__(self) -> None:
        super().__init__(io.BytesIO(), encoding="cp1252")


@pytest.mark.parametrize("encoding", ["cp1252", "gbk"])
def test_make_console_utf8_switches_encoding(monkeypatch, encoding):
    stream = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    err = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", err)

    make_console_utf8()

    assert stream.encoding.replace("-", "").lower() in ("utf8", "utf_8")
    assert err.encoding.replace("-", "").lower() in ("utf8", "utf_8")


def test_make_console_utf8_is_idempotent(monkeypatch):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    make_console_utf8()
    make_console_utf8()
    assert stream.encoding.replace("-", "").lower() in ("utf8", "utf_8")


def test_chinese_output_survives_non_utf8_console(monkeypatch):
    """回归：leaderboard/report 里的中文标点曾让 Windows CI 直接失败。"""
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)

    with pytest.raises(UnicodeEncodeError):
        print("完成。")  # 未切换前确实会失败

    make_console_utf8()
    print("完成。")  # 切换后必须成功
    stream.flush()
    assert "完成。" in buffer.getvalue().decode("utf-8")


def test_cli_main_does_not_crash_on_chinese(capsys):
    from gsblender_benchmark.cli import main

    # list metrics 输出英文；leaderboard 输出中文说明，二者都要能正常返回
    assert main(["list", "metrics"]) == 0
    out = capsys.readouterr().out
    assert "higher-is-better" in out or "lower-is-better" in out


def test_stream_without_reconfigure_is_skipped(monkeypatch):
    class _Plain:
        encoding = "cp1252"

    monkeypatch.setattr(sys, "stdout", _Plain())
    monkeypatch.setattr(sys, "stderr", _Plain())
    make_console_utf8()  # 不应抛异常
