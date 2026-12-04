"""GSBlender Benchmark —— 面向 3DGS/2DGS 资产的 Agent 评测体系。

四个任务类别共用一套 Task Schema、Agent 接口与指标定义：

* :mod:`gsblender_benchmark.core`         任务、数据集、资产、注册表、Runner
* :mod:`gsblender_benchmark.agents`       统一 Agent 接口、适配器与 Baseline
* :mod:`gsblender_benchmark.evaluators`   四类任务的评测器
* :mod:`gsblender_benchmark.replay`       轨迹记录、确定性回放与对比
* :mod:`gsblender_benchmark.reports`      指标聚合、报告生成、Leaderboard
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["__version__", "version_string"]


def _read_version() -> str:
    """版本号唯一来源：仓库根目录的 ``version.txt``（release-please 维护）。

    安装成 wheel 时该文件不在包内，退回到包目录下的 ``__version__`` 副本。
    """
    for candidate in (
        Path(__file__).resolve().parents[2] / "version.txt",
        Path(__file__).resolve().parent / "_version.txt",
    ):
        if candidate.is_file():
            raw = candidate.read_text(encoding="utf-8").strip()
            if re.fullmatch(r"\d+\.\d+\.\d+([.-][0-9A-Za-z.]+)?", raw):
                return raw
    return "0.0.0"


__version__ = _read_version()


def version_string() -> str:
    return f"gsblender-benchmark {__version__}"
