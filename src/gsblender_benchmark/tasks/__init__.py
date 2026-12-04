"""任务包：四类任务的定义与示例。

示例任务以 JSON 文件形式放在仓库的 ``benchmark/tasks/`` 下（开发清单 §13 的
``benchmark/tasks/{understanding,editing,reconstruction,autonomous}``），
代码侧只需要能加载它们。

任务类别与评测器的对应关系：

================== ==================================================
category           evaluator
================== ==================================================
understanding      gaussian_selection / attribute_estimation /
                   region_boundary / adjacency_relation /
                   multi_view_consistency
editing            gaussian_selection / material_edit / geometry_edit /
                   editing_safety
reconstruction     material_reconstruction / material_boundary /
                   physical_consistency / novel_lighting /
                   novel_view / lighting_disentanglement /
                   reconstruction_contrast
autonomous         task_completion / active_perception /
                   closed_loop / failure_recovery / efficiency
================== ==================================================
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["SUBDIRS", "TASKS_ROOT", "task_files_by_category"]

SUBDIRS = ("understanding", "editing", "reconstruction", "autonomous")
TASKS_ROOT = Path(__file__).resolve().parents[3] / "benchmark" / "tasks"


def task_files_by_category(root: str | Path | None = None) -> dict[str, list[Path]]:
    base = Path(root) if root else TASKS_ROOT
    return {name: sorted((base / name).glob("*.json")) for name in SUBDIRS if (base / name).is_dir()}
