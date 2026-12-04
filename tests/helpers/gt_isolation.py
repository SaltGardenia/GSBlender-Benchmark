"""GT 隔离检查辅助函数（测试专用）。"""

from __future__ import annotations

from typing import Any

FORBIDDEN_KEYS = (
    "ground_truth",
    "gt",
    "albedo_gt",
    "roughness_gt",
    "metallic_gt",
    "region_ids_gt",
    "object_ids_gt",
    "component_ids_gt",
    "visible_gt",
    "answer",
)


def assert_no_ground_truth(payload: Any, path: str = "") -> None:
    """递归断言 payload 中不含任何 GT 键。"""
    if isinstance(payload, dict):
        for key, value in payload.items():
            location = f"{path}.{key}" if path else key
            assert key not in FORBIDDEN_KEYS, f"ground-truth key leaked at {location}"
            assert not (isinstance(key, str) and key.endswith("_gt")), f"ground-truth array leaked at {location}"
            assert_no_ground_truth(value, location)
    elif isinstance(payload, (list, tuple)):
        for idx, value in enumerate(payload):
            assert_no_ground_truth(value, f"{path}[{idx}]")
