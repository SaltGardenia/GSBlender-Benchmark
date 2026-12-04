"""可视化（开发清单 §7.5 与 §9.1 的图表部分）。

图片渲染只用 numpy + Pillow（可选）写出 PNG：

* :func:`render_timeline` —— 操作时间线（每步一条，颜色表示成功/失败/拒绝）；
* :func:`render_step_view` —— 某一步的相机位置/选择范围（2D 投影散点）；
* :func:`render_side_by_side` —— 多次实验并排比较。

没有 Pillow 时退化为返回原始数组，调用方可以自行保存。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from collections.abc import Sequence

import numpy as np

__all__ = [
    "PALETTE",
    "render_timeline",
    "render_step_view",
    "render_side_by_side",
    "save_image",
    "to_uint8",
]

PALETTE = {
    "ok": np.array([46, 160, 67], dtype=np.float64),
    "failed": np.array([218, 54, 51], dtype=np.float64),
    "blocked": np.array([191, 135, 0], dtype=np.float64),
    "observation": np.array([31, 111, 235], dtype=np.float64),
    "final": np.array([110, 64, 170], dtype=np.float64),
    "grid": np.array([220, 220, 220], dtype=np.float64),
    "text": np.array([40, 40, 40], dtype=np.float64),
}


def to_uint8(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr
    arr = np.clip(arr.astype(np.float64), 0.0, 1.0)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def save_image(image: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = to_uint8(image)
    try:
        from PIL import Image

        Image.fromarray(arr).save(path)
    except ImportError:
        np.save(path.with_suffix(".npy"), arr)
    return path


def _canvas(width: int, height: int, background: float = 1.0) -> np.ndarray:
    return np.full((height, width, 3), background * 255.0)


def _rect(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: np.ndarray) -> None:
    h, w = canvas.shape[:2]
    x0, x1 = int(np.clip(x0, 0, w)), int(np.clip(x1, 0, w))
    y0, y1 = int(np.clip(y0, 0, h)), int(np.clip(y1, 0, h))
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = color


def render_timeline(events: Sequence[dict[str, Any]], *, row_height: int = 10, width: int = 640) -> np.ndarray:
    """事件时间线：纵轴为步数，颜色编码状态，条形长度编码耗时。"""
    n = max(len(events), 1)
    height = n * row_height + 8
    canvas = _canvas(width, height)
    max_dur = max([float(e.get("latency_s") or 0.0) for e in events] + [1e-3])
    for idx, event in enumerate(events):
        status = str(event.get("status", "ok"))
        color = PALETTE.get("observation" if event.get("type") == "observation" else status, PALETTE["ok"])
        if event.get("type") == "final":
            color = PALETTE["final"]
        width_px = int((width - 16) * max(float(event.get("latency_s") or 0.01), 0.01) / max_dur)
        _rect(canvas, 8, idx * row_height + 3, 8 + max(width_px, 3), (idx + 1) * row_height, color)
    return canvas.astype(np.uint8)


def render_step_view(
    xyz: np.ndarray,
    *,
    selected: np.ndarray | None = None,
    camera: dict[str, Any] | None = None,
    size: int = 256,
) -> np.ndarray:
    """把 3D 点（x, y）投影到平面，选中点高亮，相机位置画成十字。"""
    canvas = _canvas(size, size)
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)[:, :2]
    if pts.size == 0:
        return canvas.astype(np.uint8)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    def project(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = ((p[..., 0] - lo[0]) / span[0] * (size - 8) + 4).astype(int)
        v = (size - 4 - (p[..., 1] - lo[1]) / span[1] * (size - 8)).astype(int)
        return np.clip(u, 0, size - 1), np.clip(v, 0, size - 1)

    u, v = project(pts)
    canvas[v, u] = np.array([160.0, 160.0, 160.0])
    if selected is not None and len(selected):
        sel = np.asarray(selected, dtype=np.int64)
        sel = sel[(sel >= 0) & (sel < pts.shape[0])]
        us, vs = project(pts[sel])
        canvas[vs, us] = PALETTE["observation"]
    if camera and camera.get("position") is not None:
        pos = np.asarray(camera["position"], dtype=np.float64)[:2]
        cu, cv = project(pos[None, :])
        _rect(canvas, int(cu[0]) - 4, int(cv[0]) - 4, int(cu[0]) + 5, int(cv[0]) + 5, PALETTE["final"])
    return canvas.astype(np.uint8)


def render_side_by_side(images: Sequence[Any], labels: Sequence[str] | None = None) -> np.ndarray:
    """把多张图（尺寸不同会自动缩放/裁剪到最小公共尺寸）横向拼接。"""
    arrs = [to_uint8(img) for img in images if img is not None]
    if not arrs:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    h = min(a.shape[0] for a in arrs)
    w = min(a.shape[1] for a in arrs)
    cropped = [a[:h, :w] if a.ndim == 3 else np.repeat(a[:h, :w, None], 3, axis=2) for a in arrs]
    gap = np.full((h, 4, 3), 255, dtype=np.uint8)
    parts = []
    for i, arr in enumerate(cropped):
        if i:
            parts.append(gap)
        parts.append(arr)
    return np.concatenate(parts, axis=1)


def render_comparison_table(rows: Sequence[dict[str, Any]], *, width: int = 720, row_height: int = 18) -> np.ndarray:
    """简易表格图（用于 PR / 报告附图），每行一条实验。"""
    height = row_height * (len(rows) + 1) + 8
    canvas = _canvas(width, height)
    headers = ["agent", "model", "tool_calls", "score"]
    col_width = width // len(headers)
    for c in range(len(headers)):
        _rect(canvas, c * col_width + 4, 4, (c + 1) * col_width - 4, 4 + row_height - 2, PALETTE["grid"])
    for r, row in enumerate(rows):
        for c, header in enumerate(headers):
            value = row.get(header)
            if value is not None and c == 3:
                color = PALETTE["ok"] if float(value) >= 0.5 else PALETTE["failed"]
                _rect(canvas, c * col_width + 4, (r + 1) * row_height + 4,
                      c * col_width + 4 + int(col_width * 0.8 * float(np.clip(float(value), 0, 1))),
                      (r + 2) * row_height, color)
    return canvas.astype(np.uint8)
