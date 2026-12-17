"""生产规模 PLY 冒烟：load → convert → edit → render → evaluate。

只做 1–2 个资产，不在 CI 里跑（``data/`` 不入库），但结果写入
``benchmark/baselines/production_smoke.json`` / ``docs/production_baseline.md``，
让“合成资产通过 ≠ 生产资产可用”有可复核的证据。

用法::

    python scripts/production_smoke.py \
      --manifest benchmark/datasets/manifests/production_smoke.json \
      --out reports/production_smoke.json

* ``--max-gaussians`` 可截断顶点数，用于低内存机器；默认不截断。
* 资产缺失时默认跳过（退出码 0），加 ``--require-assets`` 则失败。
* 评测是**自洽冒烟**：用几何分位生成 5 个区域，Agent 侧只改其中 2 个，
  GT 取同一份结果。它验证评测管线与门槛，不代表模型能力。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gsblender_benchmark.core.gaussian import GaussianAsset, save_asset_npz  # noqa: E402
from gsblender_benchmark.core.ply import load_ply, read_ply_header, write_ply  # noqa: E402
from gsblender_benchmark.core.session import SessionRecord, SessionStats, ToolCallRecord, ToolResult  # noqa: E402
from gsblender_benchmark.core.task import BenchmarkTask  # noqa: E402
from gsblender_benchmark.evaluators import build_evaluator  # noqa: E402

DEFAULT_TASK_TEMPLATE = "benchmark/tasks/material/p07_multi_material_pbr.json"
DEFAULT_LIGHTING = {
    "ambient": 0.12,
    "environment": [1.0, 0.96, 0.9],
    "lights": [{"type": "directional", "direction": [0.4, 0.4, -1.0], "intensity": 1.3}],
}


def _process_memory_mb() -> float | None:
    """当前进程 RSS（Windows 用 psapi，类 Unix 用 resource）；失败返回 None。"""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = wintypes.HANDLE(kernel32.GetCurrentProcess())
            query = kernel32.K32GetProcessMemoryInfo
            query.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            query.restype = wintypes.BOOL
            if query(handle, ctypes.byref(counters), counters.cb):
                return float(counters.WorkingSetSize) / (1024 * 1024)
        except Exception:
            return None
    else:
        try:
            import resource

            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except Exception:
            return None
    return None


def _peak_tracemalloc_mb() -> float:
    _, peak = tracemalloc.get_traced_memory()
    return peak / (1024 * 1024)


class StageTimer:
    """记录每个阶段的墙钟、tracemalloc 峰值与 RSS。"""

    def __init__(self) -> None:
        self.stages: dict[str, dict[str, Any]] = {}
        tracemalloc.start()

    def run(self, name: str, fn: Any) -> Any:
        tracemalloc.reset_peak()
        rss_before = _process_memory_mb()
        started = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - started
        self.stages[name] = {
            "seconds": round(elapsed, 4),
            "tracemalloc_peak_mb": round(_peak_tracemalloc_mb(), 2),
            "rss_mb": None if _process_memory_mb() is None else round(float(_process_memory_mb()), 2),
            "rss_delta_mb": None if rss_before is None or _process_memory_mb() is None else round(float(_process_memory_mb()) - rss_before, 2),
        }
        print(f"  [stage] {name}: {elapsed:.3f}s", flush=True)
        return result


def _camera_for(asset: GaussianAsset, *, yaw: float = 0.0) -> dict[str, Any]:
    xyz = np.asarray(asset.get("xyz"), dtype=np.float64).reshape(-1, 3)
    center = np.median(xyz, axis=0)
    lo, hi = np.percentile(xyz, [2, 98], axis=0)
    span = float(np.max(hi - lo)) + 1e-6
    direction = np.array([np.sin(yaw), -np.cos(yaw), 0.55], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    position = center + direction * span * 2.4
    return {
        "position": position.astype(float).tolist(),
        "target": center.astype(float).tolist(),
        "up": [0.0, 0.0, 1.0],
        "focal": 1.2,
    }


def _regions(xyz: np.ndarray, count: int = 5) -> tuple[np.ndarray, list[str], list[np.ndarray]]:
    """按第一主轴分位切 region；冒险烟用，不具备语义材料的含义。"""
    ids = np.full(len(xyz), -1, dtype=np.int64)
    order = np.argsort(np.asarray(xyz)[:, 0], kind="stable")
    groups = np.array_split(order, count)
    names = []
    for index, group in enumerate(groups):
        ids[group] = index
        names.append(f"region_{index}")
    return ids, names, groups


def _edit_material(asset: GaussianAsset, region_ids: np.ndarray, targets: list[int]) -> GaussianAsset:
    edited = asset.copy()
    mask = np.isin(region_ids, targets)
    albedo = np.asarray(edited.get("albedo"), dtype=np.float32).copy()
    roughness = np.asarray(edited.get("roughness"), dtype=np.float32).copy()
    metallic = np.asarray(edited.get("metallic"), dtype=np.float32).copy()
    albedo[mask] = np.clip(albedo[mask] * 0.65 + 0.08, 0.0, 1.0)
    roughness[mask] = np.clip(roughness[mask] + 0.15, 0.0, 1.0)
    metallic[mask] = 0.85
    edited.set_or_update("albedo", albedo)
    edited.set_or_update("roughness", roughness)
    edited.set_or_update("metallic", metallic)
    edited.commit("production smoke material edit")
    return edited


def _smoke_task(template: Path, asset: GaussianAsset, names: list[str], camera: dict[str, Any]) -> BenchmarkTask:
    data = json.loads(template.read_text(encoding="utf-8"))
    data["task_id"] = "production_smoke_material"
    data["asset_id"] = asset.metadata.asset_id
    data["tags"] = ["production", "smoke"]
    data["constraints"]["target_regions"] = list(names)
    data["constraints"]["non_target_regions"] = []
    data["constraints"]["max_tool_calls"] = 8
    data["constraints"]["time_limit_s"] = 120.0
    data["ground_truth"] = {"region_keys": list(names)}
    data["input"]["camera"] = dict(camera)
    data["evaluation"]["options"]["evidence"] = {
        "mode": "hybrid",
        "require_asset_change": True,
        "require_no_protected_change": True,
        "require_deliverable_protocol": True,
        "require_stages": False,
        "require_target_coverage": True,
        "target_coverage_threshold": 0.2,
    }
    return BenchmarkTask.from_dict(data)


def _record_for(
    task: BenchmarkTask,
    initial: GaussianAsset,
    final: GaussianAsset,
    names: list[str],
    *,
    elapsed: float,
) -> SessionRecord:
    calls = [
        ToolCallRecord(
            step=1,
            tool="set_material",
            arguments={"stage": "material", "regions": names[:2]},
            result=ToolResult(ok=True, version=final.version),
            stage="material",
        ),
        ToolCallRecord(
            step=2,
            tool="render_preview",
            arguments={"stage": "verify"},
            result=ToolResult(ok=True, version=final.version),
            stage="verify",
        ),
    ]
    materials = {name: {"region": np.flatnonzero(np.asarray(final.get("region_ids_gt")) == i)} for i, name in enumerate(names)}
    deliverables = [
        {"name": "materials", "content": materials, "step": 1},
        {"name": "report", "content": {"summary": "production smoke", "regions": names}, "step": 2},
    ]
    return SessionRecord(
        task_id=task.task_id,
        final_output={"deliverables": ["materials", "report"]},
        initial_snapshot=initial.snapshot(),
        final_snapshot=final.snapshot(),
        calls=calls,
        stats=SessionStats(tool_calls=len(calls), mutating_calls=1, wall_time_s=elapsed),
        deliverables=deliverables,
        run_source="smoke",
        task_version=task.version,
        toolset_profile="benchmark-24",
        tool_stage_map={"set_material": "material", "render_preview": "verify"},
        provenance={"asset": "ply", "deliverables": "protocol", "trace": "in_process"},
    )


def _smoke_one(entry: dict[str, Any], template: Path, timer: StageTimer, max_gaussians: int | None) -> dict[str, Any]:
    path = (ROOT / entry["path"]).resolve()
    if not path.is_file():
        return {"asset_id": entry["asset_id"], "status": "skipped", "reason": "asset_missing", "path": str(path)}
    header = timer.run("read_header", lambda: read_ply_header(path))
    asset = timer.run("load", lambda: load_ply(path, asset_id=entry["asset_id"], max_gaussians=max_gaussians))
    out_npz = ROOT / "reports" / "production_smoke" / f"{entry['asset_id']}.npz"
    timer.run("save_npz", lambda: save_asset_npz(asset, out_npz))
    timer.run("roundtrip_ply", lambda: write_ply(out_npz.with_suffix(".roundtrip.ply"), asset))
    camera = _camera_for(asset)
    asset.metadata.extra["views"] = [{"name": "front", **camera}]
    ids, names, _ = _regions(np.asarray(asset.get("xyz")), 5)
    edited = timer.run("edit_material", lambda: _edit_material(asset, ids, [0, 1]))

    # GT 与“Agent 结果”一致：验证的是管线，不是模型能力。
    for key, values in (
        ("region_ids_gt", ids),
        ("region_names_gt", np.asarray(names)),
        ("material_region_ids_gt", ids),
        ("material_names_gt", np.asarray(names)),
        ("albedo_gt", np.asarray(edited.get("albedo"), dtype=np.float32)),
        ("roughness_gt", np.asarray(edited.get("roughness"), dtype=np.float32)),
        ("metallic_gt", np.asarray(edited.get("metallic"), dtype=np.float32)),
    ):
        edited.set_or_update(key, values)
    task = _smoke_task(template, edited, names, camera)

    from gsblender_benchmark.evaluators.rendering.quality import render_images

    side = _camera_for(asset, yaw=np.pi / 2)
    renders = timer.run(
        "render",
        lambda: render_images(edited, [{"name": "front", **camera}, {"name": "side", **side}], lighting=DEFAULT_LIGHTING),
    )
    record = _record_for(
        task,
        asset,
        edited,
        names,
        elapsed=timer.stages["edit_material"]["seconds"],
    )
    evaluator = build_evaluator(task.evaluation.evaluator, task.evaluation.options)
    result = timer.run("evaluate", lambda: evaluator(task, record, asset=edited))

    image_stats = []
    for item in renders:
        image = np.asarray(item["image"], dtype=np.float64)
        image_stats.append(
            {
                "name": item["name"],
                "shape": list(image.shape),
                "finite": bool(np.isfinite(image).all()),
                "mean": round(float(image.mean()), 6),
                "foreground_ratio": round(float((image.mean(axis=2) > 0.02).mean()), 6) if image.ndim == 3 else None,
            }
        )
    return {
        "asset_id": entry["asset_id"],
        "status": "ok",
        "tier": asset.metadata.extra.get("tier", "production"),
        "path": str(path),
        "vertex_count": header.vertex_count,
        "gaussian_count": asset.count,
        "sh_shape": list(np.asarray(asset.get("sh")).shape) if asset.get("sh") is not None else None,
        "npz": str(out_npz.relative_to(ROOT)),
        "image_stats": image_stats,
        "evaluation": result.to_dict(),
        "stages": timer.stages,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="benchmark/datasets/manifests/production_smoke.json")
    parser.add_argument("--task-template", default=DEFAULT_TASK_TEMPLATE)
    parser.add_argument("--out", default="reports/production_smoke.json")
    parser.add_argument("--max-gaussians", type=int, default=None)
    parser.add_argument("--only", default=None, help="comma-separated asset ids")
    parser.add_argument("--require-assets", action="store_true")
    args = parser.parse_args(argv)

    manifest_path = (ROOT / args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = list(manifest.get("assets") or [])
    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        entries = [item for item in entries if item.get("asset_id") in wanted]
    if not entries:
        print(f"no assets in {manifest_path}", file=sys.stderr)
        return 2

    template = (ROOT / args.task_template).resolve()
    rows = []
    started = time.perf_counter()
    for entry in entries:
        timer = StageTimer()
        try:
            row = _smoke_one(entry, template, timer, args.max_gaussians)
        except Exception as exc:  # 冒烟失败必须显式记录，不能只留下 traceback
            row = {
                "asset_id": entry.get("asset_id"),
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "stages": timer.stages,
            }
        rows.append(row)
        print(f"[{row['status']}] {row['asset_id']}: {json.dumps({k: v for k, v in row.items() if k in {'gaussian_count', 'error', 'reason'}}, ensure_ascii=False)}")
    report = {
        "schema_version": "benchmark-production-smoke/v1",
        "manifest": str(manifest_path.relative_to(ROOT)),
        "max_gaussians": args.max_gaussians,
        "wall_time_s": round(time.perf_counter() - started, 3),
        "rows": rows,
    }
    out = (ROOT / args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"report: {out}")
    errored = [row for row in rows if row["status"] == "error"]
    skipped = [row for row in rows if row["status"] == "skipped"]
    if errored:
        return 1
    if skipped and args.require_assets:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
