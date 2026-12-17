"""把 21 个生产任务迁移到 task schema v2（幂等）。

只增加任务/证据元数据，不改指令、GT、预算数值或评测器：

* ``constraints.toolset_profile`` / ``budget_policy`` / ``required_capabilities``；
* ``evaluation.options.evidence``（是否要求资产变化、目标覆盖、保护区域、显式交付、阶段）；
* 多资产任务的公开 ``constraints.target_assets``。

用法::

    python scripts/migrate_tasks_v2.py --root benchmark/tasks
    python scripts/migrate_tasks_v2.py --root benchmark/tasks --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

#: 需要资产实际变化的类别/任务；纯渲染/交付/版本任务不强制。
ASSET_EDIT_TASKS = {
    "g01_scan_to_editable_asset",
    "g02_product_redesign",
    "g03_mechanical_disassembly_animation",
    "g04_brand_material_unification",
    "p01_component_decomposition",
    "p02_editable_asset",
    "p03_assembly_exploded",
    "p04_scan_defect_repair",
    "p05_multiview_completeness",
    "p06_lightweighting",
    "p07_multi_material_pbr",
    "p08_region_material_swap",
    "p09_reflection_anomaly_repair",
    "p10_cross_asset_material_unification",
    "p14_product_animation",
    "p15_reference_redesign",
}

#: 明确只要有交付物/轨迹就能评的任务（最终资产不是唯一证据）。
DELIVERABLE_ONLY_TASKS = {"g05_quality_audit_and_repair", "p11_ecommerce_scene", "p12_multi_environment", "p13_multi_platform_delivery", "p16_versioned_assets"}

#: Grand Challenge 的阶段顺序由任务登记/契约补；这里只声明「需要阶段证据」。
GRAND_CHALLENGE = {"g01_scan_to_editable_asset", "g02_product_redesign", "g03_mechanical_disassembly_animation", "g04_brand_material_unification", "g05_quality_audit_and_repair"}

CAPABILITIES: dict[str, list[str]] = {
    "g01_scan_to_editable_asset": ["diagnose", "decompose", "repair", "material_edit", "render", "deliver"],
    "g02_product_redesign": ["inspect", "material_edit", "render", "version", "deliver"],
    "g03_mechanical_disassembly_animation": ["diagnose", "decompose", "assembly", "animation", "deliver"],
    "g04_brand_material_unification": ["diagnose", "material_edit", "render", "deliver"],
    "g05_quality_audit_and_repair": ["diagnose", "repair", "verify", "deliver"],
    "p01_component_decomposition": ["diagnose", "decompose", "structure", "deliver"],
    "p02_editable_asset": ["decompose", "edit", "structure", "deliver"],
    "p03_assembly_exploded": ["decompose", "assembly", "animation", "deliver"],
    "p04_scan_defect_repair": ["diagnose", "repair", "deliver"],
    "p05_multiview_completeness": ["diagnose", "repair", "render", "deliver"],
    "p06_lightweighting": ["optimize", "render", "deliver"],
    "p07_multi_material_pbr": ["material_edit", "render", "deliver"],
    "p08_region_material_swap": ["material_edit", "render", "deliver"],
    "p09_reflection_anomaly_repair": ["diagnose", "material_edit", "render", "deliver"],
    "p10_cross_asset_material_unification": ["material_edit", "deliver"],
    "p11_ecommerce_scene": ["render", "deliver"],
    "p12_multi_environment": ["render", "deliver"],
    "p13_multi_platform_delivery": ["export", "deliver"],
    "p14_product_animation": ["decompose", "animation", "render", "deliver"],
    "p15_reference_redesign": ["material_edit", "render", "deliver"],
    "p16_versioned_assets": ["version", "deliver"],
}

MULTI_ASSET = {"g04_brand_material_unification": "prod_brand_batch", "p10_cross_asset_material_unification": "prod_brand_batch"}


def migrate_task(data: dict[str, Any]) -> bool:
    task_id = str(data.get("task_id") or "")
    if not task_id:
        return False
    constraints = data.setdefault("constraints", {})
    changed = False
    for key, value in (
        ("toolset_profile", "benchmark-24"),
        ("budget_policy", "official"),
        ("required_capabilities", CAPABILITIES.get(task_id, [])),
    ):
        if key not in constraints:
            constraints[key] = value
            changed = True
    if task_id in MULTI_ASSET and not constraints.get("target_assets"):
        constraints["target_assets"] = [MULTI_ASSET[task_id]]
        changed = True

    evaluation = data.setdefault("evaluation", {})
    options = evaluation.setdefault("options", {})
    evidence = options.get("evidence")
    if not isinstance(evidence, dict):
        evidence = {}
        options["evidence"] = evidence
        changed = True
    desired = {
        "mode": "hybrid" if task_id in ASSET_EDIT_TASKS else "deliverables",
        "require_asset_change": task_id in ASSET_EDIT_TASKS,
        "require_no_protected_change": True,
        "require_deliverable_protocol": True,
        "require_stages": task_id in GRAND_CHALLENGE,
        "require_target_coverage": bool(
            task_id in ASSET_EDIT_TASKS
            and (constraints.get("target_regions") or [])
        ),
    }
    for key, value in desired.items():
        if key not in evidence:
            evidence[key] = value
            changed = True
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="benchmark/tasks")
    parser.add_argument("--check", action="store_true", help="只检查，不写文件")
    args = parser.parse_args(argv)
    root = Path(args.root)
    files = sorted(root.rglob("*.json"))
    changed = 0
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if migrate_task(data):
            changed += 1
            if args.check:
                print(f"would migrate: {path}")
            else:
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{'would change' if args.check else 'migrated'} {changed}/{len(files)} tasks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
