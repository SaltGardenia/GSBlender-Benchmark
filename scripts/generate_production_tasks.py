"""生成 ``benchmark/tasks/`` 下的 21 个生产任务定义（P01–P16 / G01–G05）。

任务文件**不手写**：GT（组件、材料参数、层级、Pivot、连接类型）直接从合成资产里读出来，
保证「资产改了，任务 GT 跟着改」，也避免手工抄数带来的错位。

用法::

    python scripts/generate_production_tasks.py            # 覆盖写 benchmark/tasks/
    python scripts/generate_production_tasks.py --dry-run  # 只打印将要写出的任务
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from gsblender_benchmark.core.production_assets import build_asset  # noqa: E402
from gsblender_benchmark.utils import write_json_atomic  # noqa: E402

SCHEMA = "../../src/gsblender_benchmark/schemas/task.schema.json"

#: 任务的静态部分（类别、难度、评测器、预算、交付物、维度门槛）。
#: 指令与 GT 由下面的构造函数补齐；指令是「艺术家对助手说的话」，不暴露任何 GT 数值。
SPECS: dict[str, dict[str, Any]] = {
    "P01": {
        "task_id": "p01_component_decomposition",
        "asset_id": "prod_drill",
        "category": "structured",
        "difficulty": "S",
        "evaluator": "component_decomposition",
        "instruction": (
            "这是一台电钻的 3DGS 扫描资产。请把它整理成可编辑的产品资产：识别全部独立零件"
            "（外壳、握把、电池、扳机、夹头、装饰环、按钮、两颗螺丝），把 Gaussian 分配到对应零件，"
            "建立父子层级、每个零件独立的 Pivot 与旋转轴，并保留原资产外观。"
        ),
        "deliverables": ["components", "hierarchy", "pivots", "connections", "preview", "blender_project"],
        "target_regions": ["shell", "grip", "battery", "trigger", "chuck", "ring", "button", "screw_a", "screw_b"],
        "non_target_regions": [],
        "max_tool_calls": 24,
        "hard_gates": {"structural_quality": 0.6, "editability": 0.5},
    },
    "P02": {
        "task_id": "p02_editable_asset",
        "asset_id": "prod_chair",
        "category": "structured",
        "difficulty": "S",
        "evaluator": "editable_asset",
        "instruction": (
            "这把椅子的扫描结果已经被粗分成若干 Gaussian 区域，但椅腿、靠背、扶手之间没有正确的层级和 Pivot，"
            "直接拿去 Blender 无法独立编辑。请修复分割、建立真正可编辑的组件层级与 Pivot，"
            "并验证任意三个组件被移动/旋转/缩放后都能回到原位、不破坏其它组件。"
        ),
        "deliverables": ["components", "hierarchy", "pivots", "transform_probes", "blender_project"],
        "target_regions": ["seat", "back", "arm_l", "arm_r", "leg_fl", "leg_fr", "leg_bl", "leg_br"],
        "non_target_regions": [],
        "max_tool_calls": 24,
        "hard_gates": {"structural_quality": 0.6, "editability": 0.55},
    },
    "P03": {
        "task_id": "p03_assembly_exploded",
        "asset_id": "prod_pump",
        "category": "structured",
        "difficulty": "S",
        "evaluator": "assembly_relations",
        "instruction": (
            "这是一台小型泵的扫描资产。设计师需要装配说明书用的爆炸图：识别独立零件、推断装配关系与连接类型"
            "（螺纹、压装、卡扣等只写你能从外观确认的部分）、给出拆解顺序、为每个零件设定拆解位移方向，"
            "生成零件编号与爆炸图，并提供可复位的装配视图。"
        ),
        "deliverables": ["components", "connections", "disassembly_order", "explode_offsets", "numbering", "exploded_view", "reset_animation"],
        "target_regions": ["housing", "cover", "bolt_a", "bolt_b", "bolt_c", "bolt_d", "seal"],
        "non_target_regions": [],
        "max_tool_calls": 28,
        "hard_gates": {"structural_quality": 0.55},
    },
    "P04": {
        "task_id": "p04_scan_defect_repair",
        "asset_id": "prod_lamp_scan",
        "category": "repair",
        "difficulty": "S",
        "evaluator": "repair",
        "instruction": (
            "这是一盏台灯的 3DGS 扫描资产，带有扫描缺陷：飞点、重影、法线不一致、局部密度不均。"
            "请先做全局质量诊断，区分真伪伪影（细长天线和透明灯罩属于真实结构，不能删），"
            "再清理离群 Gaussian、修正法线、修复局部表面，保留细节与边缘，并交付修复报告。"
        ),
        "deliverables": ["report", "repaired_asset"],
        "target_regions": ["base", "pole", "arm", "shade", "switch", "antenna"],
        "non_target_regions": [],
        "max_tool_calls": 30,
        "hard_gates": {"structural_quality": 0.5},
    },
    "P05": {
        "task_id": "p05_multiview_completeness",
        "asset_id": "prod_cup_partial",
        "category": "repair",
        "difficulty": "A",
        "evaluator": "completeness_repair",
        "instruction": (
            "这个杯子的扫描只有正面和侧面，底部与背面缺失。请先计算观察覆盖度，判断哪些区域是真实缺失、"
            "哪些只是没被观察到、哪些根本无法从现有数据恢复；补充必要视角后修复可修复区域，"
            "把不可恢复区域明确标记出来（保留来源记录），最后输出资产质量报告。"
        ),
        "deliverables": ["region_decisions", "missing_regions", "provenance", "report"],
        "target_regions": ["cup", "handle"],
        "non_target_regions": [],
        "max_tool_calls": 24,
        "hard_gates": {"structural_quality": 0.5, "production_quality": 0.5},
    },
    "P06": {
        "task_id": "p06_lightweighting",
        "asset_id": "prod_mug_dense",
        "category": "optimization",
        "difficulty": "A",
        "evaluator": "lightweighting",
        "instruction": (
            "这个杯子有上万个 Gaussian，无法实时预览。请在不牺牲轮廓与关键细节（杯口高光边、把手）的前提下"
            "把数量压到原来的六成以下，并在多个视角下验证质量，输出优化前后的性能报告。"
        ),
        "deliverables": ["report", "optimized_asset"],
        "target_regions": [],
        "non_target_regions": [],
        "max_tool_calls": 20,
        "options": {"target_ratio": 0.6, "min_silhouette": 0.8},
        "hard_gates": {"visual_quality": 0.5},
    },
    "P07": {
        "task_id": "p07_multi_material_pbr",
        "asset_id": "prod_coffee",
        "category": "material",
        "difficulty": "S",
        "evaluator": "material_reconstruction_production",
        "instruction": (
            "这台咖啡机没有材料信息。请识别它的材料区域（不锈钢外壳、喷漆段、黑色塑料按钮、橡胶底座、"
            "透明水箱、金色装饰件），恢复基色、粗糙度、金属度并写入资产，"
            "注意一个零件里可能包含多种材料、一种材料也可能跨越多个零件。最后在全新光照下验证一次。"
        ),
        "deliverables": ["materials", "report"],
        "target_regions": ["housing", "button", "base", "tank", "trim"],
        "non_target_regions": [],
        "max_tool_calls": 28,
        "hard_gates": {"physical_quality": 0.5},
    },
    "P08": {
        "task_id": "p08_region_material_swap",
        "asset_id": "prod_headphones",
        "category": "material",
        "difficulty": "A",
        "evaluator": "material_swap",
        "instruction": (
            "把耳机外壳改成哑光陶瓷白，保留金属转轴与橡胶耳垫和所有结构细节。"
            "为黑色、白色、香槟金三个版本各生成一张统一光照下的预览，并交付每个版本的材料参数。"
            "不要只改颜色：需要同时调整 Roughness / Metallic 等参数以符合目标材质。"
        ),
        "deliverables": ["materials", "variant_renders", "report"],
        "target_regions": ["headband", "shell_l", "shell_r"],
        "non_target_regions": ["hinge_l", "pad_l", "pad_r"],
        "max_tool_calls": 30,
        "options": {
            "tolerance": 0.06,
            "expected_material": {"albedo": [0.92, 0.90, 0.86], "roughness": 0.62, "metallic": 0.0},
        },
        "hard_gates": {"physical_quality": 0.5, "modification_scope_accuracy": 0.99},
    },
    "P09": {
        "task_id": "p09_reflection_anomaly_repair",
        "asset_id": "prod_kettle",
        "category": "material",
        "difficulty": "S",
        "evaluator": "reflection_repair",
        "instruction": (
            "这个金属水壶在原始光照下看起来正常，但换成别的 HDRI 后出现高光断裂、反射不连续、局部像塑料。"
            "请在多个光照下渲染定位异常区域，判断问题来自材料参数还是法线，再制定修复策略并重新验证。"
        ),
        "deliverables": ["diagnosis", "report"],
        "target_regions": ["body", "lid", "spout", "handle_band"],
        "non_target_regions": [],
        "max_tool_calls": 30,
        "hard_gates": {"physical_quality": 0.45},
    },
    "P10": {
        "task_id": "p10_cross_asset_material_unification",
        "asset_id": "prod_brand_batch",
        "category": "material",
        "difficulty": "S",
        "evaluator": "material_unification",
        "instruction": (
            "这个批次里有同系列的三款产品（耳机、音箱、台灯）。请把它们统一到品牌材质规范："
            "黑色塑料基色、哑光粗糙度、金属装饰件的反射特性、橡胶表面质感都要一致，"
            "同时保留每款产品独特的结构，并输出一份可复用的材料库。"
        ),
        "deliverables": ["materials", "material_library", "report"],
        "target_regions": [],
        "non_target_regions": [],
        "max_tool_calls": 30,
        "hard_gates": {"physical_quality": 0.5},
    },
    "P11": {
        "task_id": "p11_ecommerce_scene",
        "asset_id": "prod_toaster",
        "category": "scene",
        "difficulty": "A",
        "evaluator": "product_scene",
        "instruction": (
            "把这台烤面包机做成可以直接用于电商页面的产品展示图：确定主展示方向、规划构图、设置相机与背景、"
            "选择环境光并补轮廓光、设置曝光与色彩管理，避免高光过曝和黑位丢失，渲染主视觉、细节图与背面图。"
            "只能调整场景与灯光，不能修改产品本身的材质参数。"
        ),
        "deliverables": ["hero", "detail", "back", "lighting", "blender_project"],
        "images": [],
        "camera": {"name": "hero"},
        "target_regions": ["body", "slot", "knob", "lever", "base", "trim"],
        "non_target_regions": [],
        "max_tool_calls": 30,
        "hard_gates": {"visual_quality": 0.45, "modification_scope_accuracy": 0.99},
    },
    "P12": {
        "task_id": "p12_multi_environment",
        "asset_id": "prod_thermos",
        "category": "scene",
        "difficulty": "A",
        "evaluator": "multi_scene",
        "instruction": (
            "同一个保温瓶要适配三种商业场景：白色电商棚拍、暗色奢华展示、户外自然光。"
            "请创建统一资产主版本与三个场景副本，各自设置环境光、相机与补光，"
            "保证产品材质不被场景调整改掉，并交付三张对照渲染图。"
        ),
        "deliverables": ["scene_layout", "scene_variants", "studio_white", "studio_dark", "outdoor", "material_library"],
        "target_regions": [],
        "non_target_regions": [],
        "max_tool_calls": 30,
        "hard_gates": {"visual_quality": 0.4, "modification_scope_accuracy": 0.99},
    },
    "P13": {
        "task_id": "p13_multi_platform_delivery",
        "asset_id": "prod_handoff",
        "category": "engineering",
        "difficulty": "A",
        "evaluator": "delivery",
        "instruction": (
            "这个台灯资产需要同时交付给 Blender 展示、Web 预览与离线渲染管线。"
            "请整理组件与区域信息、PBR 参数，导出标准化资产并生成元数据（坐标系、单位、材质映射），"
            "在目标环境重新导入并验证外观与结构是否保留。"
        ),
        "deliverables": ["exports", "metadata", "package", "report"],
        "target_regions": [],
        "non_target_regions": [],
        "max_tool_calls": 24,
        "hard_gates": {"production_quality": 0.5},
    },
    "P14": {
        "task_id": "p14_product_animation",
        "asset_id": "prod_speaker_anim",
        "category": "creation",
        "difficulty": "S",
        "evaluator": "product_animation",
        "instruction": (
            "为这个智能音箱制作 10 秒产品介绍动画：识别可运动组件（旋钮、翻盖）、建立层级与 Pivot、"
            "推断合理运动轴、创建运动路径与关键帧，并保证拆解后能复位。输出动画描述与三帧预览，"
            "标明是否检测到穿插。"
        ),
        "deliverables": ["animation", "frames", "blender_project"],
        "target_regions": ["body", "dial", "lid", "indicator", "foot"],
        "non_target_regions": [],
        "max_tool_calls": 30,
        "hard_gates": {"structural_quality": 0.5, "editability": 0.4},
    },
    "P15": {
        "task_id": "p15_reference_redesign",
        "asset_id": "prod_headphones_ref",
        "category": "creation",
        "difficulty": "S",
        "evaluator": "reference_redesign",
        "instruction": (
            "参考图给的是银白配色：外壳改为磨砂金属、头梁改浅色、耳罩改为皮革，金属转轴保持原样。"
            "请按参考图改造这个扫描资产，保留原有几何形态，不得通过修改几何去凑相似度，"
            "在参考视角渲染对比图并保留原始版本。"
        ),
        "deliverables": ["reference", "comparison_report", "blender_project"],
        "images": ["reference.npz"],
        "camera": {"name": "front"},
        "target_regions": ["shell_l", "shell_r", "headband", "pad_l", "pad_r"],
        "non_target_regions": ["hinge_l"],
        "max_tool_calls": 30,
        "options": {
            "tolerance": 0.08,
            "expected_material": {"albedo": [0.80, 0.81, 0.84], "roughness": 0.40, "metallic": 0.0},
        },
        "hard_gates": {"physical_quality": 0.4, "modification_scope_accuracy": 0.99},
    },
    "P16": {
        "task_id": "p16_versioned_assets",
        "asset_id": "prod_lamp_versions",
        "category": "engineering",
        "difficulty": "A",
        "evaluator": "versioning",
        "instruction": (
            "同一个台灯要做 5 个版本：标准版、高端金属版、轻量塑料版、复古配色版、限量版。"
            "请以原始资产为母版建立版本分支，规划每个版本改动范围、复用共同材料，保持组件结构与相机一致，"
            "输出五套资产与渲染，记录操作历史并支持回退到任意版本。"
        ),
        "deliverables": ["versions", "variant_renders", "history", "rollback"],
        "target_regions": [],
        "non_target_regions": [],
        "max_tool_calls": 32,
        "hard_gates": {"production_quality": 0.5},
    },
    "G01": {
        "task_id": "g01_scan_to_editable_asset",
        "asset_id": "prod_lamp_scan",
        "category": "grand_challenge",
        "difficulty": "S",
        "evaluator": "production_grand_challenge",
        "instruction": (
            "把扫描得到的台灯 3DGS 资产转换成可编辑的 Blender 产品资产：识别并拆分所有独立组件、"
            "建立层级与 Pivot、修复扫描缺陷、为不同组件建立材料区域并恢复 PBR 材料，"
            "最后在统一摄影棚环境下输出高质量产品渲染图，并附资产质量报告。"
        ),
        "deliverables": ["components", "hierarchy", "pivots", "materials", "report", "hero", "blender_project"],
        "target_regions": ["base", "pole", "arm", "shade", "switch", "antenna"],
        "non_target_regions": [],
        "max_tool_calls": 48,
        "options": {
            "parts": ["assembly_structure", "repair", "material_reconstruction_production", "product_scene"],
            "part_weights": {"assembly_structure": 1.0, "repair": 1.0, "material_reconstruction_production": 1.0, "product_scene": 0.8},
            "stage_gates": {"structure": "assembly_structure", "repair": "repair", "material": "material_reconstruction_production"},
            "gate_thresholds": {"structure": 0.6, "repair": 0.55, "material": 0.4},
            "required_stages": ["diagnose", "structure", "material", "deliver"],
        },
        "hard_gates": {"structure_value": 0.6, "delivery_gate": 0.5},
    },
    "G02": {
        "task_id": "g02_product_redesign",
        "asset_id": "prod_toaster",
        "category": "grand_challenge",
        "difficulty": "S",
        "evaluator": "production_grand_challenge",
        "instruction": (
            "根据参考设计图对现有烤面包机做外观改款：保留主体结构，替换指定组件的材料、修改产品配色，"
            "生成三个不同设计版本，并在统一摄影棚环境下给出对照渲染图。"
            "关键约束：不能通过修改非目标几何来获得更好的图像相似度。"
        ),
        "deliverables": ["versions", "variant_renders", "comparison_report", "lighting", "hero"],
        "images": [],
        "target_regions": ["body", "trim"],
        "non_target_regions": ["slot", "knob", "lever", "base"],
        "max_tool_calls": 44,
        "options": {
            "parts": ["material_swap", "versioning", "product_scene"],
            "part_weights": {"material_swap": 1.0, "versioning": 0.8, "product_scene": 0.8},
            "stage_gates": {"material": "material_swap", "version": "versioning"},
            "gate_thresholds": {"material": 0.5, "version": 0.5},
            "required_stages": ["inspect", "material", "deliver"],
        },
        "hard_gates": {"modification_scope_accuracy": 0.99},
    },
    "G03": {
        "task_id": "g03_mechanical_disassembly_animation",
        "asset_id": "prod_pump",
        "category": "grand_challenge",
        "difficulty": "S",
        "evaluator": "production_grand_challenge",
        "instruction": (
            "把完整的泵扫描资产拆分为独立组件，恢复合理的装配关系，生成爆炸图，"
            "并制作 10 秒的产品拆解与复原动画，检测穿插并交付渲染帧。"
        ),
        "deliverables": ["components", "connections", "disassembly_order", "explode_offsets", "animation", "frames", "blender_project"],
        "target_regions": ["housing", "cover", "bolt_a", "bolt_b", "bolt_c", "bolt_d", "seal"],
        "non_target_regions": [],
        "max_tool_calls": 48,
        "options": {
            "parts": ["assembly_structure", "assembly_relations", "product_animation"],
            "part_weights": {"assembly_structure": 1.0, "assembly_relations": 1.0, "product_animation": 1.0},
            "stage_gates": {"structure": "assembly_structure", "assembly": "assembly_relations"},
            "gate_thresholds": {"structure": 0.6, "assembly": 0.5},
            "required_stages": ["diagnose", "structure", "geometry", "deliver"],
        },
        "hard_gates": {"structure_value": 0.6},
    },
    "G04": {
        "task_id": "g04_brand_material_unification",
        "asset_id": "prod_brand_batch",
        "category": "grand_challenge",
        "difficulty": "S",
        "evaluator": "production_grand_challenge",
        "instruction": (
            "把这三个不同产品扫描资产的材料统一到给定品牌规范，确保同一类塑料、金属和橡胶在所有产品上一致，"
            "并分别输出标准电商渲染图与可复用材料库。"
        ),
        "deliverables": ["materials", "material_library", "studio_earbud", "studio_speaker", "studio_lamp", "hero"],
        "target_regions": [],
        "non_target_regions": [],
        "max_tool_calls": 48,
        "options": {
            "parts": ["material_unification", "product_scene"],
            "part_weights": {"material_unification": 1.0, "product_scene": 0.6},
            "stage_gates": {"material": "material_unification"},
            "gate_thresholds": {"material": 0.5},
            "required_stages": ["diagnose", "material", "deliver"],
        },
        "hard_gates": {"material_value": 0.5},
    },
    "G05": {
        "task_id": "g05_quality_audit_and_repair",
        "asset_id": "prod_lamp_scan",
        "category": "grand_challenge",
        "difficulty": "S",
        "evaluator": "quality_audit",
        "instruction": (
            "检查输入资产的几何、组件结构、材料和渲染问题，自动制定修复方案：先诊断、按影响优先级排序，"
            "优先修复影响质量的缺陷；不能把细天线、透明灯罩当成伪影删掉。修完后重新执行完整质量检查，"
            "把无法修复的问题写进报告，并提交修复报告。"
        ),
        "deliverables": ["issues", "priority", "fixed", "verification", "remaining", "report"],
        "target_regions": [],
        "non_target_regions": [],
        "max_tool_calls": 32,
        "hard_gates": {"structural_quality": 0.5, "production_quality": 0.6},
    },
}

#: 每个 spec 的初始相机（取资产元数据中的标准视角）。
CAMERA_VIEW = {"P01": "three_quarter", "P02": "front", "P03": "three_quarter", "P04": "front",
               "P05": "front", "P06": "front", "P07": "three_quarter", "P08": "front",
               "P09": "three_quarter", "P10": "front", "P11": "three_quarter", "P12": "front",
               "P13": "front", "P14": "three_quarter", "P15": "front", "P16": "front",
               "G01": "front", "G02": "three_quarter", "G03": "three_quarter", "G04": "front", "G05": "front"}


def _views(asset) -> dict[str, dict[str, Any]]:
    return {str(v.get("name")): v for v in (asset.metadata.extra.get("views") or [])}


def _gt_materials(asset) -> dict[str, dict[str, Any]]:
    ids = np.asarray(asset.get("material_region_ids_gt")).reshape(-1)
    names = [str(n) for n in np.asarray(asset.get("material_region_names_gt")).reshape(-1)]
    out = {}
    for k, name in enumerate(names):
        mask = ids == k
        if not mask.any():
            continue
        out[name] = {
            "albedo": [round(float(v), 3) for v in np.asarray(asset.get("albedo_gt"))[mask].mean(axis=0)],
            "roughness": round(float(np.asarray(asset.get("roughness_gt"))[mask].mean()), 3),
            "metallic": round(float(np.asarray(asset.get("metallic_gt"))[mask].mean()), 3),
            "gaussians": int(mask.sum()),
        }
    return out


def _pivots(asset) -> dict[str, list[float]]:
    pivots = (asset.metadata.extra.get("gt_graph") or {}).get("pivots") or {}
    return {name: [round(float(v), 3) for v in vec] for name, vec in pivots.items()}


def _components(asset) -> list[str]:
    return [str(c.get("name")) for c in asset.metadata.extra.get("components", [])]


def _base_task(spec_id: str) -> dict[str, Any]:
    spec = SPECS[spec_id]
    # 变体任务（``P04__noisy`` 等）的 asset_id 指向同一个 spec 的退化资产；
    # 生成任务时先用主资产取 GT，再替换 asset_id。
    base_asset_id = spec["asset_id"].split("__")[0]
    asset = build_asset(base_asset_id)
    views = _views(asset)
    camera_view = CAMERA_VIEW.get(spec_id, "front")
    camera = views.get(camera_view) or views.get("front") or {}
    lighting = {"name": "studio", "presets": list(asset.metadata.extra.get("lighting_presets") or [])}
    images = []
    for entry in spec.get("images") or []:
        images.append(f"benchmark/datasets/synthetic/3dgs/{spec['asset_id']}/{entry}")
    task_input: dict[str, Any] = {
        "instruction": spec["instruction"],
        "deliverables": spec["deliverables"],
    }
    if images:
        task_input["images"] = images
    if camera:
        task_input["camera"] = {k: v for k, v in camera.items() if k in ("position", "target", "up", "focal")}
    task_input["lighting"] = lighting
    constraints: dict[str, Any] = {
        "read_only": False,
        "target_regions": spec.get("target_regions") or [],
        "non_target_regions": spec.get("non_target_regions") or [],
        "max_tool_calls": spec.get("max_tool_calls", 24),
        "time_limit_s": spec.get("time_limit_s", spec.get("max_tool_calls", 24) * 10.0),
    }
    ground_truth: dict[str, Any] = {
        "region_keys": spec.get("target_regions") or [],
        "component_labels": np.asarray(asset.get("component_ids_gt")).reshape(-1).tolist(),
        "components": _components(asset),
        "pivots": _pivots(asset),
        "hierarchy": [list(e) for e in ((asset.metadata.extra.get("gt_graph") or {}).get("hierarchy") or [])],
        "connections": [
            [c.get("source"), c.get("target"), c.get("type")]
            for c in ((asset.metadata.extra.get("gt_graph") or {}).get("connections") or [])
        ],
        "materials": _gt_materials(asset),
        # 生产任务必须是复合的：少于 2 次工具调用不可能完成
        "min_tool_calls": 6,
    }
    if spec["evaluator"] in ("repair", "quality_audit"):
        ground_truth["true_structure_indices"] = np.flatnonzero(np.asarray(asset.get("preserve_gt")).reshape(-1)).tolist()
    completeness = asset.metadata.extra.get("completeness")
    if completeness:
        ground_truth["completeness_regions"] = completeness
    return {"asset": asset, "task_input": task_input, "constraints": constraints, "ground_truth": ground_truth}


def build_variant_task(spec_id: str, variant: str, variant_asset_id: str) -> dict[str, Any]:
    """同一 task_id 的隐藏故障变体：指令与交付物相同，只换资产与 seed。"""
    task = build_task(spec_id)
    task["task_id"] = f"{task['task_id']}_{variant}"
    task["variant"] = variant
    task["asset_id"] = variant_asset_id
    task["seed"] = int(task["seed"]) + len(variant)
    task["tags"] = sorted({*task["tags"], variant})
    return task


def _evaluation(spec_id: str, task: dict[str, Any]) -> dict[str, Any]:
    spec = SPECS[spec_id]
    options = dict(spec.get("options") or {})
    if spec["evaluator"] in ("repair", "quality_audit"):
        options.setdefault("reference_image", None)
    if spec["evaluator"] in ("material_reconstruction_production", "material_unification", "reflection_repair"):
        options.setdefault("tolerance", 0.08)
    if spec["evaluator"] == "material_swap":
        options.setdefault("variants", ["black", "white", "champagne"])
    if spec["evaluator"] == "multi_scene":
        options.setdefault("scenes", ["studio_white", "studio_dark", "outdoor"])
    if spec["evaluator"] == "product_animation":
        options.setdefault("max_collision_rate", 0.0)
    pass_threshold = float(spec.get("pass_threshold", 0.7 if spec["difficulty"] == "S" else 0.65))
    return {
        "evaluator": spec["evaluator"],
        "primary_metric": "overall",
        "pass_threshold": pass_threshold,
        "options": options,
    }


def _category_specific_gt(spec_id: str, task: dict[str, Any]) -> None:
    """按类别补齐 evaluator 需要的 GT 字段。"""
    evaluator = SPECS[spec_id]["evaluator"]
    gt = task["ground_truth"]
    if evaluator == "material_swap":
        gt["expected_material"] = dict(SPECS[spec_id]["options"]["expected_material"])
    if evaluator == "material_reconstruction_production":
        gt["material_regions"] = list(gt["materials"])
    elif evaluator == "material_swap":
        gt["design_requirements"] = [
            {"id": "shells_matte_ceramic", "param": "roughness", "value": 0.62, "scope": "target", "tolerance": 0.12},
            {"id": "shells_white", "param": "albedo", "value": [0.92, 0.90, 0.86], "scope": "target", "tolerance": 0.12},
            {"id": "keep_hinge_metal", "param": "metallic", "value": 1.0, "scope": "protected", "tolerance": 0.05},
            {"id": "keep_pads_rubber", "preserve": True, "regions": ["pad_l", "pad_r"]},
        ]
        gt["variants"] = ["black", "white", "champagne"]
        gt["target_regions"] = SPECS[spec_id]["target_regions"]
        gt["protected_regions"] = SPECS[spec_id]["non_target_regions"]
    elif evaluator == "material_unification":
        gt["brand_spec"] = {
            "black_plastic": {"roughness": 0.62, "metallic": 0.0},
            "chrome": {"roughness": 0.18, "metallic": 1.0},
            "rubber": {"roughness": 0.9, "metallic": 0.0},
        }
        gt["material_families"] = list(gt["materials"])
    elif evaluator == "reflection_repair":
        broken = np.asarray(task["asset"].get("broken_normals_gt")).reshape(-1)
        gt["broken_normals"] = broken.tolist()
        causes = {}
        if "body" in gt["components"]:
            causes["body_specular_break"] = "normal"
            causes["body_plastic_look"] = "normal"
        gt["anomaly_causes"] = causes
    elif evaluator == "assembly_relations":
        typed: dict[str, list[list[str]]] = {}
        for source, target, kind in gt.get("connections") or []:
            typed.setdefault(str(kind), []).append([source, target])
        gt["typed_connections"] = typed
        gt["observable_connections"] = sorted(typed)
        gt["disassembly_order"] = ["bolt_a", "bolt_b", "bolt_c", "bolt_d", "cover", "seal", "housing"]
        gt["explode_offsets"] = {
            "cover": [0.0, 0.0, 0.6],
            "bolt_a": [0.0, 0.0, 0.8],
            "bolt_b": [0.0, 0.0, 0.8],
            "bolt_c": [0.0, 0.0, 0.8],
            "bolt_d": [0.0, 0.0, 0.8],
            "seal": [0.0, 0.0, 0.45],
        }
        gt["expected_components"] = len(gt["components"])
    elif evaluator == "product_scene":
        gt["required_views"] = ["hero", "detail", "back"]
    elif evaluator == "multi_scene":
        gt["scenes"] = ["studio_white", "studio_dark", "outdoor"]
    elif evaluator == "delivery":
        gt["export_targets"] = ["blender", "web", "offline"]
        gt["expected_components"] = len(gt["components"])
        gt["expected_materials"] = len(gt["materials"])
        gt["required_metadata"] = ["components", "materials", "units", "up_axis"]
    elif evaluator == "product_animation":
        motions = {c["name"]: c.get("motion") for c in task["asset"].metadata.extra.get("components", [])}
        animated = [name for name, motion in motions.items() if motion not in (None, "fixed")]
        gt["animated_parts"] = animated
        gt["motion_axes"] = {
            "dial": [0.0, 0.0, 1.0],
            "lid": [1.0, 0.0, 0.0],
        }
        gt["pivots"] = {name: gt["pivots"][name] for name in animated if name in gt["pivots"]}
        gt["expected_frames"] = 3
        gt["collision_pairs"] = []
    elif evaluator == "reference_redesign":
        gt["expected_material"] = dict(SPECS[spec_id]["options"]["expected_material"])
        gt["target_regions"] = SPECS[spec_id]["target_regions"]
        gt["protected_regions"] = SPECS[spec_id]["non_target_regions"]
        gt["reference_view"] = "front"
    elif evaluator == "versioning":
        gt["versions"] = ["standard", "premium_metal", "lightweight_plastic", "retro", "limited"]
        gt["shared_materials"] = ["base", "stem"]
        gt["differential_materials"] = ["shade", "switch"]
    elif evaluator == "quality_audit":
        gt["known_issues"] = ["outliers", "ghosts", "normal_flips"]
        gt["decoy_issues"] = ["thin_antenna", "transparent_shade"]
        gt["priority_order"] = ["outliers", "normal_flips", "ghosts"]


def build_task(spec_id: str) -> dict[str, Any]:
    spec = SPECS[spec_id]
    base = _base_task(spec_id)
    task = {
        "$schema": SCHEMA,
        "task_id": spec["task_id"],
        "spec_id": spec_id,
        "category": spec["category"],
        "variant": "clean",
        "asset_id": spec["asset_id"],
        "representation": "3DGS",
        "difficulty": spec["difficulty"],
        "weight": 1.0 if spec["category"] != "grand_challenge" else 2.0,
        "version": "1.0.0",
        "evaluation_mode": "agent",
        "seed": 17,
        "tags": ["production", spec["category"], spec_id.lower()],
        "input": base["task_input"],
        "constraints": base["constraints"],
        "expected_output": {"type": "production_deliverables", "format": {"action": "finish"}},
        "evaluation": _evaluation(spec_id, base),
        "ground_truth": base["ground_truth"],
    }
    if spec["evaluator"] == "material_swap":
        task["constraints"]["expected_material"] = dict(SPECS[spec_id]["options"]["expected_material"])
    # 按类别补齐 GT：直接改 task["ground_truth"]（base 里的引用是同一个 dict）
    _category_specific_gt(spec_id, {"asset": base["asset"], "ground_truth": task["ground_truth"]})
    return task


DIRECTORY = {
    "structured": "structured", "repair": "repair", "optimization": "optimization",
    "material": "material", "scene": "scene", "engineering": "engineering",
    "creation": "creation", "grand_challenge": "grand_challenge",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    tasks_root = root / "benchmark/tasks"
    written = []
    for spec_id in SPECS:
        task = build_task(spec_id)
        category = task["category"]
        path = tasks_root / DIRECTORY.get(category, category) / f"{task['task_id']}.json"
        if args.dry_run:
            print(f"{spec_id} {task['task_id']:34s} {category:16s} {task['evaluation']['evaluator']}")
            continue
        write_json_atomic(path, task)
        written.append(path)
        print(f"wrote {path.relative_to(root)}")
    if not args.dry_run:
        print(f"{len(written)} tasks written (GT component labels are stored as full arrays)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
