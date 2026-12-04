"""指标实现的正确性测试。

每个指标都用手算可得的小例子验证，避免「看起来在跑但定义错了」。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gsblender_benchmark.evaluators.metrics import (
    MetricUnavailable,
    aggregate,
    attribute_estimation_error,
    bbox_iou_3d,
    boundary_f1,
    confidence_interval,
    f1,
    image_mae,
    lpips_distance,
    material_mae,
    material_rmse,
    object_count_accuracy,
    observation_coverage,
    operation_success_rate,
    precision,
    psnr,
    recall,
    recovery_success_rate,
    region_iou,
    ssim,
    target_modification_recall,
    task_completion_rate,
    unintended_modification_rate,
    view_efficiency,
)


def test_region_iou_definition():
    pred = np.array([1, 1, 0, 0], dtype=bool)
    gt = np.array([1, 0, 1, 0], dtype=bool)
    assert region_iou(pred, gt) == pytest.approx(1 / 3)


def test_region_iou_empty_edge_cases():
    empty = np.zeros(4, dtype=bool)
    full = np.ones(4, dtype=bool)
    assert region_iou(empty, empty) == 1.0
    assert region_iou(empty, full) == 0.0


def test_precision_recall_f1_hand_computed():
    pred = np.array([1, 1, 1, 0, 0], dtype=bool)
    gt = np.array([1, 1, 0, 1, 0], dtype=bool)
    assert precision(pred, gt) == pytest.approx(2 / 3)
    assert recall(pred, gt) == pytest.approx(2 / 3)
    assert f1(pred, gt) == pytest.approx(2 / 3)


def test_precision_when_nothing_selected():
    pred = np.zeros(3, dtype=bool)
    gt = np.array([1, 0, 0], dtype=bool)
    assert precision(pred, gt) == 0.0
    assert recall(pred, gt) == 0.0


def test_precision_with_boolean_masks():
    pred_bool = np.array([1, 0, 1, 0], dtype=bool)
    gt_bool = np.array([1, 0, 0, 1], dtype=bool)
    assert precision(pred_bool, gt_bool) == pytest.approx(0.5)
    assert recall(pred_bool, gt_bool) == pytest.approx(0.5)


def test_bbox_iou_3d_identical_and_disjoint():
    box = [0, 0, 0, 1, 1, 1]
    assert bbox_iou_3d(box, box) == pytest.approx(1.0)
    assert bbox_iou_3d(box, [2, 2, 2, 3, 3, 3]) == 0.0
    # 交集体积 1，并集体积 8 + 8 - 1 = 15
    assert bbox_iou_3d([0, 0, 0, 2, 2, 2], [1, 1, 1, 3, 3, 3]) == pytest.approx(1 / 15)


def test_object_count_accuracy():
    assert object_count_accuracy(5, 5) == 1.0
    assert object_count_accuracy(4, 5) == pytest.approx(0.8)
    assert object_count_accuracy(0, 0) == 1.0


def test_material_mae_per_parameter_not_mixed():
    pred = {"albedo": np.array([[0.5, 0.5, 0.5]]), "roughness": np.array([0.5]), "metallic": np.array([0.5])}
    gt = {"albedo": np.array([[0.6, 0.4, 0.5]]), "roughness": np.array([0.9]), "metallic": np.array([0.0])}
    result = material_mae(pred, gt)
    assert result["albedo"] == pytest.approx(0.2 / 3)  # mean(|0.5-0.6|, |0.5-0.4|, 0)
    assert result["roughness"] == pytest.approx(0.4)
    assert result["metallic"] == pytest.approx(0.5)
    assert result["albedo_rgb"] == pytest.approx([0.1, 0.1, 0.0], abs=1e-6)
    # 绝不能给出跨参数的单一 MAE
    assert "mae" not in result


def test_material_mae_single_param_with_mask():
    pred = np.array([0.0, 1.0])
    gt = np.array([1.0, 1.0])
    value = material_mae(pred, gt, param="roughness", mask=np.array([True, False]))
    assert value == pytest.approx(1.0)


def test_material_rmse_matches_manual():
    pred = {"roughness": np.array([0.0, 0.0]), "metallic": np.array([0.0, 0.0])}
    gt = {"roughness": np.array([1.0, 0.0]), "metallic": np.array([1.0, 0.0])}
    out = material_rmse(pred, gt)
    assert out["rmse"] == pytest.approx(math.sqrt((1 + 0 + 1 + 0) / 4))
    assert out["per_param"]["roughness"] == pytest.approx(math.sqrt(0.5))


def test_material_mae_requires_common_parameters():
    with pytest.raises(MetricUnavailable):
        material_mae({"roughness": np.array([0.5])}, {"albedo": np.array([[1.0, 1.0, 1.0]])})


def test_umr_and_target_recall():
    changed = np.array([1, 1, 0, 0, 1], dtype=bool)
    non_target = np.array([0, 1, 1, 1, 0], dtype=bool)
    target = np.array([1, 0, 0, 0, 1], dtype=bool)
    assert unintended_modification_rate(changed, non_target) == pytest.approx(1 / 3)
    assert target_modification_recall(changed, target) == 1.0


def test_umr_zero_non_target_denominator():
    assert unintended_modification_rate(np.ones(3, dtype=bool), np.zeros(3, dtype=bool)) == 0.0


def test_rate_metrics():
    assert operation_success_rate(3, 4) == pytest.approx(0.75)
    assert operation_success_rate(0, 0) == 1.0
    assert task_completion_rate(2, 4) == pytest.approx(0.5)
    assert recovery_success_rate(1, 2) == pytest.approx(0.5)
    assert math.isnan(recovery_success_rate(0, 0))


def test_psnr_values():
    a = np.zeros((4, 4, 3))
    assert psnr(a, a) == float("inf")
    b = np.ones((4, 4, 3))
    assert psnr(a, b) == pytest.approx(0.0)
    c = np.full((4, 4, 3), 0.5)
    assert psnr(a, c) == pytest.approx(10 * math.log10(1 / 0.25))


def test_psnr_with_mask_ignores_background():
    a = np.zeros((2, 2, 3))
    b = np.zeros((2, 2, 3))
    b[1, 1] = 1.0
    mask = np.array([[True, True], [True, False]])
    assert psnr(a, b, mask=mask) == float("inf")


def test_ssim_identical_and_different():
    a = np.random.default_rng(0).random((16, 16, 3))
    assert ssim(a, a) == pytest.approx(1.0)
    b = np.flipud(a)
    assert ssim(a, b) < 1.0


def test_ssim_small_images_use_global_statistics():
    a = np.full((3, 3), 0.5)
    assert ssim(a, a) == pytest.approx(1.0)


def test_lpips_reports_missing_dependency():
    with pytest.raises(MetricUnavailable):
        lpips_distance(np.zeros((4, 4, 3)), np.zeros((4, 4, 3)))


def test_image_mae():
    a = np.zeros((2, 2))
    b = np.full((2, 2), 0.5)
    assert image_mae(a, b) == pytest.approx(0.5)


def test_attribute_estimation_error():
    assert attribute_estimation_error([1.0, 2.0], [2.0, 2.0]) == pytest.approx(0.5)


def test_boundary_f1_requires_coordinates():
    pred = np.array([1, 1, 0, 0], dtype=bool)
    gt = np.array([1, 0, 0, 0], dtype=bool)
    with pytest.raises(ValueError):
        boundary_f1(pred, gt)


def test_boundary_f1_perfect_and_shifted():
    # 规则栅格：边界是确定的
    grid = np.stack(np.meshgrid(np.arange(20), np.arange(20), indexing="ij"), axis=-1).reshape(-1, 2).astype(float)
    gt = (np.arange(400) % 20) < 10  # 左半边
    shifted = (np.arange(400) % 20) < 14  # 更宽的区域，边界右移
    perfect = boundary_f1(gt, gt, grid, tolerance=1e-6)
    assert perfect > 0.95
    partial = boundary_f1(shifted, gt, grid, tolerance=1e-6)
    assert partial < perfect
    far = np.isin(np.arange(400) % 20, [18, 19])  # 与 GT 边界相隔很远
    assert boundary_f1(far, gt, grid, tolerance=1.5) < 0.6


def test_confidence_interval_known_values():
    values = [1.0, 2.0, 3.0, 4.0]
    ci = confidence_interval(values)
    assert ci["n"] == 4
    assert ci["mean"] == pytest.approx(2.5)
    assert ci["std"] == pytest.approx(np.std(values, ddof=1))
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"]
    assert ci["insufficient"] is False


def test_confidence_interval_single_sample():
    ci = confidence_interval([0.5])
    assert ci["mean"] == 0.5
    assert ci["insufficient"] is True
    assert ci["ci_low"] is None


def test_confidence_interval_ignores_nan():
    ci = confidence_interval([1.0, float("nan"), 3.0])
    assert ci["n"] == 2


def test_aggregate_weighted_and_ci():
    stats = aggregate([0.0, 1.0], weights=[3.0, 1.0])
    assert stats["weighted_mean"] == pytest.approx(0.25)
    assert stats["mean"] == pytest.approx(0.5)
    assert stats["n"] == 2


def test_observation_coverage_bins():
    directions = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    assert observation_coverage(directions, n_bins=2) == pytest.approx(1 / 4)
    assert observation_coverage([[0, 0, 1], [0, 0, -1]], n_bins=2) == pytest.approx(0.5)


def test_view_efficiency_formula():
    assert view_efficiency(information_gain=0.4, observations=4) == pytest.approx(0.1)
    assert view_efficiency(information_gain=1.0, observations=0) == 0.0
    capped = view_efficiency(information_gain=1.0, observations=1, reference_observations=4)
    assert capped == 1.0
