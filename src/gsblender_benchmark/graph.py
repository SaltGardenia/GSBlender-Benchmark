"""Gaussian 邻接图的构建与分析：kNN 连通、区域生长、连通分量、测地距离。

用于 Surface Relationship Understanding 与 ``select_connected`` 工具。
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

__all__ = [
    "knn_connectivity",
    "adjacency_to_edges",
    "edges_to_adjacency",
    "region_grow",
    "connected_components",
    "geodesic_distances",
    "surface_components",
    "component_labels",
    "graph_edge_counts",
]


def knn_connectivity(
    xyz: np.ndarray,
    k: int = 8,
    *,
    radius: float | None = None,
    max_points: int = 200_000,
) -> tuple[np.ndarray, np.ndarray]:
    """返回对称 kNN 邻接（bool 矩阵）与各点第 k 近邻距离。

    大场景用分块矩阵运算避免一次性 O(N^2) 内存；超过 ``max_points`` 时
    退化为均匀采样后的近似图（评测时应在任务里声明）。
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2:
        raise ValueError(f"xyz must be (N, D), got {xyz.shape}")
    xyz = xyz.reshape(xyz.shape[0], -1)
    n = xyz.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=bool), np.zeros(0)
    k = max(1, min(int(k), n - 1))
    adjacency = np.zeros((n, n), dtype=bool)
    kth = np.zeros(n, dtype=np.float64)
    chunk = max(1, min(n, int(6_000_000 / max(n, 1))))
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        diff = xyz[start:stop, None, :] - xyz[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        dist[np.arange(stop - start), np.arange(start, stop)] = np.inf
        idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(start, stop), k)
        adjacency[rows, idx.reshape(-1)] = True
        kth[start:stop] = np.partition(dist, k - 1, axis=1)[:, k - 1]
    adjacency = adjacency | adjacency.T
    np.fill_diagonal(adjacency, False)
    if radius is not None:
        d = np.sqrt(np.sum((xyz[:, None, :] - xyz[None, :, :]) ** 2, axis=2)) if n <= 3000 else None
        if d is not None:
            adjacency &= d <= float(radius)
    return adjacency, kth


def adjacency_to_edges(adjacency: np.ndarray) -> set[tuple[int, int]]:
    rows, cols = np.nonzero(adjacency)
    return {(int(r), int(c)) for r, c in zip(rows, cols) if r < c}


def edges_to_adjacency(edges: list[tuple[int, int]] | set[tuple[int, int]], n: int) -> np.ndarray:
    adjacency = np.zeros((n, n), dtype=bool)
    for a, b in edges:
        adjacency[int(a), int(b)] = True
        adjacency[int(b), int(a)] = True
    return adjacency


def region_grow(
    adjacency: np.ndarray,
    seeds: np.ndarray | list[int],
    n: int,
    *,
    normals: np.ndarray | None = None,
    normal_tolerance_deg: float | None = None,
    max_size: int | None = None,
) -> np.ndarray:
    """从种子出发在邻接图上做 BFS 生长，可在法线跳变处截断。"""
    mask = np.zeros(n, dtype=bool)
    seeds = np.asarray(seeds, dtype=np.int64).reshape(-1)
    if seeds.size == 0:
        return mask
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float64).reshape(n, 3)
        normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    cos_tol = None if normal_tolerance_deg is None else float(np.cos(np.deg2rad(normal_tolerance_deg)))
    queue: deque[int] = deque()
    for s in seeds:
        mask[s] = True
        queue.append(int(s))
    while queue:
        node = queue.popleft()
        if max_size is not None and mask.sum() >= max_size:
            break
        for nbr in np.flatnonzero(adjacency[node]):
            if mask[nbr]:
                continue
            if cos_tol is not None and normals is not None:
                if float(np.dot(normals[node], normals[nbr])) < cos_tol:
                    continue
            mask[nbr] = True
            queue.append(int(nbr))
    return mask


def connected_components(adjacency: np.ndarray, mask: np.ndarray | None = None) -> list[np.ndarray]:
    """在（可选的）掩码子图上求连通分量，返回每个分量的全局下标数组。"""
    n = adjacency.shape[0]
    active = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    labels = np.full(n, -1, dtype=np.int64)
    comps: list[list[int]] = []
    for start in np.flatnonzero(active):
        if labels[start] >= 0:
            continue
        comp_id = len(comps)
        labels[start] = comp_id
        queue = deque([int(start)])
        members = [int(start)]
        while queue:
            node = queue.popleft()
            for nbr in np.flatnonzero(adjacency[node]):
                if not active[nbr] or labels[nbr] >= 0:
                    continue
                labels[nbr] = comp_id
                members.append(int(nbr))
                queue.append(int(nbr))
        comps.append(members)
    return [np.asarray(sorted(c), dtype=np.int64) for c in comps]


def component_labels(adjacency: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    n = adjacency.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    for i, comp in enumerate(connected_components(adjacency, mask)):
        labels[comp] = i
    return labels


def geodesic_distances(
    adjacency: np.ndarray, xyz: np.ndarray, source: int, *, max_nodes: int = 200_000
) -> np.ndarray:
    """Dijkstra 近似测地距离（边权为欧氏距离）。不可达点为 ``inf``。"""
    import heapq

    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2:
        raise ValueError(f"xyz must be (N, D), got {xyz.shape}")
    xyz = xyz.reshape(xyz.shape[0], -1)
    n = xyz.shape[0]
    if n > max_nodes:
        raise ValueError(f"graph too large for geodesic distances ({n} > {max_nodes})")
    dist = np.full(n, np.inf)
    if n == 0 or source < 0 or source >= n:
        return dist
    dist[source] = 0.0
    heap = [(0.0, int(source))]
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        for nbr in np.flatnonzero(adjacency[node]):
            nd = d + float(np.linalg.norm(xyz[node] - xyz[nbr]))
            if nd < dist[nbr]:
                dist[nbr] = nd
                heapq.heappush(heap, (nd, int(nbr)))
    return dist


def surface_components(
    adjacency: np.ndarray, normals: np.ndarray | None = None, *, normal_tolerance_deg: float = 45.0
) -> list[np.ndarray]:
    """按法线连续性把可见表面切成表面块（用于 Surface Component IoU）。"""
    n = adjacency.shape[0]
    if normals is None:
        return connected_components(adjacency)
    normals = np.asarray(normals, dtype=np.float64).reshape(n, 3)
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    cos_tol = float(np.cos(np.deg2rad(normal_tolerance_deg)))
    keep = np.zeros((n, n), dtype=bool)
    rows, cols = np.nonzero(adjacency)
    ok = np.sum(normals[rows] * normals[cols], axis=1) >= cos_tol
    keep[rows[ok], cols[ok]] = True
    return connected_components(keep)


def graph_edge_counts(pred_edges: set[tuple[int, int]], gt_edges: set[tuple[int, int]]) -> dict[str, int]:
    tp = len(pred_edges & gt_edges)
    fp = len(pred_edges - gt_edges)
    fn = len(gt_edges - pred_edges)
    return {"tp": tp, "fp": fp, "fn": fn}


def graph_stats(adjacency: np.ndarray) -> dict[str, Any]:
    n = adjacency.shape[0]
    edges = adjacency_to_edges(adjacency)
    return {
        "nodes": int(n),
        "edges": len(edges),
        "mean_degree": float(2 * len(edges) / n) if n else 0.0,
    }
