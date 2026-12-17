"""标准 3DGS PLY 读取：把生产资产接进 Benchmark 的内存表示。

生产资产（splatset / InteriorGS）以 INRIA 3DGS PLY 存放：属性名是 ``position``
以外的 ``x/y/z``、``f_dc_*``、``f_rest_*``、``opacity``、``scale_*``、``rot_*``，
且 ``opacity`` / ``scale`` 是 logit / log 空间。Benchmark 内部统一使用
``xyz`` + ``sh`` + 0..1 的 ``opacity`` + 线性 ``scale``，本模块只负责这层转换，
不做重采样、不改行数，保证后续按行对齐。

只支持 ``binary_little_endian`` 的 vertex 元素，这是 3DGS 生态的事实标准；
遇到 ASCII / 大端 / list 属性时显式报错，避免“读出来像资产”的静默错误。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .gaussian import AssetMetadata, GaussianAsset

__all__ = ["PlyError", "PlyHeader", "read_ply_header", "load_ply", "write_ply"]

_DTYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}

_SH_C0 = 0.28209479177387814


class PlyError(ValueError):
    """PLY 格式不受支持或数据不完整。"""


@dataclass
class PlyHeader:
    vertex_count: int
    properties: list[tuple[str, str]] = field(default_factory=list)
    format: str = "binary_little_endian"
    comments: list[str] = field(default_factory=list)
    #: 头部结束位置，便于调用方继续读顶点数据。
    data_offset: int = 0

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.properties]


def read_ply_header(path: str | Path) -> PlyHeader:
    """读取 PLY 头；不加载顶点数据。"""
    p = Path(path)
    with p.open("rb") as f:
        first = f.readline().strip()
        if first != b"ply":
            raise PlyError(f"{p}: not a PLY file (missing 'ply' magic)")
        fmt = "binary_little_endian"
        vertex_count: int | None = None
        properties: list[tuple[str, str]] = []
        comments: list[str] = []
        current: str | None = None
        while True:
            raw = f.readline()
            if not raw:
                raise PlyError(f"{p}: truncated header (missing end_header)")
            line = raw.decode("ascii", "replace").strip()
            if not line:
                continue
            parts = line.split()
            if parts[0] == "comment":
                comments.append(line[len("comment") :].strip())
            elif parts[0] == "format":
                if len(parts) < 2:
                    raise PlyError(f"{p}: malformed format line")
                fmt = parts[1]
            elif parts[0] == "element":
                if len(parts) != 3:
                    raise PlyError(f"{p}: malformed element line: {line!r}")
                current = parts[1]
                if current == "vertex":
                    vertex_count = int(parts[2])
            elif parts[0] == "property":
                if current != "vertex":
                    continue
                if len(parts) != 3 or parts[1] == "list":
                    raise PlyError(f"{p}: unsupported vertex property: {line!r}")
                dtype = _DTYPES.get(parts[1])
                if dtype is None:
                    raise PlyError(f"{p}: unsupported PLY type '{parts[1]}'")
                properties.append((parts[2], dtype))
            elif parts[0] == "end_header":
                break
        if vertex_count is None:
            raise PlyError(f"{p}: no vertex element")
        if fmt != "binary_little_endian":
            raise PlyError(f"{p}: only binary_little_endian is supported, got {fmt!r}")
        return PlyHeader(
            vertex_count=vertex_count,
            properties=properties,
            format=fmt,
            comments=comments,
            data_offset=f.tell(),
        )


def _read_vertices(path: Path, header: PlyHeader) -> np.ndarray:
    dtype = np.dtype([(name, dtype) for name, dtype in header.properties])
    expected = header.vertex_count * dtype.itemsize
    with path.open("rb") as f:
        f.seek(header.data_offset)
        raw = f.read(expected)
    if len(raw) != expected:
        raise PlyError(f"{path}: vertex data truncated ({len(raw)} of {expected} bytes)")
    return np.frombuffer(raw, dtype=dtype, count=header.vertex_count)


def _column(rows: np.ndarray, names: list[str], *, required: bool = False) -> np.ndarray | None:
    present = [name for name in names if name in rows.dtype.names]
    if not present:
        if required:
            raise PlyError(f"PLY is missing required properties: {', '.join(names)}")
        return None
    if len(present) != len(names):
        raise PlyError(f"PLY has incomplete property group: {present} of {names}")
    return np.stack([rows[name].astype(np.float32) for name in names], axis=1)


def _sorted_rest(rows: np.ndarray) -> np.ndarray | None:
    names = [name for name in rows.dtype.names if name.startswith("f_rest_")]
    if not names:
        return None
    indexed = sorted(((int(name.rsplit("_", 1)[1]), name) for name in names), key=lambda item: item[0])
    if [index for index, _ in indexed] != list(range(len(indexed))):
        raise PlyError(f"PLY f_rest properties are not contiguous: {[name for _, name in indexed][:5]}...")
    return np.stack([rows[name].astype(np.float32) for _, name in indexed], axis=1)


def _safe_exp(values: np.ndarray, *, min_value: float = 1e-8) -> np.ndarray:
    with np.errstate(over="ignore"):
        out = np.exp(values.astype(np.float64))
    return np.maximum(np.nan_to_num(out, nan=min_value, posinf=np.finfo(np.float64).max), min_value)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    out = np.empty_like(values)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def _normalize_quaternion(rotation: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(rotation, axis=1, keepdims=True)
    valid = np.isfinite(norm) & (norm > 1e-12)
    out = np.zeros_like(rotation, dtype=np.float32)
    out[valid[:, 0]] = (rotation[valid[:, 0]] / norm[valid[:, 0]]).astype(np.float32)
    out[~valid[:, 0], 0] = 1.0
    return out


def load_ply(
    path: str | Path,
    *,
    asset_id: str | None = None,
    max_gaussians: int | None = None,
    drop_nonfinite: bool = True,
    default_roughness: float = 0.5,
    default_metallic: float = 0.0,
    tier: str = "production",
) -> GaussianAsset:
    """把 3DGS PLY 读成 :class:`GaussianAsset`。

    ``f_rest`` 按 3DGS 的存储顺序还原为 ``(N, 15, 3)``，与 ``f_dc`` 拼接成
    ``(N, 16, 3)`` 的 ``sh``。缺少 PBR 参数时用常量补齐，避免评测器把“没有
    材料字段”误判成材质全黑。
    """
    p = Path(path)
    header = read_ply_header(p)
    rows = _read_vertices(p, header)
    if max_gaussians is not None and rows.size > int(max_gaussians):
        rows = rows[: int(max_gaussians)]

    xyz = _column(rows, ["x", "y", "z"], required=True)
    assert xyz is not None
    dc = _column(rows, [f"f_dc_{i}" for i in range(3)])
    rest = _sorted_rest(rows)
    if dc is None:
        sh = None
        albedo = np.full((len(rows), 3), 0.5, dtype=np.float32)
    else:
        if rest is None:
            rest = np.zeros((len(rows), 45), dtype=np.float32)
        if rest.shape[1] % 3:
            raise PlyError(f"{p}: f_rest has {rest.shape[1]} values, not divisible by 3")
        rest_3d = rest.reshape(len(rows), rest.shape[1] // 3, 3)
        sh = np.concatenate([dc[:, None, :], rest_3d], axis=1).astype(np.float32)
        albedo = np.clip(_SH_C0 * dc + 0.5, 0.0, 1.0).astype(np.float32)

    opacity = _column(rows, ["opacity"])
    scale = _column(rows, ["scale_0", "scale_1", "scale_2"])
    rotation = _column(rows, ["rot_0", "rot_1", "rot_2", "rot_3"])

    arrays: dict[str, np.ndarray] = {"xyz": xyz.astype(np.float32), "albedo": albedo}
    if sh is not None:
        arrays["sh"] = sh
    if opacity is not None:
        arrays["opacity"] = _sigmoid(opacity[:, 0]).astype(np.float32)
    if scale is not None:
        arrays["scale"] = _safe_exp(scale).astype(np.float32)
    if rotation is not None:
        arrays["rotation"] = _normalize_quaternion(rotation)
    arrays["roughness"] = np.full(len(rows), float(default_roughness), dtype=np.float32)
    arrays["metallic"] = np.full(len(rows), float(default_metallic), dtype=np.float32)

    dropped = 0
    if drop_nonfinite:
        finite = np.isfinite(arrays["xyz"]).all(axis=1)
        if not finite.all():
            dropped = int((~finite).sum())
            arrays = {key: value[finite] for key, value in arrays.items()}

    bounds = {
        "min": arrays["xyz"].min(axis=0).astype(float).tolist() if len(arrays["xyz"]) else [0.0, 0.0, 0.0],
        "max": arrays["xyz"].max(axis=0).astype(float).tolist() if len(arrays["xyz"]) else [0.0, 0.0, 0.0],
    }
    meta = AssetMetadata(
        asset_id=asset_id or p.stem,
        representation="3DGS",
        path=str(p),
        renderer="numpy",
        extra={
            "source_format": "ply",
            "source_vertex_count": header.vertex_count,
            "dropped_nonfinite": dropped,
            "sh_degree": 3 if sh is not None else 0,
            "bounds": bounds,
            "tier": tier,
            "pbr_defaults": {"roughness": default_roughness, "metallic": default_metallic},
        },
    )
    return GaussianAsset(arrays, meta)


def write_ply(path: str | Path, asset: GaussianAsset, *, asset_id: str | None = None) -> Path:
    """把资产写成标准 3DGS PLY，便于与 GSBlender 交换。

    只写 3DGS 的 SH 系数与几何；``albedo`` / ``roughness`` / ``metallic`` 是
    Benchmark 侧的 PBR 字段，不写入 PLY（PLY 没有对应属性）。
    """
    p = Path(path)
    xyz = np.asarray(asset.get("xyz"), dtype=np.float32).reshape(-1, 3)
    n = xyz.shape[0]
    sh = asset.get("sh")
    if sh is None:
        sh = np.zeros((n, 16, 3), dtype=np.float32)
        sh[:, 0, :] = (np.asarray(asset.get("albedo", np.full((n, 3), 0.5))) - 0.5) / _SH_C0
    sh = np.asarray(sh, dtype=np.float32).reshape(n, -1, 3)
    if sh.shape[1] > 16:
        sh = sh[:, :16, :]
    rest = np.zeros((n, 45), dtype=np.float32)
    available = min(45, sh[:, 1:, :].reshape(n, -1).shape[1])
    rest[:, :available] = sh[:, 1:, :].reshape(n, -1)[:, :available]
    opacity = np.asarray(asset.get("opacity", np.ones(n)), dtype=np.float64).reshape(n)
    opacity = np.clip(opacity, 1e-7, 1 - 1e-7)
    logits = np.log(opacity / (1 - opacity))
    scale = np.asarray(asset.get("scale", np.ones((n, 3))), dtype=np.float64).reshape(n, 3)
    log_scale = np.log(np.maximum(scale, 1e-30))
    rotation = np.asarray(asset.get("rotation", np.broadcast_to([1.0, 0.0, 0.0, 0.0], (n, 4))), dtype=np.float64).reshape(n, 4)
    norm = np.linalg.norm(rotation, axis=1, keepdims=True)
    rotation = np.divide(rotation, norm, out=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)), where=norm > 1e-12)

    fields = [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
    dtype = np.dtype([(name, "<f4") for name in ["x", "y", "z", *fields, "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]])
    out = np.empty(n, dtype=dtype)
    out["x"], out["y"], out["z"] = xyz.T
    for i in range(3):
        out[f"f_dc_{i}"] = sh[:, 0, i]
    for i in range(45):
        out[f"f_rest_{i}"] = rest[:, i]
    out["opacity"] = logits
    out["scale_0"], out["scale_1"], out["scale_2"] = log_scale.T
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = rotation.T

    p.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"comment benchmark asset {asset_id or asset.metadata.asset_id}",
        f"element vertex {n}",
        *(f"property float {name}" for name in dtype.names or ()),
        "end_header",
    ]
    with p.open("wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(out.tobytes())
    return p
