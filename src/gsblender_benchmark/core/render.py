"""基于 numpy 的渲染后端——用于无 GPU / 无 Blender 环境下跑通完整评测闭环。

这不是一个生产级光栅化器，但它必须是**确定性、光照可分离、公开相机可配置**的，
因为 Reconstruction 类评测需要「更换光照 / 更换视角」的响应信号：

* 对 Gaussian 做 splat 投影生成可见性掩码、法线缓冲、深度缓冲；
* 以与视线夹角相关的 diffuse(mu) + specular(mu) 简化 BRDF 计算颜色，
  参数取自 ``albedo`` / ``roughness`` / ``metallic``（缺失时退回 SH DC 项）；
* 光照只通过独立的 lighting 参数进入，材质只通过 PBR 参数进入，
  因此「同材质不同光照」与「同光照不同材质」两类对照实验都能表达。

接入正式评测时用 GSBlender 的 IRGS 渲染器替换即可，只要返回同样的 payload。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .gaussian import AssetView

__all__ = ["Camera", "LightingRig", "NumpyRenderer", "RendererBackend"]

DEFAULT_RENDER_SETTINGS: dict[str, Any] = {
    "resolution": 48,
    "exposure": 1.0,
    "gamma": 2.2,
    "background": 0.0,
    "samples": 1,
}


@dataclass
class Camera:
    position: tuple[float, float, float] = (0.0, -3.0, 1.0)
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    focal: float = 1.2

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Camera:
        data = data or {}
        return cls(
            position=tuple(float(v) for v in data.get("position", cls.position)),
            target=tuple(float(v) for v in data.get("target", cls.target)),
            up=tuple(float(v) for v in data.get("up", cls.up)),
            focal=float(data.get("focal", cls.focal)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"position": list(self.position), "target": list(self.target), "up": list(self.up), "focal": self.focal}

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eye = np.asarray(self.position, dtype=np.float64)
        target = np.asarray(self.target, dtype=np.float64)
        forward = target - eye
        norm = np.linalg.norm(forward)
        forward = forward / norm if norm > 1e-12 else np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, np.asarray(self.up, dtype=np.float64))
        if np.linalg.norm(right) < 1e-9:
            right = np.cross(forward, np.array([1.0, 0.0, 0.0]))
        right = right / (np.linalg.norm(right) + 1e-12)
        true_up = np.cross(right, forward)
        return right, true_up, forward


@dataclass
class LightingRig:
    """光源定义：环境光 + 若干方向光/点光。

    ``presets`` 里的每个名字对应一组参数，测试代码与 Agent 都用名字引用，
    保证“同光照”条件下除材质外的一切完全一致。
    """

    ambient: float = 0.15
    environment: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lights: list[dict[str, Any]] = field(default_factory=list)
    hdri: str | None = None
    exposure: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> LightingRig:
        data = data or {}
        return cls(
            ambient=float(data.get("ambient", 0.15)),
            environment=tuple(float(v) for v in data.get("environment", (1.0, 1.0, 1.0))),
            lights=[dict(light) for light in data.get("lights", [])],
            hdri=data.get("hdri"),
            exposure=float(data.get("exposure", 1.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ambient": self.ambient,
            "environment": list(self.environment),
            "lights": [dict(light) for light in self.lights],
            "hdri": self.hdri,
            "exposure": self.exposure,
        }

    def incident(self, normals: np.ndarray, view: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (diffuse_irradiance, specular_irradiance, incoming_dir)。

        ``incoming_dir`` 用于计算半程向量；没有方向光时退化为视线方向。
        """
        n = normals.shape[0]
        diffuse = np.full(n, self.ambient, dtype=np.float64)
        specular = np.full(n, self.ambient * 0.25, dtype=np.float64)
        dominant = -view
        best = np.zeros(n, dtype=np.float64)
        env = np.array(self.environment, dtype=np.float64).mean()
        diffuse += 0.35 * env
        for light in self.lights:
            intensity = float(light.get("intensity", 1.0))
            ltype = light.get("type", "directional")
            if ltype == "directional":
                direction = np.asarray(light.get("direction", [0.0, 0.0, -1.0]), dtype=np.float64)
            elif ltype == "point":
                position = np.asarray(light.get("position", [0.0, 0.0, 5.0]), dtype=np.float64)
                direction = position[None, :] - np.zeros((n, 3))
                direction = -direction / (np.linalg.norm(direction, axis=1, keepdims=True) + 1e-12)
            else:  # area 光源用其方向近似
                direction = np.asarray(light.get("normal", light.get("direction", [0.0, 0.0, -1.0])), dtype=np.float64)
            if direction.ndim == 1:
                direction = np.broadcast_to(direction, (n, 3))
            incoming = -direction / (np.linalg.norm(direction, axis=1, keepdims=True) + 1e-12)
            lambert = np.clip(np.sum(normals * incoming, axis=1), 0.0, 1.0)
            diffuse += intensity * lambert
            specular += 0.8 * intensity * lambert
            better = lambert > best
            best = np.where(better, lambert, best)
            dominant = np.where(better[:, None], incoming, dominant)
        return diffuse, specular, dominant


class NumpyRenderer:
    """确定性的简化 splatting 渲染器。"""

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self.settings = {**DEFAULT_RENDER_SETTINGS, **(settings or {})}

    def __call__(
        self,
        *,
        asset: AssetView,
        camera: dict[str, Any] | None = None,
        lighting: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.render(asset, camera=camera, lighting=lighting, settings=settings)

    def render(
        self,
        asset: AssetView,
        *,
        camera: dict[str, Any] | None = None,
        lighting: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = {**self.settings, **(settings or {})}
        res = int(cfg["resolution"])
        cam = Camera.from_dict(camera)
        rig = LightingRig.from_dict(lighting)

        n = asset.count
        xyz = np.asarray(asset.get("xyz"), dtype=np.float64).reshape(n, 3)
        if n == 0:
            image = np.zeros((res, res, 3), dtype=np.float32)
            return {
                "image": image,
                "camera": cam.to_dict(),
                "lighting": rig.to_dict(),
                "render_settings": cfg,
                "visibility": np.zeros(0, dtype=bool),
                "pixel_count": 0,
            }

        right, up, forward = cam.basis()
        eye = np.asarray(cam.position, dtype=np.float64)
        rel = xyz - eye
        depth = rel @ forward
        u = (rel @ right) / (depth * cam.focal + 1e-9)
        v = (rel @ up) / (depth * cam.focal + 1e-9)

        va = np.asarray(asset.get("normal"), dtype=np.float64).reshape(n, 3) if "normal" in asset else None
        if va is None:
            # 没有法线时用「从质心指向高斯」的方向作为伪法线
            centroid = xyz.mean(axis=0)
            radial = xyz - centroid
            length = np.linalg.norm(radial, axis=1, keepdims=True) + 1e-9
            va = radial / length

        view_dir = (eye[None, :] - xyz)
        view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-12
        facing = np.sum(va * view_dir, axis=1)
        va = np.where(facing[:, None] < 0, -va, va)
        mu = np.clip(np.abs(np.sum(va * view_dir, axis=1)), 0.0, 1.0)

        diffuse_irr, specular_irr, incoming = rig.incident(va, view_dir)
        half = incoming + view_dir
        half /= np.linalg.norm(half, axis=1, keepdims=True) + 1e-12
        ndoth = np.clip(np.sum(va * half, axis=1), 0.0, 1.0)

        albedo = np.asarray(asset.get("albedo"), dtype=np.float64).reshape(n, 3) if "albedo" in asset else None
        if albedo is None:
            sh = asset.get("sh")
            if sh is not None:
                dc = np.asarray(sh, dtype=np.float64).reshape(n, -1, 3)[:, 0, :]
                albedo = np.clip(0.2820948 * dc + 0.5, 0.0, 1.0)
            else:
                albedo = np.full((n, 3), 0.5)
        roughness = np.asarray(asset.get("roughness", np.full(n, 0.5)), dtype=np.float64).reshape(n)
        metallic = np.asarray(asset.get("metallic", np.zeros(n)), dtype=np.float64).reshape(n)
        opacity = np.asarray(asset.get("opacity", np.ones(n)), dtype=np.float64).reshape(n)

        alpha = np.power(2.0, int(cfg["samples"])) * 0.00145 * 1.0
        spec_power = np.maximum(1.0, np.power(2.0, 10.0 * (1.0 - roughness)))
        spec_amount = (1.0 - roughness) ** 2
        f0 = 0.04 * (1.0 - metallic) + metallic
        fresnel = f0 + (1.0 - f0) * np.power(1.0 - mu, 5)
        diffuse_terms = albedo * diffuse_irr[:, None] * (1.0 - metallic[:, None])
        spec_terms = (
            specular_irr[:, None] * np.power(ndoth, spec_power)[:, None] * spec_amount[:, None] * fresnel[:, None]
        )
        colors = np.clip(diffuse_terms + spec_terms, 0.0, 4.0)

        inside = (depth > 1e-6) & (np.abs(u) <= 1.0) & (np.abs(v) <= 1.0)
        visibility = inside & (opacity > 0.5)

        image = np.zeros((res, res, 3), dtype=np.float64)
        weight = np.zeros((res, res), dtype=np.float64)
        if np.any(visibility):
            px = np.clip(((u[visibility] + 1.0) * 0.5 * (res - 1)).astype(int), 0, res - 1)
            py = np.clip(((1.0 - v[visibility]) * 0.5 * (res - 1)).astype(int), 0, res - 1)
            w = alpha
            for c in range(3):
                np.add.at(image[..., c], (py, px), colors[visibility, c] * w)
            np.add.at(weight, (py, px), w)
        has = weight > 1e-12
        image[has] /= weight[has][:, None]
        background = float(cfg["background"])
        image[~has] = background
        image = np.clip(image * float(cfg["exposure"]) * rig.exposure, 0.0, 1.0)
        image = np.power(image, 1.0 / float(cfg["gamma"]))
        return {
            "image": image.astype(np.float32),
            "camera": cam.to_dict(),
            "lighting": rig.to_dict(),
            "render_settings": cfg,
            "visibility": visibility,
            "pixel_count": int(has.sum()),
        }


class RendererBackend:
    """可选渲染后端封装：未安装 GSBlender 时退回 :class:`NumpyRenderer`。"""

    def __init__(self, renderer: Any = None, *, prefer_blender: bool = False) -> None:
        self._renderer = renderer
        if self._renderer is None:
            if prefer_blender:
                try:  # pragma: no cover - 仅在装有 GSBlender 时执行
                    from gsblender.render import IRGSRenderer  # type: ignore

                    self._renderer = IRGSRenderer()
                    self.name = "IRGS"
                except Exception:
                    self._renderer = NumpyRenderer()
                    self.name = "numpy"
            else:
                self._renderer = NumpyRenderer()
                self.name = "numpy"

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return self._renderer(**kwargs)

    def render(self, asset: AssetView, **kwargs: Any) -> dict[str, Any]:
        return self._renderer.render(asset, **kwargs) if hasattr(self._renderer, "render") else self._renderer(asset=asset, **kwargs)
