"""通用工具：序列化、哈希、数值容差、图像 IO、日志。

这里刻意不引入 scipy / scikit-image / torch，核心路径只依赖 numpy，
保证在无 GPU、无 Blender 的 CI 机器上也能完整跑通评测与报告。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

__all__ = [
    "get_logger",
    "json_default",
    "dumps_json",
    "load_json",
    "write_json_atomic",
    "sha256_file",
    "sha256_text",
    "sha256_json",
    "ensure_dir",
    "relpath_or_str",
    "set_global_seed",
]


def get_logger(name: str = "gsbench") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        # Windows 控制台默认是 GBK/cp1252，日志里有中文和“。”会在写入时抛
        # UnicodeEncodeError；这里显式用 UTF-8 包装 stdout，并对无法编码的字符做替换。
        stream = sys.stdout
        encoding = (getattr(stream, "encoding", None) or "").lower()
        if encoding and encoding.replace("-", "") not in ("utf8", "utf_8"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
            except (AttributeError, ValueError):  # pragma: no cover - 非常旧的 stream
                pass
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(os.environ.get("GSBENCH_LOG_LEVEL", "INFO"))
    return logger


def json_default(obj: Any) -> Any:
    """json.dumps 的兜底序列化：numpy / Path / set / 带 to_dict 的对象。"""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy 是硬依赖
        np = None

    if np is not None:
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    if isinstance(obj, (Path,)):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps_json(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(obj, indent=indent, ensure_ascii=False, default=json_default, sort_keys=False)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json_atomic(path: str | Path, obj: Any, indent: int | None = 2) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(dumps_json(obj, indent=indent))
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(dumps_json(obj, indent=None).encode("utf-8")).hexdigest()


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def relpath_or_str(path: str | Path, base: str | Path | None = None) -> str:
    path = Path(path)
    if base is None:
        return str(path)
    try:
        return path.resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return str(path)


def set_global_seed(seed: int) -> None:
    """固定 Python / numpy / torch 随机种子，并尽量固定渲染采样种子。

    只固定能固定的部分；GPU 与非确定性算子无法保证 bitwise 一致，
    评测协议里因此区分「严格确定性」与「数值容差一致性」。
    """
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:  # torch 是可选依赖
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
