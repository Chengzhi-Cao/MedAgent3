"""
utils/helpers.py  —  Shared Utilities for MedSpaceAgent
========================================================
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a named logger with consistent formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s  %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def load_image(
    path: Union[str, Path],
    target_size: Optional[Tuple[int, int]] = None,
    keep_ratio: bool = True,
) -> Image.Image:
    """Load an image from disk and optionally resize it."""
    img = Image.open(path).convert("RGB")
    if target_size is not None:
        if keep_ratio:
            img.thumbnail(target_size, Image.LANCZOS)
        else:
            img = img.resize(target_size, Image.LANCZOS)
    return img


def image_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image to a base64 string (for embedding in JSON / prompts)."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def image_to_data_uri(img: Image.Image, fmt: str = "PNG") -> str:
    """Return a data URI string suitable for HTML <img> src."""
    b64 = image_to_base64(img, fmt)
    mime = f"image/{fmt.lower()}"
    return f"data:{mime};base64,{b64}"


def normalize_bbox(
    bbox: Union[List[float], Tuple[float, ...]],
    image_width: int,
    image_height: int,
) -> Tuple[float, float, float, float]:
    """Normalise an absolute pixel bounding box to [0, 1] coordinates.

    Accepts both (x1, y1, x2, y2) and (x, y, w, h) formats; output is always
    (x1_n, y1_n, x2_n, y2_n) in normalised [0,1] coordinates.
    """
    if len(bbox) != 4:
        raise ValueError(f"Expected 4-element bbox, got {len(bbox)}: {bbox}")
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    # heuristic: if x2 <= x1 or y2 <= y1 it's (x, y, w, h)
    if x2 <= x1 or y2 <= y1:
        x2, y2 = x1 + x2, y1 + y2
    W, H = max(image_width, 1), max(image_height, 1)
    return (
        max(0.0, min(1.0, x1 / W)),
        max(0.0, min(1.0, y1 / H)),
        max(0.0, min(1.0, x2 / W)),
        max(0.0, min(1.0, y2 / H)),
    )


def bbox_area(bbox: Union[List[float], Tuple[float, ...]]) -> float:
    """Return the area of an absolute (x1,y1,x2,y2) bounding box."""
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(
    box_a: Union[List[float], Tuple[float, ...]],
    box_b: Union[List[float], Tuple[float, ...]],
) -> float:
    """Compute intersection-over-union for two (x1,y1,x2,y2) bounding boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    union = bbox_area(box_a) + bbox_area(box_b) - inter
    return inter / max(union, 1e-6)


# ---------------------------------------------------------------------------
# Mask utilities
# ---------------------------------------------------------------------------

def mask_to_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) tight bounding box of a binary mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return (0, 0, 0, 0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return (int(cmin), int(rmin), int(cmax), int(rmax))


def mask_centroid(mask: np.ndarray) -> Tuple[float, float]:
    """Return (cx, cy) centroid of a binary mask."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        h, w = mask.shape
        return float(w) / 2, float(h) / 2
    return float(xs.mean()), float(ys.mean())


# ---------------------------------------------------------------------------
# JSON / config helpers
# ---------------------------------------------------------------------------

def deep_update(base: dict, override: dict) -> dict:
    """Recursively merge `override` into `base`, returning a new dict."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = deep_update(result[key], val)
        else:
            result[key] = val
    return result


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> None:
    """Write an object to a JSON file, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(path: Union[str, Path]) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Text / answer helpers
# ---------------------------------------------------------------------------

def normalize_answer(text: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_yes_no(text: str) -> Optional[str]:
    """Return 'yes' or 'no' if the answer is a closed yes/no question."""
    t = normalize_answer(text)
    if re.search(r"\byes\b", t):
        return "yes"
    if re.search(r"\bno\b", t):
        return "no"
    return None


def truncate_text(text: str, max_chars: int = 256, suffix: str = "...") -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars - len(suffix)] + suffix


# ---------------------------------------------------------------------------
# File system helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def file_hash(path: Union[str, Path], algorithm: str = "md5") -> str:
    """Compute the hash of a file."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_images(
    root: Union[str, Path],
    extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tiff"),
) -> List[Path]:
    """Recursively find all image files under a directory."""
    root = Path(root)
    return sorted(p for ext in extensions for p in root.rglob(f"*{ext}"))


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

class Timer:
    """Simple context-manager timer."""

    def __init__(self, name: str = ""):
        self.name    = name
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start
        if self.name:
            print(f"[Timer] {self.name}: {self.elapsed:.3f}s")


# ---------------------------------------------------------------------------
# Format / display
# ---------------------------------------------------------------------------

def pretty_metrics(metrics: Dict[str, float], title: str = "Metrics") -> str:
    """Return a neatly formatted string of metric name/value pairs."""
    lines = [f"\n{'='*52}", f" {title}", f"{'='*52}"]
    for k, v in sorted(metrics.items()):
        lines.append(f"  {k:<35s}  {v:.4f}")
    lines.append("="*52)
    return "\n".join(lines)


def print_metrics(metrics: Dict[str, float], title: str = "Metrics") -> None:
    print(pretty_metrics(metrics, title))
