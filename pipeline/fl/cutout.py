"""Stage 1: cut subjects out of their photos.

Produces a full-resolution RGBA image per source and per member.
The segmentation model runs at its native size (1024px); the mask is then
upscaled and edge-refined against the full-resolution photo with a guided
filter, so hair and fabric edges follow the real image.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Which segmentation model each asset category uses. Props need a general
# object model; people use the portrait model, which ignores cars/backdrops.
MODEL_FOR_CATEGORY = {
    "band": "birefnet-portrait",
    "character": "birefnet-portrait",
    "prop": "birefnet-general",
}

# Longest side we work at. 4000px covers a 12in LP at 300dpi with room to crop.
MAX_SIDE = 4000

_sessions: dict[str, object] = {}


def _session(model: str):
    if model not in _sessions:
        from rembg import new_session  # heavy import, only when needed

        _sessions.clear()  # keep one model in memory at a time
        _sessions[model] = new_session(model)
    return _sessions[model]


def _box_px(box, w, h):
    l, t, r, b = box
    return int(l * w), int(t * h), int(round(r * w)), int(round(b * h))


def apply_cleanup(rgb: np.ndarray, steps: list[dict]) -> np.ndarray:
    out = rgb.copy()
    h, w = out.shape[:2]
    for step in steps or []:
        if step["type"] == "inpaint_bright":
            x0, y0, x1, y1 = _box_px(step["box"], w, h)
            region = out[y0:y1, x0:x1]
            lum = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
            m = (lum > step.get("threshold", 120)).astype(np.uint8) * 255
            m = cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=2)
            out[y0:y1, x0:x1] = cv2.inpaint(region, m, 7, cv2.INPAINT_TELEA)
        else:
            raise ValueError(f"unknown cleanup step {step['type']}")
    return out


def _guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Fast grey-guide guided filter (He et al.)."""
    I = guide.astype(np.float32)
    p = src.astype(np.float32)
    k = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.blur(I, k)
    mean_p = cv2.blur(p, k)
    cov_Ip = cv2.blur(I * p, k) - mean_I * mean_p
    var_I = cv2.blur(I * I, k) - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.blur(a, k) * I + cv2.blur(b, k)


def _model_mask(small: np.ndarray, model: str) -> np.ndarray:
    from rembg import remove

    return np.asarray(remove(Image.fromarray(small), session=_session(model), only_mask=True))


def segment(rgb: np.ndarray, model: str) -> np.ndarray:
    """Return a float32 alpha in [0,1] at the photo's full resolution."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    h, w = rgb.shape[:2]
    small = Image.fromarray(rgb)
    small.thumbnail((2048, 2048), Image.LANCZOS)
    # The model runs in a throwaway process: BiRefNet's CPU memory is only
    # fully released when its process exits, and several photos in a row
    # otherwise run out of memory.
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        m = ex.submit(_model_mask, np.asarray(small), model).result()
    alpha = np.asarray(m, dtype=np.float32) / 255.0
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_CUBIC)
    # Edge refinement against the full-res photo, only in the uncertain band.
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    r = max(2, int(max(w, h) / 1000))
    refined = _guided_filter(grey, alpha, r, 1e-4)
    band = cv2.dilate((alpha > 0.02).astype(np.uint8), np.ones((9, 9), np.uint8)) & \
        cv2.dilate((alpha < 0.98).astype(np.uint8), np.ones((9, 9), np.uint8))
    alpha = np.where(band > 0, refined, alpha)
    return np.clip(alpha, 0, 1)


def _keep_largest(alpha: np.ndarray, min_frac: float = 0.15) -> np.ndarray:
    """Drop stray specks: keep components at least min_frac of the largest."""
    solid = (alpha > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(solid, 8)
    if n <= 2:
        return alpha
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= areas.max() * min_frac
    keepmask = keep[lab].astype(np.uint8)
    keepmask = cv2.dilate(keepmask, np.ones((15, 15), np.uint8))
    return alpha * keepmask


def cut_source(src: dict, root: Path, cache: Path) -> tuple[np.ndarray, dict]:
    """Cut one manifest source.

    Returns (photo, cuts): the cleaned full photo, and name -> (RGBA crop, (x, y))
    where (x, y) is the crop's position in the photo, for layered export."""
    path = root / src["file"]
    im = Image.open(path).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)  # working-resolution cap
    rgb = np.asarray(im)
    rgb = apply_cleanup(rgb, src.get("cleanup"))
    h, w = rgb.shape[:2]

    cache.mkdir(parents=True, exist_ok=True)
    mpath = cache / f"{src['id']}.mask.png"
    model = MODEL_FOR_CATEGORY[src["category"]]
    if mpath.exists() and os.path.getmtime(mpath) > os.path.getmtime(path):
        alpha = np.asarray(Image.open(mpath), dtype=np.float32) / 255.0
    else:
        alpha = segment(rgb, model)
        Image.fromarray((alpha * 255).astype(np.uint8)).save(mpath)

    for box in src.get("exclude", []):
        x0, y0, x1, y1 = _box_px(box, w, h)
        alpha[y0:y1, x0:x1] = 0

    out = {"_group": _crop_rgba(rgb, _keep_largest(alpha))}
    for mem in src.get("members", []):
        x0, y0, x1, y1 = _box_px(mem["box"], w, h)
        a = np.zeros_like(alpha)
        a[y0:y1, x0:x1] = alpha[y0:y1, x0:x1]
        out[mem["name"]] = _crop_rgba(rgb, _keep_largest(a))
    return rgb, out


def _crop_rgba(rgb: np.ndarray, alpha: np.ndarray, pad: int = 24) -> np.ndarray:
    ys, xs = np.where(alpha > 0.02)
    if len(xs) == 0:
        raise ValueError("empty mask")
    h, w = alpha.shape
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
    a = (alpha[y0:y1, x0:x1] * 255).astype(np.uint8)[..., None]
    return np.concatenate([rgb[y0:y1, x0:x1], a], axis=2), (int(x0), int(y0))
