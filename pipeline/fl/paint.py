"""Gouache paint stage.

Turns a photo surface into something that reads as opaque, matte gouache:
  brush     – generalized Kuwahara filter: flattens texture into brush-sized
              patches of solid color while keeping edges hard
  planes    – soft value banding: gouache is painted in a few flat values,
              not continuous photographic gradients
  lines     – optional thin ink contour (Gulacy / Steranko comic painting)
  texture   – matte paper tooth and faint directional stroke grain
All sizes scale with the image, so a 800px and a 4000px source paint alike.
"""
from __future__ import annotations

import cv2
import numpy as np


def _scale(img) -> float:
    return max(img.shape[:2]) / 2000.0


def _sector_kernels(radius: int, n: int = 8) -> list[np.ndarray]:
    """Smooth, overlapping pie-slice kernels (Papari et al. generalized Kuwahara)."""
    size = 2 * radius + 1
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
    ang = np.arctan2(y, x)
    rad = np.hypot(x, y)
    gauss = np.exp(-(rad ** 2) / (2 * (radius / 2.0) ** 2)) * (rad <= radius)
    ks = []
    for i in range(n):
        c = 2 * np.pi * i / n
        d = np.angle(np.exp(1j * (ang - c)))
        w = np.clip(np.cos(d * n / 2), 0, None) ** 2 * (np.abs(d) < np.pi / n * 1.5)
        k = (w * gauss).astype(np.float32)
        k[radius, radius] = max(k.max() * 0.5, 1e-3)  # never an empty sector
        ks.append(k / k.sum())
    return ks


def kuwahara(rgb: np.ndarray, radius: int, q: float = 8.0) -> np.ndarray:
    """Eight-sector generalized Kuwahara: flattens texture into brush-like
    patches with round, stroke-shaped boundaries (no square blocks)."""
    if radius < 1:
        return rgb
    f = rgb.astype(np.float32) / 255.0
    lum = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    num = np.zeros_like(f)
    den = np.zeros(lum.shape, np.float32)
    for k in _sector_kernels(radius):
        m = cv2.filter2D(f, -1, k, borderType=cv2.BORDER_REFLECT)
        ml = cv2.filter2D(lum, -1, k, borderType=cv2.BORDER_REFLECT)
        ml2 = cv2.filter2D(lum * lum, -1, k, borderType=cv2.BORDER_REFLECT)
        var = np.maximum(ml2 - ml * ml, 0) + 1e-4
        w = var ** (-q / 2)
        num += m * w[..., None]
        den += w
    return np.clip(num / den[..., None] * 255, 0, 255).astype(np.uint8)


def brush(rgb: np.ndarray, p: dict) -> np.ndarray:
    s = _scale(rgb)
    r = int(round(p.get("brush", 0) * s))
    if r < 1:
        return rgb
    out = kuwahara(rgb, r)
    if p.get("brush_passes", 2) > 1:
        out = kuwahara(out, max(1, r // 2))  # finer pass softens block shapes
    d = p.get("detail", 0.0)
    if d > 0:
        # Paint back fine structure (eyelashes, hair strands, fabric weave,
        # stubble) that the brush flattened. Fine detail only: the big shapes
        # stay painted.
        f = rgb.astype(np.float32)
        sig = 1.2 * s + 0.5
        hi = f - cv2.GaussianBlur(f, (0, 0), sig)
        mid = cv2.GaussianBlur(f, (0, 0), sig) - cv2.GaussianBlur(f, (0, 0), sig * 4)
        out = out.astype(np.float32) + d * hi + 0.5 * d * (mid - (cv2.GaussianBlur(out.astype(np.float32), (0, 0), sig) - cv2.GaussianBlur(out.astype(np.float32), (0, 0), sig * 4)))
        out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def planes(L: np.ndarray, alpha: np.ndarray, p: dict) -> np.ndarray:
    """Soft-quantize lightness into N painted value planes."""
    n = p.get("values", 0)
    if not n:
        return L
    strength = p.get("value_strength", 0.6)
    sel = alpha > 0.5
    lo, hi = np.percentile(L[sel], [1, 99])
    sig = p.get("value_shape", 3.0) * max(L.shape) / 2000.0
    Ls = cv2.bilateralFilter(L.astype(np.float32), 0, 12, sig * 3) if sig > 0 else L
    detail = L - Ls
    t = np.clip((Ls - lo) / max(hi - lo, 1), 0, 1) * (n - 1)
    base = np.floor(t)
    frac = t - base
    edge = p.get("value_edge", 0.15)  # width of the soft transition between planes
    frac = np.clip((frac - 0.5) / max(edge, 1e-3) + 0.5, 0, 1)
    q = (base + frac * frac * (3 - 2 * frac)) / (n - 1)
    Lq = lo + q * (hi - lo)
    return L * (1 - strength) + (Lq + 0.35 * detail) * strength


def ink_lines(L: np.ndarray, p: dict) -> np.ndarray:
    """XDoG line mask in [0,1] (1 = line)."""
    amt = p.get("lines", 0)
    if amt <= 0:
        return np.zeros_like(L)
    s = _scale(L)
    sig = 1.2 * s + 0.4
    g1 = cv2.GaussianBlur(L, (0, 0), sig)
    g2 = cv2.GaussianBlur(L, (0, 0), sig * 1.6)
    dog = g1 - 0.98 * g2
    line = 1 - np.clip(1 + np.tanh(40 * (dog / 100 + 0.012)), 0, 1)
    line = cv2.GaussianBlur(line.astype(np.float32), (0, 0), 0.5 * s + 0.3)
    return np.clip(line, 0, 1) * amt


def texture(shape, p: dict, seed: int = 11) -> np.ndarray:
    """Matte paper tooth + diagonal stroke grain, zero-mean, in L* units."""
    amt = p.get("texture", 0)
    if amt <= 0:
        return np.zeros(shape, np.float32)
    rng = np.random.default_rng(seed)
    h, w = shape
    s = max(h, w) / 2000.0
    tooth = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), 0.8 * s + 0.3)
    stroke = rng.normal(0, 1, shape).astype(np.float32)
    k = int(18 * s) | 1
    kern = np.zeros((k, k), np.float32)
    cv2.line(kern, (0, k - 1), (k - 1, 0), 1.0, 1)  # 45 degree strokes
    stroke = cv2.filter2D(stroke, -1, kern / kern.sum())
    stroke = stroke / (stroke.std() + 1e-6)
    blotch = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), 25 * s + 1)
    blotch = blotch / (blotch.std() + 1e-6)
    return (0.45 * tooth + 0.35 * stroke + 0.2 * blotch) * amt * 100
