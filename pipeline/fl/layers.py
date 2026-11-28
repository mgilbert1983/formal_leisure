"""Layered export: one Photoshop file per source photo.

Layer stack (bottom to top), every layer at its true position in the photo:
  Original photo                    hidden, for reference
  <member> · cutout                 untreated cutout, hidden
  <member> · value study            5-value grey map to paint from, hidden
  <member> · <direction>            one per treatment; only the first is visible
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer


def value_study(rgba: np.ndarray, values: int = 5) -> np.ndarray:
    L = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    L = cv2.bilateralFilter(L, 0, 20, max(3, max(L.shape) / 300))
    sel = rgba[..., 3] > 128
    lo, hi = np.percentile(L[sel], [2, 98])
    q = np.round(np.clip((L - lo) / max(hi - lo, 1), 0, 1) * (values - 1)) / (values - 1)
    g = (30 + q * 205).astype(np.uint8)
    return np.dstack([g, g, g, rgba[..., 3]])


def write_psd(path: Path, photo: np.ndarray, members: dict, treated: dict) -> None:
    """members: name -> (rgba, (x, y)); treated: direction -> name -> rgba."""
    h, w = photo.shape[:2]
    psd = PSDImage.new("RGB", (w, h))
    bg = PixelLayer.frompil(Image.fromarray(photo), psd, "Original photo", 0, 0)
    psd.append(bg)
    for name, (rgba, (x, y)) in members.items():
        lay = PixelLayer.frompil(Image.fromarray(rgba, "RGBA"), psd, f"{name} · cutout", y, x)
        lay.visible = False
        psd.append(lay)
        lay = PixelLayer.frompil(Image.fromarray(value_study(rgba), "RGBA"), psd, f"{name} · value study", y, x)
        lay.visible = False
        psd.append(lay)
    for i, (dname, by_member) in enumerate(treated.items()):
        for name, rgba in by_member.items():
            x, y = members[name][1]
            lay = PixelLayer.frompil(Image.fromarray(rgba, "RGBA"), psd, f"{name} · {dname}", y, x)
            lay.visible = i == 0
            psd.append(lay)
    bg.visible = False
    psd.save(str(path))
