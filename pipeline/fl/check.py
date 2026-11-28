"""Stage 3: measure a graded image against the hard limits in palette.yaml."""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2lab

from .spec import Spec


def check(rgba: np.ndarray, spec: Spec) -> dict:
    lim = spec.limits
    sel = rgba[..., 3] > 128
    lab = rgb2lab(rgba[..., :3][sel].astype(np.float32) / 255.0)
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360

    pal_h = []
    for n in spec.colors:
        pl = spec.lab(n)
        if np.hypot(pl[1], pl[2]) >= lim["chroma_floor"]:
            pal_h.append(np.degrees(np.arctan2(pl[2], pl[1])) % 360)
    pal_h = np.array(pal_h)
    sat = C >= lim["chroma_floor"]
    if sat.any():
        dist = np.abs((h[sat, None] - pal_h[None] + 180) % 360 - 180).min(1)
        on = float((dist <= lim["hue_tolerance_deg"]).mean() * 100)
    else:
        on = 100.0

    cherry = spec.lab("cherry")
    cherry_pct = float((np.linalg.norm(lab - cherry, axis=1) < 18).mean() * 100)

    r = {
        "black_point_L": round(float(np.percentile(L, 0.5)), 1),
        "white_point_L": round(float(np.percentile(L, 99.5)), 1),
        "median_L": round(float(np.median(L)), 1),
        "saturated_pct": round(float(sat.mean() * 100), 1),
        "on_palette_pct": round(on, 1),
        "cherry_pct": round(cherry_pct, 2),
    }
    r["pass"] = bool(
        r["black_point_L"] >= lim["black_point_min_L"] - 0.5
        and r["white_point_L"] <= lim["white_point_max_L"] + 0.5
        and r["on_palette_pct"] >= lim["min_on_palette_pct"]
    )
    return r
