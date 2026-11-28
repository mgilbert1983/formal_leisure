"""Stage 2: color-treat a cutout so it follows the FORMAL LEISURE spec.

Every direction runs the same three steps:
  1. defringe   – remove background color bleeding into the cutout edge
  2. normalize  – neutral white balance + fixed tonal anchors, so photos shot
                  in different light start from the same place
  3. treat      – the direction's own color mapping (snap / ramp / inks)
Then the hard limits from palette.yaml (black point, white point) are applied.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab

from . import paint
from .spec import Spec


# ---------------------------------------------------------------- helpers
def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _lch(lab):
    a, b = lab[..., 1], lab[..., 2]
    return np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360


def _hue_delta(target, h):
    """Signed shortest rotation from h to target, in degrees."""
    return (target - h + 180) % 360 - 180


def _scale(img):
    return max(img.shape[:2]) / 2000.0


def defringe(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Replace edge colors with colors pulled from inside the subject."""
    f = rgb.astype(np.float32)
    a = alpha[..., None]
    solid = (alpha > 0.97).astype(np.float32)[..., None]
    acc, wsum = np.zeros_like(f), np.zeros_like(a)
    for k in (5, 15, 41):
        acc += cv2.blur(f * solid, (k, k)) * 1.0
        wsum += cv2.blur(solid, (k, k))[..., None]
    inside = acc / np.maximum(wsum, 1e-4)
    edge = (alpha < 0.97)[..., None] & (wsum > 1e-3)
    out = np.where(edge, inside, f)
    return np.clip(out, 0, 255).astype(np.uint8)


def skin_mask(lab: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    C, h = _lch(lab)
    L = lab[..., 0]
    m = _smoothstep(12, 26, h) * (1 - _smoothstep(78, 92, h))
    m *= _smoothstep(4, 9, C) * (1 - _smoothstep(50, 62, C))
    m *= _smoothstep(18, 30, L) * (1 - _smoothstep(90, 96, L))
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4 * _scale(lab) + 1)
    m = np.clip(m * 1.4, 0, 1)
    return m * (alpha > 0.3)


def normalize(lab: np.ndarray, alpha: np.ndarray, p: dict) -> np.ndarray:
    lab = lab.copy()
    sel = alpha > 0.5
    L = lab[..., 0]
    C, _ = _lch(lab)
    neutral = sel & (C < 12) & (L > 25) & (L < 90)
    if neutral.sum() > 500:
        wb = p.get("white_balance", 1.0)
        lab[..., 1] -= wb * np.median(lab[..., 1][neutral])
        lab[..., 2] -= wb * np.median(lab[..., 2][neutral])
    lo, mid, hi = np.percentile(L[sel], [1, 50, 99])
    xs = [0, lo, mid, hi, 100]
    ys = [p["L_low"] * 0.7, p["L_low"], p["L_mid"], p["L_high"], min(99, p["L_high"] + 3)]
    # keep anchors strictly increasing
    for i in range(1, len(xs)):
        xs[i] = max(xs[i], xs[i - 1] + 0.5)
    # `strength` < 1 keeps the photo's own tonal relationships (dark hair stays
    # dark) and only nudges the photo toward the shared anchors.
    k = p.get("strength", 1.0)
    lab[..., 0] = L * (1 - k) + np.interp(L, xs, ys) * k
    return lab


def grain(lab: np.ndarray, amount: float, seed: int = 7) -> np.ndarray:
    if amount <= 0:
        return lab
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 100 * amount, lab.shape[:2]).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.7 * _scale(lab) + 0.3)
    lab = lab.copy()
    lab[..., 0] += n
    return lab


def rim_light(lab, alpha, spec: Spec, p: dict):
    if not p or p.get("strength", 0) <= 0:
        return lab
    width = max(2.0, p["width"] * max(alpha.shape))
    a = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), width / 2)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) + 1e-6
    # `from` is the light's direction in degrees (0 = right, 90 = top, 180 = left).
    # An edge "faces" the light when its outward normal (-grad) points there.
    ang = np.radians(p.get("from", 135))
    lx, ly = np.cos(ang), -np.sin(ang)
    facing = np.clip((-gx / mag) * lx + (-gy / mag) * ly, 0, 1) ** p.get("focus", 1.0)
    dist = cv2.distanceTransform((alpha > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    rim = np.exp(-dist / width) * facing * (alpha > 0.5) * p["strength"]
    col = spec.lab(p["color"])
    rim = rim[..., None]
    return lab * (1 - rim) + col * rim


# ---------------------------------------------------------------- modes
def treat_snap(lab, alpha, skin, spec: Spec, d: dict):
    sp = d["snap"]
    C, h = _lch(lab)
    L = lab[..., 0]
    inks = [spec.lab(n) for n in sp["inks"]]
    ink_h = np.array([_lch(i[None, None])[1].item() for i in inks])
    ink_c = np.array([_lch(i[None, None])[0].item() for i in inks])
    dh = np.stack([_hue_delta(t, h) for t in ink_h])
    idx = np.abs(dh).argmin(0)
    best_dh = np.take_along_axis(dh, idx[None], 0)[0]
    best_c = ink_c[idx]

    floor = spec.limits["chroma_floor"]
    chroma_w = _smoothstep(floor * 0.5, floor * 1.5, C)
    not_skin = 1 - skin
    # warm low-chroma pixels (hair, tan cloth) keep their warmth
    warm = _smoothstep(3, 7, C) * _smoothstep(30, 45, h) * (1 - _smoothstep(95, 110, h))

    # chromatic pixels: rotate onto palette hue, move chroma toward ink chroma
    h2 = h + sp["hue_strength"] * best_dh * chroma_w * not_skin
    C2 = C * sp["chroma_boost"] * 0.7 + best_c * 0.3 * chroma_w
    C2 = np.where(not_skin > 0.5, C2, C)

    # skin: warm, luminous, McGinnis
    sk = d["skin"]
    sh = _lch(spec.lab(sk["target"])[None, None])[1].item()
    h2 = h2 + sk["hue_strength"] * _hue_delta(sh, h2) * skin
    C2 = C2 * (1 + (sk["chroma_boost"] - 1) * skin)
    L2 = L + sk.get("glow", 0) * 100 * skin * _smoothstep(30, 70, L) * (1 - _smoothstep(80, 95, L))

    out = np.stack([L2, C2 * np.cos(np.radians(h2)), C2 * np.sin(np.radians(h2))], -1)

    # neutrals: tint darks toward navy, lights toward sail-white
    dark, light = spec.lab(sp["neutral_dark"]), spec.lab(sp["neutral_light"])
    t = np.clip(L2 / 100, 0, 1)[..., None]
    target_ab = dark[1:] * (1 - t) + light[1:] * t
    ends = (1 - _smoothstep(30, 45, L2)) + _smoothstep(70, 85, L2)  # darks + lights only
    w = (sp["neutral_tint"] * (1 - chroma_w) * not_skin * (1 - 0.85 * warm) * ends)[..., None]
    out[..., 1:] = out[..., 1:] * (1 - w) + target_ab * w
    return out


def treat_ramp(lab, alpha, skin, spec: Spec, d: dict):
    rp = d["ramp"]
    n = d["normalize"]
    L = lab[..., 0]
    t = np.clip((L - n["L_low"]) / (n["L_high"] - n["L_low"]), 0, 1)
    pos = np.array([s[0] for s in rp["stops"]])
    cols = np.stack([spec.lab(s[1]) for s in rp["stops"]])
    out = np.stack([np.interp(t, pos, cols[:, k]) for k in range(3)], -1)
    seg = np.clip(np.searchsorted(pos, t, side="right") - 1, 0, len(pos) - 2)
    u = (t - pos[seg]) / (pos[seg + 1] - pos[seg])
    out[..., 1:] *= (1 - rp.get("transition_dip", 0.8) * 4 * u * (1 - u))[..., None]

    # keep some warm skin
    sw = (skin * rp.get("skin_warmth", 0))[..., None]
    warm = np.concatenate([out[..., :1], np.broadcast_to(spec.lab("skin-mid")[1:], out[..., 1:].shape)], -1)
    out = out * (1 - sw) + warm * sw

    # cherry accent survives
    ac = rp.get("accent")
    if ac:
        C, h = _lch(lab)
        lo, hi = ac["hue_range"]
        m = _smoothstep(ac["min_chroma"] - 6, ac["min_chroma"] + 6, C) * (h >= lo) * (h <= hi) * (1 - skin)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)[..., None]
        cherry = spec.lab(ac["ink"])
        acc = np.concatenate([np.clip(L[..., None], 30, 60), np.broadcast_to(cherry[1:], out[..., 1:].shape)], -1)
        out = out * (1 - m) + acc * m
    return out


def treat_inks(lab, alpha, skin, spec: Spec, d: dict):
    ik = d["inks"]
    names = ik["set"] + ik["skin_set"]
    pal = np.stack([spec.lab(n) for n in names]).astype(np.float32)
    n_main = len(ik["set"])
    h, w = lab.shape[:2]

    # match at a reduced size, then rebuild crisp contours at full size
    s = 1400 / max(h, w)
    sw, shh = max(1, int(w * s)), max(1, int(h * s))
    small = cv2.resize(lab.astype(np.float32), (sw, shh), interpolation=cv2.INTER_AREA)
    sk = cv2.resize(skin.astype(np.float32), (sw, shh), interpolation=cv2.INTER_AREA)
    hw = ik.get("hue_weight", 1.0)
    d2 = ((small[..., None, 0] - pal[:, 0]) ** 2 +
          hw * ((small[..., None, 1] - pal[:, 1]) ** 2 + (small[..., None, 2] - pal[:, 2]) ** 2))
    big = 1e9
    is_skin = (sk > 0.5)[..., None]
    d2 = np.where(is_skin & (np.arange(len(names)) < n_main), d2 + big, d2)
    d2 = np.where(~is_skin & (np.arange(len(names)) >= n_main), d2 + big, d2)
    labels = d2.argmin(-1).astype(np.uint8)
    k = max(3, int(ik.get("clean", 0.004) * 1400) | 1)
    labels = cv2.medianBlur(labels, k)

    soft = ik.get("edge_soft", 1.0)
    score = np.zeros((h, w), np.float32) - 1
    out_idx = np.zeros((h, w), np.uint8)
    for i in range(len(names)):
        ind = (labels == i).astype(np.float32)
        if ind.max() == 0:
            continue
        ind = cv2.GaussianBlur(ind, (0, 0), soft)
        ind = cv2.resize(ind, (w, h), interpolation=cv2.INTER_CUBIC)
        better = ind > score
        out_idx[better] = i
        score = np.maximum(score, ind)
    out = pal[out_idx]
    # anti-alias the ink boundaries a touch
    return cv2.GaussianBlur(out, (0, 0), 0.6 * _scale(lab) + 0.4)


MODES = {"snap": treat_snap, "ramp": treat_ramp, "inks": treat_inks}


# ---------------------------------------------------------------- entry
def grade(rgba: np.ndarray, spec: Spec, direction: dict) -> np.ndarray:
    rgb, alpha = rgba[..., :3], rgba[..., 3].astype(np.float32) / 255.0
    pp = direction.get("paint", {})
    rgb = defringe(rgb, alpha)
    rgb = paint.brush(rgb, pp)
    lab = rgb2lab(rgb.astype(np.float32) / 255.0).astype(np.float32)
    lab = normalize(lab, alpha, direction["normalize"])
    skin = skin_mask(lab, alpha)
    lab = MODES[direction["mode"]](lab, alpha, skin, spec, direction).astype(np.float32)
    lab[..., 0] = paint.planes(lab[..., 0], alpha, pp)
    rims = direction.get("rim") or []
    for r in rims if isinstance(rims, list) else [rims]:
        lab = rim_light(lab, alpha, spec, r)
    line = paint.ink_lines(lab[..., 0], pp)[..., None]
    lab = lab * (1 - line) + spec.lab("ink") * line
    lab[..., 0] += paint.texture(lab.shape[:2], pp)
    lab = grain(lab, pp.get("grain", 0))
    lim = spec.limits
    lab[..., 0] = np.clip(lab[..., 0], lim["black_point_min_L"], lim["white_point_max_L"])
    out = np.clip(lab2rgb(lab) * 255 + 0.5, 0, 255).astype(np.uint8)
    return np.concatenate([out, rgba[..., 3:4]], -1)
