"""Load the palette and direction specs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from skimage.color import rgb2lab

REPO = Path(__file__).resolve().parents[2]
SPEC_DIR = REPO / "spec"


def hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


class Spec:
    def __init__(self, path: Path = SPEC_DIR / "palette.yaml"):
        raw = yaml.safe_load(open(path))
        self.raw = raw
        self.colors = {**raw["inks"], **raw["skin"]}
        self.limits = raw["limits"]
        self._lab = {
            k: rgb2lab(hex_rgb(v["hex"])[None, None] / 255.0)[0, 0].astype(np.float32)
            for k, v in self.colors.items()
        }

    def lab(self, name: str) -> np.ndarray:
        return self._lab[name]

    def hex(self, name: str) -> str:
        return self.colors[name]["hex"]


def load_direction(key: str) -> dict:
    """key is a letter (A/B/C) or a file stem."""
    for p in sorted((SPEC_DIR / "directions").rglob("*.yaml")):  # alternates/ too
        if p.stem == key or p.stem.split("-")[0].upper() == key.upper():
            d = yaml.safe_load(open(p))
            d["_key"] = p.stem
            return d
    raise KeyError(f"no direction {key}")


def all_directions() -> list[str]:
    return [p.stem for p in sorted((SPEC_DIR / "directions").glob("*.yaml"))]
