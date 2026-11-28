#!/usr/bin/env python3
"""FORMAL LEISURE image pipeline.

  python pipeline/run.py                         # every source, every direction
  python pipeline/run.py -d A                    # one direction
  python pipeline/run.py -s band-pinktower -d C  # one source
  python pipeline/run.py --category band         # only band photos

Output layout (under --out):
  cutouts/<source>__<member>.png       raw RGBA cutouts, untreated
  <direction>/<source>__<member>.png   treated RGBA
  <direction>/report.json              spec check for every image
  sheets/<direction>.jpg               contact sheet on cream + navy grounds
  sheets/compare__<source>.jpg         all directions side by side
  layered/<source>.psd                 each person on own layer, all treatments
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fl.check import check  # noqa: E402
from fl.cutout import cut_source  # noqa: E402
from fl.grade import grade  # noqa: E402
from fl.layers import write_psd  # noqa: E402
from fl.spec import REPO, Spec, all_directions, load_direction  # noqa: E402


def on_ground(rgba: np.ndarray, hexcol: str, size: int) -> Image.Image:
    im = Image.fromarray(rgba)
    im.thumbnail((size, size), Image.LANCZOS)
    bg = Image.new("RGBA", (size, size), hexcol)
    bg.alpha_composite(im, ((size - im.width) // 2, size - im.height))
    return bg.convert("RGB")


def sheet(tiles: list[tuple[str, Image.Image]], cols: int) -> Image.Image:
    w, h = tiles[0][1].size
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * w, rows * (h + 28)), "#F6F1E4")
    d = ImageDraw.Draw(out)
    for i, (label, t) in enumerate(tiles):
        x, y = (i % cols) * w, (i // cols) * (h + 28)
        out.paste(t, (x, y + 28))
        d.text((x + 8, y + 8), label, fill="#0E1A2E")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--direction", action="append")
    ap.add_argument("-s", "--source", action="append")
    ap.add_argument("--category")
    ap.add_argument("--manifest", default=REPO / "assets" / "manifest.yaml")
    ap.add_argument("--root", default="/mnt/project-files/uploads/hearth")
    ap.add_argument("--out", default="/mnt/project-files/band-pipeline")
    ap.add_argument("--no-group", action="store_true", help="skip the combined group cutout")
    a = ap.parse_args()

    out = Path(a.out)
    spec = Spec()
    sources = yaml.safe_load(open(a.manifest))["sources"]
    if a.source:
        sources = [s for s in sources if s["id"] in a.source]
    if a.category:
        sources = [s for s in sources if s["category"] == a.category]
    dirs = [load_direction(k) for k in (a.direction or all_directions())]

    (out / "cutouts").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(exist_ok=True)
    cuts: dict[str, np.ndarray] = {}
    layered: dict[str, tuple] = {}  # source id -> (photo, {member: (rgba, xy)})
    for s in sources:
        print(f"cut  {s['id']}", flush=True)
        photo, parts = cut_source(s, Path(a.root), out / ".cache")
        layered[s["id"]] = (photo, {n: v for n, v in parts.items() if n != "_group"})
        for name, (rgba, _xy) in parts.items():
            if name == "_group" and (a.no_group or len(s.get("members", [])) < 2):
                continue
            key = f"{s['id']}__{name.lstrip('_')}"
            Image.fromarray(rgba).save(out / "cutouts" / f"{key}.png")
            cuts[key] = rgba

    graded: dict[str, dict[str, np.ndarray]] = {}
    for d in dirs:
        dd = out / d["_key"]
        dd.mkdir(exist_ok=True)
        report, tiles = {}, []
        for key, rgba in cuts.items():
            print(f"grade {d['_key']}  {key}", flush=True)
            g = grade(rgba, spec, d)
            Image.fromarray(g).save(dd / f"{key}.png")
            report[key] = check(g, spec)
            graded.setdefault(key, {})[d["name"]] = g
            tiles.append((key, on_ground(g, spec.hex("sail-white"), 420)))
            tiles.append((key + " (navy)", on_ground(g, spec.hex("navy"), 420)))
        json.dump(report, open(dd / "report.json", "w"), indent=2)
        sheet(tiles, 4).save(out / "sheets" / f"{d['_key']}.jpg", quality=90)
        bad = [k for k, v in report.items() if not v["pass"]]
        print(f"  {d['name']}: {len(report) - len(bad)}/{len(report)} pass spec", flush=True)

    (out / "layered").mkdir(exist_ok=True)
    for sid, (photo, members) in layered.items():
        treated = {}
        for d in dirs:
            treated[d["name"]] = {n: graded[f"{sid}__{n}"][d["name"]] for n in members}
        write_psd(out / "layered" / f"{sid}.psd", photo, members, treated)
        print(f"psd  {sid}", flush=True)

    for key, by_dir in graded.items():
        tiles = [("original", on_ground(cuts[key], spec.hex("sail-white"), 520))]
        tiles += [(n, on_ground(g, spec.hex("sail-white"), 520)) for n, g in by_dir.items()]
        sheet(tiles, len(tiles)).save(out / "sheets" / f"compare__{key}.jpg", quality=90)


if __name__ == "__main__":
    main()
