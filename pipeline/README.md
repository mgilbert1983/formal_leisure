# FORMAL LEISURE image pipeline

Cuts people (later: props and characters) out of photos, paints them like
gouache, and color-treats every image to one documented spec so the whole
campaign matches.

```
pip install -r pipeline/requirements.txt
python pipeline/run.py                     # all sources, all directions
python pipeline/run.py -d A -s band-pinktower
```

First run downloads the BiRefNet model (~1 GB) into `~/.rembg`.

## Stages

| Stage | File | What it does |
|---|---|---|
| 1. Cutout | `fl/cutout.py` | BiRefNet segmentation, guided-filter edge refinement at full res, logo/text cleanup, split into one cutout per member |
| 2. Defringe + normalize | `fl/grade.py` | Removes background color bleeding into edges; neutral white balance and fixed tonal anchors so photos from different shoots start equal |
| 3. Gouache paint | `fl/paint.py` | 8-sector Kuwahara brush filter, soft value planes, optional ink line, matte paper and stroke texture |
| 4. Color treatment | `fl/grade.py` | The direction's color mapping: `snap` (pull colors onto palette), `ramp` (map lightness onto a palette ramp), `inks` (flat ink reduction) |
| 5. Spec check | `fl/check.py` | Measures black point, white point, and % on-palette; writes `report.json` with pass/fail |
| 6. Layered export | `fl/layers.py` | One `.psd` per photo: each person on own layer, untreated cutout, value study, every treatment |

## Where things live

- `spec/SPEC.md` – **the locked color spec (v1.1, Gallery Gouache)**, written out in full.
- `spec/palette.yaml` – the master palette and hard limits.
- `spec/directions/A-gallery-gouache.yaml` – the locked treatment, used by default. Alternates are in `spec/directions/alternates/`.
- `assets/manifest.yaml` – every source image, its category, members and cleanup.

## Adding props and characters later

Add a manifest entry with `category: prop` or `category: character`.
Props use the general BiRefNet model instead of the portrait model
(`MODEL_FOR_CATEGORY` in `fl/cutout.py`); everything after the cutout runs the
same spec, so they land in the same color world as the band.
