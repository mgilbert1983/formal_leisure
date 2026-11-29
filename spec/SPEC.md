# FORMAL LEISURE color spec v1.1 (locked)

**Locked:** 2026-11-28, chosen by Mike. v1.1 keeps photo detail (hair, stubble, fabric) after Mike found v1.0 too flat.  
**Treatment:** A · Gallery Gouache (`spec/directions/A-gallery-gouache.yaml`)  
**Palette and hard limits:** `spec/palette.yaml`

## Art direction

"Robert McGinnis paints a David Sanborn album cover in 1986." Nautica colors
(cream yellow, white, teal, navy), cherry red as an accent. Hard primary tones,
done tastefully. Surfaces read as opaque, matte gouache.

## Palette

| Ink | Hex | Use |
|---|---|---|
| ink | `#0E1A2E` | darkest value, replaces black |
| navy | `#1C2F57` | suits, blazers, deep shadow |
| navy-mid | `#3B5A8A` | navy fabric in light |
| shadow-blue | `#8EA2B8` | shadow side of white fabric |
| sail-white | `#F6F1E4` | lightest value, replaces white |
| cream-yellow | `#EFD98E` | jackets, warm highlights, rim light |
| teal | `#1E8C8C` | secondary color: cars, water, accents |
| teal-light | `#7CC4BC` | teal in light |
| cherry | `#C4132F` | accent only |
| skin-light / mid / shadow | `#EDC2A0` / `#CB8B66` / `#8C4F3C` | warm McGinnis skin |

## Hard rules (checked automatically, `fl/check.py`)

1. Nothing is pure black: darkest 0.5% of pixels has L* ≥ 9.
2. Nothing is pure white: lightest 0.5% of pixels has L* ≤ 96.
3. At least 92% of saturated pixels (chroma ≥ 14) sit within 22° of a palette
   or skin hue.
4. Cherry is an accent: keep it to a small area.
5. Skin is painted warm, never grey.

## The process, in order

1. **Cutout:** BiRefNet portrait model, edges refined at full resolution,
   logos and text inpainted first, one layer per person.
2. **Defringe:** background color is pulled out of the cutout edge.
3. **Brush:** one 8-sector Kuwahara pass, brush 5px at 2000px (scales with
   size), then 75% of the fine photo detail painted back in.
4. **Normalize:** 80% neutral white balance; tones nudged 40% toward anchors
   L* 10 / 45 / 94 at the 1st / 50th / 99th percentile, so dark hair and navy
   cloth stay dark.
5. **Color:** hues snapped 75% onto navy, teal, cream-yellow, cherry;
   chroma ×1.15; dark neutrals tinted navy, light neutrals tinted sail-white;
   skin pulled toward skin-mid, chroma ×1.2, slight glow.
6. **Paint:** 7 soft value planes at 20% strength, no ink line, matte paper
   and stroke texture.
7. **Light:** cream-yellow rim light from the upper left at 35%.
8. **Limits and check:** clamp to the black and white points, then write
   `report.json`. An image that fails is fixed before it is used.

## Changing the spec

Change values only in the YAML files, bump the version at the top of
`palette.yaml`, and re-run every image so the whole campaign stays matched.
The other two directions explored before locking are kept in
`spec/directions/alternates/` (run them with `-d B` or `-d C`).
