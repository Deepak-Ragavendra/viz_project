# CAD vs Real — Part presence verification (Problem Statement 1)

Working sample that answers: **"Is every part listed in the JSON, and visible in
the CAD render, actually present in the real photo?"**

---

## Files

| File | Purpose |
|---|---|
| `part_presence.py` | PS1 working code (detection + visualization + report) |
| `PS2_Architecture.md` | Problem Statement 2 — high-level architecture for location / dimension checks |
| `output/AI_sample_CAD/` | results for the main sample (4 real images) |
| `output/TestCase2/` | results for `AI_sample_CAD/TestCase2` |

## Run

```bash
python3 part_presence.py --data AI_sample_CAD --out output/AI_sample_CAD
python3 part_presence.py --data AI_sample_CAD/TestCase2 --out output/TestCase2
# when the CAD render and the real photo are NOT in the same pose:
python3 part_presence.py --data <folder> --align auto
```

Dependencies: `numpy`, `scipy`, `pillow`, `opencv-python` (all already present).

## Inputs expected in the sample folder

* `FG_*.png` / `*CAD*.png` — CAD render
* `BG_*.png` / any other photo — real image(s) (all non-CAD images are evaluated)
* `*.bmp` / `*Mask*.png` — stencil mask of the CAD render (stencil lives in channel R)
* `*.json` — part name → stencil pixel value map (the mask filename in the json
  key is matched, but a single-key json is also accepted, e.g. `TestCase2`)

## Outputs (per real image)

* `<real>_presence_real.png` — real photo: **green** = present, **red** = absent
  (filled + thick contour + numbered marker), zoom insets of every absent part
* `<real>_presence_cad.png` — same colour coding on the CAD render
* `<real>_compare.jpg` — side-by-side CAD | real overview ← **this is the screenshot to upload**
* `<real>_presence_*_preview.jpg` — downscaled previews
* `summary.csv`, `results.json` — per-part scores and reasons
* a console table with every part, its scores and the verdict

Parts listed in the JSON but with no usable pixels in the CAD render
(occluded / back side) are reported as `NOT_VISIBLE_IN_CAD` and excluded from
the decision.

---

## Method (reference-free, no ML model required)

For every part that is visible in the CAD mask, three cues are measured in the
real image **inside the part's own region**:

| Cue | Definition | What it catches |
|---|---|---|
| `struct` | fraction of CAD edge pixels supported by a real-image edge within 7 px | removed / inpainted parts (structure gone) |
| `tex` | gradient energy of real region ÷ gradient energy of CAD region | loss of detail |
| `lapR` | variance of the Laplacian of the real region, compared with the **median of the part family** (e.g. all `large_washer_*`) in the same image | ghosted, blurred or scribbled-over parts |

Decision rules (thresholds are constants at the top of `part_presence.py`):

```
NOT_VISIBLE_IN_CAD : visible mask area < 1500 px
ABSENT             : struct < 0.35                       (structure missing)
                     or lapR < 0.60 × family median      (detail collapse)
                     or tex  < 0.25                      (small families only)
PRESENT            : otherwise
```

The family-median rule is what makes the check **reference-free**: parts of the
same type are compared with each other, so no "golden" photo of the sample is
needed.

---

## Results on the supplied data

### `AI_sample_CAD` (32 parts listed, 14 visible in the CAD render)

| Real image | Detected ABSENT | Ground truth (pixel diff vs `BG_00.png`) | Match |
|---|---|---|---|
| `BG_00.png` | — | — (reference photo) | ✔ all14 present |
| `BG_00_TestImage.png` | `large_washer_1`, `hex nut …1.021` (top-right bolt) | same2 parts removed (inpainted) | ✔ |
| `BG_00_TestImage2.png` | `large_washer_1`, `hex nut …1.021` (top-right bolt) | same2 parts ghosted/blended | ✔ |
| `BG_00_TestImage3.png` | `hex nut …1.017` (top-left bolt) | same part scribbled over | ✔ |

### `AI_sample_CAD/TestCase2` (32 parts listed, 8 visible in the CAD render)

| Real image | Detected ABSENT | Check |
|---|---|---|
| `BG_00.png` | `Bolts_M8_2`, `Bolts_M8_1` (the two upper hex bolts) | ✔ the real photo only has the two lower bolts — the upper positions are empty holes |

No false positives: every other visible part is reported `PRESENT` in all five
evaluated images.

---

## Known limitations / next steps

* Thresholds are calibrated on this data set (constants in the script header).
* Parts with fewer than 3 visible instances of the same family (e.g. `box`,
  `M8_nuts_3`) cannot use the family-median rule and fall back to the absolute
  texture floor — a reference photo or a learned model is more reliable there.
* Presence only. **Location and dimension** verification (shift in mm, size
  ratio, rotation) is specified in `PS2_Architecture.md`.
