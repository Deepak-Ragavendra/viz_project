# Problem Statement 2 — High-level architecture
## "Are the present parts at the correct **location** and correct **dimensions** compared to the CAD?"

This document extends the PS1 working sample (`part_presence.py`) from a
**presence** decision to a full **pose / placement / size** verification.

---

## 1. Goal, scope and inputs

| | PS1 (implemented) | PS2 (this design) |
|---|---|---|
| Question | *Is* the part there? | If it is there, is it *where* and *what size* it should be? |
| Output per part | `PRESENT / ABSENT / NOT_VISIBLE_IN_CAD` | + `Δposition (px, mm)`, `scale error %`, `orientation error °`, `OK / DEVIATED` |
| Method | handcrafted structure + texture cues | registration → detection/segmentation → geometric comparison → fusion |

**Inputs per sample**

```
sample/
├── <X>_CAD.png                  CAD render (reference view)
├── <X>_Real.jpeg|png            real photograph of the physical part
├── <X>_Mask.png|bmp             per-pixel stencil mask of the CAD render
├── <X>_PartNamesToPixelMap.json part name  ->  stencil pixel value
├── (optional) CAD mesh/BOM      nominal dimensions, GD&T, part tolerances
├── (optional) camera model      intrinsics K, extrinsics [R|t] of the CAD camera
└── (optional) reference photo   a known-good photo of the same sample
```

**Key physical fact to exploit:** the CAD render and the mask are produced from a
known camera. If that camera pose is (or can be made) comparable to the real
photo, every CAD pixel has an exact counterpart in the real image — which turns
"location/dimension checking" into a **dense, per-pixel correspondence problem**
instead of an open-ended6-D pose estimation problem.

---

## 2. Architecture (data flow)

```
                ┌──────────────────────────────────────────────────────────────┐
                │                     0. INGESTION & CALIBRATION               │
                │  decode images · validate sizes · load stencil map ·         │
                │  attach nominal dimensions from CAD/BOM (if available)       │
                └───────────────┬──────────────────────────────────────────────┘
                                │
        ┌───────────────────────▼────────────────────────┐
        │  1. VIEW REGISTRATION  (CAD frame  →  real frame)│
        │  coarse: SIFT/ORB+RANSAC homography, or PnP if K,R│
        │  dense:  ECC / optical-flow refinement           │
        │  per-part: local template re-alignment           │
        │  out: warp W, quality metrics (inliers, residual) │
        └───────────┬─────────────────────────┬───────────┘
                    │ W(mask_i)               │ W(CAD render)
        ┌───────────▼───────────┐   ┌─────────▼──────────────┐
        │ 2. PART PROPOSALS     │   │ 2b. REFERENCE FEATURES │
        │ projected region R_i  │   │ expected edges/scale/  │
        │ per part i (from mask)│   │ silhouette per part    │
        └───────────┬───────────┘   └─────────┬──────────────┘
                    │                         │
        ┌───────────▼─────────────────────────▼───────────┐
        │ 3. DETECTION / SEGMENTATION in the real image    │
        │ proposal R_i  →  segmenter (SAM-class / trained  │
        │ synthetic detector)  →  refined part mask M_i,   │
        │ contour C_i, keypoints K_i                      │
        └───────────┬─────────────────────────────────────┘
                    │
        ┌───────────▼──────────────────┐
        │ 4. PRESENCE GATE  (PS1)      │── ABSENT ──► report "missing" (stop here)
        └───────────┬──────────────────┘
                    │ PRESENT
     ┌──────────────▼───────────────────────────────┐
     │ 5. GEOMETRIC VERIFICATION                    │
     │  5a. LOCATION : IoU(R_i, M_i), centroid Δ,   │
     │      edge Chamfer distance, keypoint repro-  │
     │      jection error → translation vector      │
     │  5b. DIMENSION: multi-scale shape match,     │
     │      contour primitives (circle/hexagon),    │
     │      scale ratio s_i, orientation θ_i        │
     └──────────────┬───────────────────────────────┘
                    │
        ┌───────────▼───────────────────────────────┐
        │ 6. FUSION & TOLERANCE RULES               │
        │  per-part verdict OK / DEVIATED / SUSPECT │
        │  assembly-level report + deviation overlay │
        └───────────┬───────────────────────────────┘
                    │
        ┌───────────▼───────────────────────────────┐
        │ 7. LEARNING & OPERATIONS LOOP             │
        │  synthetic data generation, labeling,     │
        │  metrics, threshold calibration,          │
        │  human review UI, drift monitoring        │
        └───────────────────────────────────────────┘
```

---

## 3. Stage details

### 0. Ingestion & calibration
* Validate that mask, CAD and real images share geometry; read the stencil map
  (tolerates renamed mask files, as in `TestCase2`).
* Attach **nominal dimensions** per part (washer OD/ID, nut across-flats, bolt
  length, hole pitch) from the CAD/BOM — these are the reference for stage 5b.
* Optional: camera intrinsics/extrinsics of the CAD view; if the physical setup
  is fixed (fixed camera, fixed jig), record it once and reuse.

### 1. View registration (CAD → real)
Two operating modes:

| Mode | When | How |
|---|---|---|
| **A. Known pose** | CAD camera pose and real camera pose are calibrated (robot cell / fixed jig) | project with `K[R|t]`, no image matching needed — most accurate |
| **B. Unknown pose** | arbitrary photo (the current data set) | coarse feature homography (SIFT/ORB + RANSAC) → dense ECC/flow refinement → optional per-part local re-alignment |

Output: warp `W`, plus a **registration quality score** (inlier ratio, mean
reprojection error, overlap of silhouettes). If quality is low the pipeline must
*not* silently continue: it flags `REGISTRATION_UNCERTAIN` and the parts are
evaluated with wider tolerances (or sent to human review).

> Note: in the supplied samples FG/BG are already co-registered (`--align none`
> works). `--align auto` implements mode B for the general case.

### 2. Part proposals
`W(mask_i)` gives, for every part listed in the JSON, an expected region `R_i`
in the real image — including its expected **size** and **orientation** (both
come for free from the warp). This is the crucial difference from a generic
detector: we know *where to look and how big it should be*.

### 3. Detection / segmentation refinement
The projected region is only as good as the registration. Refine it:
* zero-shot / foundation segmenter (SAM-class) seeded with `R_i`, or
* a detector trained on **synthetic data** (the CAD renderer + domain
  randomisation already available in this data pipeline) producing a tight mask
  `M_i`, contour `C_i` and keypoints `K_i`.

Output per part: `M_i`, `C_i`, `K_i`, detector confidence.

### 4. Presence gate
Exactly the PS1 module (`part_presence.py`) — cheap, reference-free, and it
prevents stage 5 from producing meaningless numbers for a missing part.

### 5a. Location verification (per part)
| Metric | Meaning | Typical use |
|---|---|---|
| `IoU(R_i, M_i)` | region overlap after refinement | global pass/fail |
| `Δcentroid` (px → mm via ground-sample distance) | translation error | "shifted by2.3 mm right" |
| Edge **Chamfer distance** `C_i ↔ CAD edges in R_i` | outline agreement, robust to partial occlusion | shape-independent check |
| Keypoint reprojection error (CAD keypoints ↔ matched real keypoints) | sub-part alignment | fine placement |
| Orientation error `θ_i` from principal axes / contour fit | rotation about the viewing axis | nut/washer rotation |

Verdict: `OK` if all metrics are inside per-part tolerances (from CAD/GD&T or
calibrated defaults, e.g. IoU ≥ 0.75, Δcentroid ≤ 2 % of part diameter).

### 5b. Dimension verification (per part)
1. **Multi-scale matching**: resample the CAD part silhouette over scale
   `s ∈ [0.8, 1.2]`, pick `s* = argmax IoU(W_s(R_i), M_i)`. `s* ≈ 1` ⇒ correct
   size; `s* = 1.08` ⇒ part is8 % too large (wrong variant / wrong fastener).
2. **Primitive fitting**: fit circle (washer OD/ID, bolt head), hexagon
   (nut across-flats), rectangle (plate) to `C_i`; compare measured dimensions
   with nominal CAD dimensions → absolute error in mm.
3. **Depth-consistency (optional)**: if the camera is calibrated, a size error
   and a position error are ambiguous (a smaller part farther away projects the
   same). Use stereo/ToF/known fixture plane to disambiguate; otherwise report
   "apparent size" and constrain the allowed translation along the optical axis.

Verdict: `OK` if `|s* − 1| ≤ tol_s` (e.g. ±5 %) **and** fitted dimensions are
within tolerance.

### 6. Fusion & reporting
* Per part: `{present, location_ok, size_ok, Δx, Δy, s*, θ, confidence, reason}`.
* Assembly level: counts, worst deviation, and an overlay image — green OK,
  amber suspect, red deviated/absent, plus arrows showing displacement and
  labels showing size ratio (extends the PS1 annotation code).
* Persist to `results.json` / `summary.csv` with the same schema as PS1 so
  downstream dashboards do not change.

### 7. Learning & operations loop
* **Training data**: the renderer already produces aligned (CAD, mask, real)
  triplets — extend it with randomised poses, missing parts, wrong-size parts
  and shifted parts to get labelled (location, size) ground truth for free.
* **Metrics**: detection recall, IoU, PCK (percentage of correct keypoints),
  scale error mean/σ, false-alarm rate on OK assemblies.
* **Calibration**: fit tolerances from the labelled set (ROC per metric) instead
  of hand-picking; keep a hold-out "golden sample" set like `BG_00.png`.
* **Human-in-the-loop**: `SUSPECT` cases go to a review queue; accepted/rejected
  labels feed back into threshold calibration and detector fine-tuning.
* **Monitoring**: track registration quality, detector confidence and deviation
  distributions over time to catch camera drift, lighting changes, lens fouling.

---

## 4. Suggested service API

```jsonc
POST /v1/verify
{
  "sample_id": "0000",
  "cad_image": "...", "real_image": "...", "mask": "...", "part_map": "...",
  "options": { "check_location": true, "check_dimensions": true,
               "tolerances": { "scale_pct": 5, "centroid_mm": 2.0 } }
}
→
{
  "registration": { "mode": "homography", "inliers": 214, "quality": 0.93 },
  "assembly": { "parts_total": 32, "present": 12, "absent": 2,
                "location_ok": 11, "size_ok": 12, "verdict": "FAIL" },
  "parts": [
    { "name": "large_washer_1", "stencil": 10, "present": false,
      "location": null, "size": null, "reason": "detail collapse vs family median" },
    { "name": "hex nut ...1.021", "stencil": 24, "present": false, ... },
    { "name": "hex nut ...1.017", "stencil": 25, "present": true,
      "location": { "iou": 0.81, "dx_px": 6, "dy_px": -4, "dx_mm": 0.7,
                    "chamfer_px": 3.1, "ok": true },
      "size":     { "scale": 1.02, "od_mm": 24.6, "nominal_mm": 24.0, "ok": true } }
  ],
  "overlays": ["0000_verify_real.png", "0000_verify_cad.png"]
}
```

---

## 5. Failure modes and mitigations

| Failure mode | Impact | Mitigation |
|---|---|---|
| CAD↔real mis-registration | everything looks "shifted" | registration quality gate; per-part local re-alignment; fallback to feature-less silhouette matching |
| Domain gap (render vs photo) | detectors/features degrade | synthetic training with domain randomisation; use geometry (edges, contours) rather than colour |
| Occlusion (part hidden behind another) | false "wrong location" | visibility reasoning from the CAD mask/depth; mark `OCCLUDED` instead of `DEVIATED` |
| Unknown camera distance | size vs depth ambiguity | calibrated fixture, stereo/ToF, or restrict to apparent-size checks |
| Lighting / glare / motion blur | low confidence | multi-frame capture, HDR, confidence-gated verdicts → `SUSPECT` |
| Wrong part variant with identical silhouette | missed size error | add appearance/feature ID check (engraving, head markings) or BOM cross-check |
| Threshold over-fitting | false alarms on new products | calibrate per part family on labelled data; keep hold-out golden samples |

---

## 6. Phased delivery

| Phase | Scope | Depends on |
|---|---|---|
| **P0 — done** | PS1 presence check (`part_presence.py`), annotated overlays, score tables | — |
| **P1 (MVP)** | registration quality gate + per-part IoU/centroid/Chamfer → location verdict | P0 |
| **P2** | multi-scale shape match + primitive fitting → dimension verdict (mm) | P1 + nominal dims from CAD |
| **P3** | learned segmenter trained on synthetic renders, uncertainty + human review loop | P2 + renderer |
| **P4** | calibrated camera / depth for true mm accuracy, API + dashboard, monitoring | P2 |

P1/P2 reuse the PS1 code paths unchanged: same inputs, same mask-to-part
mapping, same annotation and reporting layers — only stages 1, 5 and 6 grow.
