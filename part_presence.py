#!/usr/bin/env python3
"""
Problem Statement 1 - "Is every part of the CAD assembly present in the real image?"

Given one sample folder containing
    <prefix>_CAD.png / FG_*.png ............ CAD render of the assembly
    <prefix>_Real.<ext> / BG_*.png ......... real photograph(s) of the physical part
    <prefix>_Mask.png / *.bmp .............. per-pixel part mask of the CAD render
    <prefix>_PartNamesToPixelMap.json ...... part name -> stencil (pixel) value map

the script evaluates every part listed in the JSON and reports, per real image:

    PRESENT           part is visible in the CAD render AND its structure/texture is
                      supported by the real image
    ABSENT            part is visible in the CAD render but the real image does not
                      contain it (removed, inpainted, ghosted or scribbled over)
    NOT_VISIBLE_IN_CAD  part is listed in the JSON but has no usable pixels in the
                      CAD render (occluded / back side) -> cannot be judged

Method (reference-free, no ML model required)
---------------------------------------------
1. The CAD mask is (optionally) mapped into the real-image frame
   (identity by default because FG/BG are rendered in the same pose,
    --align auto estimates a homography when the two views differ).
2. For every part that is actually visible in CAD three cues are measured in the
   real image inside the part's own region:
       struct  - fraction of CAD edge pixels that are supported by a real-image
                 edge within 7 px  (geometric structure present?)
       tex     - gradient energy of the real region / gradient energy of the CAD
                 region (detail/contrast retained?)
       lapR    - variance of the Laplacian of the real region (high frequency
                 detail: removed or inpainted regions collapse to ~0)
3. A part is ABSENT when the structure cue collapses (struct < 0.35) or when its
   Laplacian variance is far below the median of its own part family
   (same name prefix, e.g. all "large_washer_*") in the same image
   (lapR < 0.60 * family median).  Parts whose family has < 3 visible members
   fall back to an absolute texture floor (tex < 0.25).

Outputs (written to --out, default ./output)
--------------------------------------------
    <real>_presence_real.png   real image with PRESENT parts outlined in green,
                               ABSENT parts filled/flashed red + zoom insets
    <real>_presence_cad.png    CAD render with the same colour coding
    <real>_compare.jpg         side-by-side CAD | real overview (upload this one)
    summary.csv / results.json full score tables

Usage
-----
    python3 part_presence.py --data AI_sample_CAD
    python3 part_presence.py --data AI_sample_CAD/TestCase2 --out output/TestCase2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

# --------------------------------------------------------------------------------------
# tunables
# --------------------------------------------------------------------------------------
CAD_EDGE_THRESH = 60.0        # sobel magnitude considered an edge in the CAD render
REAL_EDGE_THRESH = 40.0       # sobel magnitude considered an edge in the real image
EDGE_SUPPORT_PX = 7.0         # max distance (full-res px) CAD edge -> real edge
STRUCT_ABSENT = 0.35          # struct below this  => ABSENT
LAP_FAMILY_RATIO = 0.60       # lapR below this fraction of the family median => ABSENT
TEX_FLOOR = 0.25              # gradient-energy ratio floor for small families
MIN_COMPONENT_AREA = 300      # mask connected component size to count as "visible"
MIN_VISIBLE_AREA = 1500       # total visible px required to evaluate a part

GREEN = (46, 204, 64)
RED = (232, 42, 42)
GREY = (150, 150, 150)
BAR_BG = (18, 20, 24)


# --------------------------------------------------------------------------------------
# input discovery / loading
# --------------------------------------------------------------------------------------
def discover(data_dir: Path):
    data_dir = data_dir.resolve()
    masks = sorted(data_dir.glob("*.bmp")) + sorted(data_dir.glob("*[Mm]ask*.png"))
    jsons = sorted(data_dir.glob("*.json"))
    if not masks:
        sys.exit(f"[error] no mask (*.bmp / *mask*.png) found in {data_dir}")
    if not jsons:
        sys.exit(f"[error] no part map (*.json) found in {data_dir}")
    mask_path, json_path = masks[0], jsons[0]

    cad = sorted(data_dir.glob("FG_*.png")) or sorted(data_dir.glob("*CAD*.png"))
    if not cad:
        sys.exit(f"[error] no CAD image (FG_*.png / *CAD*.png) found in {data_dir}")
    cad_path = cad[0]

    reals = [
        p for p in sorted(list(data_dir.glob("*.png")) + list(data_dir.glob("*.jpg"))
                          + list(data_dir.glob("*.jpeg")))
        if p.resolve() != cad_path.resolve()
        and not p.name.startswith("FG_")
        and "mask" not in p.name.lower()
        and "compare" not in p.name.lower()
        and not p.name.endswith("_presence_real.png")
        and not p.name.endswith("_presence_cad.png")
    ]
    if not reals:
        sys.exit(f"[error] no real image found in {data_dir}")
    return mask_path, json_path, cad_path, reals


def load_parts(json_path: Path, mask_path: Path):
    """Return [{Name, StencilValue}] for the mask file (tolerates a renamed mask)."""
    raw = json.loads(json_path.read_text())
    if not isinstance(raw, dict) or not raw:
        sys.exit(f"[error] unexpected json layout in {json_path}")
    key = mask_path.name if mask_path.name in raw else None
    if key is None:                      # e.g. json key "0000_00.bmp" vs "Mask_00_00.bmp"
        if len(raw) == 1:
            key = next(iter(raw))
        else:
            sys.exit(f"[error] cannot match mask {mask_path.name} to a key of {json_path}: "
                     f"{list(raw)}")
    parts = raw[key]
    for p in parts:
        p.setdefault("Name", f"part_{p['StencilValue']}")
    return parts


def load_mask(mask_path: Path) -> np.ndarray:
    m = np.array(Image.open(mask_path))
    if m.ndim == 3:
        # the stencil lives in channel 0 (R); G/B are padding
        m = m[..., 0]
    return m.astype(np.int32)


def family_key(name: str) -> str:
    """large_washer_5 -> large_washer | ...BRep_1.019 -> ...BRep_1.0 | box -> box"""
    return re.sub(r"[_\-.]?\d+$", "", name).strip()


# --------------------------------------------------------------------------------------
# per-part region + features
# --------------------------------------------------------------------------------------
def visible_region(mask: np.ndarray, stencil: int, min_comp=MIN_COMPONENT_AREA):
    """Keep only solid connected components (mask labels are noisy at the edges)."""
    raw = mask == stencil
    if not raw.any():
        return None, 0, 0
    lab, n = ndi.label(raw)
    sizes = ndi.sum(raw, lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_comp]
    if not keep:
        return None, 0, int(sizes.max())
    region = np.isin(lab, keep)
    return region, int(region.sum()), int(sizes.max())


def _grad(g: np.ndarray) -> np.ndarray:
    return np.hypot(ndi.sobel(g, 1), ndi.sobel(g, 0))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = a.std() * b.std()
    return float((a * b).mean() / d) if d > 1e-6 else 0.0


def part_features(cad_gray, real_gray, cad_grad, real_grad, cad_lap, real_lap, region):
    ys, xs = np.nonzero(region)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    pad = 40
    Y0, Y1 = max(0, y0 - pad), min(region.shape[0], y1 + pad + 1)
    X0, X1 = max(0, x0 - pad), min(region.shape[1], x1 + pad + 1)
    sub = region[Y0:Y1, X0:X1]

    gc, gr = cad_grad[Y0:Y1, X0:X1], real_grad[Y0:Y1, X0:X1]
    lc, lr = cad_lap[Y0:Y1, X0:X1], real_lap[Y0:Y1, X0:X1]

    # --- cue 1: is the CAD structure supported by real-image edges? -------------
    cad_edges = (gc > CAD_EDGE_THRESH) & sub
    struct = float("nan")
    if cad_edges.sum() >= 50:
        dt = ndi.distance_transform_edt(~(gr > REAL_EDGE_THRESH))
        struct = float((dt[cad_edges] <= EDGE_SUPPORT_PX).mean())

    # --- cue 2/3: detail (texture) retention ------------------------------------
    cad_energy = float(gc[sub].mean())
    tex = float(gr[sub].mean()) / max(cad_energy, 1e-6)
    lap_r = float(lr[sub].var())
    lap_c = float(lc[sub].var())
    ncc = _ncc(cad_gray[Y0:Y1, X0:X1][sub], real_gray[Y0:Y1, X0:X1][sub])

    # boundary distinctness: gradient on the part outline vs. its surrounding ring
    inner = ndi.binary_erosion(region, iterations=6) & ~ndi.binary_erosion(region, iterations=20)
    outer = ndi.binary_dilation(region, iterations=25) & ~ndi.binary_dilation(region, iterations=6)
    bnd = ndi.binary_dilation(region, iterations=3) & ~ndi.binary_erosion(region, iterations=3)
    boundary = float(real_grad[bnd].mean()) if bnd.any() else float("nan")
    ring = float(real_grad[outer].mean()) if outer.any() else float("nan")
    inner_std = float(real_gray[inner].std()) if inner.any() else float("nan")

    return {
        "struct": struct,
        "tex": tex,
        "lapR": lap_r,
        "lapC": lap_c,
        "lap_ratio": lap_r / max(lap_c, 1e-6),
        "ncc_cad": ncc,
        "boundary_ratio": boundary / max(ring, 1e-6),
        "inner_std": inner_std,
        "centroid": (float(xs.mean()), float(ys.mean())),
        "bbox": (int(x0), int(y0), int(x1), int(y1)),
    }


# --------------------------------------------------------------------------------------
# decision
# --------------------------------------------------------------------------------------
def decide(rows, min_visible=MIN_VISIBLE_AREA):
    """rows: one dict per JSON part (with 'region'/'features' filled in)."""
    fam = {}
    for r in rows:
        if r["verdict_evaluatable"]:
            fam.setdefault(r["family"], []).append(r)
    fam_median = {}
    for k, members in fam.items():
        vals = [m["features"]["lapR"] for m in members]
        fam_median[k] = float(np.median(vals)) if len(vals) >= 3 else None

    for r in rows:
        if not r["verdict_evaluatable"]:
            r.update(verdict="NOT_VISIBLE_IN_CAD",
                     reason=f"only {r['largest_component']} px visible in CAD render "
                            f"(< {min_visible} px)")
            continue
        f, med = r["features"], fam_median[r["family"]]
        n_family = len(fam[r["family"]])

        if not np.isnan(f["struct"]) and f["struct"] < STRUCT_ABSENT:
            r.update(verdict="ABSENT",
                     reason=f"no CAD structure supported in real image "
                            f"(struct={f['struct']:.2f} < {STRUCT_ABSENT})")
        elif med is not None and f["lapR"] < LAP_FAMILY_RATIO * med:
            r.update(verdict="ABSENT",
                     reason=f"detail collapse vs family median "
                            f"(lapR={f['lapR']:.0f} < {LAP_FAMILY_RATIO:.2f}x{med:.0f})")
        elif med is None and f["tex"] < TEX_FLOOR:
            r.update(verdict="ABSENT",
                     reason=f"texture energy far below CAD (tex={f['tex']:.2f} < {TEX_FLOOR})")
        else:
            why = []
            if not np.isnan(f["struct"]):
                why.append(f"struct={f['struct']:.2f}")
            why.append(f"tex={f['tex']:.2f}")
            why.append(f"lapR={f['lapR']:.0f}"
                       + (f"/{med:.0f}" if med else f"/CAD={f['lapC']:.0f}"))
            r.update(verdict="PRESENT", reason=", ".join(why))
        r["family_size"] = n_family
        r["family_median_lapR"] = med
    return rows


# --------------------------------------------------------------------------------------
# visualisation
# --------------------------------------------------------------------------------------
def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _contours(region: np.ndarray):
    u8 = region.astype(np.uint8)
    u8 = cv2.dilate(u8, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in cnts if cv2.contourArea(c) > 200]


def annotate(image: np.ndarray, rows, title: str, zoom_absent: bool = True) -> Image.Image:
    """Draw part verdicts on an RGB image + a summary/legend bar on top."""
    img = Image.fromarray(image.copy()).convert("RGBA")
    overlay = np.zeros((img.size[1], img.size[0], 4), np.uint8)
    total_px = img.size[0] * img.size[1]

    evaluable = [r for r in rows if r["verdict"] != "NOT_VISIBLE_IN_CAD"]
    absent = [r for r in evaluable if r["verdict"] == "ABSENT"]

    for r in evaluable:
        colour = GREEN if r["verdict"] == "PRESENT" else RED
        alpha = 130 if r["verdict"] == "ABSENT" else 55
        thickness = 6 if r["verdict"] == "ABSENT" else 3
        cnts = _contours(r["region"])
        if r["region"].sum() < 0.15 * total_px:      # don't flood-fill huge regions
            cv2.fillPoly(overlay, cnts, colour + (alpha,))
        cv2.drawContours(overlay, cnts, -1, colour + (255,), thickness)

    img = Image.alpha_composite(img, Image.fromarray(overlay))
    draw = ImageDraw.Draw(img)

    # font sizes scale with the image so previews stay readable
    W = img.size[0]
    f_marker = _font(max(22, int(W * 0.0075)))
    f_title = _font(max(30, int(W * 0.0115)))
    f_leg = _font(max(18, int(W * 0.0068)))

    # numbered markers at the part centroid (push apart when two parts overlap)
    rad = max(18, int(W * 0.0065))
    step = 2.4 * rad
    offsets = [(0, 0), (0, step), (0, -step), (step, 0), (-step, 0),
               (0, 2 * step), (0, -2 * step), (2 * step, step), (-2 * step, step)]
    placed = []
    for i, r in enumerate(evaluable, start=1):
        cx0, cy0 = r["features"]["centroid"]
        colour = GREEN if r["verdict"] == "PRESENT" else RED
        cx, cy = cx0, cy0
        for dx, dy in offsets:
            cx, cy = cx0 + dx, cy0 + dy
            if all((cx - px) ** 2 + (cy - py) ** 2 >= (2.3 * rad) ** 2 for px, py in placed):
                break
        placed.append((cx, cy))
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad],
                     fill=(255, 255, 255, 235), outline=colour + (255,), width=max(3, rad // 6))
        tw = draw.textlength(str(i), font=f_marker)
        draw.text((cx - tw / 2, cy - rad + 2), str(i), fill=colour + (255,), font=f_marker)

    # ---- summary / legend bar -------------------------------------------------
    n_pres = sum(1 for r in evaluable if r["verdict"] == "PRESENT")
    n_abs = len(absent)
    n_nv = sum(1 for r in rows if r["verdict"] == "NOT_VISIBLE_IN_CAD")

    pad = max(16, int(W * 0.006))
    y_title = max(10, int(W * 0.0035))
    y_sum = max(50, int(W * 0.0165))
    y_leg0 = max(90, int(W * 0.026))
    row_h = max(26, int(W * 0.0085))

    cols = 2 if len(evaluable) > 10 else 1
    lines = (len(evaluable) + cols - 1) // cols
    bar_h = y_leg0 + lines * row_h + pad

    bar = Image.new("RGBA", (img.size[0], bar_h), BAR_BG + (255,))
    bd = ImageDraw.Draw(bar)
    bd.text((pad, y_title), title, font=f_title, fill=(255, 255, 255, 255))
    bd.text((pad, y_sum),
            f"PRESENT: {n_pres}    ABSENT: {n_abs}    "
            f"NOT VISIBLE IN CAD: {n_nv}    (of {len(rows)} listed parts)",
            font=f_leg,
            fill=GREEN + (255,) if n_abs == 0 else RED + (255,))

    for i, r in enumerate(evaluable, start=1):
        col, row = divmod(i - 1, lines)
        x = pad + col * (img.size[0] // cols)
        y = y_leg0 + row * row_h
        colour = GREEN if r["verdict"] == "PRESENT" else RED
        dot = max(12, int(row_h * 0.55))
        bd.ellipse([x, y + row_h * 0.2, x + dot, y + row_h * 0.2 + dot], fill=colour + (255,))
        bd.text((x + dot + 10, y), f"{i}. {r['name'][:36]}  [{r['verdict']}]",
                font=f_leg, fill=(235, 235, 235, 255))

    out = Image.new("RGBA", (img.size[0], img.size[1] + bar_h), (0, 0, 0, 255))
    out.paste(bar, (0, 0))
    out.paste(img, (0, bar_h))

    # ---- zoom insets for absent parts -----------------------------------------
    if zoom_absent and absent:
        inset_h = max(340, int(img.size[0] * 0.13))
        pad = max(14, int(img.size[0] * 0.005))
        n = len(absent)
        panel_w = out.size[0]
        panel = Image.new("RGBA", (panel_w, inset_h + 2 * pad), BAR_BG + (255,))
        pd = ImageDraw.Draw(panel)
        f_ins = _font(max(16, int(panel_w * 0.006)))
        slot_w = (panel_w - pad * (n + 1)) // n
        for i, r in enumerate(absent):
            x0, y0, x1, y1 = r["features"]["bbox"]
            m = max(60, int(0.35 * max(x1 - x0, y1 - y0)))
            crop = image[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
            ci = Image.fromarray(crop).convert("RGB")
            ci.thumbnail((slot_w - 8, inset_h - int(inset_h * 0.16)))
            x = pad + i * (slot_w + pad)
            lab_h = int(inset_h * 0.13)
            panel.paste(ci, (x, pad + lab_h))
            pd.rectangle([x - 3, pad + lab_h - 3, x + ci.size[0] + 3, pad + lab_h + ci.size[1] + 3],
                         outline=RED + (255,), width=max(3, inset_h // 100))
            pd.text((x, pad + 2), f"ABSENT: {r['name'][:38]}", font=f_ins, fill=RED + (255,))
        final = Image.new("RGBA", (out.size[0], out.size[1] + panel.size[1]), (0, 0, 0, 255))
        final.paste(out, (0, 0))
        final.paste(panel, (0, out.size[1]))
        out = final
    return out.convert("RGB")


def side_by_side(a: Image.Image, b: Image.Image, labels=("CAD model", "Real image"),
                 height=1500) -> Image.Image:
    def scaled(im, s):
        return im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))),
                         Image.LANCZOS)

    s = height / max(a.size[1], b.size[1])
    a, b = scaled(a, s), scaled(b, s)
    gap, top = 12, 64
    W = a.size[0] + b.size[0] + gap * 3
    H = max(a.size[1], b.size[1]) + top + gap
    canvas = Image.new("RGB", (W, H), (12, 12, 14))
    d = ImageDraw.Draw(canvas)
    f = _font(40)
    canvas.paste(a, (gap, top))
    canvas.paste(b, (gap * 2 + a.size[0], top))
    d.text((gap, 12), labels[0], font=f, fill=(255, 255, 255))
    d.text((gap * 2 + a.size[0], 12), labels[1], font=f, fill=(255, 255, 255))
    return canvas


def preview(im: Image.Image, max_w=2000) -> Image.Image:
    if im.size[0] <= max_w:
        return im
    return im.resize((max_w, int(im.size[1] * max_w / im.size[0])), Image.LANCZOS)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def run(data_dir: Path, out_dir: Path, align: str = "none") -> Path:
    mask_path, json_path, cad_path, real_paths = discover(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask = load_mask(mask_path)
    parts = load_parts(json_path, mask_path)
    cad_rgb = np.array(Image.open(cad_path).convert("RGB"))
    if cad_rgb.shape[:2] != mask.shape:
        sys.exit(f"[error] CAD image {cad_path.name} {cad_rgb.shape[:2]} != mask {mask.shape}")

    cad_gray = cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    cad_grad, cad_lap = _grad(cad_gray), ndi.laplace(cad_gray)

    if align == "auto":
        warp = estimate_alignment(cad_rgb, real_paths[0])
    else:
        warp = None

    print(f"sample : {data_dir}")
    print(f"mask   : {mask_path.name}   json: {json_path.name}   cad: {cad_path.name}")
    print(f"reals  : {', '.join(p.name for p in real_paths)}")
    print(f"align  : {'homography -> real frame' if warp is not None else 'identity (co-registered)'}\n")

    csv_rows = []
    compare_paths = []

    for real_path in real_paths:
        real_rgb = np.array(Image.open(real_path).convert("RGB"))
        if real_rgb.shape[:2] != mask.shape:
            print(f"[skip] {real_path.name}: size {real_rgb.shape[:2]} != mask {mask.shape}")
            continue
        if warp is not None:
            real_for_mask = cv2.warpPerspective(real_rgb, warp, (mask.shape[1], mask.shape[0]))
        else:
            real_for_mask = real_rgb

        real_gray = cv2.cvtColor(real_for_mask, cv2.COLOR_RGB2GRAY).astype(np.float64)
        real_grad, real_lap = _grad(real_gray), ndi.laplace(real_gray)

        rows = []
        for p in parts:
            region, area, largest = visible_region(mask, p["StencilValue"])
            row = {
                "image": real_path.name,
                "stencil": p["StencilValue"],
                "name": p["Name"],
                "family": family_key(p["Name"]),
                "visible_area": area,
                "largest_component": largest,
                "region": region,
                "features": None,
                "verdict_evaluatable": region is not None and area >= MIN_VISIBLE_AREA,
            }
            if row["verdict_evaluatable"]:
                row["features"] = part_features(cad_gray, real_gray, cad_grad, real_grad,
                                                cad_lap, real_lap, region)
            rows.append(row)
        decide(rows)

        # ---- report -----------------------------------------------------------
        title = f"{real_path.name}  vs  {cad_path.name}"
        print("=" * 110)
        print(title)
        print("=" * 110)
        print(f"{'#':>3} {'stencil':>7} {'part':<38} {'verdict':<19} {'area':>8} "
              f"{'struct':>6} {'tex':>5} {'lapR':>7} {'lapR/med':>8}  reason")
        for i, r in enumerate(rows, start=1):
            if r["features"]:
                f = r["features"]
                med = r.get("family_median_lapR")
                s = f"{f['struct']:.2f}" if not np.isnan(f["struct"]) else " n/a"
                ratio = (f"{f['lapR'] / med:.2f}" if med else f"{f['lap_ratio']:.2f}")
                print(f"{i:>3} {r['stencil']:>7} {r['name'][:38]:<38} {r['verdict']:<19} "
                      f"{r['visible_area']:>8} {s:>6} {f['tex']:>5.2f} {f['lapR']:>7.0f} "
                      f"{ratio:>8}  {r['reason']}")
            else:
                print(f"{i:>3} {r['stencil']:>7} {r['name'][:38]:<38} {r['verdict']:<19} "
                      f"{r['visible_area']:>8} {'-':>6} {'-':>5} {'-':>7} {'-':>8}  {r['reason']}")
            csv_rows.append({
                "image": r["image"], "stencil": r["stencil"], "name": r["name"],
                "family": r["family"], "verdict": r["verdict"],
                "visible_area": r["visible_area"],
                "struct": "" if not r["features"] else round(r["features"]["struct"], 3),
                "tex": "" if not r["features"] else round(r["features"]["tex"], 3),
                "lapR": "" if not r["features"] else round(r["features"]["lapR"], 1),
                "family_median_lapR": r.get("family_median_lapR") or "",
                "ncc_cad": "" if not r["features"] else round(r["features"]["ncc_cad"], 3),
                "reason": r["reason"],
            })

        # ---- images -----------------------------------------------------------
        ann_real = annotate(real_rgb, rows, f"PART PRESENCE - REAL: {real_path.name}")
        ann_cad = annotate(cad_rgb, rows, f"PART PRESENCE - CAD: {cad_path.name}",
                           zoom_absent=False)
        stem = real_path.stem
        ann_real.save(out_dir / f"{stem}_presence_real.png")
        ann_cad.save(out_dir / f"{stem}_presence_cad.png")
        preview(ann_real).save(out_dir / f"{stem}_presence_real_preview.jpg", quality=88)
        preview(ann_cad).save(out_dir / f"{stem}_presence_cad_preview.jpg", quality=88)

        cmp_img = side_by_side(ann_cad, ann_real)
        cmp_path = out_dir / f"{stem}_compare.jpg"
        preview(cmp_img, 2400).save(cmp_path, quality=90)
        compare_paths.append(cmp_path)

        n_abs = sum(1 for r in rows if r["verdict"] == "ABSENT")
        print(f"\n-> {n_abs} absent part(s); "
              f"images written: {stem}_presence_real.png, {stem}_presence_cad.png, "
              f"{stem}_compare.jpg\n")

    # ---- tables ---------------------------------------------------------------
    if csv_rows:
        with open(out_dir / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        (out_dir / "results.json").write_text(json.dumps(csv_rows, indent=2))
    print(f"tables : {out_dir/'summary.csv'}, {out_dir/'results.json'}")
    return compare_paths[0] if compare_paths else out_dir


def estimate_alignment(cad_rgb: np.ndarray, real_path: Path) -> np.ndarray | None:
    """Optional CAD->real homography (SIFT + RANSAC). Returns None if not reliable."""
    real = np.array(Image.open(real_path).convert("RGB"))
    if real.shape[:2] != cad_rgb.shape[:2]:
        print("[align] different resolutions - keeping identity")
        return None
    sift = cv2.SIFT_create(nfeatures=6000)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(real, cv2.COLOR_RGB2GRAY), None)
    if d1 is None or d2 is None:
        return None
    bf = cv2.BFMatcher()
    good = [a for a, b in bf.knnMatch(d1, d2, k=2) if a.distance < 0.75 * b.distance]
    if len(good) < 40:
        print(f"[align] only {len(good)} reliable matches - keeping identity")
        return None
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    n_inl = int(inl.sum()) if inl is not None else 0
    if H is None or n_inl < 40:
        print(f"[align] homography rejected ({n_inl} inliers) - keeping identity")
        return None
    print(f"[align] homography accepted with {n_inl}/{len(good)} inliers")
    return H


def main():
    ap = argparse.ArgumentParser(description="CAD vs real part presence check (PS1)")
    ap.add_argument("--data", required=True, help="sample folder (e.g. AI_sample_CAD)")
    ap.add_argument("--out", default=None, help="output folder (default <data>/../output/<name>)")
    ap.add_argument("--align", choices=["none", "auto"], default="none",
                    help="none = CAD mask already registered with the real image")
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out) if args.out else Path("output") / data_dir.name
    run(data_dir, out_dir, align=args.align)


if __name__ == "__main__":
    main()
