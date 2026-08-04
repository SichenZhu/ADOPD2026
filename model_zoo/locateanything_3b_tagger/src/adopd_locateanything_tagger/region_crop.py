# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared region-marker + ROI-crop utilities for ADOPD dual-image region tagging.

ONE source of truth imported by BOTH the training dataloader
(locany_finetune_magi_stream.py) and the eval scorer, so train/eval crops are
byte-identical (the VLM tagger repeatedly got burned by eval-format drift).

Dual-image region classification: given a document page and ONE region
(polygon + bbox in PIXEL coords) plus its content-type tag, the model sees two
images, both generated ONLINE (never pre-written to disk):

  image-1 = the full page with the region MARKED (polygon outline + tint), so the
            model knows WHERE on the page to look (global position / context).
  image-2 = an ROI CROP of the region (per-class polygon strategy), so the model
            sees the local DETAIL a full page can't resolve for small regions.

Per-class crop strategy (ported verbatim from the Qwen3.5-VL tagger's
_iter_adopd_tag_samples): context classes (color blocks / dialog boxes, judged on
the FINE pre-merge label) get a plain bbox RECT crop with NO polygon blackout and a
larger pad (frame / colored ground / on-page context is the cue, blackout would
delete it); borderless context gets an even larger pad; texture classes get a tight
pad + polygon-outside blackout. Blackout is skipped adaptively when it would turn
more than _ROI_BLACKOUT_MAX_BLACK of the crop black (thin lines / backgrounds whose
polygon ~ bbox would otherwise become illegible all-black tiles).
"""
from __future__ import annotations

import numpy as np
import cv2
from PIL import Image


# --- Per-class strategy (keys = FINE 17-class names, matched pre-merge) ---
_ADOPD_TAG_CONTEXT_CLASSES = frozenset({
    "Bordered Color Block", "Borderless Color Block",
    "Bordered Dialog Box", "Borderless Dialog Box",
})
_ADOPD_TAG_BORDERLESS_CLASSES = frozenset({
    "Borderless Color Block", "Borderless Dialog Box",
})
_ROI_PAD_PCT = 0.15            # texture classes (masked polygon)
_ROI_CONTEXT_PAD_PCT = 0.40    # bordered context classes (rect, no blackout)
_ROI_BORDERLESS_PAD_PCT = 1.0  # borderless context classes (rect, no blackout, huge pad)
_ROI_MIN_SIDE_PX = 16 * 2 + 1  # encoder factor floor; skinny crops else rejected
_ROI_BLACKOUT_MAX_BLACK = 0.78  # skip blackout above this black fraction (rescue lines/bg)

# Marker drawing
_MARKER_OUTLINE_RGB = (255, 0, 0)
_MARKER_TINT_RGB = (255, 0, 0)
_MARKER_TINT_ALPHA = 0.18


def _expand_to_min(lo: int, hi: int, bound: int, min_side: int) -> tuple[int, int]:
    """Grow [lo, hi) to at least min_side within [0, bound], spilling deficit to the
    opposite side when one bound is hit. Verbatim from the VLM tagger."""
    if hi - lo >= min_side:
        return lo, hi
    if bound <= min_side:
        return 0, bound
    need = min_side - (hi - lo)
    grow_lo = need // 2
    new_lo = lo - grow_lo
    new_hi = hi + (need - grow_lo)
    if new_lo < 0:
        new_hi += -new_lo
        new_lo = 0
    if new_hi > bound:
        new_lo -= new_hi - bound
        new_hi = bound
    return max(0, new_lo), min(bound, new_hi)


def _polys_to_pixel_lists(polygons, width: int, height: int) -> list[np.ndarray]:
    """Normalize polygon input to a list of (N,2) int32 pixel-coord arrays.

    Accepts polygons as either:
      - pixel-space flat lists [x0,y0,x1,y1,...] or nested [[x,y],...] (used directly), or
      - 0-1000 normalized flat lists (set normalized=True via width/height scaling upstream).
    This helper assumes PIXEL coords already; callers denormalize before calling.
    """
    out: list[np.ndarray] = []
    for poly in polygons or []:
        if poly is None:
            continue
        # flat [x0,y0,...] ?
        if len(poly) >= 6 and all(isinstance(v, (int, float)) for v in poly):
            pts = np.array(
                [(int(round(poly[i])), int(round(poly[i + 1]))) for i in range(0, len(poly) - 1, 2)],
                dtype=np.int32,
            )
        # nested [[x,y],...] ?
        elif len(poly) >= 3 and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in poly):
            pts = np.array([(int(round(p[0])), int(round(p[1]))) for p in poly], dtype=np.int32)
        else:
            continue
        if len(pts) >= 3:
            out.append(pts)
    return out


def build_region_marker(
    base_rgb: np.ndarray,
    bbox_px: tuple[float, float, float, float],
    polygons_px: list,
    *,
    long_edge: int = 0,
) -> Image.Image:
    """Full page with the region marked, so the model sees WHERE the region is in
    global context. ~49% of regions are <1% of the page, so a thin polygon outline is
    invisible at the resized resolution. Strategy: (1) translucent polygon tint, (2) a
    polygon/bbox outline, (3) ALWAYS draw the bbox rectangle on top with a stroke scaled
    to survive the downscale to long_edge, so even tiny regions are clearly boxed.
    Does not mutate base_rgb."""
    h, w = base_rgb.shape[:2]
    canvas = base_rgb.copy()
    polys = _polys_to_pixel_lists(polygons_px, w, h)

    # Stroke must survive the downscale to long_edge: size it in OUTPUT pixels (>=3 px
    # after resize) then map back to source px. e.g. region drawn at full res, then the
    # whole page shrinks to 1024 long edge -> a 3px output line needs ceil(3 * w/long)
    # source px.
    scale = (max(w, h) / long_edge) if long_edge and max(w, h) > long_edge else 1.0
    stroke = max(2, int(round(4 * scale)))

    x0, y0, x1, y1 = [int(round(v)) for v in bbox_px]
    overlay = canvas.copy()
    if polys:
        cv2.fillPoly(overlay, polys, _MARKER_TINT_RGB)
    else:
        cv2.rectangle(overlay, (x0, y0), (x1, y1), _MARKER_TINT_RGB, thickness=-1)
    cv2.addWeighted(overlay, _MARKER_TINT_ALPHA, canvas, 1 - _MARKER_TINT_ALPHA, 0, canvas)
    if polys:
        cv2.polylines(canvas, polys, isClosed=True, color=_MARKER_OUTLINE_RGB, thickness=stroke)
    # Always draw the bbox rectangle too: it is the most legible "look here" cue for
    # small regions whose polygon outline vanishes when the page is downscaled.
    cv2.rectangle(canvas, (x0, y0), (x1, y1), _MARKER_OUTLINE_RGB, thickness=stroke)

    img = Image.fromarray(canvas)
    if long_edge and max(img.size) > long_edge:
        s = long_edge / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.BILINEAR)
    return img


def build_region_roi_crop(
    base_rgb: np.ndarray,
    bbox_px: tuple[float, float, float, float],
    polygons_px: list,
    fine_label: str,
    *,
    long_edge: int = 0,
) -> Image.Image | None:
    """Per-class ROI crop of the region. Returns a PIL.Image, or None if unbuildable.

    base_rgb: full page RGB ndarray (HxWx3). bbox_px/polygons_px in PIXEL coords.
    fine_label: pre-merge 17-class label (decides crop strategy). long_edge>0 caps size.
    """
    h_b, w_b = base_rgb.shape[:2]
    bx0, by0, bx1, by1 = bbox_px
    bw, bh = bx1 - bx0, by1 - by0

    is_context = fine_label in _ADOPD_TAG_CONTEXT_CLASSES
    if is_context and fine_label in _ADOPD_TAG_BORDERLESS_CLASSES:
        eff_pad = _ROI_BORDERLESS_PAD_PCT
    elif is_context:
        eff_pad = _ROI_CONTEXT_PAD_PCT
    else:
        eff_pad = _ROI_PAD_PCT

    pad_x, pad_y = bw * eff_pad, bh * eff_pad
    cx0 = max(0, int(round(bx0 - pad_x)))
    cy0 = max(0, int(round(by0 - pad_y)))
    cx1 = min(w_b, int(round(bx1 + pad_x)))
    cy1 = min(h_b, int(round(by1 + pad_y)))
    cx0, cx1 = _expand_to_min(cx0, cx1, w_b, _ROI_MIN_SIDE_PX)
    cy0, cy1 = _expand_to_min(cy0, cy1, h_b, _ROI_MIN_SIDE_PX)
    if cx1 - cx0 < 4 or cy1 - cy0 < 4:
        return None

    roi = base_rgb[cy0:cy1, cx0:cx1, :].copy()
    rh, rw = roi.shape[:2]
    if not is_context:
        poly_mask = np.zeros((rh, rw), dtype=np.uint8)
        any_poly = False
        for pts in _polys_to_pixel_lists(polygons_px, w_b, h_b):
            local = pts - np.array([cx0, cy0], dtype=np.int32)
            cv2.fillPoly(poly_mask, [local], 255)
            any_poly = True
        if any_poly:
            black_frac = float((poly_mask == 0).mean())
            if black_frac <= _ROI_BLACKOUT_MAX_BLACK:
                roi[poly_mask == 0] = 0

    img = Image.fromarray(roi)
    if long_edge and max(img.size) > long_edge:
        s = long_edge / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.BILINEAR)
    return img


def denorm_polygons(polygons_norm, width: int, height: int) -> list:
    """Convert 0-1000 normalized polygons (flat or nested) to PIXEL flat lists."""
    out = []
    for poly in polygons_norm or []:
        if not poly:
            continue
        if all(isinstance(v, (int, float)) for v in poly):  # flat [x0,y0,x1,y1,...]
            flat = []
            for i in range(0, len(poly) - 1, 2):
                flat.append(poly[i] / 1000.0 * width)
                flat.append(poly[i + 1] / 1000.0 * height)
            out.append(flat)
        else:  # nested [[x,y],...]
            out.append([(p[0] / 1000.0 * width, p[1] / 1000.0 * height) for p in poly])
    return out


def denorm_bbox(box_norm, width: int, height: int) -> tuple[float, float, float, float]:
    """Convert a 0-1000 [x1,y1,x2,y2] box to pixel coords."""
    x1, y1, x2, y2 = box_norm
    return (x1 / 1000.0 * width, y1 / 1000.0 * height, x2 / 1000.0 * width, y2 / 1000.0 * height)
