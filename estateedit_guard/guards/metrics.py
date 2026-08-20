import cv2
import numpy as np
from PIL import Image
from estateedit_guard.image_ops import mask_to_bool, pil_to_float01


def outside_mask_mae(source: Image.Image, edited: Image.Image, mask: Image.Image, *, dilate_px=8):
    src, out = pil_to_float01(source), pil_to_float01(edited)
    m = mask_to_bool(mask).astype(np.uint8)
    if dilate_px:
        m = cv2.dilate(m, np.ones((dilate_px, dilate_px), np.uint8), iterations=1)
    protected = m == 0
    if protected.sum() == 0:
        return 1.0
    per_pixel = np.abs(src - out).mean(axis=-1)
    return float(per_pixel[protected].mean())


def edge_shift_px(
    source: Image.Image,
    edited: Image.Image,
    mask: Image.Image,
    *,
    canny_low=80,
    canny_high=160,
    dilate_mask_px=12,
    percentile=95.0,
):
    src_edges = cv2.Canny(np.asarray(source.convert("L")), canny_low, canny_high) > 0
    out_edges = cv2.Canny(np.asarray(edited.convert("L")), canny_low, canny_high) > 0

    m = mask_to_bool(mask).astype(np.uint8)
    if dilate_mask_px:
        m = cv2.dilate(m, np.ones((dilate_mask_px, dilate_mask_px), np.uint8), 1)
    protected = m == 0
    src_edges &= protected
    out_edges &= protected

    if src_edges.sum() == 0 or out_edges.sum() == 0:
        return 0.0

    # For every source edge pixel, measure distance to the closest output edge.
    dist = cv2.distanceTransform((~out_edges).astype(np.uint8), cv2.DIST_L2, 3)
    return float(np.percentile(dist[src_edges], percentile))


def depth_consistency(source_depth: np.ndarray, edited_depth: np.ndarray, mask: Image.Image, *, dilate_px=10):
    if source_depth.shape != edited_depth.shape:
        raise ValueError("Depth maps must have identical shapes")

    m = mask_to_bool(mask).astype(np.uint8)
    if dilate_px:
        m = cv2.dilate(m, np.ones((dilate_px, dilate_px), np.uint8), 1)
    protected = m == 0
    if protected.sum() < 32:
        return 0.0

    a = source_depth[protected].astype(np.float32)
    b = edited_depth[protected].astype(np.float32)
    # Monocular depth is scale-ambiguous, so normalize in the protected area.
    a /= np.median(a) + 1e-6
    b /= np.median(b) + 1e-6
    rel = np.abs(a - b) / (np.abs(a) + 1e-4)
    robust_error = float(np.median(np.clip(rel, 0.0, 2.0)))
    return float(np.clip(1.0 - robust_error, 0.0, 1.0))
