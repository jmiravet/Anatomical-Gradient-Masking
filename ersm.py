"""
ERSM — Explainability-guided Region Selection Method.

Heatmap-native implementation: every stage produces and consumes
continuous spatial masks rather than bounding boxes.

Pipeline
--------
  segment_lungs       → binary mask per detected lung (filled contour)
  get_anatomical_mask → pathology-aware region mask, float [0, 1]
  apply_ersm          → cam × anatomical_mask, normalised to [0, 1]
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple


# ------------------------------------------------------------------ #
#  Lung segmentation                                                   #
# ------------------------------------------------------------------ #
def segment_lungs(image_np: np.ndarray) -> List[np.ndarray]:
    """
    Segments the lungs from a CXR image (uint8 grayscale, H×W).

    Returns up to 2 binary masks (float32 [0, 1], same spatial size as
    the input), one per detected lung (left, right), sorted by x-centroid.

    Algorithm (matches the original ERSM notebooks):
      1. Percentile contrast stretch (0th–80th percentile → full range).
      2. Multi-Otsu with 3 classes; threshold at t1 (brightest class =
         rib cage + lung borders).  This is the key fix vs. the old code,
         which incorrectly thresholded at t0 (darkest class).
      3. Vertical binary erosion (5×1) to sever the thin mediastinal
         bridge that connects the two lungs.
      4. binary_fill_holes to make each rib-cage arc a solid blob.
      5. XOR recovers the filled interiors (the actual lung fields).
      6. Horizontal binary erosion (1×3) to separate touching blobs.
      7. Split image at the vertical midline; pick the largest contour
         (by bounding-box area) from each half.
    """
    from skimage import exposure
    from skimage.filters import threshold_multiotsu
    from scipy import ndimage

    H, W = image_np.shape[:2]

    # Step 1 — percentile contrast stretch
    p_lo, p_hi = np.percentile(image_np, (0, 80))
    contrast = exposure.rescale_intensity(
        image_np, in_range=(p_lo, p_hi)
    ).astype(np.uint8)

    # Step 2 — threshold at the upper Otsu level (bright = lung borders + ribs)
    try:
        _, t1 = threshold_multiotsu(contrast, classes=3)
        _, th3 = cv2.threshold(contrast, int(t1), 255, cv2.THRESH_BINARY)
    except Exception:
        _, th3 = cv2.threshold(contrast, 205, 255, cv2.THRESH_BINARY)

    # Step 3 — vertical erosion: severs the mediastinal bridge
    th3 = ndimage.binary_erosion(th3, structure=np.ones((5, 1)))

    # Step 4 — fill holes: each rib-cage arc becomes a solid filled region
    th3fh = ndimage.binary_fill_holes(th3, structure=np.ones((1, 3)))

    # Step 5 — XOR: extracts only the filled interiors (lung fields)
    xor = np.logical_xor(th3, th3fh).astype(np.uint8) * 255

    # Step 6 — horizontal erosion: separates any remaining touching blobs
    xor = ndimage.binary_erosion(xor, structure=np.ones((1, 3))).astype(np.uint8) * 255

    # Step 7 — for each half find the largest contour by bounding-box area
    mid   = W // 2
    masks = []
    for x0, x1 in [(0, mid), (mid, W)]:
        half = np.zeros((H, W), dtype=np.uint8)
        half[:, x0:x1] = xor[:, x0:x1]
        contours, _ = cv2.findContours(half, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        best = max(
            contours,
            key=lambda c: cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3],
        )
        m = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(m, [best], -1, 255, cv2.FILLED)
        if m.any():
            masks.append(m.astype(np.float32) / 255.0)

    return masks


# ------------------------------------------------------------------ #
#  Pathology-aware anatomical mask                                     #
# ------------------------------------------------------------------ #
def get_anatomical_mask(
    lung_masks: List[np.ndarray],
    pathology:  str,
    soft_sigma: float = 5.0,
) -> np.ndarray:
    """
    Builds a float [0, 1] anatomical region heatmap from lung masks.

    Spatial encoding per pathology (matches original ERSM notebooks):
    ----------------------------------------------------------------
    Pleural effusion
        Binary mask restricted to the **bottom 1/3** of each detected
        lung (yl + 2*h//3 … yl+h).  Fluid accumulates at the lung base.

    Cardiomegaly
        Binary mask covering the **lower half of the bounding box that
        spans both lungs** (mediastinum + inner lower lung portions).
        This corresponds to the cardiac silhouette region.

    All other pathologies (Atelectasis, Lung Opacity, Consolidation,
    Pneumothorax)
        Full lung union mask (equal weight everywhere inside the lungs).

    `soft_sigma` controls Gaussian edge smoothing applied after the
    mask is built.  Set to 0 to skip smoothing.
    """
    if not lung_masks:
        return np.ones((320, 320), dtype=np.float32)

    H, W     = lung_masks[0].shape[:2]
    p        = pathology.lower()
    combined = np.zeros((H, W), dtype=np.float32)

    def _bbox(mask: np.ndarray):
        rows = np.where(mask.sum(axis=1) > 0)[0]
        cols = np.where(mask.sum(axis=0) > 0)[0]
        if len(rows) == 0 or len(cols) == 0:
            return None
        return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])

    if p == "pleural effusion":
        # Bottom 1/3 of each lung (matches effusion.ipynb: yl+2*hl//3, 2*hl//3)
        for mask in lung_masks:
            bb = _bbox(mask)
            if bb is None:
                continue
            y_top, y_bot = bb[0], bb[1]
            height       = max(y_bot - y_top, 1)
            y_start      = y_top + int(2 * height / 3)
            region       = np.zeros((H, W), dtype=np.float32)
            region[y_start:y_bot + 1, :] = mask[y_start:y_bot + 1, :]
            combined = np.maximum(combined, region)

    elif p == "cardiomegaly":
        # Cardiac silhouette region: mediastinum + inner third of each lung,
        # lower half only. This captures the cardiac borders (cardiophrenic angles
        # and the mediastinal edges of both lungs) without including the full
        # lateral lung fields that are irrelevant to heart size.
        #
        # X: from the inner-third point of the image-left lung to the inner-third
        #    point of the image-right lung (covers mediastinal gap + cardiac borders).
        # Y: lower half of the combined lung extent (where the heart projects).
        bboxes = [_bbox(m) for m in lung_masks]
        bboxes = [b for b in bboxes if b is not None]
        if len(bboxes) >= 2:
            # Sort by x-centroid so sorted_bbs[0]=image-left, [1]=image-right
            sorted_bbs = sorted(bboxes, key=lambda b: (b[2] + b[3]) / 2)
            lbb = sorted_bbs[0]   # (y_top, y_bot, x_left, x_right) image-left lung
            rbb = sorted_bbs[1]   # image-right lung

            y_top   = min(lbb[0], rbb[0])
            y_bot   = max(lbb[1], rbb[1])
            y_start = y_top + (y_bot - y_top) // 2

            lw      = max(lbb[3] - lbb[2], 1)
            rw      = max(rbb[3] - rbb[2], 1)
            x_left  = max(0,     lbb[3] - lw // 3)   # inner third of image-left lung
            x_right = min(W - 1, rbb[2] + rw // 3)   # inner third of image-right lung

            combined[y_start:y_bot + 1, x_left:x_right + 1] = 1.0
        else:
            for mask in lung_masks:
                combined = np.maximum(combined, mask)

    else:
        # Full lung union: Atelectasis, Lung Opacity, Consolidation, Pneumothorax
        for mask in lung_masks:
            combined = np.maximum(combined, mask)

    if soft_sigma > 0:
        combined = cv2.GaussianBlur(combined, (0, 0), soft_sigma)
        c_max = combined.max()
        if c_max > 0:
            combined /= c_max

    return combined


# ------------------------------------------------------------------ #
#  Anatomical mask entry point                                         #
# ------------------------------------------------------------------ #
def apply_ersm(
    image_np:   np.ndarray,   # uint8 grayscale CXR, (H, W)
    pathology:  str,
    soft_sigma: float = 5.0,
) -> Optional[np.ndarray]:
    """
    Returns the anatomical region mask for `pathology` as a float [0, 1]
    heatmap at the same resolution as `image_np`.

    Returns None if lung segmentation yields no valid mask.
    Use `intersect_cam_with_mask` to combine the result with a Grad-CAM
    heatmap.
    """
    lung_masks = segment_lungs(image_np)
    if not lung_masks:
        return None

    anat_mask = get_anatomical_mask(lung_masks, pathology, soft_sigma=soft_sigma)
    if anat_mask.max() == 0:
        return None
    return anat_mask


# ------------------------------------------------------------------ #
#  CAM × anatomical mask intersection                                  #
# ------------------------------------------------------------------ #
def intersect_cam_with_mask(
    cam:       np.ndarray,             # float [0, 1] heatmap, (H, W)
    anat_mask: np.ndarray,             # float [0, 1] mask, any resolution
) -> Optional[np.ndarray]:
    """
    Multiplies a CAM heatmap by an anatomical mask and normalises the
    result to [0, 1].

    If the mask and the CAM have different spatial sizes, the mask is
    resized to match the CAM before multiplication.
    Returns None when the product is entirely zero (no overlap between
    the CAM activation and the anatomical region).
    """
    if anat_mask.shape[:2] != cam.shape[:2]:
        h, w      = cam.shape[:2]
        anat_mask = cv2.resize(anat_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    refined = cam * anat_mask
    if refined.max() == 0:
        return None
    refined /= refined.max()
    return refined


# ------------------------------------------------------------------ #
#  Evaluation helper (box-level; used by eval scripts)                #
# ------------------------------------------------------------------ #
def is_valid_ersm_box(
    ersm_box:     Tuple,
    image_size:   int   = 320,
    max_coverage: float = 0.8,
) -> bool:
    """Rejects boxes that cover too much of the image (failed localisation)."""
    x1, y1, x2, y2 = ersm_box
    return ((x2 - x1) * (y2 - y1)) / (image_size * image_size) < max_coverage
