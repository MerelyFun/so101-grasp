"""Confirm a clearly empty lift from two overhead images of the snack table."""

import numpy as np
from scipy import ndimage

from pi05_snacks_vision import FRUIT_HEIGHT_M, SOURCE_BOUNDS_XY, _fruit_components, _fruit_mask


# Calibrated for the fixed overhead camera. A lifted fruit can still look near
# its starting position when seen from above. Require agreement in position,
# scale, silhouette and appearance before declaring both fruits on the table.
MAX_CENTER_SHIFT_AT_224_PX = 1.65
MAX_OVERVIEW_SHIFT_AT_224_PX = 2.40
MIN_AREA_RATIO = 0.87
MAX_AREA_RATIO = 1.10
MIN_MASK_IOU = 0.78
MAX_MEDIAN_COLOR_CHANGE = 23.0

# Row/column search bounds, color pixel count and span for the snack_overview
# camera at 224×224. The source regions separate the fruit from the carton,
# bright arm, loose chip and bowl in the same view.
OVERVIEW_SOURCE = {
    "apple": ((149, 112), (183, 152), (230, 450), (14, 28), (14, 28)),
    "banana": ((109, 115), (138, 151), (125, 275), (12, 25), (15, 32)),
}


def _fruit_agreement(before, after, object_name):
    initial = _fruit_components(before, object_name)
    lifted = _fruit_components(after, object_name)
    if len(initial) != 1 or not lifted:
        return {
            "unchanged": False, "reason": "fruit_outline_not_unique",
            "before_candidates": len(initial), "after_candidates": len(lifted),
        }

    initial_points, initial_center, world_center, _ = initial[0]
    lifted_points, lifted_center, _, _ = min(lifted, key=lambda item: np.linalg.norm(item[1] - initial_center))
    low, high = SOURCE_BOUNDS_XY[object_name]
    if np.any(world_center < low) or np.any(world_center > high):
        return {"unchanged": False, "reason": "reference_outside_pickup_region"}
    return _compare_outlines(before, after, initial_points, initial_center, lifted_points, lifted_center,
                             MAX_CENTER_SHIFT_AT_224_PX)


def _overview_outlines(rgb, object_name):
    low, high, area_range, row_range, column_range = OVERVIEW_SOURCE[object_name]
    scale = rgb.shape[0] / 224
    mask = _fruit_mask(rgb, object_name)
    structure = np.ones((3, 3), dtype=bool)
    labels, _ = ndimage.label(mask | ndimage.binary_closing(mask, structure=structure), structure=structure)
    areas = np.bincount(labels.ravel())[1:] / scale ** 2
    outlines = []
    for label in np.flatnonzero((areas >= area_range[0]) & (areas <= area_range[1])) + 1:
        points = np.column_stack(np.nonzero(labels == label))
        center = points.mean(axis=0)
        row_span, column_span = (np.ptp(points, axis=0) + 1) / scale
        if (np.all(center / scale >= low) and np.all(center / scale <= high)
                and row_range[0] <= row_span <= row_range[1]
                and column_range[0] <= column_span <= column_range[1]):
            outlines.append((points, center))
    return outlines


def _overview_agreement(before, after, object_name):
    initial = _overview_outlines(before, object_name)
    lifted = _overview_outlines(after, object_name)
    if len(initial) != 1 or not lifted:
        return {
            "unchanged": False, "reason": "fruit_outline_not_unique",
            "before_candidates": len(initial), "after_candidates": len(lifted),
        }
    initial_points, initial_center = initial[0]
    lifted_points, lifted_center = min(lifted, key=lambda item: np.linalg.norm(item[1] - initial_center))
    return _compare_outlines(before, after, initial_points, initial_center, lifted_points, lifted_center,
                             MAX_OVERVIEW_SHIFT_AT_224_PX, register=True)


def _compare_outlines(before, after, initial_points, initial_center, lifted_points, lifted_center, max_shift,
                      *, register=False):
    shape = before.shape[:2]
    displacement = lifted_center - initial_center
    center_shift = float(np.linalg.norm(displacement))
    max_shift_px = max_shift * shape[0] / 224
    offset = np.zeros(2, dtype=int)
    # Correct small translations in the oblique silhouette comparison. This
    # tolerates a nudge along the table without accepting a larger displacement.
    if register and center_shift <= max_shift_px:
        offset = np.rint(displacement).astype(int)

    for points in (initial_points, lifted_points, lifted_points - offset):
        if np.any(points.min(axis=0) <= 0) or np.any(points.max(axis=0) >= np.asarray(shape) - 1):
            return {"unchanged": False, "reason": "fruit_outline_clipped"}

    before_pixels = np.ravel_multi_index(initial_points.T, shape)
    after_pixels = np.ravel_multi_index((lifted_points - offset).T, shape)
    common = np.intersect1d(before_pixels, after_pixels, assume_unique=True)
    iou = len(common) / (len(before_pixels) + len(after_pixels) - len(common))
    area_ratio = len(after_pixels) / len(before_pixels)

    color_change = None
    if common.size:
        rows, columns = np.unravel_index(common, shape)
        delta = (before[rows, columns].astype(np.int16)
                 - after[rows + offset[0], columns + offset[1]].astype(np.int16))
        color_change = float(np.median(np.abs(delta).mean(axis=1)))
    unchanged = (
        center_shift <= max_shift_px
        and MIN_AREA_RATIO <= area_ratio <= MAX_AREA_RATIO
        and iou >= MIN_MASK_IOU
        and color_change is not None and color_change <= MAX_MEDIAN_COLOR_CHANGE
    )
    return {
        "unchanged": unchanged,
        "reason": "outline_matches_reference" if unchanged else "fruit_outline_or_appearance_changed",
        "center_shift_px": round(center_shift, 3),
        "area_ratio": round(area_ratio, 3),
        "mask_overlap_iou": round(iou, 3),
        "median_color_change": None if color_change is None else round(color_change, 2),
    }


def _validate_pair(before_rgb, lifted_rgb, camera):
    if (
        before_rgb.ndim != 3 or before_rgb.shape[2] != 3 or min(before_rgb.shape[:2]) < 64
        or before_rgb.shape[0] != before_rgb.shape[1] or before_rgb.shape != lifted_rgb.shape
        or before_rgb.dtype != np.uint8 or lifted_rgb.dtype != np.uint8
    ):
        raise ValueError(f"Expected two same-size square RGB uint8 frames from the {camera} snack camera")


def confirm_empty_lift(before_rgb, lifted_rgb, object_name, *, overview_pair=None):
    """Check both fruits still match their unobstructed pre-pick silhouettes.

    Use this only for consecutive before-approach and after-lift frames in the
    fixed snack scene. The optional ``overview_pair`` contains the same instants
    from ``snack_overview``, which can see the fruit beneath the lifted gripper.
    An uncertain result leaves the ordinary sequence running.
    """
    if object_name not in FRUIT_HEIGHT_M:
        raise ValueError(f"Unsupported snack: {object_name}")
    _validate_pair(before_rgb, lifted_rgb, "overhead")
    fruit = {name: _fruit_agreement(before_rgb, lifted_rgb, name) for name in FRUIT_HEIGHT_M}
    views = {name: ["overhead"] if check["unchanged"] else [] for name, check in fruit.items()}
    result = {"fruit": fruit, "confirmation_views": views}
    if overview_pair is not None:
        _validate_pair(*overview_pair, "overview")
        overview_fruit = {name: _overview_agreement(*overview_pair, name) for name in FRUIT_HEIGHT_M}
        for name, check in overview_fruit.items():
            if check["unchanged"]:
                views[name].append("snack_overview")
        result["overview_fruit"] = overview_fruit

    confirmed = all(views.values())
    return {"confirmed_empty": confirmed, "status": "empty" if confirmed else "unknown", **result}

