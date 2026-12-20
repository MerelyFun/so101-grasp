"""Check fruit placement from the fixed snack-table overhead RGB camera."""

import numpy as np
from scipy import ndimage


# The camera looks straight down, with columns along world +Y and rows along +X.
# Calibration and tray inner dimensions are from scene_snacks.xml.
CAMERA_XY = np.array([0.158, 0.015])
CAMERA_HEIGHT_M = 0.750
CAMERA_HALF_FOV = np.tan(np.deg2rad(19.0))
TRAY_LOWER_XY = np.array([0.255, 0.179])
TRAY_UPPER_XY = np.array([0.381, 0.255])

# Representative silhouette heights are for fruit resting on a surface.
FRUIT_HEIGHT_M = {"apple": 0.026, "banana": 0.012}
SOURCE_BOUNDS_XY = {
    "apple": (np.array([0.300, -0.076]), np.array([0.347, -0.024])),
    "banana": (np.array([0.209, 0.075]), np.array([0.254, 0.126])),
}


def _fruit_mask(rgb, object_name):
    red, green, blue = np.moveaxis(rgb.astype(np.int32), 2, 0)
    if object_name == "apple":
        return (red >= 60) & (red - green >= 28) & (red - blue >= 30) & (green * 100 < red * 64)

    # Banana peel contains more blue than the saturated yellow robot links.
    return (
        (red >= 93) & (green >= 80) & (green - blue >= 31)
        & (green * 100 >= red * 74) & (green - red <= 10)
        & (blue * 100 >= green * 23) & (blue * 100 <= green * 59)
    )


def _fruit_components(rgb, object_name):
    height, width = rgb.shape[:2]
    meters_per_pixel = 2 * (CAMERA_HEIGHT_M - FRUIT_HEIGHT_M[object_name]) * CAMERA_HALF_FOV / height
    mask = _fruit_mask(rgb, object_name)
    # Closing one pixel joins tiny holes in the printed skin or shaded peel.
    mask |= ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel())[1:] * meters_per_pixel ** 2
    candidates = []
    for label in np.flatnonzero((areas >= 0.00065) & (areas <= 0.0031)) + 1:
        rows, columns = np.nonzero(labels == label)
        points = np.column_stack((rows, columns))
        center = points.mean(axis=0)
        world_center = CAMERA_XY + (center + 0.5 - np.array([height, width]) / 2) * meters_per_pixel
        # The arm base and the bowl of yellow chips lie outside the fruit work area.
        if not (0.188 <= world_center[0] <= 0.430 and -0.170 <= world_center[1] <= 0.274):
            continue
        offsets = (points - center) * meters_per_pixel
        _, axes = np.linalg.eigh(offsets.T @ offsets)
        minor, major = np.ptp(offsets @ axes, axis=0) + meters_per_pixel
        if object_name == "apple":
            matches = 0.033 <= minor <= major <= 0.069 and minor >= 0.66 * major
        else:
            matches = 0.067 <= major <= 0.124 and 0.009 <= minor <= 0.055 and minor <= 0.67 * major
        if matches:
            candidates.append((points, center, world_center, meters_per_pixel))
    return candidates


def fruit_image_pose(rgb, object_name):
    """Measure the visible tabletop silhouette in 224-pixel image coordinates."""
    candidates = _fruit_components(rgb, object_name)
    if len(candidates) != 1:
        return None
    points, center, _, _ = candidates[0]
    shape = np.asarray(rgb.shape[:2])
    if np.any(points.min(axis=0) == 0) or np.any(points.max(axis=0) == shape - 1):
        return None
    direction = np.zeros(2)
    if object_name == "banana":
        offsets = points - center
        moments = offsets.T @ offsets
        direction = np.array([moments[0, 0] - moments[1, 1], 2 * moments[0, 1]]) / np.trace(moments)
    return np.r_[(center + 0.5) * 224 / shape, direction]


def classify_snack(rgb, object_name):
    """Classify the visible fruit once the jaws have left it and the scene settled.

    The result uses a conservative estimated silhouette in the calibrated fixed
    scene. An occluded, clipped or ambiguous fruit yields ``unknown``.
    ``source`` denotes the original pickup area for the selected fruit.
    """
    if object_name not in FRUIT_HEIGHT_M:
        raise ValueError(f"Unsupported snack: {object_name}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 64:
        raise ValueError("Expected an RGB uint8 frame from the overhead snack camera")
    candidates = _fruit_components(rgb, object_name)
    if len(candidates) != 1:
        reason = "ambiguous" if candidates else "no_visible_fruit"
        return {"status": "unknown", "reason": reason, "candidate_count": len(candidates)}
    points, center, world_center, meters_per_pixel = candidates[0]
    low, high = points.min(axis=0), points.max(axis=0)
    if np.any(low == 0) or np.any(high == np.array(rgb.shape[:2]) - 1):
        return {"status": "unknown", "reason": "image_edge", "candidate_count": 1}

    # Color selection can miss the fruit's shaded boundary. Allow one pixel
    # for the silhouette and the width of the selected boundary pixel itself.
    low_xy = world_center + (low - center - 1.5) * meters_per_pixel
    high_xy = world_center + (high - center + 1.5) * meters_per_pixel
    margin = float(np.min(np.minimum(low_xy - TRAY_LOWER_XY, TRAY_UPPER_XY - high_xy)))
    source_low, source_high = SOURCE_BOUNDS_XY[object_name]
    if margin >= 0:
        status = "placed"
    elif np.all(high_xy >= TRAY_LOWER_XY) and np.all(low_xy <= TRAY_UPPER_XY):
        status = "edge"
    elif np.all(world_center >= source_low) and np.all(world_center <= source_high):
        status = "source"
    else:
        status = "elsewhere"
    return {
        "status": status,
        "center_xy_px": center[::-1].tolist(),
        "center_xy_m": world_center.tolist(),
        "footprint_xy_m": [low_xy.tolist(), high_xy.tolist()],
        "tray_margin_mm": round(margin * 1000, 2),
        "selected_pixel_margin_mm": round((margin + meters_per_pixel) * 1000, 2),
        "candidate_count": 1,
    }

