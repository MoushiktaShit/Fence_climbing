"""
fence_detector.py
Manages the fence zone definition. Grounding DINO is disabled.
The fence is defined by a 4-point polygon (config.FENCE_ZONE_POLY) that
the user calibrates once for their camera view.

Exposes:
  FenceDetector.update(frame, frame_idx) -> bounding_box tuple (for drawing)
  FenceDetector.get_poly()              -> list of (x,y) points
  is_bbox_in_fence_zone(bbox)           -> bool  (main contact check)
"""

import numpy as np
import cv2
import config


def _poly_to_bbox(poly):
    """Convert a polygon point list to an axis-aligned bounding box (x1,y1,x2,y2)."""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def is_bbox_in_fence_zone(bbox, poly=None, margin=None):
    """
    Returns True if the person bounding box (x1,y1,x2,y2) overlaps or is
    within FENCE_CONTACT_MARGIN pixels of the fence polygon.

    Overlap is tested by checking whether any corner of the inflated bbox
    lies inside the polygon, or any corner of the polygon lies inside the
    inflated bbox.  This handles both partial and full overlap.

    poly   : list of (x,y) tuples. Defaults to config.FENCE_ZONE_POLY.
    margin : pixel tolerance. Defaults to config.FENCE_CONTACT_MARGIN.
    """
    if poly is None:
        poly = getattr(config, "FENCE_ZONE_POLY", None)
    if poly is None or bbox is None:
        return False

    if margin is None:
        margin = getattr(config, "FENCE_CONTACT_MARGIN", 20)

    bx1, by1, bx2, by2 = bbox

    # Expand the person bbox by margin to create a contact zone
    ebx1, eby1 = bx1 - margin, by1 - margin
    ebx2, eby2 = bx2 + margin, by2 + margin

    poly_np = np.array(poly, dtype=np.float32)

    # Test 1: any of the expanded bbox corners inside the polygon?
    corners = [
        (ebx1, eby1), (ebx2, eby1),
        (ebx2, eby2), (ebx1, eby2),
        ((ebx1 + ebx2) / 2, (eby1 + eby2) / 2),  # centre
    ]
    for pt in corners:
        if cv2.pointPolygonTest(poly_np, pt, False) >= 0:
            return True

    # Test 2: any polygon corner inside the expanded bbox?
    for (px, py) in poly:
        if ebx1 <= px <= ebx2 and eby1 <= py <= eby2:
            return True

    return False


class FenceDetector:
    """
    Thin wrapper so main.py can call the same update() interface as before.
    Always uses the manual polygon defined in config.FENCE_ZONE_POLY.
    """

    def __init__(self):
        self._poly = getattr(config, "FENCE_ZONE_POLY", None)
        self._bbox = _poly_to_bbox(self._poly) if self._poly else None

    def get_poly(self):
        return self._poly

    def update(self, frame, frame_idx: int):
        """
        Returns the axis-aligned bounding box of the fence polygon so that
        existing drawing.draw_fence() calls still work unchanged.
        Returns None if no polygon is configured.
        """
        return self._bbox
