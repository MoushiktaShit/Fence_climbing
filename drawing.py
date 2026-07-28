"""
drawing.py
Draws the fence zone polygon, per-person bounding boxes + skeleton + labels,
and the top-of-frame alert banner when any track is in an alert state.
"""

import cv2
import config

import numpy as np


def draw_fence(frame, fence_box):
    """Draw axis-aligned bounding box for the fence (fallback / compatibility)."""
    if fence_box is None:
        return frame
    x1, y1, x2, y2 = [int(v) for v in fence_box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_FENCE, 2)
    cv2.putText(frame, "Fence Zone", (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_FENCE, 2)
    return frame


def draw_fence_poly(frame, poly):
    """Draw the 4-point fence zone polygon on the frame."""
    if poly is None or len(poly) < 3:
        return frame
    pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=config.COLOR_FENCE, thickness=2)
    # Semi-transparent fill so the zone is visible but not blocking the view
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color=config.COLOR_FENCE)
    cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)
    # Label at the top-left corner of the polygon
    lx, ly = int(poly[0][0]), max(0, int(poly[0][1]) - 8)
    cv2.putText(frame, "Fence Zone", (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_FENCE, 2)
    return frame


def draw_skeleton(frame, keypoints):
    if keypoints is None:
        return frame

    for i, j in config.SKELETON_EDGES:
        xi, yi, ci = keypoints[i]
        xj, yj, cj = keypoints[j]
        if ci >= config.KP_CONF_THRESH and cj >= config.KP_CONF_THRESH:
            cv2.line(frame, (int(xi), int(yi)), (int(xj), int(yj)), config.COLOR_SKELETON, 2)

    for (x, y, c) in keypoints:
        if c >= config.KP_CONF_THRESH:
            cv2.circle(frame, (int(x), int(y)), 3, config.COLOR_SKELETON, -1)

    return frame


def draw_person(frame, track_id, bbox, behavior, risk_level, is_alert):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = config.COLOR_PERSON_SUSPICIOUS if is_alert else config.COLOR_PERSON_NORMAL
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"ID {track_id} | {behavior} | {risk_level}"
    if is_alert:
        label = "Suspicious Person: " + label

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    return frame


def draw_alert_banner(frame):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, config.BANNER_HEIGHT), config.COLOR_ALERT_BANNER_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    text = "!! INTRUSION ALERT - PERSON CLIMBING FENCE !!"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x = max(10, (w - tw) // 2)
    y = config.BANNER_HEIGHT // 2 + th // 2
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return frame


def draw_frame_info(frame, frame_idx, num_tracks):
    text = f"Frame: {frame_idx} | Active tracks: {num_tracks}"
    cv2.putText(frame, text, (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_TEXT, 1)
    return frame
