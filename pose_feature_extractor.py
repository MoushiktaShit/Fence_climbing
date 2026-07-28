"""
pose_feature_extractor.py
Converts raw COCO-17 keypoints into higher-level pose features used by the
behavior engine and risk scoring.
"""

import math
import config


def _pt(keypoints, idx):
    """Returns (x, y, conf) for a keypoint index, or None if low-confidence."""
    x, y, c = keypoints[idx]
    if c < config.KP_CONF_THRESH:
        return None
    return float(x), float(y), float(c)


def _midpoint(p1, p2):
    if p1 is None or p2 is None:
        return None
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


def extract_features(keypoints, bbox, prev_features=None):
    """
    keypoints: (17, 3) array [x, y, conf]
    bbox: (x1, y1, x2, y2) of the person track (used to normalize heights)
    prev_features: features dict from the previous frame for this track,
                   used to compute walking speed. May be None.

    Returns a dict of features. Any unavailable feature is set to None.
    """
    kp = keypoints
    bbox_h = max(1.0, bbox[3] - bbox[1])

    nose = _pt(kp, config.KP_NOSE)
    l_sh, r_sh = _pt(kp, config.KP_LEFT_SHOULDER), _pt(kp, config.KP_RIGHT_SHOULDER)
    l_wr, r_wr = _pt(kp, config.KP_LEFT_WRIST), _pt(kp, config.KP_RIGHT_WRIST)
    l_hip, r_hip = _pt(kp, config.KP_LEFT_HIP), _pt(kp, config.KP_RIGHT_HIP)
    l_knee, r_knee = _pt(kp, config.KP_LEFT_KNEE), _pt(kp, config.KP_RIGHT_KNEE)
    l_ank, r_ank = _pt(kp, config.KP_LEFT_ANKLE), _pt(kp, config.KP_RIGHT_ANKLE)

    shoulder_mid = _midpoint(l_sh, r_sh)
    hip_mid = _midpoint(l_hip, r_hip)
    knee_mid = _midpoint(l_knee, r_knee)
    ankle_mid = _midpoint(l_ank, r_ank)

    body_center = _midpoint(shoulder_mid, hip_mid) if shoulder_mid and hip_mid else None

    # Body angle: angle of the shoulder->hip line from vertical (0 = upright)
    body_angle = None
    if shoulder_mid and hip_mid:
        dx = hip_mid[0] - shoulder_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]
        body_angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    # Hand height: how far the higher wrist is above the shoulders,
    # normalized by bbox height. Positive => hands raised.
    hand_height = None
    if shoulder_mid and (l_wr or r_wr):
        wrist_ys = [w[1] for w in (l_wr, r_wr) if w is not None]
        highest_wrist_y = min(wrist_ys)  # smaller y = higher in the image
        hand_height = (shoulder_mid[1] - highest_wrist_y) / bbox_h

    # Knee height: how far the higher knee is raised above the hips,
    # normalized by bbox height. Positive => knee lifted toward/above hip.
    knee_height = None
    if hip_mid and (l_knee or r_knee):
        knee_ys = [k[1] for k in (l_knee, r_knee) if k is not None]
        highest_knee_y = min(knee_ys)
        knee_height = (hip_mid[1] - highest_knee_y) / bbox_h

    walking_speed = None
    if prev_features is not None and prev_features.get("body_center") and body_center:
        pcx, pcy = prev_features["body_center"]
        walking_speed = math.hypot(body_center[0] - pcx, body_center[1] - pcy)

    return {
        "nose": nose,
        "shoulder_mid": shoulder_mid,
        "hip_mid": hip_mid,
        "knee_mid": knee_mid,
        "ankle_mid": ankle_mid,
        "body_center": body_center,
        "body_angle": body_angle,
        "hand_height": hand_height,
        "knee_height": knee_height,
        "walking_speed": walking_speed,
        "left_wrist": l_wr,
        "right_wrist": r_wr,
        "left_knee": l_knee,
        "right_knee": r_knee,
        "left_ankle": l_ank,
        "right_ankle": r_ank,
    }
