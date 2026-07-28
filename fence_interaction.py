"""
fence_interaction.py
Checks how a tracked person's bounding box / keypoints relate to the
detected fence box: proximity, hand contact, knee-above-fence, body overlap,
and whether the person's legs/body-center have crossed to the other side.
"""

import config


def _boxes_overlap(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


def _distance_between_boxes(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    dx = max(bx1 - ax2, ax1 - bx2, 0)
    dy = max(by1 - ay2, ay1 - by2, 0)
    return (dx ** 2 + dy ** 2) ** 0.5


def analyze(person_bbox, features, fence_box):
    """
    person_bbox: (x1,y1,x2,y2)
    features: dict from pose_feature_extractor (may have None values)
    fence_box: (x1,y1,x2,y2) or None

    Returns a dict of boolean/derived signals.
    """
    result = {
        "near_fence": False,
        "hand_touch": False,
        "body_overlap": False,
        "leg_crossing": False,
        "center_crossing": False,
    }

    if fence_box is None:
        return result

    fx1, fy1, fx2, fy2 = fence_box

    dist = _distance_between_boxes(person_bbox, fence_box)
    result["near_fence"] = dist <= config.FENCE_PROXIMITY_MARGIN

    result["body_overlap"] = _boxes_overlap(person_bbox, fence_box)

    contact_box = (
        fx1 - config.FENCE_CONTACT_MARGIN, fy1 - config.FENCE_CONTACT_MARGIN,
        fx2 + config.FENCE_CONTACT_MARGIN, fy2 + config.FENCE_CONTACT_MARGIN,
    )

    for wrist_key in ("left_wrist", "right_wrist"):
        wrist = features.get(wrist_key)
        if wrist is not None:
            wx, wy = wrist[0], wrist[1]
            if contact_box[0] <= wx <= contact_box[2] and contact_box[1] <= wy <= contact_box[3]:
                result["hand_touch"] = True
                break

    # A leg has crossed the fence line if an ankle is past the fence's
    # top edge (i.e., higher up / on the far side vertically) while the
    # body is still overlapping the fence horizontally.
    for ankle_key in ("left_ankle", "right_ankle"):
        ankle = features.get(ankle_key)
        if ankle is not None:
            ax, ay = ankle[0], ankle[1]
            if fx1 <= ax <= fx2 and ay < fy1:
                result["leg_crossing"] = True
                break

    body_center = features.get("body_center")
    if body_center is not None:
        cx, cy = body_center
        if fx1 <= cx <= fx2 and cy < fy1:
            result["center_crossing"] = True

    return result
