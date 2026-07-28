"""
yolo_pose_estimator.py
Runs YOLOv8-Pose on the full frame, then matches each pose detection to a
tracked person box (by IoU) so keypoints can be attached to a track_id.
"""

import numpy as np
from ultralytics import YOLO
import config


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    return inter_area / union if union > 0 else 0.0


class PoseEstimator:
    def __init__(self):
        self.model = YOLO(config.YOLO_POSE_MODEL_PATH)

    def estimate(self, frame, tracked_persons):
        """
        tracked_persons: list of {track_id, bbox, conf} from PersonTracker.
        Returns dict: track_id -> keypoints (17, 3) array [x, y, conf], or
        None if no matching pose was found for that track.
        """
        results = self.model.predict(
            frame, conf=config.YOLO_POSE_CONF, verbose=False
        )
        r = results[0]

        keypoints_by_track = {tp["track_id"]: None for tp in tracked_persons}

        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return keypoints_by_track

        pose_boxes = r.boxes.xyxy.cpu().numpy()
        pose_kpts = r.keypoints.data.cpu().numpy()  # (N, 17, 3)

        for tp in tracked_persons:
            best_iou, best_idx = 0.0, -1
            for i, pbox in enumerate(pose_boxes):
                iou = _iou(tp["bbox"], pbox)
                if iou > best_iou:
                    best_iou, best_idx = iou, i

            if best_idx >= 0 and best_iou >= config.POSE_MATCH_IOU_THRESH:
                keypoints_by_track[tp["track_id"]] = pose_kpts[best_idx]

        return keypoints_by_track
