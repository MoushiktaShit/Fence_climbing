"""
yolo_detector.py
Runs YOLOv8 and keeps only "person" class detections.
"""

import numpy as np
from ultralytics import YOLO
import config


class PersonDetector:
    def __init__(self):
        self.model = YOLO(config.YOLO_DET_MODEL_PATH)

    def detect(self, frame):
        """
        Returns an (N, 5) numpy array of [x1, y1, x2, y2, conf] for person
        detections only.
        """
        results = self.model.predict(
            frame,
            conf=config.YOLO_DET_CONF,
            iou=config.YOLO_DET_IOU,
            classes=[config.YOLO_PERSON_CLASS_ID],
            verbose=False,
        )

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 5), dtype=np.float32)

        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy().reshape(-1, 1)
        return np.hstack([xyxy, conf]).astype(np.float32)
