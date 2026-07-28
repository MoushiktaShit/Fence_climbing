"""
bytetrack_tracker.py
Wraps the ByteTrack multi-object tracker (via the `supervision` package) so
person detections get a persistent track ID across frames.
"""

import numpy as np
import supervision as sv
import config


class PersonTracker:
    def __init__(self):
        self.tracker = sv.ByteTrack(
            track_activation_threshold=config.BYTETRACK_TRACK_THRESH,
            lost_track_buffer=config.BYTETRACK_TRACK_BUFFER,
            minimum_matching_threshold=config.BYTETRACK_MATCH_THRESH,
            frame_rate=config.BYTETRACK_FRAME_RATE,
        )

    def update(self, detections_xyxy_conf):
        """
        detections_xyxy_conf: (N, 5) array of [x1, y1, x2, y2, conf]
        Returns list of dicts: {track_id, bbox (x1,y1,x2,y2), conf}
        """
        if detections_xyxy_conf.shape[0] == 0:
            xyxy = np.zeros((0, 4), dtype=np.float32)
            conf = np.zeros((0,), dtype=np.float32)
            class_id = np.zeros((0,), dtype=int)
        else:
            xyxy = detections_xyxy_conf[:, :4]
            conf = detections_xyxy_conf[:, 4]
            class_id = np.zeros((len(conf),), dtype=int)

        sv_detections = sv.Detections(xyxy=xyxy, confidence=conf, class_id=class_id)
        tracked = self.tracker.update_with_detections(sv_detections)

        results = []
        if tracked.tracker_id is not None:
            for box, conf_v, tid in zip(tracked.xyxy, tracked.confidence, tracked.tracker_id):
                results.append({
                    "track_id": int(tid),
                    "bbox": tuple(float(v) for v in box),
                    "conf": float(conf_v) if conf_v is not None else 0.0,
                })
        return results
