"""
alert_manager.py
Saves evidence (screenshot, log row) when the decision engine triggers an
alert, and tracks a per-track cooldown so the same person doesn't spam
duplicate alerts every frame.
"""

import csv
import os
import time
import cv2
import config


class AlertManager:
    def __init__(self):
        os.makedirs(config.SCREENSHOT_DIR, exist_ok=True)
        os.makedirs(config.CLIP_DIR, exist_ok=True)
        os.makedirs(config.LOG_DIR, exist_ok=True)

        self._last_alert_time = {}  # track_id -> timestamp
        self.active_alert_track_ids = set()  # tracks currently in "alert" state this frame

        if not os.path.exists(config.LOG_CSV_PATH):
            with open(config.LOG_CSV_PATH, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "track_id", "behavior", "score", "risk_level", "screenshot"])

    def _cooldown_ok(self, track_id):
        last = self._last_alert_time.get(track_id)
        return last is None or (time.time() - last) >= config.ALERT_COOLDOWN_SECONDS

    def raise_alert(self, frame, track_id, behavior, score, risk_level, bbox):
        self.active_alert_track_ids.add(track_id)

        if not self._cooldown_ok(track_id):
            return  # already alerted recently for this track, skip saving evidence again

        self._last_alert_time[track_id] = time.time()

        ts = time.strftime("%Y%m%d_%H%M%S")
        screenshot_name = f"alert_track{track_id}_{ts}.jpg"
        screenshot_path = os.path.join(config.SCREENSHOT_DIR, screenshot_name)
        cv2.imwrite(screenshot_path, frame)

        with open(config.LOG_CSV_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([ts, track_id, behavior, score, risk_level, screenshot_path])

        print(f"[ALERT] track_id={track_id} behavior={behavior} score={score} "
              f"risk={risk_level} -> {screenshot_path}")

    def reset_frame(self):
        """Call once per frame before processing tracks, to clear the
        'currently alerting' set used for the on-screen banner."""
        self.active_alert_track_ids = set()

    def has_active_alerts(self):
        return len(self.active_alert_track_ids) > 0
