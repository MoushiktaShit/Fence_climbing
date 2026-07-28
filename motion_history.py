"""
motion_history.py
Stores the last N frames of pose features for each tracked person, so the
behavior engine can look at motion patterns rather than single frames.
"""

from collections import deque
import config


class MotionHistory:
    def __init__(self):
        self._history = {}  # track_id -> deque[features dict]

    def update(self, track_id, features):
        if track_id not in self._history:
            self._history[track_id] = deque(maxlen=config.MOTION_HISTORY_LEN)
        self._history[track_id].append(features)

    def get(self, track_id):
        return list(self._history.get(track_id, []))

    def prev_features(self, track_id):
        hist = self._history.get(track_id)
        if hist and len(hist) > 0:
            return hist[-1]
        return None

    def cleanup(self, active_track_ids):
        """Drop history for tracks that are no longer active."""
        stale = [tid for tid in self._history if tid not in active_track_ids]
        for tid in stale:
            del self._history[tid]
