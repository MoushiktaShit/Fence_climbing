"""
decision_engine.py
Decides whether to trigger an alert: the risk score must exceed the
threshold AND persist for several consecutive frames, per track ID. This
avoids one noisy frame triggering a false alert.
"""

import config


class DecisionEngine:
    def __init__(self):
        self._consecutive_high = {}  # track_id -> consecutive frame count

    def evaluate(self, track_id, score):
        """
        Returns True if an alert should be raised for this track this frame.
        """
        if score > config.ALERT_SCORE_THRESHOLD:
            self._consecutive_high[track_id] = self._consecutive_high.get(track_id, 0) + 1
        else:
            self._consecutive_high[track_id] = 0

        return self._consecutive_high[track_id] >= config.ALERT_PERSISTENCE_FRAMES

    def cleanup(self, active_track_ids):
        stale = [tid for tid in self._consecutive_high if tid not in active_track_ids]
        for tid in stale:
            del self._consecutive_high[tid]
