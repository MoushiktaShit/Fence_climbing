"""
risk_engine.py
Combines behavior signals into a single confidence score and risk level,
following the scoring scheme from the workflow:

    Hands Up          +2
    Knee Up           +2
    Upward Motion     +2
    Leaning           +2
    Fence Contact     +3
    Motion History    +2   (consistency: several recent frames agree)

Changes vs. original:
  - Fence Contact was documented above but never actually implemented -
    `signals.get("fence_contact")` didn't exist anywhere. It's now wired
    up (behavior_engine.py sets it) and scored here.
  - Added a short per-track score hold/decay. The raw per-frame score can
    dip sharply for a frame or two right at the top of the fence (pose
    flicker, hands coming down onto the rail) even while the person is
    actively going over it. Instead of the reported score/risk snapping
    straight back to Low the instant one frame's signals go quiet, it
    holds near the recent peak and decays smoothly.
"""

import time
import config


def _motion_history_consistent(history, min_frames=3):
    """
    Rewards temporal consistency: True if several of the most recent frames
    all show at least one 'climbing-like' cue (hands up OR knee up OR leaning).
    This reduces one-off false positives from a single noisy frame.
    """
    if len(history) < min_frames:
        return False

    recent = history[-min_frames:]
    consistent = 0
    for feat in recent:
        hand_h = feat.get("hand_height")
        knee_h = feat.get("knee_height")
        angle = feat.get("body_angle")
        cue = (
            (hand_h is not None and hand_h > config.HAND_RAISE_RATIO_THRESH) or
            (knee_h is not None and knee_h > config.KNEE_RAISE_RATIO_THRESH) or
            (angle is not None and angle > config.LEAN_ANGLE_THRESH_DEG)
        )
        if cue:
            consistent += 1

    return consistent >= min_frames


def _raw_score(signals, history):
    score = 0
    breakdown = {}

    if signals.get("hands_up"):
        score += config.SCORE_HANDS_UP
        breakdown["hands_up"] = config.SCORE_HANDS_UP

    if signals.get("knee_up"):
        score += config.SCORE_KNEE_UP
        breakdown["knee_up"] = config.SCORE_KNEE_UP

    if signals.get("upward_motion"):
        score += config.SCORE_UPWARD_MOTION
        breakdown["upward_motion"] = config.SCORE_UPWARD_MOTION

    if signals.get("leaning"):
        score += config.SCORE_LEANING
        breakdown["leaning"] = config.SCORE_LEANING

    if signals.get("fence_contact"):
        fence_score = getattr(config, "SCORE_FENCE_CONTACT", 3)
        score += fence_score
        breakdown["fence_contact"] = fence_score

    if _motion_history_consistent(history):
        score += config.SCORE_MOTION_HISTORY
        breakdown["motion_history"] = config.SCORE_MOTION_HISTORY

    return score, breakdown


class RiskEngine:
    """
    Stateful scorer with a short per-track peak-hold, so risk doesn't
    instantly collapse back to Low the moment a single frame's signals
    go quiet (e.g. right at the top of the fence, mid-vault).
    """

    def __init__(self):
        self._peak_score = {}    # track_id -> currently held score
        self._peak_expires = {}  # track_id -> monotonic expiry time for that peak

    def compute_score(self, track_id, signals, history):
        raw_score, breakdown = _raw_score(signals, history)

        hold_seconds = getattr(config, "SCORE_HOLD_SECONDS", 1.5)
        decay_per_second = getattr(config, "SCORE_DECAY_PER_SECOND", 4.0)
        now = time.monotonic()

        held = self._peak_score.get(track_id, 0)
        expires = self._peak_expires.get(track_id, 0)

        if raw_score >= held:
            # New peak (or first frame) - start a fresh hold window.
            held = raw_score
            expires = now + hold_seconds
        elif now < expires:
            # Still within the hold window - decay gently toward the raw
            # score instead of snapping straight down to it.
            elapsed = hold_seconds - (expires - now)
            held = max(raw_score, held - decay_per_second * elapsed)
        else:
            # Hold window expired - fall through to the raw score.
            held = raw_score

        self._peak_score[track_id] = held
        self._peak_expires[track_id] = expires

        effective_score = max(raw_score, held)
        return effective_score, breakdown

    def cleanup(self, active_track_ids):
        stale = [tid for tid in self._peak_score if tid not in active_track_ids]
        for tid in stale:
            del self._peak_score[tid]
            self._peak_expires.pop(tid, None)

    @staticmethod
    def classify_risk(score):
        return classify_risk(score)


def classify_risk(score):
    if score <= config.RISK_LOW_MAX:
        return "Low"
    elif score <= config.RISK_MEDIUM_MAX:
        return "Medium"
    else:
        return "High"


# --- Backwards-compatible module-level shim --------------------------
# main.py should use RiskEngine directly (see updated main.py) so each
# track gets its own hold/decay state and gets cleaned up properly.
_default_engine = RiskEngine()


def compute_score(signals, history, track_id="_default"):
    return _default_engine.compute_score(track_id, signals, history)
