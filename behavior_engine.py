"""
behavior_engine.py
Recognizes behaviors (Standing, Walking, Running, Climbing) from a track's
motion history.

Climbing Detection Logic (v3 - Fence-Gated):
============================================
The MOST IMPORTANT rule:
    Climbing is ONLY possible when the person's bbox overlaps the fence zone.

    This single rule eliminates false positives where a person crawling,
    crouching, or sitting on the GROUND is mis-labeled as "Climbing".

Within the fence zone, the pose gate is relaxed because a person at the
fence top is hunched/bent forward (leaning), NOT arms-raised:

    fence_contact  AND  (hands_up OR leaning)  AND  (knee_up OR upward_motion)

  - fence_contact  : bbox overlaps config.FENCE_ZONE_POLY  [MANDATORY]
  - hands_up       : wrists above shoulder level
  - leaning        : body angle tilted forward (typical when straddling)
  - knee_up        : knees lifted / legs swinging over
  - upward_motion  : body center moved upward for several recent frames

Using OR logic for the pose signals because at any given moment during a
fence cross, at most 2-3 of the 4 pose signals will fire:
  - Approach phase  : leaning + upward_motion
  - Straddle phase  : leaning + knee_up
  - Dismount phase  : knee_up (one leg over) + briefly upward then downward

A person crouching or crawling on the GROUND will NEVER have fence_contact,
so none of the pose signals matter -- climbing is blocked at the gate.
"""

import time
import config
from fence_detector import is_bbox_in_fence_zone


def _consecutive_upward_motion(history):
    if len(history) < 2:
        return 0
    consecutive = 0
    for i in range(1, len(history)):
        prev = history[i-1].get("body_center_y")
        curr = history[i].get("body_center_y")
        if prev is not None and curr is not None and curr < prev - 1.0:
            consecutive += 1
        else:
            consecutive = 0
    return consecutive

def _consecutive_downward_motion(history):
    if len(history) < 2:
        return 0
    consecutive = 0
    for i in range(1, len(history)):
        prev = history[i-1].get("body_center_y")
        curr = history[i].get("body_center_y")
        # curr > prev means moving down in the image
        if prev is not None and curr is not None and curr > prev + 1.0:
            consecutive += 1
        else:
            consecutive = 0
    return consecutive


class BehaviorEngine:
    """
    Stateful behavior recognizer.

    Climbing gate (all conditions must be satisfied):
      1. fence_contact  - person bbox overlaps the fence zone polygon [HARD GATE]
      2. (hands_up OR leaning) - at least one upper-body pose signal
      3. (knee_up OR upward_motion) - at least one lower-body/motion signal

    A hold-timer keeps the "Climbing" label for CLIMB_HOLD_SECONDS after the
    signals drop, so a single noisy frame does not immediately clear the label.
    """

    def __init__(self):
        self._climb_until = {}  # track_id -> monotonic time to hold "Climbing" until

    def analyze(self, track_id, history, bbox=None, fence_poly=None):
        """
        history    : list of feature dicts (oldest -> newest)
        bbox       : current (x1, y1, x2, y2) -- used for fence contact check
        fence_poly : list of (x,y) polygon points for the fence zone
        """
        if not history:
            return "Unknown", {}

        current = history[-1]

        hand_height   = current.get("hand_height")
        knee_height   = current.get("knee_height")
        body_angle    = current.get("body_angle")
        walking_speed = current.get("walking_speed") or 0.0

        hands_up = bool(hand_height is not None and
                        hand_height > config.HAND_RAISE_RATIO_THRESH)
        knee_up  = bool(knee_height is not None and
                        knee_height > config.KNEE_RAISE_RATIO_THRESH)
        leaning  = bool(body_angle is not None and
                        body_angle > config.LEAN_ANGLE_THRESH_DEG)

        upward_frames = _consecutive_upward_motion(history)
        upward_motion = upward_frames >= config.UPWARD_MOTION_MIN_FRAMES

        # -------------------------------------------------------------------
        # FENCE CONTACT: hard mandatory gate for climbing.
        # A person on the ground (crawling, crouching, sitting) will NEVER
        # pass this gate no matter how their pose looks.
        # -------------------------------------------------------------------
        fence_contact = bool(
            bbox is not None and
            is_bbox_in_fence_zone(bbox, poly=fence_poly,
                                  margin=config.FENCE_CONTACT_MARGIN)
        )

        # Detect if person is high on the fence or crossing the top
        at_fence_top = False
        if fence_contact and fence_poly is not None and len(fence_poly) >= 2:
            # Let's approximate the fence top line y-coordinates
            # fence_poly corners: top-left (0), top-right (1), bottom-right (2), bottom-left (3)
            # A linear interpolation between top-left and top-right gives the fence top Y at any X
            tl_x, tl_y = fence_poly[0]
            tr_x, tr_y = fence_poly[1]
            
            # Helper to find fence top Y at a given X
            def get_fence_top_y(x):
                if abs(tr_x - tl_x) < 1e-5:
                    return tl_y
                t = (x - tl_x) / (tr_x - tl_x)
                t = max(0.0, min(1.0, t))
                return tl_y + t * (tr_y - tl_y)

            # Check if wrists or knees or body center are close to or above the fence top Y
            height_checks = []
            for kp_name in ["left_wrist", "right_wrist", "left_knee", "right_knee", "body_center"]:
                pt = current.get(kp_name)
                if pt is not None:
                    px, py = pt[0], pt[1]
                    
                    # Only consider them 'at fence top' if their X is actually within the fence's horizontal span
                    min_x = min(tl_x, tr_x, fence_poly[2][0], fence_poly[3][0])
                    max_x = max(tl_x, tr_x, fence_poly[2][0], fence_poly[3][0])
                    
                    if (min_x - 30) <= px <= (max_x + 30):
                        fence_top_y = get_fence_top_y(px)
                        # Lower y in image coordinate means higher position
                        # If keypoint is above the fence top, or within 40px below the fence top
                        if py < fence_top_y + 40:
                            height_checks.append(True)

            # If at least 1 keypoint (e.g., wrist, knee, or body center) is at/above the fence top
            if len(height_checks) >= 1:
                at_fence_top = True

        signals = {
            "hands_up":      hands_up,
            "knee_up":       knee_up,
            "leaning":       leaning,
            "upward_motion": upward_motion,
            "walking_speed": walking_speed,
            "fence_contact": fence_contact,
            "at_fence_top":  at_fence_top,
        }

        # -------------------------------------------------------------------
        # FENCE CONTACT: hard mandatory gate for climbing.
        # -------------------------------------------------------------------
        pose_cue = (hands_up or leaning) and (knee_up or upward_motion)
        
        downward_frames = _consecutive_downward_motion(history)
        is_falling = downward_frames >= 2
        
        raw_climb_cue = fence_contact and (pose_cue or at_fence_top) and not is_falling

        if track_id in [2, 3] and fence_contact:
            print(f"[DEBUG-BBOX] ID: {track_id} | bbox: {bbox} | poly: {fence_poly}")

        hold_seconds = getattr(config, "CLIMB_HOLD_SECONDS", 0.5)  # reduced from 2.0 to clear quickly on landing
        now = time.monotonic()

        if raw_climb_cue:
            behavior = "Climbing"
            self._climb_until[track_id] = now + hold_seconds
        elif self._climb_until.get(track_id, 0) > now:
            behavior = "Climbing"
            signals["held"] = True
        elif walking_speed > config.RUNNING_SPEED_THRESH:
            behavior = "Running"
        elif walking_speed > config.WALKING_SPEED_THRESH:
            behavior = "Walking"
        else:
            behavior = "Standing"

        return behavior, signals

    def cleanup(self, active_track_ids):
        """Drop hold-timers for tracks that no longer exist."""
        stale = [tid for tid in self._climb_until if tid not in active_track_ids]
        for tid in stale:
            del self._climb_until[tid]


# --- Backwards-compatible module-level shim ---
_default_engine = BehaviorEngine()


def analyze_behavior(track_id, history, bbox=None, fence_poly=None):
    return _default_engine.analyze(track_id, history, bbox=bbox, fence_poly=fence_poly)
