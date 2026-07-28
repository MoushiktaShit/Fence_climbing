"""
config.py
Central configuration for the Perimeter Intrusion Detection pipeline.
"""

import os

# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
DEFAULT_INPUT_VIDEO = "input.mp4"
DEFAULT_OUTPUT_VIDEO = "output.mp4"

ALERTS_DIR = "alerts"
SCREENSHOT_DIR = os.path.join(ALERTS_DIR, "screenshots")
CLIP_DIR = os.path.join(ALERTS_DIR, "clips")
LOG_DIR = os.path.join(ALERTS_DIR, "logs")
LOG_CSV_PATH = os.path.join(LOG_DIR, "alerts_log.csv")

# ---------------------------------------------------------------------------
# Frame preprocessing
# ---------------------------------------------------------------------------
RESIZE_WIDTH = 960          # set None to keep original size
APPLY_CLAHE = False
APPLY_DENOISE = False

# ---------------------------------------------------------------------------
# Fence zone (manual 4-point polygon — Grounding DINO is disabled)
# ---------------------------------------------------------------------------
# Define the fence as a quadrilateral with exactly 4 corners:
#   top-left, top-right, bottom-right, bottom-left
# Coordinates are (x, y) pixels in the RESIZED frame (960 px wide).
#
# *** UPDATE THESE FOUR POINTS FOR YOUR CAMERA VIEW ***
# To find them: pause the video on a clear frame, hover over the
# four fence corners and read off the pixel coordinates.
FENCE_ZONE_POLY = [
    (444, 168),   # top-left
    (507, 170),   # top-right
    (510, 470),   # bottom-right
    (456, 474),   # bottom-left
]

# How many pixels a person's bbox edge can be outside the polygon
# and still count as "in contact" with the fence zone.
FENCE_CONTACT_MARGIN = 20

# Legacy — kept so nothing else breaks, but no longer used for detection.
FENCE_DETECTION_MODE = "manual"
FENCE_PROXIMITY_MARGIN = 40

# ---------------------------------------------------------------------------
# Person detection (YOLOv8)
# ---------------------------------------------------------------------------
YOLO_DET_MODEL_PATH = "yolov8n.pt"
YOLO_PERSON_CLASS_ID = 0
YOLO_DET_CONF = 0.35
YOLO_DET_IOU = 0.45

# ---------------------------------------------------------------------------
# ByteTrack
# ---------------------------------------------------------------------------
BYTETRACK_TRACK_THRESH = 0.25
BYTETRACK_TRACK_BUFFER = 30
BYTETRACK_MATCH_THRESH = 0.8
BYTETRACK_FRAME_RATE = 30

# ---------------------------------------------------------------------------
# Pose estimation (YOLOv8-Pose)
# ---------------------------------------------------------------------------
YOLO_POSE_MODEL_PATH = "yolov8n-pose.pt"
YOLO_POSE_CONF = 0.30
POSE_MATCH_IOU_THRESH = 0.3   # to link a pose detection back to a tracked box

# COCO-17 keypoint indices
KP_NOSE = 0
KP_LEFT_EYE, KP_RIGHT_EYE = 1, 2
KP_LEFT_EAR, KP_RIGHT_EAR = 3, 4
KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER = 5, 6
KP_LEFT_ELBOW, KP_RIGHT_ELBOW = 7, 8
KP_LEFT_WRIST, KP_RIGHT_WRIST = 9, 10
KP_LEFT_HIP, KP_RIGHT_HIP = 11, 12
KP_LEFT_KNEE, KP_RIGHT_KNEE = 13, 14
KP_LEFT_ANKLE, KP_RIGHT_ANKLE = 15, 16

KP_CONF_THRESH = 0.35  # minimum keypoint confidence to trust it

SKELETON_EDGES = [
    (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER),
    (KP_LEFT_SHOULDER, KP_LEFT_ELBOW), (KP_LEFT_ELBOW, KP_LEFT_WRIST),
    (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW), (KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
    (KP_LEFT_SHOULDER, KP_LEFT_HIP), (KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_LEFT_KNEE), (KP_LEFT_KNEE, KP_LEFT_ANKLE),
    (KP_RIGHT_HIP, KP_RIGHT_KNEE), (KP_RIGHT_KNEE, KP_RIGHT_ANKLE),
    (KP_NOSE, KP_LEFT_SHOULDER), (KP_NOSE, KP_RIGHT_SHOULDER),
]

# ---------------------------------------------------------------------------
# Motion history
# ---------------------------------------------------------------------------
MOTION_HISTORY_LEN = 30  # frames kept per track id

# ---------------------------------------------------------------------------
# Behavior engine thresholds
# ---------------------------------------------------------------------------
RUNNING_SPEED_THRESH = 18.0     # px/frame of body-center displacement
WALKING_SPEED_THRESH = 4.0
# Relaxed for fence-crossing postures: person is hunched/leaning, not arms-up
HAND_RAISE_RATIO_THRESH = 0.05  # wrist above shoulder by > this * bbox height (was 0.15)
KNEE_RAISE_RATIO_THRESH = 0.05  # knee above hip by > this * bbox height (was 0.12)
UPWARD_MOTION_MIN_FRAMES = 2    # consecutive frames of upward body motion (was 5 — fence crossing is fast)
LEAN_ANGLE_THRESH_DEG = 20.0
CLIMB_HOLD_SECONDS = 0.5        # keep "Climbing" label this long after cue drops (was 1.5/2.0)

# ---------------------------------------------------------------------------
# Risk / confidence scoring (matches the workflow's point system)
# ---------------------------------------------------------------------------
SCORE_HANDS_UP = 2
SCORE_KNEE_UP = 2
SCORE_UPWARD_MOTION = 2
SCORE_LEANING = 2
SCORE_FENCE_CONTACT = 3
SCORE_MOTION_HISTORY = 2
MAX_SCORE = (SCORE_HANDS_UP + SCORE_KNEE_UP + SCORE_UPWARD_MOTION +
             SCORE_LEANING + SCORE_FENCE_CONTACT + SCORE_MOTION_HISTORY)  # 13

RISK_LOW_MAX = 4        # score <= 4  -> Low
RISK_MEDIUM_MAX = 8     # 5-8         -> Medium
                         # > 8         -> High

# ---------------------------------------------------------------------------
# Decision engine
# ---------------------------------------------------------------------------
ALERT_SCORE_THRESHOLD = 7        # trigger candidate when score > threshold
ALERT_PERSISTENCE_FRAMES = 5     # must persist this many consecutive frames
ALERT_COOLDOWN_SECONDS = 15      # per track id, avoid duplicate alerts

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
COLOR_FENCE = (0, 165, 255)       # orange (BGR)
COLOR_PERSON_NORMAL = (0, 200, 0)
COLOR_PERSON_SUSPICIOUS = (0, 0, 255)
COLOR_SKELETON = (255, 255, 0)
COLOR_TEXT = (255, 255, 255)
COLOR_ALERT_BANNER_BG = (0, 0, 200)

BANNER_HEIGHT = 50
