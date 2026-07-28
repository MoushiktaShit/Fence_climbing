# Perimeter Intrusion Detection — Fence Climbing Test Pipeline

Detects a fence automatically (no manual ROI or fence-model training needed),
tracks people, estimates pose, recognizes climbing/crossing behavior, and
raises an on-screen alert banner + logged evidence.

## Setup

```bash
pip install -r requirements.txt
```

First run will auto-download:
- `yolov8n.pt`, `yolov8n-pose.pt` (ultralytics, from GitHub releases)
- `IDEA-Research/grounding-dino-tiny` (HuggingFace, for fence detection)

## Run on a test video

```bash
python main.py --input path/to/your_test_video.mp4 --output path/to/output.mp4
```

Output video is written with:
- Orange fence box
- Green person boxes (red + "Suspicious Person" label when alerting)
- Cyan skeleton overlay
- Red "INTRUSION ALERT" banner across the top while any track is alerting

Evidence is saved under `alerts/`:
- `alerts/screenshots/` — one JPG per alert (respecting per-track cooldown)
- `alerts/logs/alerts_log.csv` — timestamp, track_id, behavior, score, risk

## If Grounding DINO can't detect your fence well

Switch to manual mode in `config.py`:

```python
FENCE_DETECTION_MODE = "manual"
MANUAL_FENCE_BOX = (x1, y1, x2, y2)   # pixel coords in the (resized) frame
```

Use your existing point-picker tool on a sample frame from your actual
camera/video to get accurate coordinates — same approach used for the
polygon fence-band ROI in the earlier version of this project.

## Tuning

Most behavior is controlled from `config.py`:
- `ALERT_SCORE_THRESHOLD` / `ALERT_PERSISTENCE_FRAMES` — how sensitive/robust alerts are
- `HAND_RAISE_RATIO_THRESH`, `KNEE_RAISE_RATIO_THRESH`, `LEAN_ANGLE_THRESH_DEG` — climbing pose cues
- `FENCE_PROXIMITY_MARGIN`, `FENCE_CONTACT_MARGIN` — how close counts as "near"/"touching" the fence
- `RESIZE_WIDTH` — lower this for faster processing on CPU

## Module map

| File | Responsibility |
|---|---|
| `video_loader.py` | Read frames / write annotated output video |
| `frame_preprocessor.py` | Resize, optional CLAHE/denoise |
| `fence_detector.py` | Zero-shot fence box detection (Grounding DINO), periodic re-detect, manual fallback |
| `yolo_detector.py` | YOLOv8 person-only detection |
| `bytetrack_tracker.py` | ByteTrack ID assignment |
| `yolo_pose_estimator.py` | YOLOv8-Pose keypoints, matched to tracks via IoU |
| `pose_feature_extractor.py` | Keypoints → hand/knee height, body angle, center, speed |
| `motion_history.py` | Rolling per-track feature buffer (20–30 frames) |
| `behavior_engine.py` | State machine: Standing/Walking/Running/Preparing/Climbing/Crossing |
| `fence_interaction.py` | Proximity, hand contact, leg/center crossing vs. fence box |
| `risk_engine.py` | Weighted confidence score + Low/Medium/High classification |
| `decision_engine.py` | Threshold + persistence check before alerting |
| `alert_manager.py` | Screenshot + CSV log + per-track cooldown |
| `drawing.py` | Fence box, skeleton, person labels, alert banner |
| `main.py` | Orchestrates the full pipeline, CLI entry point |
