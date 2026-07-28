"""
main.py
Perimeter Intrusion Detection - Fence Climbing Detection
"""

import time

import config
from video_loader import VideoLoader, VideoWriter
from frame_preprocessor import preprocess_frame
from yolo_detector import PersonDetector
from bytetrack_tracker import PersonTracker
from yolo_pose_estimator import PoseEstimator
import pose_feature_extractor
from motion_history import MotionHistory
from behavior_engine import BehaviorEngine
from fence_detector import FenceDetector
from risk_engine import RiskEngine
from decision_engine import DecisionEngine
from alert_manager import AlertManager
import drawing


# =====================================================
# CHANGE THESE PATHS ONLY
# =====================================================

INPUT_VIDEO = r"C:\Users\manda\Downloads\perimeter_intrusion\perimeter_intrusion\clideo_editor_2e1ad2f72f524380b8a9974a766ad566.mp4"

OUTPUT_VIDEO = r"C:\Users\manda\Downloads\perimeter_intrusion\perimeter_intrusion\output12.mp4"

# =====================================================


def main():

    print(f"[INFO] Loading video: {INPUT_VIDEO}")

    loader = VideoLoader(INPUT_VIDEO)
    person_detector = PersonDetector()
    tracker = PersonTracker()
    pose_estimator = PoseEstimator()
    motion_history = MotionHistory()
    behavior_engine = BehaviorEngine()
    fence_detector = FenceDetector()
    risk_engine = RiskEngine()
    decision_engine = DecisionEngine()
    alert_manager = AlertManager()

    writer = None
    frame_idx = 0
    start_time = time.time()

    while True:

        success, frame = loader.read()

        if not success:
            break

        frame = preprocess_frame(frame)

        if writer is None:
            h, w = frame.shape[:2]
            writer = VideoWriter(
                OUTPUT_VIDEO,
                loader.fps,
                w,
                h
            )

        # -------------------------------------------------
        # 1. Fence Zone
        # -------------------------------------------------
        fence_poly = fence_detector.get_poly()
        fence_box  = fence_detector.update(frame, frame_idx)  # bbox for drawing

        if fence_poly is not None:
            frame = drawing.draw_fence_poly(frame, fence_poly)
        elif fence_box is not None:
            frame = drawing.draw_fence(frame, fence_box)

        # -------------------------------------------------
        # 2. Person Detection
        # -------------------------------------------------

        detections = person_detector.detect(frame)

        # -------------------------------------------------
        # 3. Tracking
        # -------------------------------------------------

        tracked_persons = tracker.update(detections)

        active_track_ids = {
            person["track_id"]
            for person in tracked_persons
        }

        # -------------------------------------------------
        # 4. Pose Estimation
        # -------------------------------------------------

        keypoints_by_track = pose_estimator.estimate(
            frame,
            tracked_persons
        )

        alert_manager.reset_frame()

        climbing_active = False  # any track climbing this frame -> show banner right away

        # -------------------------------------------------
        # Process Every Person
        # -------------------------------------------------

        for person in tracked_persons:

            track_id = person["track_id"]
            bbox = person["bbox"]

            keypoints = keypoints_by_track.get(track_id)

            behavior = "Unknown"
            risk_level = "Low"
            score = 0
            is_alert = False

            if keypoints is not None:

                previous_features = motion_history.prev_features(track_id)

                features = pose_feature_extractor.extract_features(
                    keypoints,
                    bbox,
                    previous_features
                )

                motion_history.update(
                    track_id,
                    features
                )

                history = motion_history.get(track_id)

                behavior, signals = behavior_engine.analyze(
                    track_id,
                    history,
                    bbox=bbox,
                    fence_poly=fence_poly
                )

                score, breakdown = risk_engine.compute_score(
                    track_id,
                    signals,
                    history
                )

                risk_level = risk_engine.classify_risk(score)

                is_alert = decision_engine.evaluate(
                    track_id,
                    score
                )

                # -------------------------------------------------
                # Display override: while a track is actively
                # "Climbing", show High/alert on screen immediately,
                # without waiting for decision_engine's persistence
                # window. The underlying score/risk_engine logic (and
                # decision_engine's cooldown-gated logging/screenshot
                # saving below) is untouched - this only affects what
                # gets drawn on the frame.
                # -------------------------------------------------
                if behavior == "Climbing":
                    risk_level = "High"
                    climbing_active = True

                display_alert = is_alert or behavior == "Climbing"

                if is_alert:

                    alert_manager.raise_alert(
                        frame,
                        track_id,
                        behavior,
                        score,
                        risk_level,
                        bbox
                    )

                frame = drawing.draw_skeleton(
                    frame,
                    keypoints
                )

            else:
                display_alert = is_alert

            frame = drawing.draw_person(
                frame,
                track_id,
                bbox,
                behavior,
                risk_level,
                display_alert
            )

        # -------------------------------------------------
        # Cleanup
        # -------------------------------------------------

        motion_history.cleanup(active_track_ids)
        behavior_engine.cleanup(active_track_ids)
        risk_engine.cleanup(active_track_ids)
        decision_engine.cleanup(active_track_ids)

        # -------------------------------------------------
        # Alert Banner
        # -------------------------------------------------

        if climbing_active or alert_manager.has_active_alerts():

            frame = drawing.draw_alert_banner(frame)

        # -------------------------------------------------
        # Frame Information
        # -------------------------------------------------

        frame = drawing.draw_frame_info(
            frame,
            frame_idx,
            len(tracked_persons)
        )

        writer.write(frame)

        frame_idx += 1

        if frame_idx % 50 == 0:

            elapsed = time.time() - start_time

            fps = frame_idx / elapsed if elapsed > 0 else 0

            print(
                f"Frame: {frame_idx} | "
                f"Processing FPS: {fps:.2f}"
            )

    loader.release()

    if writer is not None:
        writer.release()

    print("\n===================================")
    print("Processing Completed")
    print("===================================")
    print("Frames Processed :", frame_idx)
    print("Output Video     :", OUTPUT_VIDEO)
    print("Alert Log        :", config.LOG_CSV_PATH)
    print("===================================")


if __name__ == "__main__":
    main()
