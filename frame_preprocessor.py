"""
frame_preprocessor.py
Optional resize / CLAHE / denoise preprocessing applied before detection.
"""

import cv2
import config


def preprocess_frame(frame):
    if config.RESIZE_WIDTH is not None:
        h, w = frame.shape[:2]
        if w != config.RESIZE_WIDTH:
            scale = config.RESIZE_WIDTH / float(w)
            new_h = int(h * scale)
            frame = cv2.resize(frame, (config.RESIZE_WIDTH, new_h))

    if config.APPLY_CLAHE:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if config.APPLY_DENOISE:
        frame = cv2.fastNlMeansDenoisingColored(frame, None, 5, 5, 7, 21)

    return frame
