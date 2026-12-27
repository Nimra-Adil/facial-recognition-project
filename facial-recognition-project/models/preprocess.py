"""Face cropping and scaling shared by the backend for recognition and enrolment."""
import cv2
import numpy as np

# A Haar box is roughly square, but the LFW training crops are tall (47x62).
# These ratios (relative to the box width) approximate the LFW framing.
CROP_W, CROP_H = 0.90, 1.20


def crop_face(image_bgr, box):
    x, y, w, h = [int(v) for v in box]
    img_h, img_w = image_bgr.shape[:2]
    # A tiny image is already an LFW-style crop: use it unchanged.
    if not (img_w <= 100 and img_h <= 120):
        cx, cy = x + w / 2, y + h / 2
        half_w, half_h = w * CROP_W / 2, w * CROP_H / 2
        x, y = max(int(cx - half_w), 0), max(int(cy - half_h), 0)
        w, h = int(cx + half_w) - x, int(cy + half_h) - y
    face = cv2.cvtColor(image_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
    return cv2.resize(face, (47, 62)).astype(np.float32) / 255.0
