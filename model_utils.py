import cv2
import numpy as np


def all_emotion_labels():
    return ["happy", "sad", "angry", "surprised", "neutral", "fear", "disgust"]


def supported_labels():
    return all_emotion_labels()


def resize_frame_bgr(frame_bgr, max_width=480):
    if frame_bgr is None:
        return None
    h, w = frame_bgr.shape[:2]
    if w <= max_width:
        return frame_bgr
    scale = max_width / float(w)
    nw = max_width
    nh = max(1, int(h * scale))
    return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def decode_image_file(file_storage):
    file_bytes = file_storage.read()
    if not file_bytes:
        return None

    np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    return frame_bgr


def preprocess_for_inference(frame_bgr):
    if frame_bgr is None:
        return None
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
