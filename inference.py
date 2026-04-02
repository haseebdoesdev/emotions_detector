import os
from collections import deque

try:
    from deepface import DeepFace

    _DEEPFACE_AVAILABLE = True
except ImportError:
    _DEEPFACE_AVAILABLE = False

try:
    from fer import FER
except ImportError:
    from fer.fer import FER

from model_utils import preprocess_for_inference, resize_frame_bgr, supported_labels


class EmotionDetector:
    def __init__(self):
        self._target_labels = supported_labels()
        self._smooth_frames = max(0, int(os.environ.get("EMOTION_SMOOTH_FRAMES", "1")))
        maxlen = self._smooth_frames if self._smooth_frames >= 2 else 2
        self._score_history = deque(maxlen=maxlen)
        self._min_face_area_ratio = 0.02
        self._min_confidence = float(os.environ.get("EMOTION_MIN_CONFIDENCE", "0.22"))
        self._fer = None
        self._deepface_detector = os.environ.get("DEEPFACE_DETECTOR_BACKEND", "opencv")
        self._engine = os.environ.get("EMOTION_ENGINE", "deepface_first").lower()
        if self._engine not in ("fer", "deepface", "deepface_first"):
            self._engine = "fer"
        self._max_frame_width = int(os.environ.get("EMOTION_MAX_FRAME_WIDTH", "480"))

        if self._engine in ("fer", "deepface_first"):
            self._init_fer()
        elif self._engine == "deepface" and not _DEEPFACE_AVAILABLE:
            self._engine = "fer"
            self._init_fer()

    def _init_fer(self):
        self._backend = "mtcnn"
        try:
            self._fer = FER(mtcnn=True)
        except Exception:
            self._fer = FER(mtcnn=False)
            self._backend = "opencv"

    def detect(self, frame_bgr):
        if frame_bgr is None:
            return {"face_found": False}

        frame_bgr = resize_frame_bgr(frame_bgr, max_width=self._max_frame_width)
        if frame_bgr is None:
            return {"face_found": False}

        if self._engine == "fer":
            if self._fer is None:
                self._init_fer()
            return self._detect_fer(frame_bgr)

        if _DEEPFACE_AVAILABLE and self._engine in ("deepface", "deepface_first"):
            try:
                out = self._detect_deepface(frame_bgr)
                if out is not None:
                    return out
            except Exception:
                pass

        if self._fer is None:
            self._init_fer()
        return self._detect_fer(frame_bgr)

    def _detect_deepface(self, frame_bgr):
        frame_area = int(frame_bgr.shape[0]) * int(frame_bgr.shape[1])
        if frame_area <= 0:
            return None

        kwargs = {
            "img_path": frame_bgr,
            "actions": ["emotion"],
            "enforce_detection": True,
            "detector_backend": self._deepface_detector,
        }
        objs = None
        try:
            objs = DeepFace.analyze(**kwargs, silent=True)
        except TypeError:
            try:
                objs = DeepFace.analyze(**kwargs)
            except Exception:
                objs = None
        except Exception:
            objs = None

        if objs is None:
            kwargs["enforce_detection"] = False
            try:
                objs = DeepFace.analyze(**kwargs, silent=True)
            except TypeError:
                try:
                    objs = DeepFace.analyze(**kwargs)
                except Exception:
                    return None
            except Exception:
                return None

        if not objs:
            return {"face_found": False}
        if isinstance(objs, dict):
            objs = [objs]

        primary = max(objs, key=lambda o: self._region_area(o.get("region")))
        region = primary.get("region") or {}
        box = self._region_to_box(region)
        if self._area(box) / frame_area < self._min_face_area_ratio:
            return {"face_found": False}

        emotion = primary.get("emotion") or {}
        mapped_scores = self._normalize_emotion_scores(emotion)
        if not mapped_scores:
            return {"face_found": False}

        smoothed_scores = self._smooth_scores(mapped_scores)
        label, confidence = max(smoothed_scores.items(), key=lambda kv: kv[1])
        if confidence < self._min_confidence:
            return {"face_found": False}

        frame_rgb = preprocess_for_inference(frame_bgr)
        face_crop = self._extract_face(frame_rgb, box) if frame_rgb is not None else None
        return {
            "face_found": True,
            "label": label,
            "confidence": round(float(confidence), 4),
            "scores": smoothed_scores,
            "backend": f"deepface:{self._deepface_detector}",
            "face_box": self._to_int_box(box),
            "face_crop_shape": list(face_crop.shape) if face_crop is not None else None,
        }

    def _detect_fer(self, frame_bgr):
        frame_rgb = preprocess_for_inference(frame_bgr)
        if frame_rgb is None:
            return {"face_found": False}

        detections = self._fer.detect_emotions(frame_rgb)
        if not detections:
            return {"face_found": False}

        primary = max(detections, key=lambda item: self._area(item.get("box", (0, 0, 0, 0))))
        frame_area = int(frame_rgb.shape[0]) * int(frame_rgb.shape[1])
        if frame_area <= 0:
            return {"face_found": False}
        if self._area(primary.get("box", (0, 0, 0, 0))) / frame_area < self._min_face_area_ratio:
            return {"face_found": False}

        face_crop = self._extract_face(frame_rgb, primary.get("box", (0, 0, 0, 0)))
        raw_scores = primary.get("emotions", {})
        mapped_scores = self._normalize_emotion_scores(raw_scores)

        if not mapped_scores:
            return {"face_found": False}

        smoothed_scores = self._smooth_scores(mapped_scores)
        label, confidence = max(smoothed_scores.items(), key=lambda kv: kv[1])
        if confidence < self._min_confidence:
            return {"face_found": False}

        raw_box = primary.get("box", (0, 0, 0, 0))
        safe_box = self._to_int_box(raw_box)
        return {
            "face_found": True,
            "label": label,
            "confidence": round(float(confidence), 4),
            "scores": smoothed_scores,
            "backend": getattr(self, "_backend", "opencv"),
            "face_box": safe_box,
            "face_crop_shape": list(face_crop.shape) if face_crop is not None else None,
        }

    def _normalize_emotion_scores(self, emotion_dict):
        keys = self._target_labels
        alias = {
            "surprise": "surprised",
            "surprised": "surprised",
            "happiness": "happy",
        }
        out = {label: 0.0 for label in keys}
        for raw_key, value in emotion_dict.items():
            key = alias.get(str(raw_key).lower(), str(raw_key).lower())
            if key not in out:
                continue
            val = float(value)
            if val > 1.5:
                val = val / 100.0
            out[key] += val

        total = sum(out.values())
        if total <= 0:
            return {}
        return {label: round(out[label] / total, 4) for label in keys}

    def _smooth_scores(self, current_scores):
        if self._smooth_frames < 2:
            return current_scores

        self._score_history.append(current_scores)
        smoothed = {label: 0.0 for label in self._target_labels}

        for score_map in self._score_history:
            for label in self._target_labels:
                smoothed[label] += float(score_map.get(label, 0.0))

        count = len(self._score_history)
        if count <= 0:
            return current_scores

        normalized = {label: smoothed[label] / count for label in self._target_labels}
        total = sum(normalized.values())
        if total <= 0:
            return current_scores
        return {label: round(normalized[label] / total, 4) for label in self._target_labels}

    @staticmethod
    def _region_area(region):
        if not region:
            return 0
        if isinstance(region, dict):
            w = int(region.get("w", 0) or 0)
            h = int(region.get("h", 0) or 0)
        elif isinstance(region, (list, tuple)) and len(region) >= 4:
            w = int(region[2])
            h = int(region[3])
        else:
            return 0
        return max(0, w) * max(0, h)

    @staticmethod
    def _region_to_box(region):
        if not region:
            return (0, 0, 0, 0)
        if isinstance(region, dict):
            x = int(region.get("x", 0) or 0)
            y = int(region.get("y", 0) or 0)
            w = int(region.get("w", 0) or 0)
            h = int(region.get("h", 0) or 0)
            return (x, y, w, h)
        if isinstance(region, (list, tuple)) and len(region) >= 4:
            return tuple(int(v) for v in region[:4])
        return (0, 0, 0, 0)

    @staticmethod
    def _area(box):
        if len(box) != 4:
            return 0
        return max(0, int(box[2])) * max(0, int(box[3]))

    @staticmethod
    def _extract_face(frame_rgb, box):
        if len(box) != 4:
            return None

        x, y, w, h = [int(v) for v in box]
        if w <= 0 or h <= 0:
            return None

        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(frame_rgb.shape[1], x + w)
        y1 = min(frame_rgb.shape[0], y + h)

        if x1 <= x0 or y1 <= y0:
            return None
        return frame_rgb[y0:y1, x0:x1]

    @staticmethod
    def _to_int_box(box):
        if box is None:
            return [0, 0, 0, 0]
        values = list(box)
        if len(values) != 4:
            return [0, 0, 0, 0]
        return [int(v) for v in values]
