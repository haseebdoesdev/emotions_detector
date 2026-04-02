import os
from collections import deque
from datetime import datetime

from flask import Flask, jsonify, render_template, request, send_from_directory

from inference import EmotionDetector
from model_utils import decode_image_file, supported_labels


app = Flask(__name__)
MEDIA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "media")
detector = EmotionDetector()
trend_buffer = deque(maxlen=240)
EMOTIONS = supported_labels()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if hasattr(value, "item"):
        return value.item()
    return value


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/media/<path:filename>")
def serve_media(filename):
    return send_from_directory(MEDIA_ROOT, filename)


@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    frame_file = request.files.get("frame")
    if frame_file is None:
        return jsonify({"ok": False, "error": "Missing frame file"}), 400

    frame = decode_image_file(frame_file)
    if frame is None:
        return jsonify({"ok": False, "error": "Invalid image data"}), 400

    result = detector.detect(frame)
    if not result["face_found"]:
        return jsonify({"ok": True, "face_found": False, "message": "No face detected"})

    trend_buffer.append(
        {
            "ts": datetime.utcnow().isoformat(),
            "label": result["label"],
            "confidence": result["confidence"],
        }
    )
    return jsonify(json_safe({"ok": True, "face_found": True, **result}))


@app.route("/emotion_trends", methods=["GET"])
def emotion_trends():
    points = list(trend_buffer)[-60:]
    labels = [str(i + 1) for i in range(len(points))]
    series = {emotion: [] for emotion in EMOTIONS}

    for point in points:
        for emotion in EMOTIONS:
            series[emotion].append(1 if point["label"] == emotion else 0)

    return jsonify({"ok": True, "labels": labels, "series": series, "points": points})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
