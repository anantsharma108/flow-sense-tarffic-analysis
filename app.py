from __future__ import annotations

import os
import uuid
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
VEHICLE_LABELS = {"car", "motorcycle", "bus", "truck", "bicycle"}
EMERGENCY_LABELS = {"ambulance", "fire truck", "firetruck", "police", "police car"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def point_in_polygon(point, polygon) -> bool:
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def analyse_video(source: Path, options: dict) -> tuple[dict, Path]:
    """Run all three Flow Sense rules on a video and return an annotated copy."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("AI dependencies are not installed. Run: pip install -r requirements.txt") from exc

    model_path = os.getenv("FLOWSENSE_MODEL", "yolo11n.pt")
    model = YOLO(model_path)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError("The uploaded file could not be opened as a video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output_path = OUTPUT_DIR / f"flow-sense-{uuid.uuid4().hex[:10]}.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # The horizontal rule line and tracking history power wrong-way detection.
    direction = options.get("expected_direction", "down")
    line_y = int(height * 0.55)
    stationary_seconds = max(1, int(options.get("stationary_seconds", 12)))
    stationary_frames = int(stationary_seconds * fps)
    histories: dict[int, deque] = defaultdict(lambda: deque(maxlen=stationary_frames + 1))
    wrong_way_ids, parked_ids, emergency_frames = set(), set(), 0
    incidents: list[dict] = []
    captured_incidents: set[tuple[str, int]] = set()
    class_counts = Counter()
    seen_ids = set()
    frame_number = 0

    def save_incident(kind: str, track_id: int, frame_to_save) -> None:
        """Save one annotated evidence image per incident and vehicle."""
        key = (kind, track_id)
        if key in captured_incidents or len(incidents) >= 12:
            return
        captured_incidents.add(key)
        filename = f"incident-{uuid.uuid4().hex[:10]}.jpg"
        cv2.imwrite(str(OUTPUT_DIR / filename), frame_to_save)
        incidents.append({"type": kind, "vehicle_id": track_id,
                          "frame": frame_number,
                          "timestamp_seconds": round(frame_number / fps, 1),
                          "image_url": f"/outputs/{filename}"})

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_number += 1
        # Tracking gives each vehicle a stable ID across frames.
        # Do not pre-filter model classes: a custom emergency model may expose
        # ambulance, police, or fire-truck labels outside the COCO class IDs.
        result = model.track(frame, persist=True, verbose=False)[0]
        cv2.line(frame, (0, line_y), (width, line_y), (42, 236, 167), 2)
        cv2.putText(frame, f"Expected traffic: {direction}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)

        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().int().tolist()
            ids = result.boxes.id.cpu().int().tolist()
            classes = result.boxes.cls.cpu().int().tolist()
            names = result.names
            for (x1, y1, x2, y2), track_id, class_id in zip(boxes, ids, classes):
                label = str(names[class_id]).lower()
                if label not in VEHICLE_LABELS and label not in EMERGENCY_LABELS:
                    continue
                seen_ids.add(track_id)
                class_counts[label] += 1
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                histories[track_id].append((frame_number, center))
                color, warning = (42, 236, 167), ""

                history = histories[track_id]
                if len(history) > max(5, int(fps)):
                    delta_y = history[-1][1][1] - history[0][1][1]
                    # A meaningful opposite movement near the monitored line is a wrong-way event.
                    opposite = (direction == "down" and delta_y < -28) or (direction == "up" and delta_y > 28)
                    crosses_line = min(p[1][1] for p in history) <= line_y <= max(p[1][1] for p in history)
                    if opposite and crosses_line:
                        wrong_way_ids.add(track_id)
                        color, warning = (40, 50, 240), "WRONG WAY"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{label} #{track_id} {warning}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2)
                        save_incident("Wrong-way driving", track_id, frame.copy())

                if len(history) >= stationary_frames:
                    dx = max(p[1][0] for p in history) - min(p[1][0] for p in history)
                    dy = max(p[1][1] for p in history) - min(p[1][1] for p in history)
                    if dx + dy < 35:
                        parked_ids.add(track_id)
                        color, warning = (0, 165, 255), "ILLEGAL PARKING"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{label} #{track_id} {warning}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2)
                        save_incident("Illegal parking", track_id, frame.copy())

                if label in EMERGENCY_LABELS:
                    emergency_frames += 1
                    color, warning = (255, 80, 80), "EMERGENCY PRIORITY"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} #{track_id} {warning}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2)
                    save_incident("Emergency priority", track_id, frame.copy())
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} #{track_id} {warning}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2)

        writer.write(frame)

    cap.release()
    writer.release()
    duration = round(frame_number / fps, 1) if fps else 0
    return {
        "duration_seconds": duration,
        "frames_processed": frame_number,
        "unique_vehicles": len(seen_ids),
        "vehicle_observations": sum(class_counts.values()),
        "wrong_way_events": len(wrong_way_ids),
        "illegal_parking_events": len(parked_ids),
        "emergency_detected": emergency_frames > 0,
        "emergency_frames": emergency_frames,
        "class_observations": dict(class_counts),
        "incidents": incidents,
        "progress": 100 if total_frames else 0,
    }, output_path


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/analyse")
def analyse():
    video = request.files.get("video")
    if not video or not video.filename:
        return jsonify(error="Choose a traffic video first."), 400
    if not allowed_file(video.filename):
        return jsonify(error="Use an MP4, AVI, MOV, MKV, or WEBM video."), 400
    filename = f"{uuid.uuid4().hex}_{secure_filename(video.filename)}"
    source = UPLOAD_DIR / filename
    video.save(source)
    options = {
        "expected_direction": request.form.get("expected_direction", "down"),
        "stationary_seconds": request.form.get("stationary_seconds", 12),
    }
    try:
        report, output = analyse_video(source, options)
        # OpenCV's MP4V output is not consistently playable in Chromium.
        # Preserve the browser-compatible original alongside evidence images.
        report["video_url"] = f"/uploads/{source.name}"
        report["annotated_video_url"] = f"/outputs/{output.name}"
        return jsonify(report)
    except Exception as exc:
        return jsonify(error=str(exc)), 500


@app.get("/uploads/<path:filename>")
def upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.get("/outputs/<path:filename>")
def output(filename):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True)
