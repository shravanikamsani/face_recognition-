import base64
import binascii
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, send_file
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

from face_recognition_app import FaceEngine, identify_face, load_database


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "face_database.json"
MODELS_DIR = BASE_DIR / "models"
ATTENDANCE_PATH = BASE_DIR / "attendance.xlsx"

app = Flask(__name__)

engine = None
database = None
eye_detector = None


def has_blink(eye_states):
    saw_open_eyes = False
    saw_closed_eyes = False
    for eyes_open in eye_states:
        if eyes_open:
            if saw_closed_eyes:
                return True
            saw_open_eyes = True
        elif saw_open_eyes:
            saw_closed_eyes = True
    return False


def initialize():
    global engine, database, eye_detector
    if engine is not None:
        return
    new_engine = FaceEngine(MODELS_DIR)
    new_database = load_database(DATABASE_PATH)
    new_eye_detector = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_eye.xml")
    )
    if new_eye_detector.empty():
        raise RuntimeError("Could not load OpenCV's eye-detection model.")
    ensure_workbook()
    engine = new_engine
    database = new_database
    eye_detector = new_eye_detector


def decode_image(encoded):
    if not isinstance(encoded, str):
        raise ValueError("Invalid image data.")
    if "," in encoded:
        encoded = encoded.split(",", 1)[1]
    image_bytes = base64.b64decode(encoded, validate=True)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr_image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise ValueError("Could not decode image.")
    return bgr_image, cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)


def eyes_are_open(gray_image, rectangle):
    left = max(0, rectangle.left())
    top = max(0, rectangle.top())
    right = min(gray_image.shape[1], rectangle.right())
    bottom = min(gray_image.shape[0], top + int((rectangle.bottom() - top) * 0.65))
    eye_region = gray_image[top:bottom, left:right]
    if eye_region.size == 0:
        return False
    detected_eyes = eye_detector.detectMultiScale(
        eye_region, scaleFactor=1.1, minNeighbors=4, minSize=(12, 12)
    )
    return len(detected_eyes) > 0


def ensure_workbook():
    if ATTENDANCE_PATH.exists():
        workbook = load_workbook(ATTENDANCE_PATH)
        if "Attendance" not in workbook.sheetnames:
            workbook.create_sheet("Attendance")
        return workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Attendance"
    headers = ["Date", "Name", "Check-in Time", "Status"]
    for column, header in enumerate(headers, start=1):
        cell = sheet.cell(row=1, column=column, value=header)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F2937")
    workbook.save(ATTENDANCE_PATH)
    return workbook


def read_attendance():
    ensure_workbook()
    workbook = load_workbook(ATTENDANCE_PATH)
    sheet = workbook["Attendance"]
    records = []
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if not row or not row[0]:
            continue
        records.append(
            {
                "date": str(row[0]),
                "name": str(row[1]),
                "time": str(row[2]),
                "status": str(row[3]),
            }
        )
    return records


def record_attendance(name):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    workbook = ensure_workbook()
    sheet = workbook["Attendance"]

    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row and str(row[0]) == date and str(row[1]) == name:
            return False, str(row[2])

    sheet.append([date, name, time, "Present"])
    workbook.save(ATTENDANCE_PATH)
    return True, time


@app.route("/")
def index():
    initialize()
    people = [person["name"] for person in database["people"]]
    records = read_attendance()
    today = datetime.now().strftime("%Y-%m-%d")
    today_records = [record for record in records if record["date"] == today]
    return render_template(
        "index.html",
        people=people,
        records=list(reversed(today_records)),
        present_count=len(today_records),
        total_count=len(people),
        threshold=0.6,
    )


@app.route("/api/check-in", methods=["POST"])
def check_in():
    initialize()
    from flask import request

    payload = request.get_json(silent=True)
    images = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(images, list) or not 3 <= len(images) <= 40:
        return jsonify({"error": "Capture a short sequence while blinking, then try again."}), 400

    try:
        eye_states = []
        open_eye_descriptors = []
        for encoded in images:
            bgr_image, rgb_image = decode_image(encoded)
            faces = engine.describe_faces(rgb_image)
            if not faces:
                return jsonify({"error": "Keep your face in view and try again."}), 404
            if len(faces) > 1:
                return jsonify({"error": "Check in one person at a time."}), 400

            rectangle, descriptor = faces[0]
            gray_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
            eyes_open = eyes_are_open(gray_image, rectangle)
            eye_states.append(eyes_open)
            if eyes_open:
                open_eye_descriptors.append(descriptor)
    except (ValueError, binascii.Error):
        return jsonify({"error": "The captured image is invalid."}), 400

    if not has_blink(eye_states):
        return jsonify({"error": "Blink once while looking at the camera, then try again."}), 400

    name, distance = identify_face(open_eye_descriptors[-1], database, 0.6)
    if name == "Unknown":
        return jsonify({"error": "Face not recognized.", "distance": round(distance, 3)}), 404

    recorded, time = record_attendance(name)
    if recorded:
        return jsonify({"name": name, "time": time, "distance": round(distance, 3), "recorded": True})
    return jsonify({"name": name, "time": time, "distance": round(distance, 3), "recorded": False})


@app.route("/api/attendance")
def attendance():
    initialize()
    records = read_attendance()
    today = datetime.now().strftime("%Y-%m-%d")
    return jsonify(
        {
            "today": today,
            "records": [record for record in records if record["date"] == today],
        }
    )


@app.route("/download")
def download():
    initialize()
    ensure_workbook()
    return send_file(
        ATTENDANCE_PATH,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name="attendance.xlsx",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
