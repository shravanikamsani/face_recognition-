import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from openpyxl import load_workbook

from attendance_app import has_blink
from face_recognition_app import (
    euclidean_distance,
    group_enrollment_images,
    identify_face,
    load_database,
    save_database,
)


class FaceRecognitionHelpersTests(unittest.TestCase):
    def test_groups_images_by_filename_person_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            images_dir = Path(temp_dir)
            for filename in ("Alex.jpg", "Alex__2.png", "Sam.jpeg", "notes.txt"):
                (images_dir / filename).touch()

            grouped = group_enrollment_images(images_dir)

            self.assertEqual(
                {name: [path.name for path in paths] for name, paths in grouped.items()},
                {"Alex": ["Alex.jpg", "Alex__2.png"], "Sam": ["Sam.jpeg"]},
            )

    def test_rejects_malformed_numbered_image_filename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            images_dir = Path(temp_dir)
            (images_dir / "Alex__side.jpg").touch()

            with self.assertRaises(ValueError):
                group_enrollment_images(images_dir)

    def test_identifies_nearest_person_only_within_threshold(self):
        database = {
            "people": [
                {"name": "Alex", "descriptor": [0.0, 0.0]},
                {"name": "Sam", "descriptor": [1.0, 1.0]},
            ]
        }
        self.assertEqual(identify_face([0.1, 0.1], database, 0.5)[0], "Alex")
        self.assertEqual(identify_face([0.6, 0.6], database, 0.5)[0], "Unknown")

    def test_distance_requires_equal_dimensions(self):
        with self.assertRaises(ValueError):
            euclidean_distance([1.0], [1.0, 2.0])

    def test_database_round_trip(self):
        database = {
            "version": 1,
            "people": [{"name": "Alex", "descriptor": [0.0] * 128}],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "nested" / "faces.json"
            save_database(database_path, database)
            self.assertEqual(load_database(database_path), database)
            self.assertEqual(json.loads(database_path.read_text(encoding="utf-8")), database)

    def test_database_rejects_malformed_descriptor(self):
        database = {"version": 1, "people": [{"name": "Alex", "descriptor": [0.0]}]}
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "faces.json"
            database_path.write_text(json.dumps(database), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_database(database_path)


class AttendanceTests(unittest.TestCase):
    def test_blink_requires_open_closed_open_eye_sequence(self):
        self.assertTrue(has_blink([True, True, False, True]))
        self.assertFalse(has_blink([True, True, True]))
        self.assertFalse(has_blink([False, True, False]))
        self.assertFalse(has_blink([True, False, False]))

    def test_check_in_requires_blink_before_recording_attendance(self):
        from attendance_app import app

        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        fake_engine = Mock()
        fake_engine.describe_faces.return_value = [(object(), [0.0] * 128)]
        database = {
            "people": [{"name": "Alex", "descriptor": [0.0] * 128}]
        }

        with app.test_client() as client:
            with patch("attendance_app.initialize"), patch(
                "attendance_app.engine", fake_engine
            ), patch("attendance_app.database", database), patch(
                "attendance_app.decode_image", return_value=(frame, frame)
            ), patch(
                "attendance_app.eyes_are_open", side_effect=[True, True, True]
            ), patch("attendance_app.record_attendance") as record:
                response = client.post(
                    "/api/check-in",
                    json={"images": ["frame"] * 3},
                )
                self.assertEqual(response.status_code, 400)
                record.assert_not_called()

            with patch("attendance_app.initialize"), patch(
                "attendance_app.engine", fake_engine
            ), patch("attendance_app.database", database), patch(
                "attendance_app.decode_image", return_value=(frame, frame)
            ), patch(
                "attendance_app.eyes_are_open", side_effect=[True, False, True]
            ), patch(
                "attendance_app.record_attendance", return_value=(True, "09:00:00")
            ) as record:
                response = client.post(
                    "/api/check-in",
                    json={"images": ["frame"] * 3},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.get_json()["name"], "Alex")
                record.assert_called_once_with("Alex")

    def test_records_one_person_once_per_day(self):
        from attendance_app import record_attendance

        with tempfile.TemporaryDirectory() as temp_dir:
            attendance_path = Path(temp_dir) / "attendance.xlsx"
            with patch("attendance_app.ATTENDANCE_PATH", attendance_path):
                first_recorded, first_time = record_attendance("Alex")
                second_recorded, second_time = record_attendance("Alex")

            self.assertTrue(first_recorded)
            self.assertFalse(second_recorded)
            self.assertEqual(first_time, second_time)

            workbook = load_workbook(attendance_path)
            sheet = workbook["Attendance"]
            self.assertEqual(sheet["A2"].value, datetime.now().strftime("%Y-%m-%d"))
            self.assertEqual(sheet["B2"].value, "Alex")
            self.assertEqual(sheet["D2"].value, "Present")


if __name__ == "__main__":
    unittest.main()
