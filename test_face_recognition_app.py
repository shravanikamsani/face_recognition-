import json
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
