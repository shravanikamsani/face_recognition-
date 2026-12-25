"""Face enrollment and recognition with dlib's 128D face descriptors."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path


DATABASE_VERSION = 1
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _load_libraries():
    try:
        import cv2
        import dlib
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency. Install project requirements with "
            "'python -m pip install -r requirements.txt'."
        ) from exc
    return cv2, dlib


def euclidean_distance(first, second):
    if len(first) != len(second):
        raise ValueError("Face descriptors must have the same length.")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second)))


def identify_face(descriptor, database, threshold):
    best_name = None
    best_distance = float("inf")
    for person in database["people"]:
        distance = euclidean_distance(descriptor, person["descriptor"])
        if distance < best_distance:
            best_name = person["name"]
            best_distance = distance
    if best_distance <= threshold:
        return best_name, best_distance
    return "Unknown", best_distance


def group_enrollment_images(images_dir):
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise NotADirectoryError("Enrollment directory not found: {}".format(images_dir))

    grouped_images = {}
    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    for image_path in image_paths:
        stem = image_path.stem
        if "__" in stem:
            name, separator, image_number = stem.rpartition("__")
            if not separator or not name.strip() or not image_number.isdigit():
                raise ValueError(
                    "Image filenames using '__' must end with a number, "
                    "for example 'Alex__2.jpg': {}".format(image_path.name)
                )
        else:
            name = stem
        name = name.strip()
        if not name:
            raise ValueError("Image filename must include a person's name: {}".format(image_path.name))
        grouped_images.setdefault(name, []).append(image_path)
    return grouped_images


def load_database(path):
    with Path(path).open("r", encoding="utf-8") as file:
        database = json.load(file)
    if not isinstance(database, dict) or database.get("version") != DATABASE_VERSION:
        raise ValueError("Unsupported or invalid face database format.")
    people = database.get("people")
    if not isinstance(people, list) or not people:
        raise ValueError("The face database contains no enrolled people.")
    names = set()
    for person in people:
        if not isinstance(person, dict) or not isinstance(person.get("name"), str):
            raise ValueError("Invalid person entry in face database.")
        descriptor = person.get("descriptor")
        if (
            person["name"] in names
            or not isinstance(descriptor, list)
            or len(descriptor) != 128
            or any(not isinstance(value, (int, float)) for value in descriptor)
        ):
            raise ValueError("Invalid or duplicate face descriptor in database.")
        names.add(person["name"])
    return database


def save_database(path, database):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=destination.name + ".",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(database, file, indent=2)
            file.write("\n")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class FaceEngine:
    def __init__(self, models_dir):
        self.cv2, self.dlib = _load_libraries()
        models_dir = Path(models_dir)
        predictor_path = models_dir / "shape_predictor_5_face_landmarks.dat"
        recognition_path = models_dir / "dlib_face_recognition_resnet_model_v1.dat"
        for model_path in (predictor_path, recognition_path):
            if not model_path.is_file():
                raise FileNotFoundError("Required dlib model not found: {}".format(model_path))

        self.detector = self.dlib.get_frontal_face_detector()
        self.shape_predictor = self.dlib.shape_predictor(str(predictor_path))
        self.face_recognition_model = self.dlib.face_recognition_model_v1(
            str(recognition_path)
        )

    def describe_faces(self, rgb_image):
        rectangles = self.detector(rgb_image, 1)
        faces = []
        for rectangle in rectangles:
            shape = self.shape_predictor(rgb_image, rectangle)
            descriptor = self.face_recognition_model.compute_face_descriptor(
                rgb_image, shape
            )
            faces.append((rectangle, list(descriptor)))
        return faces

    def read_image(self, path):
        image = self.cv2.imread(str(path))
        if image is None:
            raise ValueError("Could not read image: {}".format(path))
        return self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB)

    def enroll(self, images_dir, database_path):
        people = []
        grouped_images = group_enrollment_images(images_dir)
        if not grouped_images:
            raise ValueError(
                "No supported images found in enrollment directory: {}".format(images_dir)
            )

        for name, image_paths in sorted(grouped_images.items()):
            descriptors = []
            for image_path in image_paths:
                faces = self.describe_faces(self.read_image(image_path))
                if len(faces) != 1:
                    print(
                        "Skipping {}: expected one face, found {}.".format(
                            image_path, len(faces)
                        )
                    )
                    continue
                descriptors.append(faces[0][1])

            if not descriptors:
                raise ValueError(
                    "No usable single-face images found for '{}'.".format(name)
                )
            mean_descriptor = [
                sum(descriptor[index] for descriptor in descriptors) / len(descriptors)
                for index in range(128)
            ]
            people.append({"name": name, "descriptor": mean_descriptor})

        database = {"version": DATABASE_VERSION, "people": people}
        save_database(database_path, database)
        print("Enrolled {} people in {}.".format(len(people), database_path))

    def recognize_image(self, image_path, database, threshold):
        faces = self.describe_faces(self.read_image(image_path))
        if not faces:
            print("No faces found.")
            return
        for index, (rectangle, descriptor) in enumerate(faces, start=1):
            name, distance = identify_face(descriptor, database, threshold)
            print(
                "Face {}: {} (distance {:.3f}) at [{}, {}, {}, {}]".format(
                    index,
                    name,
                    distance,
                    rectangle.left(),
                    rectangle.top(),
                    rectangle.right(),
                    rectangle.bottom(),
                )
            )

    def recognize_webcam(self, database, threshold, camera_index):
        capture = self.cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("Could not open webcam at index {}.".format(camera_index))

        try:
            while True:
                success, frame = capture.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")
                rgb_image = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
                for rectangle, descriptor in self.describe_faces(rgb_image):
                    name, distance = identify_face(descriptor, database, threshold)
                    left = max(0, rectangle.left())
                    top = max(0, rectangle.top())
                    right = min(frame.shape[1], rectangle.right())
                    bottom = min(frame.shape[0], rectangle.bottom())
                    self.cv2.rectangle(frame, (left, top), (right, bottom), (0, 200, 0), 2)
                    self.cv2.putText(
                        frame,
                        "{} ({:.2f})".format(name, distance),
                        (left, max(20, top - 8)),
                        self.cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 200, 0),
                        2,
                    )
                self.cv2.imshow("dlib face recognition - press q to quit", frame)
                if self.cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            capture.release()
            self.cv2.destroyAllWindows()


def build_parser():
    parser = argparse.ArgumentParser(description="Face recognition using dlib.")
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory containing the two required dlib .dat model files.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    enroll_parser = commands.add_parser(
        "enroll", help="Build a face database from name-prefixed image files."
    )
    enroll_parser.add_argument("--images", default="known_faces")
    enroll_parser.add_argument("--database", default="face_database.json")

    image_parser = commands.add_parser("image", help="Recognize faces in an image.")
    image_parser.add_argument("image")
    image_parser.add_argument("--database", default="face_database.json")
    image_parser.add_argument("--threshold", type=float, default=0.6)

    webcam_parser = commands.add_parser("webcam", help="Recognize faces from a webcam.")
    webcam_parser.add_argument("--database", default="face_database.json")
    webcam_parser.add_argument("--threshold", type=float, default=0.6)
    webcam_parser.add_argument("--camera", type=int, default=0)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "threshold") and args.threshold <= 0:
        parser.error("--threshold must be greater than zero.")

    try:
        if args.command == "enroll":
            engine = FaceEngine(args.models_dir)
            engine.enroll(args.images, args.database)
        else:
            database = load_database(args.database)
            engine = FaceEngine(args.models_dir)
            if args.command == "image":
                engine.recognize_image(args.image, database, args.threshold)
            else:
                engine.recognize_webcam(database, args.threshold, args.camera)
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        parser.exit(1, "Error: {}\n".format(exc))


if __name__ == "__main__":
    main()
