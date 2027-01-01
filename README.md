# Dlib Face Recognition

A local face recognition CLI that uses dlib's face detector, 5-point landmark
predictor, and 128-dimensional face recognition model. It can enroll people
from images, recognize faces in a still image, or label faces from a webcam.

## Requirements

- Python 3.9 or newer
- A webcam for webcam mode
- The dlib models listed below

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

On Windows, installing `dlib` may require CMake and a C++ build toolchain if a
compatible wheel is not available for your Python version.

Download and extract the two model files from the
[dlib model downloads](https://dlib.net/files/):

- `shape_predictor_5_face_landmarks.dat.bz2`
- `dlib_face_recognition_resnet_model_v1.dat.bz2`

Place the extracted `.dat` files in a `models` directory at the project root.

## Enroll people

Put all enrollment photos directly in one folder. Use the person's name as the
image filename; to add multiple images for one person, append `__` and a number
to additional filenames. Each image should contain exactly one face:

```text
known_faces/
  Alex.jpg
  Alex__2.jpg
  Alex__3.png
  Sam.jpg
```

Names can include spaces, for example `Alex Smith.jpg` and
`Alex Smith__2.jpg`. Use `.jpg`, `.jpeg`, `.png`, or `.bmp`; keep the images
directly inside `known_faces` (not in subfolders).

Then build the local face database:

```powershell
python face_recognition_app.py enroll --images known_faces --database face_database.json
```

Enrollment groups photos by the filename portion before `__<number>` and
averages each person's descriptors. It replaces the database with the people
found in the supplied folder. Images with zero or multiple faces are skipped;
each person must have at least one usable image.

## Recognize faces

From a still image:

```powershell
python face_recognition_app.py image path\to\photo.jpg --database face_database.json
```

From the default webcam (press `q` to quit):

```powershell
python face_recognition_app.py webcam --database face_database.json
```

Use `--camera 1` for another camera or `--threshold 0.55` to adjust the
maximum Euclidean descriptor distance for a match. Lower thresholds are more
selective; results depend on image quality, pose, and lighting.

The database contains face embeddings and names. Keep it local and do not
commit it or the source face images. Use this tool only with appropriate
consent and follow applicable privacy and biometric-data laws.

## Tests

```powershell
python -m unittest
```

## Facial attendance website

Install the web dependencies and start the local server:

```powershell
python -m pip install -r requirements.txt
.\.venv\Scripts\python.exe attendance_app.py
```

Open <http://127.0.0.1:5000> in a browser and allow webcam access.
For each check-in, press **Scan face** and blink once while looking at the
camera. The app checks for an open-closed-open eye sequence before recognizing
the face and recording attendance. This is a basic blink check, not protection
against replayed video or other advanced spoofing.

The page identifies a face and records one check-in per enrolled person per day.
Attendance is stored in `attendance.xlsx` with date, name, check-in time, and
status columns. Use **Download Excel** to save a copy.
