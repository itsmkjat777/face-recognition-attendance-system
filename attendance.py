"""A small webcam attendance demo using OpenCV's LBPH face recognizer."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
FACES_DIR = ROOT / "data" / "faces"
ATTENDANCE_FILE = ROOT / "attendance.csv"
FACE_SIZE = (200, 200)
SAMPLES_TO_CAPTURE = 30
CONFIDENCE_LIMIT = 65.0


def face_detector() -> cv2.CascadeClassifier:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Could not load OpenCV's face detector.")
    return detector


def open_camera(camera_index: int) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam {camera_index}. Check camera permissions or try --camera 1."
        )
    return camera


def enroll(name: str, camera_index: int) -> None:
    safe_name = " ".join(name.strip().split())
    if not safe_name or any(char in safe_name for char in "/\\"):
        raise ValueError("Enter a valid name without path separators.")

    person_dir = FACES_DIR / safe_name
    person_dir.mkdir(parents=True, exist_ok=True)
    detector = face_detector()
    camera = open_camera(camera_index)
    saved = 0
    last_capture = 0.0

    print("Look at the camera and move your head slightly. Press q to stop early.")
    try:
        while saved < SAMPLES_TO_CAPTURE:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
            for (x, y, width, height) in faces:
                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 220, 0), 2)
            cv2.putText(frame, f"Samples: {saved}/{SAMPLES_TO_CAPTURE}  (q to stop)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Enroll face", frame)

            now = time.monotonic()
            if len(faces) == 1 and now - last_capture >= 0.18:
                x, y, width, height = faces[0]
                face = gray[y:y + height, x:x + width]
                face = cv2.resize(face, FACE_SIZE)
                cv2.imwrite(str(person_dir / f"{int(time.time() * 1000)}.png"), face)
                saved += 1
                last_capture = now

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if saved == 0:
        print("No face samples were saved. Try again in brighter light.")
    else:
        print(f"Saved {saved} face samples for {safe_name!r} in {person_dir}.")


def load_training_data() -> tuple[list[np.ndarray], list[int], dict[int, str]]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    names: dict[int, str] = {}
    if not FACES_DIR.exists():
        return images, labels, names

    for label, person_dir in enumerate(sorted(path for path in FACES_DIR.iterdir() if path.is_dir())):
        names[label] = person_dir.name
        for image_path in sorted(person_dir.glob("*.png")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                images.append(cv2.resize(image, FACE_SIZE))
                labels.append(label)
    return images, labels, names


def record_attendance(name: str) -> bool:
    """Write one record per person per day. Return whether a row was added."""
    today = datetime.now().astimezone().date().isoformat()
    ATTENDANCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    already_marked = False
    if ATTENDANCE_FILE.exists():
        with ATTENDANCE_FILE.open("r", newline="", encoding="utf-8") as file:
            already_marked = any(row.get("name") == name and row.get("date") == today
                                 for row in csv.DictReader(file))
    if already_marked:
        return False

    needs_header = not ATTENDANCE_FILE.exists() or ATTENDANCE_FILE.stat().st_size == 0
    with ATTENDANCE_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["name", "date", "time"])
        if needs_header:
            writer.writeheader()
        writer.writerow({"name": name, "date": today,
                         "time": datetime.now().astimezone().strftime("%H:%M:%S")})
    print(f"Attendance marked: {name} ({today})")
    return True


def run_attendance(camera_index: int) -> None:
    images, labels, names = load_training_data()
    if not images:
        raise RuntimeError("No enrolled faces found. Enroll someone first with the enroll command.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.asarray(labels, dtype=np.int32))
    detector = face_detector()
    camera = open_camera(camera_index)
    last_marked: dict[str, float] = {}
    print(f"Recognizing {len(names)} enrolled person(s). Press q to quit.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
            for (x, y, width, height) in faces:
                face = cv2.resize(gray[y:y + height, x:x + width], FACE_SIZE)
                label, confidence = recognizer.predict(face)
                if label in names and confidence <= CONFIDENCE_LIMIT:
                    name = names[label]
                    color = (0, 200, 0)
                    caption = f"{name} ({confidence:.0f})"
                    if time.monotonic() - last_marked.get(name, 0) >= 10:
                        record_attendance(name)
                        last_marked[name] = time.monotonic()
                else:
                    color, caption = (0, 0, 220), "Unknown"
                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                cv2.putText(frame, caption, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, color, 2)
            cv2.imshow("Face Attendance - q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Webcam face recognition attendance demo")
    subparsers = parser.add_subparsers(dest="command", required=True)
    enroll_parser = subparsers.add_parser("enroll", help="Capture face samples for a person")
    enroll_parser.add_argument("--name", required=True, help="Person's name")
    enroll_parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    run_parser = subparsers.add_parser("start", help="Recognize enrolled people and mark attendance")
    run_parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    args = parser.parse_args()

    try:
        if args.command == "enroll":
            enroll(args.name, args.camera)
        else:
            run_attendance(args.camera)
    except (RuntimeError, ValueError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

