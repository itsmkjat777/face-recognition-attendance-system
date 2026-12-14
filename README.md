# Face Recognition Attendance System

A small Python and OpenCV college project. It enrolls people from a webcam, recognizes enrolled faces, and writes one attendance row per person per day to `attendance.csv`.

## Requirements

- Python 3.10 or newer
- A working webcam
- Good, even lighting for enrollment and recognition

## Setup

Open this folder in VS Code, then use its integrated terminal:

```powershell
python -m venv .venv
..\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, use the interpreter directly: `.venv\Scripts\python.exe`.

## Enroll a person

```powershell
python attendance.py enroll --name "Asha Kumar"
```

Keep one face in view and move your head slightly while about 30 samples are captured. Press `q` to stop early. Samples are stored under `data/faces/`.

## Start attendance

```powershell
python attendance.py start
```

Press `q` in the camera window to quit. The CSV is saved beside the script with columns `name`, `date`, and `time`. If the default webcam does not open, try `--camera 1` on either command.

## Notes

- Install `opencv-contrib-python`, which includes OpenCV's `cv2.face` LBPH recognizer.
- The confidence cutoff is a simple demo setting; lighting, camera quality, and enrollment samples affect accuracy. Tune `CONFIDENCE_LIMIT` in `attendance.py` for your environment.
- This is a learning demo, not a secure identity or anti-spoofing system. Use it with participants' knowledge and consent, and protect or remove the stored face samples when no longer needed.

