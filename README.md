# Gesture Controlled Contactless Switch

Turn a virtual (or physical) switch ON with a closed palm and OFF with an open palm using your webcam.

## Features
- Real-time hand gesture detection (open vs closed palm) via MediaPipe Hands + OpenCV.
- Simple rule-based classifier (count extended fingers).
- Debounced switch state to avoid flicker.
- On-screen only display of the switch state (no Arduino required).
- Overlay window showing current state, FPS, and gesture classification.

## Installation (Windows PowerShell)
```powershell
# (Optional) create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Run
```powershell
python app.py --camera 0 --stable-frames 5
```

Serial output has been removed for simplicity as requested.

## Usage
Show a clearly OPEN palm (all fingers extended) to turn switch OFF.
Show a CLOSED palm (fingers folded; fist) to turn switch ON.
State changes only occur after the gesture is stable for the configured number of frames.

## Troubleshooting
- If MediaPipe fails to load, ensure you have a supported Python (>=3.9). Run `python --version`.
- Low FPS? Reduce resolution by editing `--width` and `--height` arguments.
- Gesture misclassification: Improve lighting; keep hand centered; avoid partial occlusion.

## Future Improvements
- Add model-based gesture classifier for robustness.
- Support multi-hand and differentiate left/right.
- Add GUI toggle and logging.

## License
MIT
