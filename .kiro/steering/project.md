# Football Vision
Football video analytics: upload a ~2-minute tactical-camera clip, get tracking data and stats.
- macOS Apple Silicon: use device "mps", fall back to "cpu". Never assume CUDA.
- Python 3.11, venv at .venv. Run `pytest` after every change.
- Stack: Ultralytics YOLO (detection), ByteTrack via supervision (tracking), OpenCV, Streamlit (UI).
- Small, testable modules under src/. One feature per spec.
- Only report real measured numbers. Never invent metrics.
