"""Run the parking detector against the configured live camera."""

import os
from types import SimpleNamespace


# Prefer reliable RTSP/TCP transport. This must be set before importing cv2
# through main.py.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

from main import DEFAULT_CONFIDENCE, DEFAULT_IMAGE_SIZE, run  # noqa: E402


CAMERA_SOURCE_VALUE = os.getenv("PARKFINDER_CAMERA_SOURCE", "0").strip()
CAMERA_SOURCE = (
    int(CAMERA_SOURCE_VALUE)
    if CAMERA_SOURCE_VALUE.isdigit()
    else CAMERA_SOURCE_VALUE
)


if __name__ == "__main__":
    run(
        SimpleNamespace(
            source=CAMERA_SOURCE,
            model="yolov8s.pt",
            confidence=DEFAULT_CONFIDENCE,
            imgsz=DEFAULT_IMAGE_SIZE,
            headless=False,
            # Sync detected occupancy to Appwrite. Set this to True for
            # camera-only operation without database writes.
            offline=False,
            max_frames=0,
            output=None,
        )
    )
