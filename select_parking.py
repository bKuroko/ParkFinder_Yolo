import cv2
import json
import os
import time


# =========================================
# SETTINGS
# =========================================

CAMERA_SOURCE_VALUE = os.getenv(
    "PARKFINDER_CAMERA_SOURCE",
    os.getenv("PARKFINDER_CAMERA_URL", "0"),
).strip()

# OpenCV expects a numeric device index for a USB/webcam, not the string "0".
CAMERA_SOURCE = (
    int(CAMERA_SOURCE_VALUE)
    if CAMERA_SOURCE_VALUE.isdigit()
    else CAMERA_SOURCE_VALUE
)

FRAME_TIME_MS = 0
# 0 = first frame
# 5000 = 5 seconds
# 10000 = 10 seconds

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

CAMERA_WIDTH = int(os.getenv("PARKFINDER_CAMERA_WIDTH", "2560"))
CAMERA_HEIGHT = int(os.getenv("PARKFINDER_CAMERA_HEIGHT", "1440"))
CAMERA_FPS = int(os.getenv("PARKFINDER_CAMERA_FPS", "30"))


# =========================================
# STORAGE
# =========================================

points = []
parking_spaces = []


# =========================================
# MOUSE CALLBACK
# =========================================

def mouse_callback(event, x, y, flags, param):

    global points
    global parking_spaces

    if event == cv2.EVENT_LBUTTONDOWN:

        points.append((x, y))

        print(f"Point selected: ({x}, {y})")

        # Every 4 clicks = one parking space
        if len(points) == 4:

            parking_spaces.append(
                points.copy()
            )

            print(
                f"Parking space A{len(parking_spaces)} created."
            )

            points = []


# =========================================
# OPEN VIDEO
# =========================================

if isinstance(CAMERA_SOURCE, int) and os.name == "nt":
    cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAMERA_SOURCE)

if isinstance(CAMERA_SOURCE, int):
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

if not cap.isOpened():

    print(
        f"ERROR: Could not open camera source {CAMERA_SOURCE_VALUE}"
    )

    exit()


# =========================================
# SELECT FRAME FROM VIDEO OR CAMERA
# =========================================

if isinstance(CAMERA_SOURCE, int):
    # USB cameras often return a black first frame while auto-exposure starts.
    # Warm up the camera and retain the brightest valid frame seen.
    print("Warming up the 2k camera for 3 seconds...")
    deadline = time.monotonic() + 3.0
    attempts = 0
    successful_frames = 0
    best_brightness = -1.0
    frame = None

    while (
        attempts < 90
        and (
            time.monotonic() < deadline
            or successful_frames < 10
        )
    ):
        attempts += 1
        current_success, current_frame = cap.read()

        if not current_success or current_frame is None:
            continue

        successful_frames += 1
        brightness = sum(cv2.mean(current_frame)[:3]) / 3.0

        if brightness > best_brightness:
            best_brightness = brightness
            frame = current_frame.copy()

    success = frame is not None

    if success:
        print(
            f"Camera ready: captured {successful_frames} warm-up frames "
            f"(brightness {best_brightness:.1f})."
        )
else:
    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        FRAME_TIME_MS
    )
    success, frame = cap.read()

cap.release()


if not success or frame is None:

    print(
        "ERROR: Could not read frame from parking video."
    )

    exit()


# =========================================
# RESIZE FRAME
# =========================================

frame = cv2.resize(
    frame,
    (
        DISPLAY_WIDTH,
        DISPLAY_HEIGHT
    )
)


print(
    f"Reference frame size: "
    f"{DISPLAY_WIDTH}x{DISPLAY_HEIGHT}"
)


# =========================================
# CREATE WINDOW
# =========================================

window_name = "Parking Space Selector"

cv2.namedWindow(
    window_name,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    window_name,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT
)

cv2.setMouseCallback(
    window_name,
    mouse_callback
)


# =========================================
# MAIN LOOP
# =========================================

while True:

    display = frame.copy()


    # =====================================
    # DRAW SAVED PARKING SPACES
    # =====================================

    for index, space in enumerate(
        parking_spaces
    ):

        # Draw polygon lines
        for i in range(4):

            start = space[i]

            end = space[
                (i + 1) % 4
            ]

            cv2.line(
                display,
                start,
                end,
                (0, 255, 0),
                2
            )


        # =================================
        # PARKING SPACE LABEL
        # =================================

        x, y = space[0]

        cv2.putText(
            display,
            f"A{index + 1}",
            (
                x,
                max(25, y - 8)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


    # =====================================
    # DRAW CURRENT UNSAVED POINTS
    # =====================================

    for point in points:

        cv2.circle(
            display,
            point,
            6,
            (0, 0, 255),
            -1
        )


    # =====================================
    # INSTRUCTIONS
    # =====================================

    cv2.rectangle(
        display,
        (10, 10),
        (650, 55),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        display,
        "Click 4 corners | S=Save | R=Reset | Q=Quit",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # =====================================
    # SHOW WINDOW
    # =====================================

    cv2.imshow(
        window_name,
        display
    )


    key = cv2.waitKey(1) & 0xFF


    # =====================================
    # SAVE
    # =====================================

    if key == ord("s"):

        if len(parking_spaces) == 0:

            print(
                "WARNING: No parking spaces selected."
            )

            continue


        data = {}

        for index, space in enumerate(
            parking_spaces
        ):

            data[
                f"A{index + 1}"
            ] = space


        with open(
            "data/parking_spaces.json",
            "w"
        ) as file:

            json.dump(
                data,
                file,
                indent=4
            )


        print(
            "Saved to data/parking_spaces.json"
        )

        print(
            f"Total parking spaces: "
            f"{len(parking_spaces)}"
        )


    # =====================================
    # RESET
    # =====================================

    elif key == ord("r"):

        points = []
        parking_spaces = []

        print(
            "All parking spaces cleared."
        )


    # =====================================
    # QUIT
    # =====================================

    elif key == ord("q"):

        print(
            "Closing parking selector."
        )

        break


# =========================================
# CLEANUP
# =========================================

cv2.destroyAllWindows()
