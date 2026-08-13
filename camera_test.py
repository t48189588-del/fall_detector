import cv2
import sys
import time


# ============================================================
# Configuration
# ============================================================

DEFAULT_DEVICE = "/dev/video4"
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30


# ============================================================
# Helpers
# ============================================================

def fourcc_to_string(value: int) -> str:
    return "".join(
        [
            chr(value & 0xFF),
            chr((value >> 8) & 0xFF),
            chr((value >> 16) & 0xFF),
            chr((value >> 24) & 0xFF),
        ]
    )


# ============================================================
# Camera
# ============================================================

def open_camera(
    device: str,
    width: int,
    height: int,
    fps: int,
):

    print(f"Opening: {device}")

    cap = cv2.VideoCapture(
        device,
        cv2.CAP_V4L2
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera: {device}"
        )

    # --------------------------------------------------------
    # IMPORTANT:
    # Request MJPEG before resolution.
    # --------------------------------------------------------

    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        width
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        height
    )

    cap.set(
        cv2.CAP_PROP_FPS,
        fps
    )

    # Minimum buffering = lower latency.
    cap.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )

    actual_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    actual_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    actual_fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    actual_fourcc = fourcc_to_string(
        int(cap.get(cv2.CAP_PROP_FOURCC))
    )

    print()
    print("Camera configuration")
    print("--------------------")
    print(f"Device     : {device}")
    print(
        f"Resolution : "
        f"{actual_width} x {actual_height}"
    )
    print(
        f"FPS        : "
        f"{actual_fps:.2f}"
    )
    print(
        f"Format     : "
        f"{actual_fourcc}"
    )
    print()

    return cap


# ============================================================
# Main
# ============================================================

def main():

    device = (
        sys.argv[1]
        if len(sys.argv) > 1
        else DEFAULT_DEVICE
    )

    cap = open_camera(
        device,
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        DEFAULT_FPS,
    )

    frame_count = 0

    start = time.perf_counter()

    while True:

        ret, frame = cap.read()

        if not ret:
            print(
                "ERROR: "
                "cap.read() failed"
            )
            break

        frame_count += 1

        # ----------------------------------------------------
        # Pixel diagnostics
        # ----------------------------------------------------

        minimum = int(frame.min())
        maximum = int(frame.max())
        mean = float(frame.mean())

        # ----------------------------------------------------
        # Display diagnostics
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"Device: {device}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            (
                f"min={minimum} "
                f"max={maximum} "
                f"mean={mean:.1f}"
            ),
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.imshow(
            "C920 Camera Test",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    elapsed = (
        time.perf_counter() - start
    )

    print()
    print("Test results")
    print("------------")
    print(f"Frames: {frame_count}")

    if elapsed > 0:
        print(
            f"Measured FPS: "
            f"{frame_count / elapsed:.2f}"
        )

    cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
