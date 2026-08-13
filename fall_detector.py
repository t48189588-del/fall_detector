import cv2
import numpy as np
import time
import json
import math
import yaml
from dataclasses import dataclass, field
from collections import deque


# ============================================================
# Configuration
# ============================================================

with open("config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)


# ============================================================
# Track
# ============================================================

@dataclass
class Track:
    track_id: int

    points: deque = field(
        default_factory=lambda: deque(maxlen=20)
    )

    last_seen: float = 0.0

    bbox: tuple = (0, 0, 0, 0)

    velocity_x: float = 0.0
    velocity_y: float = 0.0

    acceleration_x: float = 0.0
    acceleration_y: float = 0.0

    falling: bool = False

    confidence: float = 0.0


# ============================================================
# Camera
# ============================================================

def open_camera():

    camera_config = CONFIG["camera"]

    device = camera_config["device"]

    width = camera_config["width"]
    height = camera_config["height"]
    fps = camera_config["fps"]

    camera_format = camera_config.get(
        "format",
        "MJPG"
    )

    print()
    print("Opening camera")
    print("--------------")
    print(f"Device : {device}")
    print(f"Format : {camera_format}")
    print(
        f"Requested: "
        f"{width}x{height} @ {fps} FPS"
    )

    cap = cv2.VideoCapture(
        device,
        cv2.CAP_V4L2
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open camera: {device}"
        )

    # --------------------------------------------------------
    # Pixel format
    # --------------------------------------------------------

    if camera_format.upper() == "MJPG":

        cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

    elif camera_format.upper() == "YUYV":

        cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"YUYV")
        )

    # --------------------------------------------------------
    # Resolution / FPS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Latency
    # --------------------------------------------------------

    cap.set(
        cv2.CAP_PROP_BUFFERSIZE,
        camera_config.get(
            "buffer_size",
            1
        )
    )

    # --------------------------------------------------------
    # Read actual negotiated configuration
    # --------------------------------------------------------

    actual_width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    actual_height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    actual_fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    print(
        f"Actual: "
        f"{actual_width}x"
        f"{actual_height} @ "
        f"{actual_fps:.2f} FPS"
    )

    if (
        actual_width != width
        or actual_height != height
    ):

        print(
            "WARNING: Camera did not "
            "accept requested resolution."
        )

    print()

    return (
        cap,
        actual_width,
        actual_height,
        actual_fps,
    )


# ============================================================
# Background model
# ============================================================

class BackgroundModel:

    def __init__(self):

        self.model = None

        self.learning_rate = CONFIG["background"]["learning_rate"]

        self.threshold = CONFIG["motion"]["threshold"]

        kernel_size = CONFIG["motion"]["morphology_kernel"]

        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size)
        )

    def initialize(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        self.model = gray.astype(np.float32)

    def process(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # Difference from current background
        background = cv2.convertScaleAbs(
            self.model
        )

        diff = cv2.absdiff(
            gray,
            background
        )

        _, mask = cv2.threshold(
            diff,
            self.threshold,
            255,
            cv2.THRESH_BINARY
        )

        # Clean noise
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel
        )

        # Dilate slightly to connect moving pixels
        mask = cv2.dilate(
            mask,
            self.kernel,
            iterations=1
        )

        # Update background slowly
        cv2.accumulateWeighted(
            gray,
            self.model,
            self.learning_rate
        )

        return mask


# ============================================================
# Motion candidates
# ============================================================

def detect_candidates(mask):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = CONFIG["motion"]["min_area_px"]
    max_area = CONFIG["motion"]["max_area_px"]

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        if area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cx = x + w / 2.0
        cy = y + h / 2.0

        candidates.append(
            {
                "bbox": (x, y, w, h),
                "center": (cx, cy),
                "area": area,
            }
        )

    return candidates


# ============================================================
# Tracking
# ============================================================

class Tracker:

    def __init__(self):

        self.tracks = {}

        self.next_id = 1

        self.max_distance = 150.0

        self.max_gap = CONFIG["fall"]["max_track_gap_seconds"]

    def create_track(self, candidate, timestamp):

        track = Track(
            track_id=self.next_id,
            last_seen=timestamp,
            bbox=candidate["bbox"],
        )

        track.points.append(
            (timestamp, *candidate["center"])
        )

        self.tracks[self.next_id] = track

        self.next_id += 1

    def update(self, candidates, timestamp):

        unmatched = list(range(len(candidates)))

        # ----------------------------------------------------
        # Match candidates against existing tracks
        # ----------------------------------------------------

        for track_id, track in list(self.tracks.items()):

            if not track.points:
                continue

            _, previous_x, previous_y = track.points[-1]

            best_index = None
            best_distance = float("inf")

            for i in unmatched:

                cx, cy = candidates[i]["center"]

                distance = math.hypot(
                    cx - previous_x,
                    cy - previous_y
                )

                if distance < best_distance:
                    best_distance = distance
                    best_index = i

            if (
                best_index is not None
                and best_distance <= self.max_distance
            ):

                candidate = candidates[best_index]

                track.points.append(
                    (
                        timestamp,
                        *candidate["center"]
                    )
                )

                track.last_seen = timestamp
                track.bbox = candidate["bbox"]

                unmatched.remove(best_index)

                self.calculate_motion(track)

        # ----------------------------------------------------
        # Create new tracks
        # ----------------------------------------------------

        for i in unmatched:

            self.create_track(
                candidates[i],
                timestamp
            )

        # ----------------------------------------------------
        # Remove expired tracks
        # ----------------------------------------------------

        expired = []

        for track_id, track in self.tracks.items():

            if timestamp - track.last_seen > self.max_gap:

                expired.append(track_id)

        for track_id in expired:

            del self.tracks[track_id]

    def calculate_motion(self, track):

        if len(track.points) < 2:
            return

        # Use the most recent observations.
        p1 = track.points[-2]
        p2 = track.points[-1]

        t1, x1, y1 = p1
        t2, x2, y2 = p2

        dt = t2 - t1

        if dt <= 0:
            return

        vx = (x2 - x1) / dt
        vy = (y2 - y1) / dt

        previous_vx = track.velocity_x
        previous_vy = track.velocity_y

        track.velocity_x = vx
        track.velocity_y = vy

        track.acceleration_x = 0.0
        track.acceleration_y = 0.0

        if len(track.points) >= 3:

            previous = track.points[-3]

            t0, x0, y0 = previous

            dt_previous = t1 - t0

            if dt_previous > 0:

                old_vx = (x1 - x0) / dt_previous
                old_vy = (y1 - y0) / dt_previous

                track.acceleration_x = (
                    vx - old_vx
                ) / dt

                track.acceleration_y = (
                    vy - old_vy
                ) / dt

        self.classify_fall(track)

    def classify_fall(self, track):

        if len(track.points) < CONFIG["fall"]["min_track_points"]:
            return

        vx = track.velocity_x
        vy = track.velocity_y

        speed = math.hypot(vx, vy)

        if speed <= 0:
            return

        vertical_ratio = abs(vy) / speed

        downward = vy > 0

        minimum_velocity = CONFIG["fall"]["min_vertical_velocity"]

        minimum_ratio = CONFIG["fall"]["min_vertical_ratio"]

        track.falling = (
            downward
            and vy >= minimum_velocity
            and vertical_ratio >= minimum_ratio
        )

        if track.falling:

            # Simple confidence estimate.
            velocity_score = min(
                vy / (minimum_velocity * 3.0),
                1.0
            )

            direction_score = min(
                vertical_ratio,
                1.0
            )

            track.confidence = (
                0.5 * velocity_score
                + 0.5 * direction_score
            )


# ============================================================
# Event generation
# ============================================================

def track_event(track, width, height):

    if not track.falling:
        return None

    if not track.points:
        return None

    timestamp, x, y = track.points[-1]

    event = {

        "event": "falling_object",

        "timestamp": timestamp,

        "track_id": track.track_id,

        "camera": {
            "width": width,
            "height": height,
        },

        # Pixel coordinates
        "position_px": {
            "x": round(x, 2),
            "y": round(y, 2),
        },

        # Normalized image coordinates
        "position_normalized": {
            "x": round(x / width, 6),
            "y": round(y / height, 6),
        },

        "velocity_px_s": {
            "x": round(track.velocity_x, 2),
            "y": round(track.velocity_y, 2),
        },

        "acceleration_px_s2": {
            "x": round(track.acceleration_x, 2),
            "y": round(track.acceleration_y, 2),
        },

        "bbox": {
            "x": track.bbox[0],
            "y": track.bbox[1],
            "width": track.bbox[2],
            "height": track.bbox[3],
        },

        "confidence": round(
            track.confidence,
            3
        ),
    }

    return event

def get_fourcc(cap):

    value = int(
        cap.get(
            cv2.CAP_PROP_FOURCC
        )
    )

    return "".join(
        [
            chr(value & 0xFF),
            chr((value >> 8) & 0xFF),
            chr((value >> 16) & 0xFF),
            chr((value >> 24) & 0xFF),
        ]
    )



# ============================================================
# Main
# ============================================================

def main():

    cap, width, height, camera_fps = open_camera()

    background = BackgroundModel()

    tracker = Tracker()

    print("Initializing background...")
    print(
        f"Warmup: "
        f"{CONFIG['background']['warmup_seconds']:.1f} seconds"
    )

    start = time.perf_counter()

    initialized = False

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame acquisition failed.")
            break

        now = time.time()

        if not initialized:

            background.initialize(frame)

            initialized = True

            warmup_start = time.perf_counter()

        elapsed = time.perf_counter() - warmup_start

        if elapsed < CONFIG["background"]["warmup_seconds"]:

            remaining = (
                CONFIG["background"]["warmup_seconds"]
                - elapsed
            )

            cv2.putText(
                frame,
                f"BACKGROUND ACQUISITION "
                f"{remaining:.1f}s",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2,
            )

            # Continue updating the background.
            background.process(frame)

            if CONFIG["display"]["enabled"]:

                cv2.imshow(
                    "Fall Detector",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            continue

        # ----------------------------------------------------
        # Detect motion
        # ----------------------------------------------------

        mask = background.process(frame)

        candidates = detect_candidates(mask)

        # ----------------------------------------------------
        # Update tracks
        # ----------------------------------------------------

        tracker.update(
            candidates,
            now
        )

        # ----------------------------------------------------
        # Draw detections
        # ----------------------------------------------------

        for track in tracker.tracks.values():

            x, y, w, h = track.bbox

            color = (
                (0, 0, 255)
                if track.falling
                else (0, 255, 0)
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2,
            )

            label = (
                f"FALL #{track.track_id}"
                if track.falling
                else f"#{track.track_id}"
            )

            cv2.putText(
                frame,
                label,
                (x, max(y - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

            if track.falling:

                cv2.putText(
                    frame,
                    f"VY {track.velocity_y:.0f}px/s",
                    (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )

                event = track_event(
                    track,
                    width,
                    height
                )

                if event:

                    print(
                        json.dumps(
                            event,
                            separators=(",", ":")
                        )
                    )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        if CONFIG["display"]["enabled"]:

            cv2.imshow(
                "Fall Detector",
                frame
            )

            cv2.imshow(
                "Motion Mask",
                mask
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

