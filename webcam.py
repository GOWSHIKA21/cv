"""Standalone local OpenCV webcam object detection script."""

import argparse
import sys
import time

import cv2

from detector import detect_objects, load_model


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments for camera index and confidence threshold."""
    parser = argparse.ArgumentParser(description="Real-Time AI Object Detection via Local Webcam")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold between 0.0 and 1.0 (default: 0.25)",
    )
    return parser.parse_args()


def run_webcam_detection(camera_index: int = 0, conf_threshold: float = 0.25) -> int:
    """Open local webcam, run YOLOv8n detection per frame, and display results."""
    if not 0.0 <= conf_threshold <= 1.0:
        print("Error: Confidence threshold must be between 0.0 and 1.0.")
        return 1

    try:
        print("Loading YOLOv8n model (CPU)...")
        model = load_model()
    except RuntimeError as exc:
        print(f"Model Error: {exc}")
        return 1

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(
            f"Error: Unable to access webcam at index {camera_index}. "
            "Check that a camera is connected and not used by another app."
        )
        cap.release()
        return 1

    window_name = "Real-Time AI Object Detection (Press 'q' or 'ESC' to quit)"
    print(f"Webcam started on camera {camera_index}. Press 'q' or 'ESC' to stop.")
    prev_loop_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: Failed to read a frame from the webcam. Stopping.")
                break

            result = detect_objects(frame, model, conf_threshold=conf_threshold)
            display_frame = result.annotated_frame

            now = time.perf_counter()
            loop_fps = 1.0 / max(now - prev_loop_time, 1e-6)
            prev_loop_time = now

            summary_text = (
                f"FPS: {loop_fps:.1f} | Inference: {result.inference_time_ms:.1f} ms | "
                f"Objects: {result.total_objects}"
            )
            cv2.rectangle(display_frame, (10, 10), (min(display_frame.shape[1] - 10, 640), 46), (20, 20, 20), -1)
            cv2.putText(
                display_frame,
                summary_text,
                (18, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 180),
                2,
                cv2.LINE_AA,
            )

            if result.counts:
                counts_line = ", ".join(f"{k}: {v}" for k, v in result.counts.items())
                cv2.putText(
                    display_frame,
                    f"Frame counts: {counts_line}",
                    (18, 72),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                break

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released cleanly.")

    return 0


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_webcam_detection(camera_index=args.camera, conf_threshold=args.conf))
