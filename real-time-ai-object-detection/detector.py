"""Core object detection module using Ultralytics YOLOv8n and OpenCV."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import cv2
import numpy as np


def _ensure_ultralytics_config_dir() -> None:
    """Fall back to a temp config dir if the default user config dir is not accessible."""
    if os.getenv("YOLO_CONFIG_DIR"):
        return
    default_dir = Path.home() / "AppData" / "Roaming" / "Ultralytics"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        probe_file = default_dir / ".write_test"
        probe_file.touch(exist_ok=True)
        probe_file.unlink(missing_ok=True)
    except OSError:
        os.environ["YOLO_CONFIG_DIR"] = tempfile.gettempdir()


_ensure_ultralytics_config_dir()
from ultralytics import YOLO  # noqa: E402

DEFAULT_MODEL_PATH = "yolov8n.pt"


@dataclass
class DetectionResult:
    """Stores detection outputs for a single image or video frame."""

    annotated_frame: np.ndarray
    detections: list[dict[str, Any]]
    counts: dict[str, int]
    total_objects: int
    inference_time_ms: float
    fps: float


@lru_cache(maxsize=2)
def load_model(model_path: str = DEFAULT_MODEL_PATH) -> YOLO:
    """Load and cache the pretrained YOLOv8 model (downloads automatically if missing)."""
    try:
        model = YOLO(model_path)
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load YOLO model '{model_path}'. "
            "Check your internet connection for first-time download or verify the model path."
        ) from exc


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR image array."""
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")

    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Could not decode image. Please upload a valid JPG, JPEG, PNG, or BMP file.")

    return image_bgr


def encode_image_to_png_bytes(image_bgr: np.ndarray) -> bytes:
    """Encode an OpenCV BGR image into PNG bytes for downloading."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot encode an empty image.")

    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        raise RuntimeError("Failed to encode the processed image as PNG.")

    return encoded.tobytes()


def _get_class_color(class_id: int) -> tuple[int, int, int]:
    """Generate a consistent, high-contrast BGR color for a class ID."""
    return (
        int((class_id * 67 + 80) % 200 + 55),
        int((class_id * 131 + 120) % 200 + 55),
        int((class_id * 199 + 60) % 200 + 55),
    )


def _draw_bounding_boxes(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Draw bounding boxes, class names, and confidence scores onto a copy of the frame."""
    annotated = frame_bgr.copy()

    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        label = f"{item['class_name']} {item['confidence']:.2f}"
        color = _get_class_color(item["class_id"])

        # Draw object bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Measure label size so we can draw a readable filled background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        label_top = max(y1 - text_h - baseline - 6, 0)
        label_bottom = label_top + text_h + baseline + 6
        label_right = min(x1 + text_w + 8, annotated.shape[1])

        cv2.rectangle(annotated, (x1, label_top), (label_right, label_bottom), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_bottom - baseline - 3),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    return annotated


def detect_objects(
    frame_bgr: np.ndarray,
    model: YOLO,
    conf_threshold: float = 0.25,
) -> DetectionResult:
    """
    Run YOLOv8 CPU object detection on a single BGR image/frame.

    Returns bounding boxes, per-category counts for the current frame,
    inference time in milliseconds, and estimated FPS.
    """
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        raise ValueError("Input frame must be a non-empty 3-channel BGR image array.")

    if not 0.0 <= conf_threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0.0 and 1.0.")

    start_time = time.perf_counter()
    results = model.predict(
        source=frame_bgr,
        conf=conf_threshold,
        device="cpu",
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0

    detections: list[dict[str, Any]] = []
    category_counts: Counter[str] = Counter()

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        class_names = results[0].names

        for box in boxes:
            coords = box.xyxy[0].tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in coords]
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            class_name = str(class_names.get(class_id, f"class_{class_id}"))

            detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": [x1, y1, x2, y2],
                }
            )
            category_counts[class_name] += 1

    annotated_frame = _draw_bounding_boxes(frame_bgr, detections)
    sorted_counts = dict(sorted(category_counts.items()))

    return DetectionResult(
        annotated_frame=annotated_frame,
        detections=detections,
        counts=sorted_counts,
        total_objects=len(detections),
        inference_time_ms=round(elapsed_ms, 2),
        fps=round(fps, 2),
    )
