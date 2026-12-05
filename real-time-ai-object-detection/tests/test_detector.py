"""Automated tests for the Real-Time AI Object Detection System."""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from detector import (  # noqa: E402
    DetectionResult,
    decode_image_bytes,
    detect_objects,
    encode_image_to_png_bytes,
    load_model,
)

SAMPLE_IMAGE = PROJECT_ROOT / "sample_data" / "sample_scene.jpg"


def test_load_model_is_cached():
    """Verify load_model returns the exact same cached YOLO instance."""
    model_first = load_model()
    model_second = load_model()
    assert model_first is model_second


def test_decode_invalid_image_bytes_raises():
    """Verify invalid or empty bytes raise a clear ValueError."""
    with pytest.raises(ValueError, match="empty"):
        decode_image_bytes(b"")

    with pytest.raises(ValueError, match="Could not decode"):
        decode_image_bytes(b"not-a-valid-image")


def test_detect_objects_invalid_inputs():
    """Verify invalid frames and out-of-range thresholds raise ValueError."""
    model = load_model()

    with pytest.raises(ValueError):
        detect_objects(np.array([]), model)

    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        detect_objects(blank, model, conf_threshold=1.5)


def test_detect_objects_empty_frame():
    """Verify a blank frame returns zero detections cleanly without crashing."""
    model = load_model()
    blank = np.zeros((320, 320, 3), dtype=np.uint8)

    result = detect_objects(blank, model, conf_threshold=0.5)
    assert isinstance(result, DetectionResult)
    assert result.total_objects == 0
    assert result.counts == {}
    assert result.detections == []
    assert result.annotated_frame.shape == blank.shape
    assert result.inference_time_ms > 0
    assert result.fps > 0


def test_detect_objects_sample_image():
    """Verify detection outputs, counts, bounding boxes, and PNG encoding on sample_scene.jpg."""
    assert SAMPLE_IMAGE.exists(), f"Missing sample image at {SAMPLE_IMAGE}"
    image_bgr = decode_image_bytes(SAMPLE_IMAGE.read_bytes())

    model = load_model()
    result = detect_objects(image_bgr, model, conf_threshold=0.25)

    assert result.total_objects >= 1
    assert sum(result.counts.values()) == result.total_objects

    for item in result.detections:
        assert "class_name" in item
        assert 0.25 <= item["confidence"] <= 1.0
        assert len(item["bbox"]) == 4

    png_bytes = encode_image_to_png_bytes(result.annotated_frame)
    assert png_bytes.startswith(b"\x89PNG")
