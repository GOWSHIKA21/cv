"""Streamlit web dashboard for the Real-Time AI Object Detection System."""

from pathlib import Path
import tempfile
import time

import cv2
import streamlit as st

from detector import (
    DetectionResult,
    decode_image_bytes,
    detect_objects,
    encode_image_to_png_bytes,
    load_model,
)

SAMPLE_IMAGE_PATH = Path(__file__).parent / "sample_data" / "sample_scene.jpg"
SAMPLE_VIDEO_PATH = Path(__file__).parent / "sample_data" / "sample_video.mp4"


st.set_page_config(
    page_title="Real-Time AI Object Detection System",
    layout="wide",
)


@st.cache_resource
def get_cached_model():
    """Cache the YOLOv8n model across Streamlit reruns."""
    return load_model()


def _bgr_to_rgb(image_bgr):
    """Convert an OpenCV BGR image to RGB for Streamlit display."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _render_detection_summary(result: DetectionResult, key_prefix: str) -> None:
    """Render metrics, per-frame category counts, and detection details."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Detected Objects", result.total_objects)
    col2.metric("Inference Time", f"{result.inference_time_ms:.1f} ms")
    col3.metric("Estimated FPS", f"{result.fps:.1f}")

    if result.total_objects == 0:
        st.info("No objects detected above the current confidence threshold. Try lowering the slider.")
        return

    count_rows = [
        {"Category": name, "Count (Current Frame/Image)": count}
        for name, count in result.counts.items()
    ]
    st.subheader("Object-wise Count")
    st.dataframe(count_rows, width="stretch", hide_index=True)

    detail_rows = [
        {
            "Object": item["class_name"],
            "Confidence": f"{item['confidence']:.2f}",
            "Bounding Box [x1, y1, x2, y2]": str(item["bbox"]),
        }
        for item in result.detections
    ]
    st.subheader("Detection Results")
    st.dataframe(detail_rows, width="stretch", hide_index=True)


def run_image_mode(model, conf_threshold: float) -> None:
    """Handle image upload, object detection, preview, and download."""
    st.subheader("Image Object Detection")
    uploaded_file = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG, BMP)",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    image_bytes = None
    filename_stem = "processed_image"

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        filename_stem = Path(uploaded_file.name).stem
    elif SAMPLE_IMAGE_PATH.exists():
        if st.checkbox("Use built-in sample image", value=False):
            image_bytes = SAMPLE_IMAGE_PATH.read_bytes()
            filename_stem = SAMPLE_IMAGE_PATH.stem

    if image_bytes is None:
        st.info("Upload an image above to detect objects.")
        return

    try:
        image_bgr = decode_image_bytes(image_bytes)
        result = detect_objects(image_bgr, model, conf_threshold=conf_threshold)
    except ValueError as exc:
        st.error(f"Invalid image: {exc}")
        return
    except Exception as exc:
        st.error(f"Detection failed: {exc}")
        return

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**Original Image**")
        st.image(_bgr_to_rgb(image_bgr), width="stretch")

    with right_col:
        st.markdown("**Processed Image**")
        st.image(_bgr_to_rgb(result.annotated_frame), width="stretch")

    _render_detection_summary(result, key_prefix="image")

    png_bytes = encode_image_to_png_bytes(result.annotated_frame)
    st.download_button(
        label="Download Processed Image (PNG)",
        data=png_bytes,
        file_name=f"{filename_stem}_detected.png",
        mime="image/png",
    )


def run_video_mode(model, conf_threshold: float) -> None:
    """Handle video upload and frame-by-frame object detection."""
    st.subheader("Video Object Detection")
    uploaded_video = st.file_uploader(
        "Upload a video (MP4, AVI, MOV, MKV)",
        type=["mp4", "avi", "mov", "mkv"],
    )

    video_bytes = None
    video_suffix = ".mp4"
    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        video_suffix = Path(uploaded_video.name).suffix or ".mp4"
    elif SAMPLE_VIDEO_PATH.exists():
        if st.checkbox("Use built-in sample video", value=False):
            video_bytes = SAMPLE_VIDEO_PATH.read_bytes()
            video_suffix = ".mp4"

    if video_bytes is None:
        st.info("Upload a video above to detect objects frame by frame.")
        return

    if "video_running" not in st.session_state:
        st.session_state["video_running"] = False

    col_start, col_stop = st.columns(2)
    if col_start.button("Start Video Detection", type="primary"):
        st.session_state["video_running"] = True
    if col_stop.button("Stop Video Detection"):
        st.session_state["video_running"] = False

    if not st.session_state["video_running"]:
        st.info("Click 'Start Video Detection' to process the video.")
        return

    temp_path = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=video_suffix) as tmp:
            tmp.write(video_bytes)
            temp_path = Path(tmp.name)

        cap = cv2.VideoCapture(str(temp_path))
        if not cap.isOpened():
            st.error("Could not open the uploaded video file. Please try another format (e.g. MP4).")
            st.session_state["video_running"] = False
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        progress_bar = st.progress(0.0)
        frame_placeholder = st.empty()
        metrics_placeholder = st.empty()
        counts_placeholder = st.empty()

        frame_idx = 0
        while st.session_state["video_running"]:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_idx += 1
            result = detect_objects(frame, model, conf_threshold=conf_threshold)

            frame_placeholder.image(
                _bgr_to_rgb(result.annotated_frame),
                caption=f"Processed Frame {frame_idx}",
                width="stretch",
            )

            with metrics_placeholder.container():
                m1, m2, m3 = st.columns(3)
                m1.metric("Current Frame Objects", result.total_objects)
                m2.metric("Inference Time", f"{result.inference_time_ms:.1f} ms")
                m3.metric("Estimated FPS", f"{result.fps:.1f}")

            with counts_placeholder.container():
                if result.counts:
                    st.write("**Object-wise Count (Current Frame):**", result.counts)
                else:
                    st.write("No objects detected in the current frame.")

            if total_frames > 0:
                progress_bar.progress(min(frame_idx / total_frames, 1.0))

        st.session_state["video_running"] = False
        if frame_idx == 0:
            st.warning("No readable video frames were found in this file.")
        else:
            st.success(f"Finished processing {frame_idx} frame(s).")
    finally:
        if cap is not None:
            cap.release()
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def run_webcam_mode(model, conf_threshold: float) -> None:
    """Handle live webcam object detection with Start/Stop controls."""
    st.subheader("Webcam Object Detection")
    st.caption(
        "If webcam access through the browser/Streamlit is unavailable on your setup, "
        "run `python webcam.py` from your terminal for direct local OpenCV display."
    )

    camera_index = st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)

    if "webcam_running" not in st.session_state:
        st.session_state["webcam_running"] = False

    col_start, col_stop = st.columns(2)
    if col_start.button("Start Webcam", type="primary"):
        st.session_state["webcam_running"] = True
    if col_stop.button("Stop Webcam"):
        st.session_state["webcam_running"] = False

    if not st.session_state["webcam_running"]:
        st.info("Click 'Start Webcam' to begin live detection.")
        return

    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        cap.release()
        st.session_state["webcam_running"] = False
        st.error(
            f"Unable to open webcam (index {int(camera_index)}). "
            "Ensure a camera is connected and not in use, or run `python webcam.py` locally."
        )
        return

    frame_placeholder = st.empty()
    metrics_placeholder = st.empty()
    counts_placeholder = st.empty()
    prev_time = time.perf_counter()

    try:
        while st.session_state["webcam_running"]:
            ret, frame = cap.read()
            if not ret or frame is None:
                st.warning("Lost connection to the webcam.")
                st.session_state["webcam_running"] = False
                break

            result = detect_objects(frame, model, conf_threshold=conf_threshold)

            now = time.perf_counter()
            live_fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            frame_placeholder.image(_bgr_to_rgb(result.annotated_frame), width="stretch")

            with metrics_placeholder.container():
                m1, m2, m3 = st.columns(3)
                m1.metric("Current Frame Objects", result.total_objects)
                m2.metric("Inference Time", f"{result.inference_time_ms:.1f} ms")
                m3.metric("Live FPS", f"{live_fps:.1f}")

            with counts_placeholder.container():
                if result.counts:
                    st.write("**Object-wise Count (Current Frame):**", result.counts)
                else:
                    st.write("No objects detected in the current frame.")
    finally:
        cap.release()


def main() -> None:
    """Render the Streamlit dashboard layout and route to the selected mode."""
    st.title("Real-Time AI Object Detection System")
    st.write(
        "Detect everyday objects in images, videos, and live webcam feeds using "
        "a pretrained **YOLOv8n** model on CPU."
    )

    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Detection Mode", ["Image", "Video", "Webcam"])
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.25,
            step=0.05,
        )
        st.caption(
            "Note: Object counts show the number of objects detected in the current "
            "image or video frame, not cumulative unique tracking across frames."
        )

    try:
        with st.spinner("Loading YOLOv8n model (CPU)..."):
            model = get_cached_model()
    except Exception as exc:
        st.error(f"Model failed to load: {exc}")
        st.stop()

    if mode == "Image":
        run_image_mode(model, conf_threshold)
    elif mode == "Video":
        run_video_mode(model, conf_threshold)
    else:
        run_webcam_mode(model, conf_threshold)


if __name__ == "__main__":
    main()
