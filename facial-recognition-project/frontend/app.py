import os
import tempfile
import time

import av
import cv2
import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageOps
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

API_URL = "http://127.0.0.1:8000"


class WebcamProcessor(VideoProcessorBase):
    def __init__(self, frame_skip=3):
        self.frame_count = 0
        self.frame_skip = int(frame_skip)
        self.last_results = []
        self.last_latency = 0.0
        self.last_detection_time = time.time()
        self.fps_started = time.time()
        self.fps_frames = 0
        self.display_fps = 0.0

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        self.frame_count += 1
        self.fps_frames += 1
        elapsed_fps = time.time() - self.fps_started
        if elapsed_fps >= 1.0:
            self.display_fps = self.fps_frames / elapsed_fps
            self.fps_frames = 0
            self.fps_started = time.time()

        if self.frame_count % self.frame_skip == 0:
            ok, encoded = cv2.imencode(".jpg", image)
            if ok:
                try:
                    response = requests.post(
                        f"{API_URL}/recognize",
                        files={"file": ("webcam.jpg", encoded.tobytes(), "image/jpeg")},
                        timeout=5,
                    )
                    response.raise_for_status()
                    data = response.json()
                    self.last_results = data.get("results", [])
                    self.last_latency = data.get("processing_time_ms", 0.0)
                    self.last_detection_time = time.time()
                except requests.RequestException:
                    self.last_results = []

        # Keep the most recent detections visible between inference frames.
        for face in self.last_results:
            box = face["box"]
            x, y, w, h = box["x"], box["y"], box["width"], box["height"]
            label = f"{face['name']} ({face['distance']:.2f})"
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(image, f"API latency: {self.last_latency:.1f} ms | FPS: {self.display_fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return av.VideoFrame.from_ndarray(image, format="bgr24")



st.set_page_config(
    page_title="PEEKA",
    page_icon="👤",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800&display=swap');

.stApp {
    background-color: #050505;
    color: #FF4FA3;
}

html, body, [class*="css"] {
    font-family: 'Orbitron', sans-serif !important;
    color: #FF4FA3 !important;
}

[data-testid="stSidebar"] {
    background-color: #0A0A0A;
    border-right: 1px solid #FF4FA3;
}

h1, h2, h3, p, label {
    font-family: 'Orbitron', sans-serif !important;
    color: #FF4FA3 !important;
}

.stButton > button {
    background-color: #FF4FA3;
    color: #050505 !important;
    border: 1px solid #FF4FA3;
    border-radius: 8px;
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700;
}

.stButton > button:hover {
    background-color: #FF80BB;
    box-shadow: 0 0 18px #FF4FA3;
}

[data-testid="stMetric"] {
    background-color: #111111;
    border: 1px solid #8D2857;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #FF4FA3 !important;
}

input, textarea {
    background-color: #111111 !important;
    color: #FF4FA3 !important;
}

hr {
    border-color: #8D2857;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center; padding:25px 0 35px 0;">
    <h1 style="
        font-family:Orbitron,sans-serif;
        font-size:58px;
        font-weight:800;
        letter-spacing:9px;
        color:#FF4FA3;
        margin-bottom:8px;">
        PEEKA
    </h1>
    <p style="
        font-family:Orbitron,sans-serif;
        font-size:14px;
        letter-spacing:2px;
        color:#FF4FA3;">
        We know who's there.
    </p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Choose an option",
    ["Face Recognition", "Video Recognition", "Live Webcam", "Enroll Person", "Gallery", "About"],
)


def show_api_error(error):
    st.error(f"Could not connect to the FastAPI backend. Make sure it is running. Details: {error}")


def draw_results(image_rgb, results):
    output = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    for face in results:
        box = face["box"]
        x, y, w, h = box["x"], box["y"], box["width"], box["height"]
        label = face["name"]
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(output, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


if page == "Face Recognition":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image_rgb = np.array(ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB"))
        st.image(image_rgb, caption="Uploaded image", use_container_width=True)
        if st.button("Recognize Faces"):
            try:
                response = requests.post(
                    f"{API_URL}/recognize",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")},
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()
                results = data.get("results", [])
                if results:
                    st.image(draw_results(image_rgb, results), caption="Recognition result", use_container_width=True)
                    for i, face in enumerate(results, 1):
                        st.write(f"**Face {i}:** {face['name']} | Distance: {face['distance']}")
                else:
                    st.warning("No face was detected in this image.")
                st.metric("Processing latency", f"{data.get('processing_time_ms', 0):.2f} ms")
            except requests.RequestException as error:
                show_api_error(error)

elif page == "Video Recognition":
    st.header("Video Recognition")
    st.write("Choose how often the model checks a video frame. The latest result is kept on the frames between checks.")
    frame_skip = st.slider("Run recognition every Nth frame", min_value=2, max_value=4, value=3)
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded_video and st.button("Process Video"):
        input_path = output_path = None
        cap = None
        writer = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as source:
                source.write(uploaded_video.getvalue())
                input_path = source.name
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                st.error("Could not open this video. Try an MP4, AVI or MOV file.")
            else:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as target:
                    output_path = target.name
                writer = av.open(output_path, "w")
                stream = writer.add_stream("libx264", rate=round(source_fps))
                stream.width, stream.height = width - width % 2, height - height % 2
                stream.pix_fmt = "yuv420p"
                progress = st.progress(0)
                latest_results = []
                frame_no = 0
                inference_times = []
                started = time.time()
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame_no += 1
                    if frame_no % frame_skip == 0:
                        encoded_ok, encoded = cv2.imencode(".jpg", frame)
                        if encoded_ok:
                            call_start = time.time()
                            response = requests.post(
                                f"{API_URL}/recognize",
                                files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
                                timeout=60,
                            )
                            response.raise_for_status()
                            payload = response.json()
                            latest_results = payload.get("results", [])
                            inference_times.append(payload.get("processing_time_ms", (time.time() - call_start) * 1000))
                    for face in latest_results:
                        box = face["box"]
                        x, y, w, h = box["x"], box["y"], box["width"], box["height"]
                        label = face["name"]
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(frame, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    out = av.VideoFrame.from_ndarray(frame[:stream.height, :stream.width], format="bgr24")
                    writer.mux(stream.encode(out))
                    if total_frames:
                        progress.progress(min(frame_no / total_frames, 1.0))
                writer.mux(stream.encode())
                writer.close()
                writer = None
                elapsed = max(time.time() - started, 0.001)
                st.success("Video processing completed.")
                st.video(output_path)
                st.metric("Processing speed", f"{frame_no / elapsed:.2f} frames/sec")
                if inference_times:
                    st.metric("Average API latency", f"{np.mean(inference_times):.2f} ms")
        except requests.RequestException as error:
            show_api_error(error)
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.close()
            if input_path and os.path.exists(input_path):
                os.remove(input_path)
            # The output is retained for st.video display during this run.
            # Streamlit's temporary directory cleans it up after the session.

elif page == "Live Webcam":
    st.header("Live Webcam Recognition")
    frame_skip = st.slider("Run recognition every Nth frame", min_value=2, max_value=4, value=3, key="webcam_skip")
    st.info("Allow camera access when your browser asks. Keep the FastAPI backend running in another terminal. If no video appears, allow the camera in your browser site settings and close other apps using it.")
    try:
        requests.get(f"{API_URL}/health", timeout=3).raise_for_status()
    except requests.RequestException as error:
        show_api_error(error)
    webrtc_streamer(
        key="face-recognition-webcam",
        video_processor_factory=lambda: WebcamProcessor(frame_skip=frame_skip),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

elif page == "Enroll Person":
    st.header("Register a Person")
    st.write("Upload several clear photos of the same person. Use different angles and lighting where possible.")
    person_name = st.text_input("Person's name")
    person_images = st.file_uploader(
        "Upload face photos",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="enroll_images",
    )

    snapshot = st.camera_input("Or take a photo with your webcam")
    if snapshot:
        person_images = list(person_images or []) + [snapshot]

    if person_images:
        st.caption(f"{len(person_images)} photo(s) selected.")
        preview_cols = st.columns(min(len(person_images), 4))
        for index, uploaded_image in enumerate(person_images):
            with preview_cols[index % len(preview_cols)]:
                st.image(uploaded_image, caption=uploaded_image.name, use_container_width=True)

    if st.button("Register / Add Photos", type="primary"):
        if not person_name.strip():
            st.error("Please enter a name.")
        elif not person_images:
            st.error("Please upload at least one photo.")
        else:
            try:
                files = [
                    ("files", (image.name, image.getvalue(), image.type or "image/jpeg"))
                    for image in person_images
                ]
                response = requests.post(
                    f"{API_URL}/enroll",
                    data={"name": person_name.strip()},
                    files=files,
                    timeout=180,
                )
                if response.ok:
                    result = response.json()
                    st.success(result.get("message", "Photos saved successfully."))
                    st.write("Photos processed:", result.get("photos_processed", len(person_images)))
                    st.write("Registered people:", result.get("registered_people"))
                else:
                    try:
                        st.error(response.json().get("detail", "Could not register this person."))
                    except ValueError:
                        st.error("Could not register this person.")
            except requests.RequestException as error:
                show_api_error(error)

elif page == "Gallery":
    st.header("Registered People")
    try:
        response = requests.get(f"{API_URL}/gallery", timeout=10)
        response.raise_for_status()
        payload = response.json()
        people = payload.get("people", [])
        enrolled = payload.get("enrolled_people", [])
        st.write(f"Total registered people: **{len(people)}**")
        st.caption("LFW identities are generated automatically. Enrolled profiles are the people added through the enrolment form.")
        if people:
            st.subheader("All registered identities")
            st.write(" · ".join(people))
        else:
            st.info("The gallery is empty. Add someone using Enroll Person.")
        st.divider()
        st.subheader("Remove an enrolled profile")
        if enrolled:
            selected_person = st.selectbox("Choose an enrolled profile", enrolled)
            confirm_delete = st.checkbox("I understand this removes the selected saved profile.")
            if st.button("Delete selected profile", type="secondary", disabled=not confirm_delete):
                try:
                    delete_response = requests.delete(
                        f"{API_URL}/gallery/delete/{requests.utils.quote(selected_person, safe='')}",
                        timeout=20,
                    )
                    delete_response.raise_for_status()
                    st.success(delete_response.json().get("message", "Profile deleted."))
                    st.rerun()
                except requests.RequestException as error:
                    show_api_error(error)
        else:
            st.info("There are no manually enrolled profiles to delete.")
    except requests.RequestException as error:
        show_api_error(error)

else:
    st.subheader("About the Project")
    st.write("This project uses a custom CNN embedding network trained with Triplet Loss on the LFW dataset. FastAPI handles recognition and enrolment, while Streamlit provides the user interface.")
