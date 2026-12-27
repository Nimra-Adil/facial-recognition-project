import os
import cv2
import torch
import numpy as np
import time
import json
import hashlib
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

from models.model import FaceEmbeddingNet
from models.preprocess import crop_face

app = FastAPI(title="Face Recognition API")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = os.getenv("FACE_MODEL_PATH", "saved_model/face_model_semi-hard.pth")
CONFIG_PATH = os.getenv("FACE_CONFIG_PATH", "saved_model/config.json")
DEFAULT_THRESHOLD = 1.0190

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
        CONFIG = json.load(config_file)
else:
    CONFIG = {}

THRESHOLD = float(os.getenv("FACE_THRESHOLD", CONFIG.get("threshold", DEFAULT_THRESHOLD)))
# "Unknown" needs its own open-set threshold (testing/evaluate_identification.py).
if "FACE_THRESHOLD" not in os.environ and CONFIG.get("identification_checkpoint") == MODEL_PATH:
    THRESHOLD = float(CONFIG["identification_threshold"])
print("LOADED THRESHOLD:", THRESHOLD, flush=True)
print("LOADED MODEL:", MODEL_PATH, flush=True)

# Load the trained model once when the backend starts.
model = FaceEmbeddingNet().to(device)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Rebuild the same LFW identity split used by the project.
lfw = fetch_lfw_people(min_faces_per_person=20, resize=0.5, color=True)
X, y, names = lfw.images, lfw.target, lfw.target_names
unique_ids = np.unique(y)

train_ids, test_ids = train_test_split(
    unique_ids, test_size=0.2, random_state=42
)
train_mask = np.isin(y, train_ids)
X_train, y_train = X[train_mask], y[train_mask]

gallery = {}

def normalize_embedding(embedding):
    embedding = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding

with torch.no_grad():
    for label in np.unique(y_train):
        person_images = X_train[y_train == label]
        embeddings = []

        for image in person_images:
            tensor = torch.as_tensor(
                image, dtype=torch.float32
            ).permute(2, 0, 1).unsqueeze(0).to(device)
            embeddings.append(model(tensor).cpu().numpy()[0])

        centroid = normalize_embedding(np.mean(embeddings, axis=0))
        gallery[int(label)] = {
            "name": str(names[label]),
            "embedding": centroid,
            "enrolled": False
        }

ENROLLED_PATH = "saved_model/enrolled_gallery.npz"

def save_enrolled_gallery():
    enrolled = [
        (person["name"], person["embedding"], int(person.get("photo_count", 1)))
        for person in gallery.values()
        if person.get("enrolled", False)
    ]

    os.makedirs(os.path.dirname(ENROLLED_PATH), exist_ok=True)
    np.savez(
        ENROLLED_PATH,
        names=np.array([item[0] for item in enrolled], dtype=str),
        embeddings=np.asarray(
            [item[1] for item in enrolled], dtype=np.float32
        ).reshape(-1, 128),
        photo_counts=np.asarray([item[2] for item in enrolled], dtype=np.int32)
    )

def load_enrolled_gallery():
    if not os.path.exists(ENROLLED_PATH):
        return

    with np.load(ENROLLED_PATH, allow_pickle=False) as saved:
        saved_names = saved["names"]
        saved_embeddings = saved["embeddings"]
        if "photo_counts" in saved.files:
            photo_counts = saved["photo_counts"]
        else:
            # Backward compatibility with the earlier gallery file format.
            photo_counts = np.ones(len(saved_names), dtype=np.int32)

    next_id = -1
    for index, name in enumerate(saved_names):
        gallery[next_id] = {
            "name": str(name),
            "embedding": normalize_embedding(saved_embeddings[index]),
            "enrolled": True,
            "photo_count": int(photo_counts[index])
        }
        next_id -= 1

load_enrolled_gallery()

def image_to_embedding(image_bytes: bytes):
    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image file.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    if len(faces) == 0:
        raise ValueError("No face detected.")

    # Use the largest detected face, matching the previous enrolment behaviour.
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    face = crop_face(image, (x, y, w, h))

    tensor = torch.as_tensor(face, dtype=torch.float32)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model(tensor).cpu().numpy()[0]

    return normalize_embedding(embedding)

def identify_face(face):
    tensor = torch.as_tensor(
        face, dtype=torch.float32
    ).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model(tensor).cpu().numpy()[0]

    distances = []
    for person in gallery.values():
        distance = np.linalg.norm(embedding - person["embedding"])
        distances.append((person["name"], float(distance)))

    if not distances:
        return "Unknown", float("inf")

    distances.sort(key=lambda item: item[1])
    print("TOP 5 MATCHES:", flush=True)
    for name, distance in distances[:5]:
        print(f"{name}: {distance:.4f}", flush=True)

    best_name, best_distance = distances[0]
    print(
        f"DEBUG MATCH: {best_name} | Distance: {best_distance:.4f} | "
        f"Threshold: {THRESHOLD}",
        flush=True
    )

    if best_distance > THRESHOLD:
        best_name = "Unknown"

    return best_name, float(best_distance)

@app.get("/")
def home():
    return {"message": "Face Recognition API is running"}

@app.get("/health")
def health():
    return {
        "status": "running",
        "registered_people": len({p["name"] for p in gallery.values()}),
        "device": str(device)
    }


@app.get("/model-info")
def model_info():
    return {
        "checkpoint": MODEL_PATH,
        "threshold": THRESHOLD,
        "embedding_size": 128,
        "device": str(device),
        "note": "Threshold is a verification calibration value; real-world identification must be validated separately."
    }

@app.get("/gallery")
def get_gallery():
    people = sorted({person["name"] for person in gallery.values()})
    enrolled = sorted({
        person["name"] for person in gallery.values()
        if person.get("enrolled", False)
    })
    return {
        "registered_people": len(people),
        "people": people,
        "enrolled_people": enrolled
    }

@app.post("/recognize")
async def recognize_face(file: UploadFile = File(...)):
    start_time = time.time()

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    contents = await file.read()
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    # LFW images are already tightly cropped (47x62 in this project).
    # Haar Cascade often cannot detect a face inside such a tiny crop.
    if len(faces) == 0 and image.shape[1] <= 100 and image.shape[0] <= 120:
        faces = np.array([[0, 0, image.shape[1], image.shape[0]]], dtype=int)

    results = []
    for (x, y, w, h) in faces:
        face = crop_face(image, (x, y, w, h))
        name, distance = identify_face(face)
        results.append({
            "name": name,
            "distance": round(distance, 4),
            "box": {
                "x": int(x), "y": int(y),
                "width": int(w), "height": int(h)
            }
        })

    return {
        "faces_detected": len(results),
        "results": results,
        "processing_time_ms": round((time.time() - start_time) * 1000, 2)
    }

@app.post("/enroll")
async def enroll_person(
    name: str = Form(...),
    files: List[UploadFile] = File(...),
):
    name = name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Enter a name.")
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one photo.")

    # Find an existing user-enrolled profile, if present.
    existing_id = next(
        (
            person_id for person_id, person in gallery.items()
            if person.get("enrolled", False)
            and person["name"].casefold() == name.casefold()
        ),
        None
    )

    # Do not silently merge a new enrolment into an LFW identity.
    lfw_name_exists = any(
        not person.get("enrolled", False)
        and person["name"].casefold() == name.casefold()
        for person in gallery.values()
    )
    if existing_id is None and lfw_name_exists:
        raise HTTPException(
            status_code=409,
            detail="That name already exists in the LFW gallery. Use a distinct enrolment name."
        )

    embeddings = []
    errors = []
    for upload in files:
        if not upload.content_type or not upload.content_type.startswith("image/"):
            errors.append(f"{upload.filename}: not an image file")
            continue
        contents = await upload.read()
        try:
            embeddings.append(image_to_embedding(contents))
        except ValueError as error:
            errors.append(f"{upload.filename}: {error}")

    if not embeddings:
        detail = "No usable face photos were found. " + "; ".join(errors)
        raise HTTPException(status_code=400, detail=detail)

    new_count = len(embeddings)
    new_mean = np.mean(np.stack(embeddings), axis=0)

    if existing_id is not None:
        existing = gallery[existing_id]
        old_count = int(existing.get("photo_count", 1))
        combined_mean = (
            existing["embedding"] * old_count + new_mean * new_count
        ) / (old_count + new_count)
        existing["embedding"] = normalize_embedding(combined_mean)
        existing["photo_count"] = old_count + new_count
        message = f"Added {new_count} photo(s) to {existing['name']}'s profile."
    else:
        new_id = min(
            [key for key in gallery if isinstance(key, int)] + [0]
        ) - 1
        gallery[new_id] = {
            "name": name,
            "embedding": normalize_embedding(new_mean),
            "enrolled": True,
            "photo_count": new_count
        }
        message = f"{name} registered using {new_count} photo(s)."

    save_enrolled_gallery()

    return {
        "message": message,
        "photos_processed": new_count,
        "photo_errors": errors,
        "registered_people": len({p["name"] for p in gallery.values()})
    }


@app.post("/recognize-video")
async def recognize_video(file: UploadFile = File(...), frame_skip: int = Form(3)):
    """Process an uploaded video and return detections on sampled frames."""
    if not 2 <= frame_skip <= 4:
        raise HTTPException(status_code=400, detail="frame_skip must be 2, 3, or 4.")
    if not file.filename or not file.filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        raise HTTPException(status_code=400, detail="Upload an MP4, AVI, MOV, or MKV video.")
    contents = await file.read()
    import tempfile
    temp_path = None
    cap = None
    started = time.time()
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp:
            temp.write(contents)
            temp_path = temp.name
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open the uploaded video.")
        frame_index, sampled, frame_results = 0, 0, []
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % frame_skip != 0:
                continue
            sampled += 1
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            boxes = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
            detections = []
            for x, y, w, h in boxes:
                face = crop_face(image, (x, y, w, h))
                name, distance = identify_face(face)
                detections.append({"name":name,"distance":round(distance,4),
                    "box":{"x":int(x),"y":int(y),"width":int(w),"height":int(h)}})
            frame_results.append({"frame":frame_index,"detections":detections})
        elapsed = max(time.time()-started, 1e-6)
        return {"total_frames":total_frames,"processed_frames":sampled,"frame_skip":frame_skip,
                "source_fps":source_fps,"processing_fps":round(total_frames/elapsed,2),
                "processing_time_ms":round(elapsed*1000,2),"frames":frame_results}
    finally:
        if cap is not None:
            cap.release()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

@app.delete("/gallery/delete/{name}")
def delete_person(name: str):

    matching_ids = [
        person_id
        for person_id, person in gallery.items()
        if person.get("enrolled", False)
        and person["name"].casefold() == name.casefold()
    ]

    if not matching_ids:
        raise HTTPException(
            status_code=404,
            detail="Enrolled person not found."
        )

    for person_id in matching_ids:
        del gallery[person_id]

    save_enrolled_gallery()

    return {
        "message": f"{name} deleted successfully.",
        "remaining_people": len({
            person["name"] for person in gallery.values()
        })
    }