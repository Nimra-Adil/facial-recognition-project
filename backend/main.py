
import cv2
import torch
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

from models.model import FaceEmbeddingNet

app = FastAPI(title="Face Recognition API")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "saved_model/face_model.pth"
THRESHOLD = 0.7552

# Load model once when backend starts
model = FaceEmbeddingNet().to(device)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)
model.eval()

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Load LFW and recreate the same identity split
lfw = fetch_lfw_people(
    min_faces_per_person=20,
    resize=0.5,
    color=True
)

X = lfw.images
y = lfw.target
names = lfw.target_names

unique_ids = np.unique(y)

train_ids, test_ids = train_test_split(
    unique_ids,
    test_size=0.2,
    random_state=42
)

train_mask = np.isin(y, train_ids)
X_train = X[train_mask]
y_train = y[train_mask]

# Build registered-person gallery
gallery = {}

with torch.no_grad():
    for label in np.unique(y_train):

        person_images = X_train[y_train == label]
        embeddings = []

        for image in person_images:
            tensor = torch.tensor(
                image,
                dtype=torch.float32
            ).permute(2, 0, 1).unsqueeze(0).to(device)

            embedding = model(tensor)
            embeddings.append(embedding.cpu().numpy()[0])

        centroid = np.mean(embeddings, axis=0)
        centroid /= np.linalg.norm(centroid)

        gallery[int(label)] = {
            "name": names[label],
            "embedding": centroid
        }


def identify_face(face):
    tensor = torch.tensor(
        face,
        dtype=torch.float32
    ).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model(tensor).cpu().numpy()[0]

    best_distance = float("inf")
    best_name = "Unknown"

    for person in gallery.values():

        distance = np.linalg.norm(
            embedding - person["embedding"]
        )

        if distance < best_distance:
            best_distance = distance
            best_name = person["name"]

    if best_distance > THRESHOLD:
        best_name = "Unknown"

    return best_name, float(best_distance)


@app.get("/")
def home():
    return {
        "message": "Face Recognition API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "registered_people": len(gallery)
    }


@app.post("/recognize")
async def recognize_face(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    contents = await file.read()

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image."
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    results = []

    for (x, y, w, h) in faces:

        face = image[y:y+h, x:x+w]

        face = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2RGB
        )

        face = cv2.resize(face, (47, 62))
        face = face.astype("float32") / 255.0

        name, distance = identify_face(face)

        results.append({
            "name": name,
            "distance": round(distance, 4),
            "box": {
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h)
            }
        })

    return {
        "faces_detected": len(results),
        "results": results
    }
