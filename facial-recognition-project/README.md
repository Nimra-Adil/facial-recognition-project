# PEEKA – Facial Recognition System

## Project Overview

PEEKA is a facial recognition system built using a custom CNN and Triplet Loss. It uses the Labeled Faces in the Wild (LFW) dataset to train a model that creates a 128-dimensional embedding for each face.

The project includes a FastAPI backend and a Streamlit frontend. Users can upload images and videos, use a webcam, register people and view the gallery.

## Technologies Used

- Python
- PyTorch
- OpenCV
- scikit-learn
- FastAPI
- Streamlit

## Project Structure

```text
facial-recognition-project/
├── backend/
├── frontend/
├── models/
├── training/
├── testing/
├── saved_model/
├── facialrecog.ipynb
├── requirements.txt
└── README.md
```

## Dataset

The project uses the LFW dataset. It is downloaded through scikit-learn when it is needed. The dataset is not included in this repository.

The data is split by identity so that the test set contains people who were not used during training.

## Installation

Open a terminal in the main project folder.

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
py -m pip install -r requirements.txt
```

## Running the Project

The backend and frontend need to run in separate terminals.

**1. Start the backend:**

```powershell
$env:FACE_MODEL_PATH="saved_model/face_model_semi-hard.pth"
py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**2. Start the frontend in another terminal:**

```powershell
py -m streamlit run frontend/app.py
```

Open the local address shown in the terminal. It is usually `http://localhost:8501`.

The frontend has options for image recognition, video recognition, live webcam, enrolling a person and viewing the gallery.

## Training

To explore the LFW dataset:

```powershell
py -m training.explore_lfw
```

To run the mining experiment:

```powershell
py -m training.mining_experiment
```

To compare online mining:

```powershell
py -m training.compare_online_mining
```

To train the model:

```powershell
py -m training.train
```

The training script saves a separate retrained checkpoint. The application uses `saved_model/face_model_semi-hard.pth` by default.

## Testing

To evaluate the model:

```powershell
$env:FACE_MODEL_PATH="saved_model/face_model_semi-hard.pth"
py -m testing.test_model
```

The evaluation script reports verification accuracy and AUC and saves result plots in `testing/results/`.

For the separate identification evaluation, run:

```powershell
py -m testing.evaluate_identification
```

## Recorded Results

The recorded results for the semi-hard model are:

| Metric | Result |
|---|---:|
| Verification accuracy | 80.84% |
| ROC-AUC | 0.820 |
| Verification threshold | 1.0190 |
| Known-person Rank-1 identification accuracy | 89.90% |

The model has difficulty rejecting unknown people. In the recorded test, it correctly rejected 1 out of 280 unknown samples. This is a limitation of the current system.

## Backend Endpoints

- `GET /health` – checks whether the backend is running.
- `GET /gallery` – shows registered people.
- `POST /recognize` – recognises faces in an image.
- `POST /recognize-video` – processes a video.
- `POST /enroll` – registers a person.
- `DELETE /gallery/delete/{name}` – deletes an enrolled profile.

API documentation is available at `http://127.0.0.1:8000/docs` while the backend is running.

## Limitations

Recognition can be affected by lighting, face angle, image quality and the number of photos used during enrolment. Unknown-person rejection is also a limitation of the current model.

## Author

Nimra Adil

Institute of Space Technology, Islamabad
