# PEEKA – Facial Recognition System

## About the Project

PEEKA is a facial recognition system that I developed as part of my Artificial Intelligence project. The main goal of this project is to build a system that can recognize people by looking at their faces.

The system uses deep learning to learn facial features and compare faces. It can recognize registered people, check whether two faces belong to the same person, and allow new people to be added to the system.

I used the LFW (Labeled Faces in the Wild) dataset to train and test the model.

## Features

- Recognizes faces in images.
- Supports video-based face recognition.
- Provides real-time recognition using a webcam.
- Allows new people to be registered.
- Stores facial information in a gallery.
- Compares two faces to check if they belong to the same person.
- Can identify faces that are not registered in the gallery.
- Includes easy, semi-hard, and hard triplet mining.

## Technologies Used

- Python
- PyTorch
- OpenCV
- NumPy
- Scikit-learn
- FastAPI
- Streamlit
- Matplotlib

## How It Works

The system uses a deep learning model to convert each face into a numerical representation called an embedding.

It is trained using Triplet Loss, which helps the model learn that:
- Faces of the same person should have similar embeddings.
- Faces of different people should have different embeddings.

I also implemented and compared three triplet mining methods: easy, semi-hard, and hard mining.

## Dataset

This project uses the LFW (Labeled Faces in the Wild) dataset.

The dataset is downloaded using Scikit-learn when needed. It is not included in this repository because of its size.

## Project Structure

```text
facial-recognition-project/
│
├── backend/          # Backend and recognition API
├── frontend/         # User interface
├── models/           # Model and loss functions
├── saved_model/      # Trained model files
├── training/         # Dataset and training code
├── testing/          # Model testing and evaluation
│
├── facialrecog.ipynb
├── requirements.txt
└── README.md
```

## How to Run

First, clone the repository:

```bash
git clone https://github.com/Nimra-Adil/facial-recognition-project.git
cd facial-recognition-project
```

Install the required libraries:

```bash
