
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    roc_curve,
    auc
)
from models.model import FaceEmbeddingNet
from training.dataset import load_lfw_dataset, split_dataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the saved model
model = FaceEmbeddingNet().to(device)

model.load_state_dict(
    torch.load(
        "saved_model/face_model.pth",
        map_location=device
    )
)

model.eval()

# Load test data
images, labels, names = load_lfw_dataset()

X_train, y_train, X_test, y_test = split_dataset(
    images, labels
)

# Generate embeddings
embeddings = []

with torch.no_grad():

    for image in X_test:

        image = torch.tensor(
            image,
            dtype=torch.float32
        ).permute(2, 0, 1).unsqueeze(0)

        image = image.to(device)

        embedding = model(image)

        embeddings.append(embedding.cpu().numpy()[0])

embeddings = np.array(embeddings)

print("Test embeddings shape:", embeddings.shape)

# Create same-person and different-person pairs
same_distances = []
different_distances = []

for i in range(len(embeddings)):

    for j in range(i + 1, len(embeddings)):

        distance = np.linalg.norm(
            embeddings[i] - embeddings[j]
        )

        if y_test[i] == y_test[j]:
            same_distances.append(distance)
        else:
            different_distances.append(distance)

same_distances = np.array(same_distances)
different_distances = np.array(different_distances)

# Create verification labels and scores
distances = np.concatenate([
    same_distances,
    different_distances
])

true_labels = np.concatenate([
    np.ones(len(same_distances)),
    np.zeros(len(different_distances))
])

predicted_scores = -distances

# ROC and AUC
fpr, tpr, thresholds = roc_curve(
    true_labels,
    predicted_scores
)

roc_auc = auc(fpr, tpr)

print("AUC:", roc_auc)

# Choose threshold using ROC
best_index = np.argmax(tpr - fpr)
best_threshold = -thresholds[best_index]

predictions = (distances <= best_threshold).astype(int)

accuracy = accuracy_score(
    true_labels,
    predictions
)

print("Best distance threshold:", best_threshold)
print("Verification accuracy:", accuracy)

# Plot ROC
plt.figure(figsize=(7, 5))

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Face Verification ROC Curve")

plt.legend()
plt.grid()
plt.show()

# Plot distance distributions
plt.figure(figsize=(8, 5))

plt.hist(same_distances, bins=30, alpha=0.6, label="Same Person")
plt.hist(different_distances, bins=30, alpha=0.6, label="Different People")

plt.xlabel("Euclidean Distance")
plt.ylabel("Frequency")
plt.title("Face Distance Distribution")

plt.legend()
plt.show()
