
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
import json
import os

from models.model import FaceEmbeddingNet
from models.triplet_loss import TripletLoss
from training.dataset import create_data_loaders


# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
train_loader, val_loader, names = create_data_loaders(batch_size=16)

# Create model
model = FaceEmbeddingNet().to(device)

# Loss and optimizer
criterion = TripletLoss(margin=0.2)
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 10
train_losses = []
val_losses = []


# Training
for epoch in range(epochs):

    model.train()
    running_loss = 0.0

    for anchor, positive, negative, labels in train_loader:

        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        optimizer.zero_grad()

        anchor_emb = model(anchor)
        positive_emb = model(positive)
        negative_emb = model(negative)

        loss = criterion(
            anchor_emb,
            positive_emb,
            negative_emb
        )

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)
    train_losses.append(epoch_loss)


    # Validation
    model.eval()
    validation_loss = 0.0

    with torch.no_grad():

        for anchor, positive, negative, labels in val_loader:

            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            anchor_emb = model(anchor)
            positive_emb = model(positive)
            negative_emb = model(negative)

            loss = criterion(
                anchor_emb,
                positive_emb,
                negative_emb
            )

            validation_loss += loss.item()

    validation_loss = validation_loss / len(val_loader)
    val_losses.append(validation_loss)

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Train Loss: {epoch_loss:.4f} | "
        f"Validation Loss: {validation_loss:.4f}"
    )


# Save model
os.makedirs("saved_model", exist_ok=True)

torch.save(
    model.state_dict(),
    "saved_model/face_model.pth"
)

# Save configuration
config = {
    "embedding_size": 128,
    "margin": 0.2,
    "learning_rate": 0.001,
    "batch_size": 16,
    "epochs": epochs,
    "image_height": 62,
    "image_width": 47
}

with open("saved_model/config.json", "w") as file:
    json.dump(config, file, indent=4)


# Plot losses
plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid()
plt.savefig("saved_model/loss_graph.png")
plt.show()

print("Training completed!")
