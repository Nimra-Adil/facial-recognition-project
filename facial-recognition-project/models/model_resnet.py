import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetFaceEmbedding(nn.Module):
    """
    ResNet18-based face embedding model.
    Uses ImageNet-pretrained ResNet18 features and a new 128-D embedding head.
    This is NOT a pretrained face-recognition model; it must be trained on LFW.
    """

    def __init__(self, embedding_size=128, pretrained=True):
        super().__init__()

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        # Remove ResNet18's original ImageNet classification layer.
        self.backbone.fc = nn.Identity()

        # Add our own face-embedding layer.
        self.embedding = nn.Linear(512, embedding_size)

    def forward(self, x):
        features = self.backbone(x)          # (batch_size, 512)
        embeddings = self.embedding(features)  # (batch_size, 128)
        return F.normalize(embeddings, p=2, dim=1)


if __name__ == "__main__":
    model = ResNetFaceEmbedding(embedding_size=128, pretrained=False)
    sample = torch.randn(2, 3, 224, 224)
    output = model(sample)
    print("Output shape:", output.shape)
    print("Embedding norms:", torch.linalg.vector_norm(output, dim=1))
