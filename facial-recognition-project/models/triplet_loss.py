# Custom triplet loss implementation
import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):

    def __init__(self, margin=0.2):
        super(TripletLoss, self).__init__()

        self.margin = margin

    def forward(self, anchor, positive, negative):

        positive_distance = F.pairwise_distance(
            anchor, positive
        )

        negative_distance = F.pairwise_distance(
            anchor, negative
        )

        loss = torch.clamp(
            positive_distance - negative_distance + self.margin,
            min=0.0
        )

        return loss.mean()
