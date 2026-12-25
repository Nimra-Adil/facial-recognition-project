# Easy, semi-hard and hard triplet mining

import torch
import torch.nn.functional as F


def get_distances(anchor, positive, negative):

    positive_distance = F.pairwise_distance(anchor, positive)
    negative_distance = F.pairwise_distance(anchor, negative)

    return positive_distance, negative_distance


def easy_mining(anchor, positive, negative, margin=0.2):

    positive_distance, negative_distance = get_distances(
        anchor, positive, negative
    )

    # Easy negative: already farther away than required
    mask = negative_distance >= positive_distance + margin

    return mask


def hard_mining(anchor, positive, negative):

    positive_distance, negative_distance = get_distances(
        anchor, positive, negative
    )

    # Hard negative: closer than the positive
    mask = negative_distance < positive_distance

    return mask


def semi_hard_mining(anchor, positive, negative, margin=0.2):

    positive_distance, negative_distance = get_distances(
        anchor, positive, negative
    )

    # Semi-hard negative: farther than positive,
    # but still inside the margin boundary
    mask = (
        (negative_distance > positive_distance) &
        (negative_distance < positive_distance + margin)
    )

    return mask


def compare_mining(anchor, positive, negative, margin=0.2):

    easy = easy_mining(anchor, positive, negative, margin)
    semi_hard = semi_hard_mining(
        anchor, positive, negative, margin
    )
    hard = hard_mining(anchor, positive, negative)

    return {
        "Easy": easy.sum().item(),
        "Semi-hard": semi_hard.sum().item(),
        "Hard": hard.sum().item()
    }
