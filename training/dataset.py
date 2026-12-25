# LFW dataset and triplet preparation

import random
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from collections import defaultdict
import numpy as np


def load_lfw_dataset():

    lfw = fetch_lfw_people(
        min_faces_per_person=20,
        resize=0.5,
        color=True
    )

    images = lfw.images
    labels = lfw.target
    names = lfw.target_names

    return images, labels, names


def split_dataset(images, labels):

    unique_ids = np.unique(labels)

    train_ids, test_ids = train_test_split(
        unique_ids,
        test_size=0.2,
        random_state=42
    )

    train_mask = np.isin(labels, train_ids)
    test_mask = np.isin(labels, test_ids)

    X_train = images[train_mask]
    y_train = labels[train_mask]

    X_test = images[test_mask]
    y_test = labels[test_mask]

    return X_train, y_train, X_test, y_test


class TripletFaceDataset(Dataset):

    def __init__(self, images, labels):

        self.images = images
        self.labels = labels

        self.identity_to_indices = defaultdict(list)

        for index, label in enumerate(labels):
            self.identity_to_indices[label].append(index)

        self.identities = list(self.identity_to_indices.keys())

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        anchor = self.images[index]
        anchor_label = self.labels[index]

        positive_index = random.choice(
            self.identity_to_indices[anchor_label]
        )

        while positive_index == index:
            positive_index = random.choice(
                self.identity_to_indices[anchor_label]
            )

        positive = self.images[positive_index]

        negative_label = random.choice(self.identities)

        while negative_label == anchor_label:
            negative_label = random.choice(self.identities)

        negative_index = random.choice(
            self.identity_to_indices[negative_label]
        )

        negative = self.images[negative_index]

        anchor = torch.tensor(anchor, dtype=torch.float32).permute(2, 0, 1)
        positive = torch.tensor(positive, dtype=torch.float32).permute(2, 0, 1)
        negative = torch.tensor(negative, dtype=torch.float32).permute(2, 0, 1)

        return anchor, positive, negative, int(anchor_label)


def create_data_loaders(batch_size=16):

    images, labels, names = load_lfw_dataset()

    X_train, y_train, X_test, y_test = split_dataset(
        images, labels
    )

    train_dataset = TripletFaceDataset(X_train, y_train)
    test_dataset = TripletFaceDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, test_loader, names
