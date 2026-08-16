"""CRNN model components (from official main_crnn.ipynb)."""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class DatasetCRNN(Dataset):
    def __init__(self, data_path, folders, labels, frames, transform=None):
        self.data_path = data_path
        self.labels = labels
        self.folders = folders
        self.transform = transform
        self.frames = frames

    def __len__(self):
        return len(self.folders)

    def read_images(self, path, selected_folder, use_transform):
        images = []
        for i in self.frames:
            image = Image.open(
                os.path.join(path, selected_folder, f"frame_{i:06d}.jpg")
            )
            if use_transform is not None:
                image = use_transform(image)
            images.append(image)
        return torch.stack(images, dim=0)

    def __getitem__(self, index):
        folder = self.folders[index]
        x = self.read_images(self.data_path, folder, self.transform)
        y = torch.LongTensor([self.labels[index]])
        return x, y


class ResCNNEncoder(nn.Module):
    def __init__(self, fc_hidden1=512, fc_hidden2=512, drop_p=0.3, CNN_embed_dim=300):
        super().__init__()
        self.fc_hidden1, self.fc_hidden2 = fc_hidden1, fc_hidden2
        self.drop_p = drop_p
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.fc1 = nn.Linear(resnet.fc.in_features, fc_hidden1)
        self.bn1 = nn.BatchNorm1d(fc_hidden1, momentum=0.01)
        self.fc2 = nn.Linear(fc_hidden1, fc_hidden2)
        self.bn2 = nn.BatchNorm1d(fc_hidden2, momentum=0.01)
        self.fc3 = nn.Linear(fc_hidden2, CNN_embed_dim)

    def forward(self, x_3d):
        cnn_embed_seq = []
        for t in range(x_3d.size(1)):
            with torch.no_grad():
                x = self.resnet(x_3d[:, t, :, :, :])
                x = x.view(x.size(0), -1)
            x = self.bn1(self.fc1(x))
            x = F.relu(x)
            x = self.bn2(self.fc2(x))
            x = F.relu(x)
            x = F.dropout(x, p=self.drop_p, training=self.training)
            x = self.fc3(x)
            cnn_embed_seq.append(x)
        return torch.stack(cnn_embed_seq, dim=0).transpose_(0, 1)


class DecoderRNN(nn.Module):
    def __init__(
        self,
        CNN_embed_dim=300,
        h_RNN_layers=3,
        h_RNN=256,
        h_FC_dim=128,
        drop_p=0.3,
        num_classes=3,
    ):
        super().__init__()
        self.h_RNN_layers = h_RNN_layers
        self.h_RNN = h_RNN
        self.h_FC_dim = h_FC_dim
        self.drop_p = drop_p
        self.num_classes = num_classes
        self.lstm = nn.LSTM(
            input_size=CNN_embed_dim,
            hidden_size=h_RNN,
            num_layers=h_RNN_layers,
            batch_first=True,
        )
        self.fc1 = nn.Linear(h_RNN, h_FC_dim)
        self.fc2 = nn.Linear(h_FC_dim, num_classes)

    def forward(self, x_rnn):
        self.lstm.flatten_parameters()
        rnn_out, _ = self.lstm(x_rnn, None)
        x = self.fc1(rnn_out[:, -1, :])
        x = F.relu(x)
        x = F.dropout(x, p=self.drop_p, training=self.training)
        return self.fc2(x)


def build_transform(res_size: int):
    return transforms.Compose(
        [
            transforms.Resize([res_size, res_size]),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )


def make_loader(
    data_path: str,
    folders: list[str],
    labels: list[int],
    frames: list[int],
    transform,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    drop_last: bool = False,
):
    ds = DatasetCRNN(data_path, folders, labels, frames, transform=transform)
    params = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "drop_last": drop_last,
    }
    if device.type == "cuda":
        params["pin_memory"] = True
    return DataLoader(ds, **params)
