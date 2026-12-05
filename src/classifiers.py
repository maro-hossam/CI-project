import copy
import torch
import torch.nn as nn
from torchvision import models
from src.autoencoder import Autoencoder

def build_head(latent_dim=256, num_classes=10, head_type="linear", hidden_dim=128, dropout=0.2):
    if head_type == "linear":
        return nn.Linear(latent_dim, num_classes)
    elif head_type == "mlp":
        return nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
    raise ValueError(f"Unknown head_type: {head_type}")

class LinearProbe(nn.Module):
    def __init__(self, encoder, latent_dim=256, num_classes=10):
        super().__init__()
        self.encoder = copy.deepcopy(encoder)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.head = build_head(latent_dim, num_classes, head_type="linear")

    def forward(self, x):
        with torch.no_grad():
            z = self.encoder(x)
        return self.head(z)

class MLPProbe(nn.Module):
    def __init__(self, encoder, latent_dim=256, num_classes=10, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.encoder = copy.deepcopy(encoder)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.head = build_head(latent_dim, num_classes, head_type="mlp", hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x):
        with torch.no_grad():
            z = self.encoder(x)
        return self.head(z)

class FineTunedClassifier(nn.Module):
    def __init__(self, encoder, latent_dim=256, num_classes=10, head_type="linear", hidden_dim=128, dropout=0.2):
        super().__init__()
        self.encoder = copy.deepcopy(encoder)
        for p in self.encoder.parameters():
            p.requires_grad = True
        self.head = build_head(latent_dim, num_classes, head_type=head_type, hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x):
        return self.head(self.encoder(x))

class SupervisedBaseline(nn.Module):
    def __init__(self, latent_dim=256, num_classes=10, head_type="linear", hidden_dim=128, dropout=0.2):
        super().__init__()
        self.encoder = Autoencoder(latent_dim=latent_dim).encoder
        self.head = build_head(latent_dim, num_classes, head_type=head_type, hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x):
        return self.head(self.encoder(x))

class PretrainedResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)

def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
