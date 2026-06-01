import torch
import torch.nn as nn
from torchvision import models

class BrainTumorModel(nn.Module):
    def __init__(self):
        super(BrainTumorModel, self).__init__()

        # Load pretrained EfficientNet
        self.model = models.efficientnet_b0(pretrained=True)

        # Replace classifier for 4 classes
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, 4)

    def forward(self, x):
        return self.model(x)