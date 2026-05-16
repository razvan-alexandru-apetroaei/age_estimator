import timm
import torch
import torch.nn as nn


class AgeEstimator(nn.Module):
    """
    EfficientNet-B0 backbone with two heads:
      - regression_head: predicts exact age (single float)
      - group_head:      classifies into 8 age groups (used as auxiliary loss)
    """

    NUM_GROUPS = 8

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features

        self.reg = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.cls = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, self.NUM_GROUPS),
        )

    def forward(self, x):
        features = self.backbone(x)
        age = self.reg(features).squeeze(1)
        groups = self.cls(features)
        return age, groups


def load_model(weights_path: str, device: str = "cpu") -> AgeEstimator:
    model = AgeEstimator(pretrained=False)
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model
