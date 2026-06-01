import torch
import torch.nn as nn
from typing import Tuple, Optional, Any

class BaseTeacher(nn.Module):
    """
    Abstract base class for Teacher models (e.g., EfficientSAM, YOLOv8).
    Teachers should implement methods to extract features and spatial routing priors.
    """
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        # Freeze teacher by default
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature embeddings from the teacher model.
        Args:
            x (torch.Tensor): Input image tensor of shape (B, 3, H, W).
        Returns:
            torch.Tensor: Feature embeddings FT of shape (B, CT, HT, WT).
        """
        raise NotImplementedError

    def extract_routing_prior(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Extract spatial routing prior (attention maps or normalized activation maps).
        Args:
            x (torch.Tensor): Input image tensor of shape (B, 3, H, W).
        Returns:
            torch.Tensor: Routing prior Matt of shape (B, 1, HT, WT) scaled to [0, 1].
        """
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for distillation.
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (Feature Embeddings, Routing Prior)
        """
        with torch.no_grad():
            features = self.extract_features(x)
            routing_prior = self.extract_routing_prior(x)
        return features, routing_prior


class MockEfficientSAMTeacher(BaseTeacher):
    """
    A mock implementation of EfficientSAM teacher for testing purposes.
    """
    def __init__(self):
        # Dummy backbone for mock
        super().__init__(nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv2d(64, 256, kernel_size=3, stride=2, padding=1)
        ))
        
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # Dummy feature extraction: spatial reduction by 4x
        return self.backbone(x)

    def extract_routing_prior(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # Dummy routing prior (e.g., aggregated attention map)
        features = self.backbone(x)
        # Min-max normalization on activation energy as a proxy for attention
        activation_energy = features.mean(dim=1, keepdim=True)
        b, c, h, w = activation_energy.shape
        # Normalize to [0, 1] per image
        min_vals = activation_energy.view(b, c, -1).min(dim=-1)[0].view(b, c, 1, 1)
        max_vals = activation_energy.view(b, c, -1).max(dim=-1)[0].view(b, c, 1, 1)
        # Avoid division by zero
        range_vals = torch.clamp(max_vals - min_vals, min=1e-5)
        routing_prior = (activation_energy - min_vals) / range_vals
        return routing_prior
