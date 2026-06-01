import torch
import torch.nn as nn
from typing import Tuple

class DualHeadStudent(nn.Module):
    """
    Lightweight CNN Student Encoder with Dual-Head Design.
    - Feature Alignment Head: aligns student features with teacher embedding space.
    - Spatial Routing Head: predicts a continuous spatial routing map [0, 1].
    """
    def __init__(self, backbone: nn.Module, student_channels: int, teacher_channels: int):
        super().__init__()
        self.backbone = backbone
        
        # Feature Alignment Head: 1x1 conv to match teacher channel dimension (CT)
        self.feature_alignment_head = nn.Conv2d(
            in_channels=student_channels, 
            out_channels=teacher_channels, 
            kernel_size=1
        )
        
        # Spatial Routing Head: predicts continuous routing map R \in [0, 1]
        self.routing_head = nn.Sequential(
            nn.Conv2d(student_channels, student_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(student_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(student_channels // 2, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward_train(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass during distillation training.
        Returns:
            FS: Raw student features (used for downstream sparse decoder)
            F_aligned: Aligned features (used for Feature Alignment Loss)
            R: Predicted routing map (used for Routing BCE Loss)
        """
        fs = self.backbone(x)
        f_aligned = self.feature_alignment_head(fs)
        r = self.routing_head(fs)
        return fs, f_aligned, r

    def forward_infer(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass during inference (Feature Alignment Head is discarded).
        Returns:
            FS: Raw student features
            R: Predicted routing map
        """
        fs = self.backbone(x)
        r = self.routing_head(fs)
        return fs, r

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Default to training forward
        return self.forward_train(x)


def create_mobilenet_student(teacher_channels: int) -> DualHeadStudent:
    """
    Creates a Student model using MobileNetV3 small backbone.
    """
    import torchvision.models as models
    # Use MobileNetV3 small as the lightweight backbone
    backbone = models.mobilenet_v3_small(pretrained=True).features
    # Determine output channels of the backbone (MobileNetV3 small features output is 576 channels)
    student_channels = 576
    return DualHeadStudent(backbone, student_channels, teacher_channels)

class MockStudent(DualHeadStudent):
    """
    A mock student model for quick testing/dry runs.
    """
    def __init__(self, teacher_channels: int):
        # Dummy backbone with fewer channels for speed
        student_channels = 64
        backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, student_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        super().__init__(backbone, student_channels, teacher_channels)
