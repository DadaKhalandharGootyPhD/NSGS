import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureAlignmentLoss(nn.Module):
    """
    Computes the L2 distance between the projected student features and teacher embeddings.
    """
    def forward(self, student_features_aligned: torch.Tensor, teacher_features: torch.Tensor) -> torch.Tensor:
        # Downsample teacher features to match student feature resolution if necessary
        if student_features_aligned.shape[-2:] != teacher_features.shape[-2:]:
            teacher_features = F.adaptive_avg_pool2d(teacher_features, output_size=student_features_aligned.shape[-2:])
        return F.mse_loss(student_features_aligned, teacher_features)

class RoutingLoss(nn.Module):
    """
    Computes Binary Cross Entropy between the predicted routing map and the teacher's routing prior.
    """
    def forward(self, predicted_routing: torch.Tensor, target_routing: torch.Tensor) -> torch.Tensor:
        # Downsample target routing to match student predicted routing resolution if necessary
        if predicted_routing.shape[-2:] != target_routing.shape[-2:]:
            target_routing = F.adaptive_avg_pool2d(target_routing, output_size=predicted_routing.shape[-2:])
        return F.binary_cross_entropy(predicted_routing, target_routing)

class TaskLoss(nn.Module):
    """
    Standard segmentation task loss (e.g., BCE or Dice).
    Aligns the student prediction to the ground truth resolution, NOT the other way around.
    Upsampling the logits preserves full-resolution supervision signal and avoids
    destroying fine-grained details in binary masks via downsampling.
    """
    def forward(self, predicted_mask: torch.Tensor, ground_truth: torch.Tensor) -> torch.Tensor:
        if predicted_mask.shape[-2:] != ground_truth.shape[-2:]:
            # Upsample the student prediction to match the ground truth resolution.
            # This is the canonical approach for segmentation: apply bilinear upsampling
            # to logits so the loss receives a full-resolution gradient signal.
            predicted_mask = F.interpolate(
                predicted_mask,
                size=ground_truth.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        return F.binary_cross_entropy_with_logits(predicted_mask, ground_truth.float())


class DistillationCriterion(nn.Module):
    """
    Replaceable Cost Function for distillation.
    Combines feature alignment, routing supervision, and end-task loss.
    """
    def __init__(self, alpha_feat: float = 1.0, beta_attn: float = 0.5, lambda_task: float = 1.0):
        super().__init__()
        self.alpha_feat = alpha_feat
        self.beta_attn = beta_attn
        self.lambda_task = lambda_task
        
        self.feature_loss_fn = FeatureAlignmentLoss()
        self.routing_loss_fn = RoutingLoss()
        self.task_loss_fn = TaskLoss()

    def forward(self, 
                student_aligned: torch.Tensor, teacher_features: torch.Tensor,
                student_routing: torch.Tensor, teacher_routing: torch.Tensor,
                student_mask: torch.Tensor, ground_truth: torch.Tensor) -> dict:
        
        loss_feat = self.feature_loss_fn(student_aligned, teacher_features)
        loss_route = self.routing_loss_fn(student_routing, teacher_routing)
        loss_task = self.task_loss_fn(student_mask, ground_truth)
        
        total_loss = (self.alpha_feat * loss_feat) + \
                     (self.beta_attn * loss_route) + \
                     (self.lambda_task * loss_task)
                     
        return {
            'total_loss': total_loss,
            'loss_feat': loss_feat,
            'loss_route': loss_route,
            'loss_task': loss_task
        }
