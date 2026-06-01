import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Optional
try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm is not installed
    def tqdm(iterable, *args, **kwargs):
        return iterable
import os

class DistillationTrainer:
    """
    Trainer pipeline for Attention-Guided Cross-Architecture Distillation.
    """
    def __init__(self,
                 teacher: nn.Module,
                 student: nn.Module,
                 sparse_scheduler: nn.Module,
                 sparse_decoder_fn: nn.Module,
                 criterion: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 device: torch.device,
                 lr_scheduler=None):
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.sparse_scheduler = sparse_scheduler.to(device)
        self.sparse_decoder_fn = sparse_decoder_fn.to(device)
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.device = device
        
        self.teacher.eval() # Teacher is always frozen

    def train_epoch(self, dataloader, max_batches: Optional[int] = None) -> dict:
        self.student.train()
        epoch_losses = {'total': 0.0, 'feat': 0.0, 'route': 0.0, 'task': 0.0}
        
        for batch_idx, (images, masks) in enumerate(tqdm(dataloader, desc="Training Epoch")):
            if max_batches is not None and batch_idx >= max_batches:
                break
                
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            self.optimizer.zero_grad()
            
            # 1. Teacher Forward (Prior and Embedding Extraction)
            with torch.no_grad():
                f_teacher, r_teacher = self.teacher(images)
                
            # 2. Student Forward (Dual Head)
            fs_student, f_aligned, r_student = self.student(images)
            
            # 3. Sparse Decoder Simulation for Task Loss
            # During training, we pass the student features through the sparse scheduler
            f_dense_out, _ = self.sparse_scheduler(fs_student, r_student, self.sparse_decoder_fn)
            
            # Aggregate channels to get 1-channel logit map at low resolution (e.g. 16x16)
            predicted_mask_low = f_dense_out.mean(dim=1, keepdim=True)
            
            # Upsample student logits to the ground-truth mask resolution so the task
            # loss sees a full-resolution gradient signal instead of a tiny 16x16 map.
            target_h, target_w = masks.shape[-2], masks.shape[-1]
            predicted_mask = F.interpolate(
                predicted_mask_low,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
            
            # 4. Compute Losses
            loss_dict = self.criterion(
                student_aligned=f_aligned, 
                teacher_features=f_teacher,
                student_routing=r_student, 
                teacher_routing=r_teacher,
                student_mask=predicted_mask, 
                ground_truth=masks
            )
            
            # 5. Backpropagation
            loss_dict['total_loss'].backward()
            # Clip gradients to prevent large spikes from the upsampled task loss
            torch.nn.utils.clip_grad_norm_(
                list(self.student.parameters()) + list(self.sparse_decoder_fn.parameters()),
                max_norm=1.0
            )
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            
            # Logging
            epoch_losses['total'] += loss_dict['total_loss'].item()
            epoch_losses['feat'] += loss_dict['loss_feat'].item()
            epoch_losses['route'] += loss_dict['loss_route'].item()
            epoch_losses['task'] += loss_dict['loss_task'].item()
            
            print(f"Batch {batch_idx+1} | Loss: {loss_dict['total_loss'].item():.4f} "
                  f"(Feat: {loss_dict['loss_feat'].item():.4f}, "
                  f"Route: {loss_dict['loss_route'].item():.4f}, "
                  f"Task: {loss_dict['loss_task'].item():.4f})")
            
        num_batches = max_batches if max_batches is not None else len(dataloader)
        if num_batches == 0:
            return epoch_losses
            
        return {k: v / num_batches for k, v in epoch_losses.items()}

    def save_student(self, path: str):
        """Save the student model weights."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            'student': self.student.state_dict(),
            'task_head': self.sparse_decoder_fn.state_dict() if self.sparse_decoder_fn is not None else None
        }
        torch.save(state, path)
        print(f"Student model and task head saved to {path}")
        
    def load_student(self, path: str):
        """Load the student model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'student' in checkpoint:
            self.student.load_state_dict(checkpoint['student'])
            if 'task_head' in checkpoint and checkpoint['task_head'] is not None and self.sparse_decoder_fn is not None:
                self.sparse_decoder_fn.load_state_dict(checkpoint['task_head'])
            print(f"Student model and task head loaded from {path}")
        else:
            self.student.load_state_dict(checkpoint)
            print(f"Student model loaded from {path} (legacy format)")
