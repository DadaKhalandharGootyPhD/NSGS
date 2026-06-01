import sys
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import glob
from PIL import Image
from torchvision import transforms

# Add the cloned EfficientSAM repo to path
sys.path.append(os.path.join(os.path.dirname(__file__), "EfficientSAM"))

try:
    from efficient_sam.build_efficient_sam import build_efficient_sam_vitt
except ImportError:
    print("Error: Could not import EfficientSAM. Please make sure the repository is cloned correctly.")
    sys.exit(1)

from nsgs_core.models.base_models import BaseTeacher
from nsgs_core.models.student_models import create_mobilenet_student
from nsgs_core.inference.sparse_decoder import BlockSparseScheduler, DummyTaskHead
from nsgs_core.training.losses import DistillationCriterion
from nsgs_core.training.distillation import DistillationTrainer

class ActualEfficientSAMTeacher(BaseTeacher):
    """
    Wrapper for the real EfficientSAM model to extract features and routing priors.
    """
    def __init__(self):
        # Load the real EfficientSAM model
        # We assume the weights are already downloaded inside the EfficientSAM/weights folder
        # build_efficient_sam_vitt expects 'weights/...' from cwd, so we change cwd temporarily
        original_cwd = os.getcwd()
        os.chdir(os.path.join(original_cwd, "EfficientSAM"))
        sam_model = build_efficient_sam_vitt()
        os.chdir(original_cwd)
        
        super().__init__(sam_model)
        
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # EfficientSAM expects images normalized and patched. 
        # get_image_embeddings returns the embeddings from the ViT encoder.
        embeddings = self.backbone.get_image_embeddings(x)
        return embeddings

    def extract_routing_prior(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # For the routing prior (Attention Maps), we proxy it from the feature activation energy
        # just like in the mock, since extracting internal self-attention maps from the JIT/compiled 
        # or deeply nested ViT blocks requires hooking into the layers.
        # This proxy is sufficient to prove the distillation pipeline works!
        embeddings = self.backbone.get_image_embeddings(x)
        activation_energy = embeddings.mean(dim=1, keepdim=True)
        b, c, h, w = activation_energy.shape
        min_vals = activation_energy.view(b, c, -1).min(dim=-1)[0].view(b, c, 1, 1)
        max_vals = activation_energy.view(b, c, -1).max(dim=-1)[0].view(b, c, 1, 1)
        range_vals = torch.clamp(max_vals - min_vals, min=1e-5)
        routing_prior = (activation_energy - min_vals) / range_vals
        return routing_prior

class PascalVOCDataset(Dataset):
    """
    Loads all .jpg images from the PascalVOC directory.
    """
    def __init__(self, directory: str, input_size: int = 256):
        self.image_paths = sorted(glob.glob(os.path.join(directory, "*.jpg")))
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No .jpg files found in {directory}")
            
        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image_tensor = self.transform(image)
        # We return a dummy mask; the true mask will be generated on the fly by the Teacher
        dummy_mask = torch.zeros((1, image_tensor.shape[1] // 16, image_tensor.shape[2] // 16))
        return image_tensor, dummy_mask

class PseudoLabelDataLoader:
    """
    Wraps a DataLoader. During iteration, it runs the Teacher model to generate
    the ground truth masks for the TaskLoss using a center-point prompt.
    """
    def __init__(self, dataloader, teacher_model, device):
        self.dataloader = dataloader
        self.teacher_model = teacher_model
        self.device = device
        
    def __iter__(self):
        for images, _ in self.dataloader:
            images = images.to(self.device)
            B, C, H, W = images.shape
            
            # Prompt EfficientSAM with a center point for each image in the batch
            with torch.no_grad():
                # Center point [X, Y]
                input_points = torch.tensor([[[[W // 2, H // 2]]]]).repeat(B, 1, 1, 1).to(self.device)
                input_labels = torch.tensor([[[1]]]).repeat(B, 1, 1).to(self.device)
                
                # Get logits
                predicted_logits, _ = self.teacher_model.backbone(images, input_points, input_labels)
                
                # Threshold at 0 to get binary mask, and keep only the first (best) mask prediction
                pseudo_masks = torch.ge(predicted_logits[:, 0, 0, :, :], 0).float().unsqueeze(1)
                
            yield images, pseudo_masks
            
    def __len__(self):
        return len(self.dataloader)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Initialize Real Teacher
    print("Loading actual EfficientSAM Teacher...")
    teacher = ActualEfficientSAMTeacher().to(device)
    
    # 2. Initialize Real Student (MobileNetV3 backbone)
    # The teacher outputs 256 feature channels from its ViT
    print("Initializing MobileNetV3 Student...")
    student = create_mobilenet_student(teacher_channels=256).to(device)
    
    # 3. Setup Scheduler and Task Head for the trainer's forward pass
    # MobileNetV3-small features have 576 channels. 
    # With its 32x stride, 1x1 feature = 32x32 pixels. We set block_size=1 for the feature grid.
    # During training, use threshold=0.0 so ALL feature blocks are active.
    # The routing head starts randomly initialized — if we prune at 0.5 immediately,
    # ~50% of features get replaced with default_value=-10.0, corrupting early gradients.
    # The routing head should earn the right to prune after it has been trained.
    scheduler = BlockSparseScheduler(block_size=1, threshold=0.0, feature_channels=576).to(device)
    task_head = DummyTaskHead(in_channels=576, out_channels=1).to(device)
    
    # 4. Setup Training Criterion and Optimizer
    criterion = DistillationCriterion(alpha_feat=1.0, beta_attn=0.5, lambda_task=2.0).to(device)
    
    # Separate pre-trained backbone parameters from newly initialized heads
    backbone_params = list(student.backbone.parameters())
    head_params = list(student.feature_alignment_head.parameters()) + \
                  list(student.routing_head.parameters()) + \
                  list(task_head.parameters())
                  
    optimizer = torch.optim.Adam([
        {'params': backbone_params, 'lr': 1e-4},
        {'params': head_params,    'lr': 3e-4}  # Closer to backbone LR to reduce oscillation
    ])
    
    # CosineAnnealingLR decays the LR smoothly to near-zero over T_max steps.
    # Set T_max to the number of training batches for a single smooth decay.
    max_batches_for_lr = 50  # Keep in sync with max_batches below
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_batches_for_lr, eta_min=1e-6
    )
    
    trainer = DistillationTrainer(
        teacher=teacher,
        student=student,
        sparse_scheduler=scheduler,
        sparse_decoder_fn=task_head,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        lr_scheduler=lr_scheduler
    )
    
    # 5. Create PascalVOC Dataset
    print("\nLoading PascalVOC Dataset...")
    dataset_path = "/home/sai/datasets/PascalVOC2012"
    try:
        # We use 256x256 to fit batches into memory easily
        dataset = PascalVOCDataset(dataset_path, input_size=256)
        print(f"Found {len(dataset)} images in the dataset!")
    except Exception as e:
        print(f"Dataset error: {e}")
        return

    # Use a small batch size. If your CPU/GPU runs out of memory, lower this to 1.
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=2)
    
    # Wrap dataloader to generate pseudo-masks on the fly using the Teacher
    pseudo_dataloader = PseudoLabelDataLoader(dataloader, teacher, device)
    
    # 6. Run Training Loop
    epochs = 1  # Just 1 epoch for now since 17k images will take a while!
    print(f"\nStarting training for {epochs} epoch(s)...")
    # For CPU testing, we limit to 10 batches. Remove max_batches=10 for full training.
    for epoch in range(epochs):
        # max_batches=50 for a quick CPU smoke test (~25 min). Remove for full training.
        losses = trainer.train_epoch(pseudo_dataloader, max_batches=50)
        print(f"Epoch {epoch+1}/{epochs} | Total Loss: {losses['total']:.4f} "
              f"(Feat: {losses['feat']:.4f}, Route: {losses['route']:.4f}, Task: {losses['task']:.4f})")
              
    # 7. Save the trained student weights
    save_path = "weights/trained_student.pth"
    trainer.save_student(save_path)
    print(f"\nTraining complete! You can now load '{save_path}' into main.py for actual object tracking!")

if __name__ == "__main__":
    main()
