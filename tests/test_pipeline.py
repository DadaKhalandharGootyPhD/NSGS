import torch
import torch.nn as nn
from nsgs_core.models.base_models import MockEfficientSAMTeacher
from nsgs_core.models.student_models import MockStudent
from nsgs_core.inference.sparse_decoder import BlockSparseScheduler, DummyTaskHead
from nsgs_core.training.losses import DistillationCriterion
from nsgs_core.training.distillation import DistillationTrainer
from nsgs_core.utils.profiler import ModelProfiler, profile_model_execution

def test_training_pipeline():
    print("Testing Training Pipeline...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Initialize Models
    teacher = MockEfficientSAMTeacher()
    student = MockStudent(teacher_channels=256)
    
    scheduler = BlockSparseScheduler(block_size=16, threshold=0.15, feature_channels=64)
    decoder_fn = DummyTaskHead(in_channels=64, out_channels=1) # 1 class mask
    
    criterion = DistillationCriterion()
    
    # Separate pre-trained backbone parameters from newly initialized heads
    backbone_params = list(student.backbone.parameters())
    head_params = list(student.feature_alignment_head.parameters()) + \
                  list(student.routing_head.parameters()) + \
                  list(decoder_fn.parameters())
                  
    optimizer = torch.optim.Adam([
        {'params': backbone_params, 'lr': 1e-4},
        {'params': head_params, 'lr': 1e-3}
    ])
    
    trainer = DistillationTrainer(
        teacher=teacher,
        student=student,
        sparse_scheduler=scheduler,
        sparse_decoder_fn=decoder_fn,
        criterion=criterion,
        optimizer=optimizer,
        device=device
    )
    
    # Dummy data
    B, C, H, W = 2, 3, 256, 256
    dummy_images = torch.rand((B, C, H, W))
    dummy_masks = torch.randint(0, 2, (B, 1, H // 4, W // 4)).float() # Assume 4x spatial reduction
    
    class DummyLoader:
        def __iter__(self):
            yield dummy_images, dummy_masks
        def __len__(self):
            return 1
            
    # Run one epoch
    losses = trainer.train_epoch(DummyLoader())
    print("Training Losses:", losses)
    assert losses['total'] > 0
    print("Training Pipeline test passed!\n")

def test_profiler():
    print("Testing Profiler...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    teacher = MockEfficientSAMTeacher().to(device)
    dummy_images = torch.rand((1, 3, 256, 256)).to(device)
    
    profiler = ModelProfiler(device)
    with profiler.profile("Teacher_Forward"):
        _ = teacher(dummy_images)
        
    profiler.print_summary()
    print("Profiler test passed!\n")

def test_inference_pipeline():
    print("Testing Inference Pipeline (Sparse Scheduler)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    student = MockStudent(teacher_channels=256).to(device)
    scheduler = BlockSparseScheduler(block_size=16, threshold=0.15, feature_channels=64).to(device)
    decoder_fn = DummyTaskHead(in_channels=64, out_channels=1).to(device)
    
    dummy_images = torch.rand((1, 3, 256, 256)).to(device)
    
    student.eval()
    scheduler.eval()
    decoder_fn.eval()
    
    with torch.no_grad():
        fs, r = student.forward_infer(dummy_images)
        f_dense, mask = scheduler(fs, r, decoder_fn)
        
    print(f"Input image shape: {dummy_images.shape}")
    print(f"Student feature shape: {fs.shape}")
    print(f"Routing map shape: {r.shape}")
    print(f"Macro-block mask shape: {mask.shape}")
    print(f"Dense output shape: {f_dense.shape}")
    
    assert f_dense.shape == (1, 1, fs.shape[2], fs.shape[3])
    print("Inference Pipeline test passed!\n")

if __name__ == "__main__":
    test_training_pipeline()
    test_profiler()
    test_inference_pipeline()
