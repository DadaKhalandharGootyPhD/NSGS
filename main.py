import argparse
import cv2
import torch
import numpy as np

from nsgs_core.models.student_models import create_mobilenet_student
from nsgs_core.inference.sparse_decoder import BlockSparseScheduler, DummyTaskHead
from nsgs_core.video.temporal_routing import TemporalRoutingWrapper

def process_video(video_path: str, model_name: str, output_path: str = "output.mp4"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Initialize models
    print(f"Loading trained MobileNetV3 student model...")
    student = create_mobilenet_student(teacher_channels=256).to(device)
    decoder_fn = DummyTaskHead(in_channels=576, out_channels=1).to(device)
    
    # Load the trained weights we just generated!
    try:
        checkpoint = torch.load("weights/trained_student.pth", map_location=device)
        if isinstance(checkpoint, dict) and 'student' in checkpoint:
            student.load_state_dict(checkpoint['student'])
            if 'task_head' in checkpoint and checkpoint['task_head'] is not None:
                decoder_fn.load_state_dict(checkpoint['task_head'])
                print("Successfully loaded trained student and task head weights!")
            else:
                print("Successfully loaded trained student weights (no task head found).")
        else:
            student.load_state_dict(checkpoint)
            print("Successfully loaded trained student weights (legacy format).")
    except FileNotFoundError:
        print("Warning: weights/trained_student.pth not found. The model will run with untrained weights.")
    
    student.eval()
    decoder_fn.eval()
    
    # MobileNetV3 features have 576 channels and 32x stride (so 1x1 feature = 32x32 pixels)
    scheduler = BlockSparseScheduler(block_size=1, threshold=0.15, feature_channels=576).to(device)
    scheduler.eval()
    
    temporal_router = TemporalRoutingWrapper(block_size=1, flow_threshold=0.5)
    
    # 2. Open Video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video stream or file: {video_path}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_idx = 0
    
    print(f"Processing video: {video_path} ({width}x{height} @ {fps}fps)")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert BGR (OpenCV) to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Prepare input tensor
        # In a real scenario, you'd resize to model's expected resolution (e.g. 1024x1024)
        # Here we resize to 256x256 for the mock model
        target_size = (256, 256)
        frame_resized = cv2.resize(frame_rgb, target_size)
        input_tensor = torch.from_numpy(frame_resized).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
        
        with torch.no_grad():
            if frame_idx == 0:
                # First frame: Process densely
                print(f"Frame {frame_idx}: Dense Processing")
                fs, r = student.forward_infer(input_tensor)
                
                # Base grid is removed; pruned blocks are initialized to 0
                f_dense, active_mask = scheduler(fs, r, decoder_fn)
                

                
                # For temporal router to initialize its state
                _ = temporal_router.process_frame(
                    frame_resized, 
                    routing_threshold=0.15, 
                    student_routing_fn=lambda x: student.forward_infer(x.to(device))[1]
                )
            else:
                # Successive frames: Process sparsely and merge with previous frame
                
                # 1. Temporal Routing: skip stable background blocks
                r_temporal = temporal_router.process_frame(
                    frame_resized, 
                    routing_threshold=0.55, 
                    student_routing_fn=lambda x: student.forward_infer(x.to(device))[1]
                )
                
                # 2. Get student features
                fs, _ = student.forward_infer(input_tensor)
                
                # 3. Block-Sparse Decoding
                f_dense, active_mask = scheduler(fs, r_temporal, decoder_fn)
                

                
                # Logging sparsity
                active_blocks = active_mask.sum().item()
                total_blocks = active_mask.numel()
                sparsity = 1.0 - (active_blocks / total_blocks)
                print(f"Frame {frame_idx}: Sparse Processing | Sparsity: {sparsity*100:.1f}% ({active_blocks}/{total_blocks} blocks active)")
                
        # Post-process mask for visualization (assuming single-channel mask)
        mask_out = torch.sigmoid(f_dense[0, 0]).cpu().numpy()
        
        # Normalize to [0, 255]
        mask_min, mask_max = mask_out.min(), mask_out.max()
        if mask_max > mask_min:
            mask_out = (mask_out - mask_min) / (mask_max - mask_min)
            
        mask_out = (mask_out * 255).astype(np.uint8)
        
        # Create a colored mask (using Jet)
        mask_out_colored = cv2.applyColorMap(mask_out, cv2.COLORMAP_JET)
        
        # To avoid the whole screen being green/blue when the model is untrained,
        # we'll use the mask as an alpha blend only where it's confident (e.g., > 128)
        mask_out_resized = cv2.resize(mask_out_colored, (width, height))
        alpha = cv2.resize((mask_out > 128).astype(np.float32), (width, height))[..., np.newaxis]
        
        # Blend original frame and mask
        blended = (frame * (1 - alpha * 0.4) + mask_out_resized * (alpha * 0.4)).astype(np.uint8)
        out.write(blended)
        
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Processing complete. Output saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NSGS Video Processing Entry Point")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--model", type=str, default="EfficientSAM-small", help="Model name (e.g., EfficientSAM-small)")
    parser.add_argument("--output", type=str, default="output.mp4", help="Path to output video file")
    
    args = parser.parse_args()
    
    process_video(args.video, args.model, args.output)
