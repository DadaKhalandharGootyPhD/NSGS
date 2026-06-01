import sys
import os
import cv2
import torch
import numpy as np
from torchvision import transforms

# Add the cloned EfficientSAM repo to path
sys.path.append(os.path.join(os.path.dirname(__file__), "EfficientSAM"))
from efficient_sam.build_efficient_sam import build_efficient_sam_vitt

from nsgs_core.models.student_models import create_mobilenet_student
from nsgs_core.inference.sparse_decoder import BlockSparseScheduler, DummyTaskHead

def test_on_image(video_path: str):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Extract the first frame of the video to use as a test image
    ret, frame = False, None
    if os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        # Skip first 100 frames to avoid potential black/fade-in frames at the start
        cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
        ret, frame = cap.read()
        cap.release()
        
    if not ret:
        print("Video not found, falling back to a PascalVOC2012 image...")
        import glob
        images = sorted(glob.glob("/home/sai/datasets/PascalVOC2012/*.jpg"))
        if len(images) > 0:
            frame = cv2.imread(images[0])
            ret = True
            
    if not ret:
        print("Failed to read video or find any image!")
        return

    # Resize to 512x512 for testing
    input_size = 512
    frame_resized = cv2.resize(frame, (input_size, input_size))
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    
    # 2. Run EfficientSAM (Teacher)
    print("\n--- Running Teacher (EfficientSAM) ---")
    original_cwd = os.getcwd()
    os.chdir(os.path.join(original_cwd, "EfficientSAM"))
    teacher = build_efficient_sam_vitt().to(device).eval()
    os.chdir(original_cwd)

    # Convert to tensor
    tensor_transform = transforms.ToTensor()
    image_tensor = tensor_transform(frame_rgb).unsqueeze(0).to(device)

    # Prompt EfficientSAM with a point in the very center of the image
    center_x, center_y = input_size // 2, input_size // 2
    input_points = torch.tensor([[[[center_x, center_y]]]]).to(device)
    input_labels = torch.tensor([[[1]]]).to(device)

    with torch.no_grad():
        predicted_logits, predicted_iou = teacher(image_tensor, input_points, input_labels)
        # Get the first mask prediction
        mask_teacher = torch.ge(predicted_logits[0, 0, 0, :, :], 0).cpu().numpy()

    # Save Teacher prediction
    teacher_overlay = frame_resized.copy()
    teacher_overlay[mask_teacher] = teacher_overlay[mask_teacher] * 0.5 + np.array([0, 255, 0]) * 0.5
    cv2.imwrite("teacher_prediction.jpg", teacher_overlay)
    print("Saved Teacher prediction to 'teacher_prediction.jpg'. (Look at this to see the real model working!)")
    
    # Save Teacher mask alone (black and white)
    cv2.imwrite("teacher_mask.png", (mask_teacher * 255).astype(np.uint8))
    print("Saved Teacher mask alone to 'teacher_mask.png'.")

    # 3. Run MobileNetV3 (Student)
    print("\n--- Running Student (MobileNetV3 Sparse) ---")
    student = create_mobilenet_student(teacher_channels=256).to(device)
    task_head = DummyTaskHead(in_channels=576, out_channels=1).to(device)
    
    try:
        checkpoint = torch.load("weights/trained_student.pth", map_location=device)
        if isinstance(checkpoint, dict) and 'student' in checkpoint:
            student.load_state_dict(checkpoint['student'])
            if 'task_head' in checkpoint and checkpoint['task_head'] is not None:
                task_head.load_state_dict(checkpoint['task_head'])
                print("Loaded recently trained student and task head weights.")
            else:
                print("Loaded recently trained student weights (no task head found).")
        else:
            student.load_state_dict(checkpoint)
            print("Loaded recently trained student weights (legacy format).")
    except FileNotFoundError:
        print("Using a randomly initialized Student and Task Head model (weights not found).")
        
    student.eval()
    task_head.eval()

    # Set threshold to 0.15 for realistic sparse execution visualization
    scheduler = BlockSparseScheduler(block_size=1, threshold=0.15, feature_channels=576).to(device)
    scheduler.eval()

    with torch.no_grad():
        fs, r = student.forward_infer(image_tensor)
        f_dense, active_mask = scheduler(fs, r, task_head)
        # f_dense is (1, 1, 16, 16) — aggregate channels then upsample to match
        # the teacher's full-resolution mask (input_size x input_size)
        import torch.nn.functional as F_nn
        logits_low = f_dense.mean(dim=1, keepdim=True)   # (1, 1, 16, 16)
        logits_full = F_nn.interpolate(
            logits_low,
            size=(input_size, input_size),
            mode='bilinear',
            align_corners=False
        )  # (1, 1, input_size, input_size)
        mask_student_prob = torch.sigmoid(logits_full[0, 0]).cpu().numpy()  # float [0, 1]

    # Binarize at 0.5 probability
    mask_student_binary = mask_student_prob > 0.5

    # Create clean Red overlay for the student prediction
    student_overlay = frame_resized.copy()
    student_overlay[mask_student_binary] = student_overlay[mask_student_binary] * 0.5 + np.array([0, 0, 255]) * 0.5
    
    cv2.imwrite("student_prediction.jpg", student_overlay)
    print("Saved Student prediction to 'student_prediction.jpg'.")
    
    # Save Student mask alone (black and white)
    cv2.imwrite("student_mask.png", (mask_student_binary * 255).astype(np.uint8))
    print("Saved Student mask alone to 'student_mask.png'.")

if __name__ == "__main__":
    video_file = os.path.expanduser("~/Downloads/input_video.mp4")
    test_on_image(video_file)
