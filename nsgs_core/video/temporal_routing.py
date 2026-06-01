import torch
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None
import torch.nn.functional as F

class TemporalRoutingWrapper:
    """
    Temporal Routing Wrapper for Video Sequences.
    Implements temporal consistency using optical flow (e.g. DIS) to warp routing maps
    and skip stable background blocks to reduce decoder computation.
    """
    def __init__(self, block_size: int = 16, flow_threshold: float = 0.5):
        self.block_size = K = block_size
        self.flow_threshold = flow_threshold
        
        self.prev_frame_gray = None
        self.prev_routing_map = None
        
        if cv2 is not None:
            self.dis_optflow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        else:
            self.dis_optflow = None

    def reset(self):
        """Reset temporal state for a new video sequence."""
        self.prev_frame_gray = None
        self.prev_routing_map = None

    def _compute_flow(self, current_frame_gray: np.ndarray) -> np.ndarray:
        """Compute dense optical flow from previous to current frame."""
        if self.prev_frame_gray is None:
            return np.zeros((*current_frame_gray.shape, 2), dtype=np.float32)
        
        flow = self.dis_optflow.calc(self.prev_frame_gray, current_frame_gray, None)
        return flow

    def warp_routing_map(self, prev_routing: torch.Tensor, flow: np.ndarray, device: torch.device) -> torch.Tensor:
        """
        Warp previous routing map forward using optical flow.
        Uses grid_sample for backward warping.
        """
        B, C, H, W = prev_routing.shape
        # flow is (H, W, 2) numpy array. Convert to torch and reshape to (B, H, W, 2)
        flow_tensor = torch.from_numpy(flow).unsqueeze(0).to(device)
        
        # Create normalized meshgrid
        y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
        grid = torch.stack((x, y), dim=-1).float() # (H, W, 2)
        grid = grid.unsqueeze(0) # (1, H, W, 2)
        
        # Apply flow (backward mapping: current -> previous)
        # Assuming flow gives displacement from prev to current.
        # To sample from prev at current pixel p, we need p - flow(p)
        sample_grid = grid - flow_tensor 
        
        # Normalize to [-1, 1] for grid_sample
        sample_grid[..., 0] = 2.0 * sample_grid[..., 0] / (W - 1) - 1.0
        sample_grid[..., 1] = 2.0 * sample_grid[..., 1] / (H - 1) - 1.0
        
        warped_routing = F.grid_sample(prev_routing, sample_grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        return warped_routing

    def get_stable_background_mask(self, flow: np.ndarray, warped_routing: torch.Tensor, threshold: float) -> torch.Tensor:
        """
        Identify stable background blocks.
        A block is stable if its max flow magnitude is small and its warped routing is inactive (below threshold).
        """
        B, C, H, W = warped_routing.shape
        flow_tensor = torch.from_numpy(flow).unsqueeze(0).to(warped_routing.device) # (1, H, W, 2)
        flow_mag = torch.norm(flow_tensor, dim=-1, keepdim=True) # (1, H, W, 1)
        flow_mag = flow_mag.permute(0, 3, 1, 2) # (1, 1, H, W)
        
        # Block-wise max flow and max routing
        pooled_flow = F.max_pool2d(flow_mag, kernel_size=self.block_size, stride=self.block_size)
        pooled_route = F.max_pool2d(warped_routing, kernel_size=self.block_size, stride=self.block_size)
        
        # Stable: low flow AND previously inactive
        stable_mask = (pooled_flow < self.flow_threshold) & (pooled_route <= threshold)
        return stable_mask # (1, 1, H/K, W/K) bool tensor

    def process_frame(self, frame_np: np.ndarray, routing_threshold: float, student_routing_fn: callable) -> torch.Tensor:
        """
        Process a single frame. 
        frame_np: RGB image as numpy array (H, W, 3).
        student_routing_fn: Callable that takes image and returns raw predicted routing map.
        
        Returns final routing map to be passed to sparse scheduler.
        """
        if self.dis_optflow is None:
            raise RuntimeError("OpenCV is required for temporal routing (cv2.optflow).")

        # Convert to grayscale for DIS
        # Assume frame_np is uint8 [0, 255] RGB
        gray = cv2.cvtColor(frame_np, cv2.COLOR_RGB2GRAY)
        # Resize to 1/4 resolution for faster optical flow (as in paper 128x128 for 512x512)
        small_gray = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25)
        
        if self.prev_frame_gray is None:
            self.prev_frame_gray = small_gray
            # First frame: dense evaluation
            frame_tensor = torch.from_numpy(frame_np).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            # Get full routing map from student
            routing_map = student_routing_fn(frame_tensor)
            self.prev_routing_map = routing_map.detach()
            return routing_map

        # Frame t > 0
        flow_small = self._compute_flow(small_gray)
        # Upscale flow to routing map resolution (assuming routing map is at input resolution or similar)
        # Note: if routing map is lower res, we upscale flow to routing map res.
        device = self.prev_routing_map.device
        _, _, HR, WR = self.prev_routing_map.shape
        flow = cv2.resize(flow_small, (WR, HR)) * (WR / small_gray.shape[1]) # Scale magnitude
        
        # Warp previous routing
        warped_routing = self.warp_routing_map(self.prev_routing_map, flow, device)
        
        # Get stable mask
        stable_mask = self.get_stable_background_mask(flow, warped_routing, routing_threshold)
        
        # Evaluate student routing for current frame (dense for simplicity, 
        # but in an optimal implementation, we would only evaluate spatial routing on unstable blocks)
        frame_tensor = torch.from_numpy(frame_np).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        current_routing_map = student_routing_fn(frame_tensor)
        
        # Override stable background blocks in the current routing map to 0 (inactive)
        # Upsample stable_mask to routing map resolution
        stable_mask_upsampled = F.interpolate(stable_mask.float(), size=(HR, WR), mode='nearest').bool()
        
        final_routing_map = current_routing_map.clone()
        final_routing_map[stable_mask_upsampled] = 0.0 # Force inactive
        
        self.prev_frame_gray = small_gray
        self.prev_routing_map = final_routing_map.detach()
        
        return final_routing_map
