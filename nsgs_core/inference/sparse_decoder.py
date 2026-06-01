import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List

class BlockSparseScheduler(nn.Module):
    """
    Asynchronous Block-Sparse Execution Scheduler (Phase C).
    - Block Gating: Thresholds continuous routing map R into KxK macro-block mask.
    - Memory Gather: Compacts active blocks into a contiguous 1D memory buffer.
    - Sparse Compute: Applies decoder logic only on the active buffer.
    - Scatter-Reconstruct: Scatters active features back to full dense grid.
    """
    def __init__(self, block_size: int = 16, threshold: float = 0.15, feature_channels: int = 256, default_value: float = -10.0):
        super().__init__()
        self.K = block_size
        self.threshold = threshold
        self.feature_channels = feature_channels
        self.default_value = default_value
        
        # Learned zero-initialized embedding for pruned blocks
        self.zero_embedding = nn.Parameter(torch.zeros(1, feature_channels, self.K, self.K))

    def _block_gating(self, R: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Partition R into KxK blocks and apply max-pooling gating.
        Args:
            R: Routing map of shape (B, 1, HR, WR)
        Returns:
            mask: Macro-block mask of shape (B, 1, HR//K, WR//K)
            active_indices: List (per batch item) of 1D indices of active blocks.
        """
        B, C, HR, WR = R.shape
        # Ensure dimensions are divisible by K
        assert HR % self.K == 0 and WR % self.K == 0, f"R dims ({HR},{WR}) must be divisible by K ({self.K})"
        
        # Max-pooling gating to check if any token in KxK block exceeds threshold
        pooled_R = F.max_pool2d(R, kernel_size=self.K, stride=self.K)
        mask = (pooled_R > self.threshold).float()
        
        active_indices = []
        for b in range(B):
            # Find indices where mask == 1 for this batch item
            indices = mask[b, 0].nonzero(as_tuple=False)
            active_indices.append(indices)
            
        return mask, active_indices

    def _memory_gather(self, FS: torch.Tensor, active_indices: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Gather active KxK blocks from Student features.
        Args:
            FS: Student features of shape (B, C, H, W)
            active_indices: List of active block coordinates (y, x) per batch.
        Returns:
            List of compacted active tensors, each shape (NumActive, C, K, K)
        """
        B, C, H, W = FS.shape
        gathered_features = []
        for b in range(B):
            indices = active_indices[b]
            num_active = indices.shape[0]
            if num_active == 0:
                gathered_features.append(torch.empty((0, C, self.K, self.K), device=FS.device))
                continue
            
            # Extract blocks. For efficiency in a real implementation this would use unfold or custom CUDA kernel.
            # Here we simulate the gather using standard slicing/unfold.
            blocks = []
            for idx in indices:
                y, x = idx[0].item(), idx[1].item()
                y_start, y_end = y * self.K, (y + 1) * self.K
                x_start, x_end = x * self.K, (x + 1) * self.K
                blocks.append(FS[b:b+1, :, y_start:y_end, x_start:x_end])
            
            gathered = torch.cat(blocks, dim=0) # (NumActive, C, K, K)
            gathered_features.append(gathered)
            
        return gathered_features

    def _scatter_reconstruct(self, V_ca: List[torch.Tensor], active_indices: List[torch.Tensor], H: int, W: int) -> torch.Tensor:
        """
        Scatter modified active tokens back to their 2D positions.
        Pruned blocks are filled with zeros.
        Args:
            V_ca: List of processed active tensors per batch.
            active_indices: List of active block coordinates.
            H, W: Target dense grid dimensions.
        Returns:
            Dense tensor F_dense of shape (B, C_out, H, W)
        """
        B = len(V_ca)
        
        # Determine output channels from V_ca. If all V_ca are empty, fallback to 1
        C_out = 1
        device = V_ca[0].device if B > 0 else torch.device('cpu')
        
        for v in V_ca:
            if v.shape[0] > 0:
                C_out = v.shape[1]
                device = v.device
                break
                
        grid_H, grid_W = H // self.K, W // self.K
        
        # We need a mutable tensor to scatter into. 
        # Using self.default_value (e.g., -10.0 background logits) for pruned blocks.
        F_out = torch.full((B, grid_H, grid_W, C_out, self.K, self.K), self.default_value, device=device)
        
        for b in range(B):
            indices = active_indices[b]
            active_features = V_ca[b]
            for i, idx in enumerate(indices):
                y, x = idx[0].item(), idx[1].item()
                F_out[b, y, x] = active_features[i]
                
        F_out = F_out.permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C_out, H, W)
        return F_out

    def forward(self, FS: torch.Tensor, R: torch.Tensor, sparse_decoder_fn) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Execute the full block-sparse pipeline.
        Args:
            FS: Dense student features
            R: Predicted routing map
            sparse_decoder_fn: A callable that takes compacted features and applies sparse logic.
        Returns:
            F_dense: Reconstructed dense features.
            mask: The macro-block mask (for logging/visualization).
        """
        B, C, H, W = FS.shape
        
        # Phase 1: Block Gating
        mask, active_indices = self._block_gating(R)
        
        # Phase 2: Memory Gather
        V_active = self._memory_gather(FS, active_indices)
        
        # Phase 3: Sparse Decoder Execution
        V_ca = sparse_decoder_fn(V_active)
        
        # Phase 4: Scatter-Reconstruct
        F_dense = self._scatter_reconstruct(V_ca, active_indices, H, W)
        
        return F_dense, mask


class DummyTaskHead(nn.Module):
    """
    Dummy convolutional head to simulate a task-specific segmentation head.
    Can be used as the sparse_decoder_fn wrapper for CNN heads.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        
    def forward(self, V_active_list: List[torch.Tensor]) -> List[torch.Tensor]:
        V_out_list = []
        for V_active in V_active_list:
            if V_active.shape[0] == 0:
                V_out_list.append(torch.empty((0, self.conv[-1].out_channels, V_active.shape[2], V_active.shape[3]), device=V_active.device))
                continue
            # Apply task head to the compacted N_active blocks
            V_out = self.conv(V_active)
            V_out_list.append(V_out)
        return V_out_list
