import time
try:
    import psutil
except ImportError:
    psutil = None
import torch
from contextlib import contextmanager
import warnings

class ModelProfiler:
    """
    Profiles time, CPU, and GPU utilization for models.
    """
    def __init__(self, device: torch.device):
        self.device = device
        self.history = []

    @contextmanager
    def profile(self, operation_name: str):
        """Context manager to profile a block of code."""
        # Synchronize GPU if using CUDA
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            
        start_time = time.perf_counter()
        
        # CPU Memory
        start_cpu_mem = 0
        if psutil is not None:
            process = psutil.Process()
            start_cpu_mem = process.memory_info().rss / (1024 * 1024) # MB
        
        # GPU Memory
        start_gpu_mem = 0
        if self.device.type == 'cuda':
            start_gpu_mem = torch.cuda.memory_allocated(self.device) / (1024 * 1024)
            
        try:
            yield
        finally:
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
                
            end_time = time.perf_counter()
            end_cpu_mem = 0
            if psutil is not None:
                end_cpu_mem = process.memory_info().rss / (1024 * 1024)
            
            end_gpu_mem = 0
            if self.device.type == 'cuda':
                end_gpu_mem = torch.cuda.memory_allocated(self.device) / (1024 * 1024)
                
            metrics = {
                'operation': operation_name,
                'latency_ms': (end_time - start_time) * 1000.0,
                'cpu_mem_delta_mb': end_cpu_mem - start_cpu_mem,
                'gpu_mem_delta_mb': end_gpu_mem - start_gpu_mem
            }
            self.history.append(metrics)

    def print_summary(self):
        """Prints a summary of all profiled operations."""
        print("-" * 60)
        print(f"{'Operation':<20} | {'Latency (ms)':<12} | {'CPU Mem (Delta MB)':<15} | {'GPU Mem (Delta MB)':<15}")
        print("-" * 60)
        for m in self.history:
            print(f"{m['operation']:<20} | {m['latency_ms']:<12.2f} | {m['cpu_mem_delta_mb']:<15.2f} | {m['gpu_mem_delta_mb']:<15.2f}")
        print("-" * 60)


def profile_model_execution(model: torch.nn.Module, inputs: torch.Tensor, device: torch.device, num_warmup: int = 5, num_iters: int = 10):
    """
    Utility function to profile a model's forward pass latency.
    """
    model.eval()
    model.to(device)
    inputs = inputs.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(inputs)
            
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_iters):
            _ = model(inputs)
            
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        
    end = time.perf_counter()
    
    avg_latency_ms = ((end - start) / num_iters) * 1000.0
    print(f"[{model.__class__.__name__}] Average Latency over {num_iters} iterations: {avg_latency_ms:.2f} ms")
    return avg_latency_ms
