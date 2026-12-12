"""One device policy for model training, validation, and checkpoint inference."""
import torch


def require_cuda(device=None):
    """Resolve a CUDA device or fail explicitly; never fall back to CPU."""
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("CUDA is required for model computation; CPU devices are not supported.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required, but PyTorch cannot access a CUDA GPU. "
            "Check your NVIDIA driver and CUDA-enabled PyTorch installation."
        )
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {device} is unavailable.")
    return device
