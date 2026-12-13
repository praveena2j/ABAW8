"""Try both fusion blocks from https://github.com/praveena2j/ABAW8.

Place this script in the repository root and run python quickstart_fusion.py
with PyTorch installed. Uses random feature tensors and untrained models.
Checks the interface and gradients only. No dataset, checkpoint or GPU needed.
"""

import os

if __name__ == "__main__":
    # The original constructors automatically use CUDA when available.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from models.GRJCA import GRJCA_cam
from models.HGRJCA import HGRJCA_cam


def check_fusion(block_class):
    torch.manual_seed(42)
    model = block_class().cpu().eval()

    # Aligned features, ordered as batch, time, channels.
    # DenseCoAttn uses two Linear(300, 300) layers along the time axis.
    video = torch.randn(2, 300, 256, requires_grad=True)
    audio = torch.randn(2, 300, 128, requires_grad=True)
    fused = model(video, audio)
    if fused.shape != (2, 300, 384) or not torch.isfinite(fused).all():
        raise RuntimeError(f"Unexpected output from {block_class.__name__}")

    # Test whether a downstream loss can pass gradients to both inputs.
    fused.square().mean().backward()
    for name, features in (("video", video), ("audio", audio)):
        grad = features.grad
        if grad is None or not torch.isfinite(grad).all() or not grad.any():
            raise RuntimeError(f"Missing or invalid {name} gradient")
    print(f"{block_class.__name__} | output {tuple(fused.shape)} | both gradients OK")


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__} | CPU | synthetic inputs")
    for block in (GRJCA_cam, HGRJCA_cam):
        check_fusion(block)
