"""Weight storage for the Windows PI05 CUDA path on 6 GiB GPUs."""

import torch
from torch import nn
from torch.nn import functional as F


class Int8WeightLinear(nn.Module):
    """Store a linear layer as row-wise INT8 and reconstruct its weight for GEMM."""

    def __init__(self, linear: nn.Linear, weight: torch.Tensor, device: str) -> None:
        super().__init__()
        self.bias = linear.bias
        self.dtype = linear.weight.dtype
        weight = weight.to(device="cpu", dtype=torch.float32, copy=True)
        scales = weight.abs().amax(dim=1, keepdim=True).clamp_min_(1e-8) / 127
        self.register_buffer(
            "packed", weight.div_(scales).round_().clamp_(-127, 127).to(device, torch.int8)
        )
        self.register_buffer("scales", scales.to(device, self.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.packed.to(self.dtype).mul_(self.scales)
        return F.linear(x, weight, self.bias)


def configure_bf16_vision(model: nn.Module) -> None:
    """Keep the vision encoder and projector in BF16 for the compact CUDA path."""
    paligemma = model.paligemma_with_expert.paligemma.model
    paligemma.vision_tower.to(dtype=torch.bfloat16)
    paligemma.multi_modal_projector.to(dtype=torch.bfloat16)

    def cast_pixels(_module, args):
        return (args[0].to(torch.bfloat16), *args[1:])

    paligemma.vision_tower.register_forward_pre_hook(cast_pixels)
