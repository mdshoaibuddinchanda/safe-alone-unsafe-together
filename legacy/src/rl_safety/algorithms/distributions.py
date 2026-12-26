"""Numerically stable bounded-action distribution calculations."""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import roots_hermitenorm


_GH_NODES_NP, _GH_WEIGHTS_NP = roots_hermitenorm(512)
_GH_WEIGHTS_NP = _GH_WEIGHTS_NP / np.sqrt(2.0 * np.pi)


def tanh_log_abs_det_jacobian(latents: torch.Tensor) -> torch.Tensor:
    """Stable log |d tanh(z) / dz|, including float32-saturated latents."""
    return 2.0 * (np.log(2.0) - latents - torch.nn.functional.softplus(-2.0 * latents))


def bounded_tanh_normal_action_sd(mean: torch.Tensor, log_std: torch.Tensor) -> float:
    """Deterministically integrate SD(tanh(N(mean, std²))) by 512-point GH.

    This diagnostic is computed over normalized policy actions. The relatively
    high fixed order handles the broadest configured standard deviation much
    better than low-order quadrature; reference fixtures guard that endpoint.
    """
    nodes = torch.as_tensor(_GH_NODES_NP, dtype=mean.dtype, device=mean.device)
    weights = torch.as_tensor(_GH_WEIGHTS_NP, dtype=mean.dtype, device=mean.device)
    std = log_std.clamp(-20, 2).exp()
    values = torch.tanh(mean.unsqueeze(-1) + std.unsqueeze(-1) * nodes)
    expected = torch.sum(values * weights, dim=-1)
    second_moment = torch.sum(values.square() * weights, dim=-1)
    variance = torch.clamp(second_moment - expected.square(), min=0.0)
    return float(torch.sqrt(variance).mean().item())
