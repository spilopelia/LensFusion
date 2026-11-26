import torch
import numpy as np


def _soft_power_inverse_torch(y, gamma):
    gamma = float(gamma)
    if gamma <= 0.0:
        raise ValueError(f"soft_power decompression requires gamma > 0, got {gamma}")
    return torch.clamp(y, min=0.0).pow(1.0 / gamma)


def _soft_power_inverse_np(y, gamma):
    gamma = float(gamma)
    if gamma <= 0.0:
        raise ValueError(f"soft_power decompression requires gamma > 0, got {gamma}")
    return np.power(np.clip(y, a_min=0.0, a_max=None), 1.0 / gamma)

# Inference-time inverse transforms for latents compressed during training.
# Clipping is intentionally not encoded in these functions; use
# task.operator.latent_mappings.<latent>.clip_min/clip_max explicitly.
_DECOMPRESSION_FUNCS = {
    'linear': lambda y, s: y * s,
    'arcsinh': lambda y, s: s * torch.sinh(y),
    'soft_power': _soft_power_inverse_torch,
}

_DECOMPRESSION_FUNCS_NP = {
    'linear': lambda y, s: y * s,
    'arcsinh': lambda y, s: s * np.sinh(y),
    'soft_power': _soft_power_inverse_np,
}
