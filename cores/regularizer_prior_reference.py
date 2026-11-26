"""Auxiliary diffusion-prior references used by production regularizers.

The helpers in this module deliberately keep reference construction outside the
regularizer classes: the sampler owns stochastic prior calls, the operator owns
physical rendering/state attachment, and regularizers consume detached image
references only.
"""
from __future__ import annotations

import torch

from utils.reproducibility import derive_auxiliary_seed
from utils.runtime_profiler import profiled_call


def prepare_fixed_sigma_prior_lens_reference(
    owner,
    *,
    operator,
    prior_adapter,
    reference_state,
    outer_iter,
    regularizer_ratio,
    base_seed,
    reference_outer_iter=None,
):
    """Build one detached likelihood->noise->prior lens-light radial reference.

    The auxiliary RNG is purpose-derived and therefore does not consume the
    production DAPS/PnPDM random stream. The denoised output is used only as
    regularizer reference state; no semantic inference variable is replaced.
    """
    request_fn = getattr(
        operator, "fixed_sigma_prior_lens_light_reference_request", None
    )
    if not callable(request_fn):
        return None
    request = request_fn(stage="daps", ratio=float(regularizer_ratio))
    if request is None:
        return None
    if prior_adapter.mode != "coupled":
        raise ValueError(
            "fixed_sigma_prior_lens_light baseline currently requires prior.mode='coupled'"
        )
    if prior_adapter.coupled_input_mode != "joint":
        raise ValueError(
            "fixed_sigma_prior_lens_light baseline requires a joint coupled-prior input view"
        )
    if (
        reference_state.get("convergence", None) is None
        or reference_state.get("lens_light", None) is None
    ):
        raise ValueError(
            "fixed_sigma_prior_lens_light baseline requires convergence and lens_light likelihood state"
        )

    sigma = float(request["sigma"])
    noise_scale = float(request["noise_scale"])
    seed = derive_auxiliary_seed(
        int(base_seed), "fixed_sigma_prior_lens_light_reference", int(outer_iter)
    )
    conv = reference_state["convergence"].detach()
    light = reference_state["lens_light"].detach()
    if conv.device != light.device:
        raise ValueError(
            "fixed-sigma prior reference requires convergence and lens_light on the same device"
        )
    generator = torch.Generator(device=conv.device)
    generator.manual_seed(int(seed))

    def _noise_like(tensor):
        return torch.randn(
            tensor.shape,
            dtype=tensor.dtype,
            device=tensor.device,
            generator=generator,
        )

    noisy_state = {
        "convergence": conv + sigma * noise_scale * _noise_like(conv),
        "lens_light": light + sigma * noise_scale * _noise_like(light),
    }
    with torch.no_grad():
        denoised = profiled_call(
            owner,
            "regularizer_reference_prior_denoise",
            prior_adapter.denoise_lens,
            noisy_state,
            sigma,
        )
        reference_image = operator.lens_light_semantic_to_image_grid(
            denoised["lens_light"]
        )
    operator.set_fixed_sigma_prior_lens_light_reference(
        reference_image,
        sigma=sigma,
        noise_scale=noise_scale,
        outer_iter=int(outer_iter),
        reference_outer_iter=reference_outer_iter,
    )
    return {
        "sigma": sigma,
        "noise_scale": noise_scale,
        "seed": int(seed),
        "outer_iter": int(outer_iter),
        "reference_outer_iter": (
            None if reference_outer_iter is None else int(reference_outer_iter)
        ),
    }
