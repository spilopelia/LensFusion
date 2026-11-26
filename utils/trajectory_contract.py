"""Mode-aware trajectory extraction for strong-lensing samplers.

Conditional samplers record only the variables they update.  This module turns
that sparse recorder output into an explicit physical-state view for plotting
and final-artifact generation while keeping inactive-variable gradients absent.
"""

from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import torch


TensorTransform = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class TwoFieldTrajectoryView:
    video_mode: str
    gradient_storage_mode: str
    source_x0hat: torch.Tensor
    convergence_x0hat: torch.Tensor
    y_hat: torch.Tensor
    source_x0y: Optional[torch.Tensor] = None
    source_xt: Optional[torch.Tensor] = None
    convergence_x0y: Optional[torch.Tensor] = None
    convergence_xt: Optional[torch.Tensor] = None
    source_z: Optional[torch.Tensor] = None
    convergence_z: Optional[torch.Tensor] = None
    source_grad_f: Optional[torch.Tensor] = None
    source_grad_l: Optional[torch.Tensor] = None
    convergence_grad_f: Optional[torch.Tensor] = None
    convergence_grad_l: Optional[torch.Tensor] = None
    source_grad: Optional[torch.Tensor] = None
    convergence_grad: Optional[torch.Tensor] = None


_VALID_INFERENCE_MODES = frozenset({"joint", "source_only", "lens_only"})
_VALID_SAMPLER_MODES = frozenset({"daps", "pnpdm", "dps"})


def _infer_gradient_storage_mode(tensor_data, value_data):
    dense_keys = {
        "source_grad_f",
        "source_grad_l",
        "convergence_grad_f",
        "convergence_grad_l",
        "lens_light_grad_f",
        "lens_light_grad_l",
        "source_grad",
        "convergence_grad",
        "lens_light_grad",
    }
    if any(key in tensor_data for key in dense_keys):
        return "full"
    if any(str(key).endswith(("_grad_f_rms", "_grad_l_rms")) for key in value_data):
        return "summary"
    return "off"


def _optional_active_gradient(tensor_data, key):
    value = tensor_data.get(key)
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"trajectory gradient series {key!r} must compile to a torch.Tensor")
    return value


def _require_tensor(
    tensor_data: Mapping[str, torch.Tensor],
    key: str,
    *,
    sampler_mode: str,
    inference_mode: str,
) -> torch.Tensor:
    value = tensor_data.get(key)
    if not torch.is_tensor(value):
        raise KeyError(
            f"{sampler_mode} {inference_mode} trajectory is missing required "
            f"active tensor key {key!r}"
        )
    return value


def _transform_required(
    tensor_data: Mapping[str, torch.Tensor],
    key: str,
    transform: TensorTransform,
    *,
    sampler_mode: str,
    inference_mode: str,
) -> torch.Tensor:
    return transform(
        _require_tensor(
            tensor_data,
            key,
            sampler_mode=sampler_mode,
            inference_mode=inference_mode,
        )
    )


def _repeat_fixed_state(
    state: torch.Tensor,
    *,
    time_steps: int,
    batch_size: int,
    component_name: str,
    reference: torch.Tensor,
) -> torch.Tensor:
    if not torch.is_tensor(state):
        raise TypeError(f"final {component_name} state must be a torch.Tensor")
    if state.ndim < 1:
        raise ValueError(
            f"final {component_name} state must include a batch dimension, "
            f"got shape {tuple(state.shape)}"
        )
    if int(state.shape[0]) != batch_size:
        raise ValueError(
            f"final {component_name} batch size {int(state.shape[0])} does not "
            f"match trajectory batch size {batch_size}"
        )
    state = state.detach().to(device=reference.device, dtype=reference.dtype)
    return state.unsqueeze(0).expand((time_steps,) + tuple(state.shape))


def _validate_time_batch(
    tensor: torch.Tensor,
    *,
    key: str,
    time_steps: int,
    batch_size: int,
) -> None:
    if tensor.ndim < 2:
        raise ValueError(
            f"trajectory tensor {key!r} must have time and batch dimensions, "
            f"got shape {tuple(tensor.shape)}"
        )
    if int(tensor.shape[0]) != time_steps or int(tensor.shape[1]) != batch_size:
        raise ValueError(
            f"trajectory tensor {key!r} has shape {tuple(tensor.shape)}; "
            f"expected time/batch dimensions ({time_steps}, {batch_size})"
        )


def build_two_field_trajectory_view(
    tensor_data: Mapping[str, torch.Tensor],
    *,
    sampler_mode: str,
    inference_mode: str,
    final_source: torch.Tensor,
    final_convergence: torch.Tensor,
    inv_source_transform: TensorTransform,
    inv_convergence_transform: TensorTransform,
) -> TwoFieldTrajectoryView:
    """Build a strict physical trajectory view for joint or conditional runs.

    Active variables must provide every sampler-specific recorder key.  An
    inactive conditional variable is represented by its final fixed physical
    state repeated across time.  Its auxiliary likelihood/prior states and
    gradients remain ``None`` so diagnostics cannot misrepresent it as updated.
    """

    sampler_mode = str(sampler_mode).strip().lower()
    inference_mode = str(inference_mode).strip().lower()
    if sampler_mode not in _VALID_SAMPLER_MODES:
        raise ValueError(
            f"unsupported sampler_mode {sampler_mode!r}; expected one of "
            f"{sorted(_VALID_SAMPLER_MODES)}"
        )
    if inference_mode not in _VALID_INFERENCE_MODES:
        raise ValueError(
            f"unsupported inference_mode {inference_mode!r}; expected one of "
            f"{sorted(_VALID_INFERENCE_MODES)}"
        )

    y_hat = _require_tensor(
        tensor_data,
        "y_hat",
        sampler_mode=sampler_mode,
        inference_mode=inference_mode,
    )
    if y_hat.ndim < 2:
        raise ValueError(
            f"trajectory tensor 'y_hat' must have time and batch dimensions, "
            f"got shape {tuple(y_hat.shape)}"
        )
    time_steps = int(y_hat.shape[0])
    batch_size = int(y_hat.shape[1])

    source_active = inference_mode in {"joint", "source_only"}
    convergence_active = inference_mode in {"joint", "lens_only"}

    if source_active:
        source_x0hat = _transform_required(
            tensor_data,
            "x0hat_source",
            inv_source_transform,
            sampler_mode=sampler_mode,
            inference_mode=inference_mode,
        )
    else:
        source_x0hat = _repeat_fixed_state(
            final_source,
            time_steps=time_steps,
            batch_size=batch_size,
            component_name="source",
            reference=y_hat,
        )

    if convergence_active:
        convergence_x0hat = _transform_required(
            tensor_data,
            "x0hat_kappa",
            inv_convergence_transform,
            sampler_mode=sampler_mode,
            inference_mode=inference_mode,
        )
    else:
        convergence_x0hat = _repeat_fixed_state(
            final_convergence,
            time_steps=time_steps,
            batch_size=batch_size,
            component_name="convergence",
            reference=y_hat,
        )

    _validate_time_batch(
        source_x0hat,
        key="source_x0hat",
        time_steps=time_steps,
        batch_size=batch_size,
    )
    _validate_time_batch(
        convergence_x0hat,
        key="convergence_x0hat",
        time_steps=time_steps,
        batch_size=batch_size,
    )

    kwargs = {
        "video_mode": sampler_mode,
        "gradient_storage_mode": _infer_gradient_storage_mode(tensor_data, {}),
        "source_x0hat": source_x0hat,
        "convergence_x0hat": convergence_x0hat,
        "y_hat": y_hat,
    }

    if sampler_mode == "daps":
        if source_active:
            kwargs.update(
                source_x0y=_transform_required(
                    tensor_data,
                    "x0y_source",
                    inv_source_transform,
                    sampler_mode=sampler_mode,
                    inference_mode=inference_mode,
                ),
                source_xt=_transform_required(
                    tensor_data,
                    "xt_source",
                    inv_source_transform,
                    sampler_mode=sampler_mode,
                    inference_mode=inference_mode,
                ),
                source_grad_f=_optional_active_gradient(tensor_data, "source_grad_f"),
                source_grad_l=_optional_active_gradient(tensor_data, "source_grad_l"),
            )
        if convergence_active:
            kwargs.update(
                convergence_x0y=_transform_required(
                    tensor_data,
                    "x0y_kappa",
                    inv_convergence_transform,
                    sampler_mode=sampler_mode,
                    inference_mode=inference_mode,
                ),
                convergence_xt=_transform_required(
                    tensor_data,
                    "xt_kappa",
                    inv_convergence_transform,
                    sampler_mode=sampler_mode,
                    inference_mode=inference_mode,
                ),
                convergence_grad_f=_optional_active_gradient(tensor_data, "convergence_grad_f"),
                convergence_grad_l=_optional_active_gradient(tensor_data, "convergence_grad_l"),
            )
    elif sampler_mode == "pnpdm":
        if source_active:
            kwargs.update(
                source_z=_transform_required(
                    tensor_data,
                    "z_source",
                    inv_source_transform,
                    sampler_mode=sampler_mode,
                    inference_mode=inference_mode,
                ),
                source_grad_f=_optional_active_gradient(tensor_data, "source_grad_f"),
                source_grad_l=_optional_active_gradient(tensor_data, "source_grad_l"),
            )
        if convergence_active:
            kwargs.update(
                convergence_z=_transform_required(
                    tensor_data,
                    "z_kappa",
                    inv_convergence_transform,
                    sampler_mode=sampler_mode,
                    inference_mode=inference_mode,
                ),
                convergence_grad_f=_optional_active_gradient(tensor_data, "convergence_grad_f"),
                convergence_grad_l=_optional_active_gradient(tensor_data, "convergence_grad_l"),
            )
    else:  # dps
        if source_active:
            kwargs.update(
                source_xt=_transform_required(
                    tensor_data,
                    "xt_source",
                    inv_source_transform,
                    sampler_mode=sampler_mode,
                    inference_mode=inference_mode,
                ),
                source_grad=_optional_active_gradient(tensor_data, "source_grad"),
            )
        if convergence_active:
            kwargs.update(
                convergence_xt=_transform_required(
                    tensor_data,
                    "xt_kappa",
                    inv_convergence_transform,
                    sampler_mode=sampler_mode,
                    inference_mode=inference_mode,
                ),
                convergence_grad=_optional_active_gradient(tensor_data, "convergence_grad"),
            )

    for key, value in kwargs.items():
        if key in {"video_mode", "gradient_storage_mode"} or value is None or key == "y_hat":
            continue
        _validate_time_batch(
            value,
            key=key,
            time_steps=time_steps,
            batch_size=batch_size,
        )

    return TwoFieldTrajectoryView(**kwargs)


@dataclass(frozen=True)
class SemanticComponentTrajectory:
    """One semantic latent branch in prior/endpoint/downstream coordinates."""

    prior: Optional[torch.Tensor]
    endpoint: Optional[torch.Tensor]
    propagated: Optional[torch.Tensor]


@dataclass(frozen=True)
class LikelihoodTrajectory:
    """Recorded measurement-plane identities, never reconstructed from latents."""

    endpoint_total_image: torch.Tensor
    endpoint_source_image: torch.Tensor
    endpoint_lens_image: torch.Tensor
    prior_total_image: Optional[torch.Tensor]
    prior_source_image: Optional[torch.Tensor]
    prior_lens_image: Optional[torch.Tensor]
    display_total_image: torch.Tensor
    display_source_image: torch.Tensor
    display_lens_image: torch.Tensor


@dataclass(frozen=True)
class AmplitudeTrajectory:
    source: Optional[torch.Tensor]
    lens: Optional[torch.Tensor]
    source_pre: Optional[torch.Tensor]
    lens_pre: Optional[torch.Tensor]
    source_post: Optional[torch.Tensor]
    lens_post: Optional[torch.Tensor]


@dataclass(frozen=True)
class EndpointProvenanceTrajectory:
    """Numeric endpoint ownership series: 1=external, 0=latent."""

    lens_external: Optional[torch.Tensor]


@dataclass(frozen=True)
class StrongLensingTrajectoryView:
    """Canonical interpretation of a compiled strong-lensing trajectory.

    Semantic lens-light states and physical likelihood products intentionally
    live in separate namespaces.  In particular, the likelihood lens image is
    always the recorded total prediction minus its recorded source component;
    it is never inferred by rendering or scaling the displayed semantic lens
    latent.
    """

    video_mode: str
    gradient_storage_mode: str
    source: SemanticComponentTrajectory
    convergence: SemanticComponentTrajectory
    lens_light: SemanticComponentTrajectory
    likelihood: LikelihoodTrajectory
    amplitude: AmplitudeTrajectory
    provenance: EndpointProvenanceTrajectory
    source_grad_f: Optional[torch.Tensor] = None
    source_grad_l: Optional[torch.Tensor] = None
    convergence_grad_f: Optional[torch.Tensor] = None
    convergence_grad_l: Optional[torch.Tensor] = None
    lens_light_grad_f: Optional[torch.Tensor] = None
    lens_light_grad_l: Optional[torch.Tensor] = None
    source_grad: Optional[torch.Tensor] = None
    convergence_grad: Optional[torch.Tensor] = None
    lens_light_grad: Optional[torch.Tensor] = None

    # Narrow convenience properties keep call sites readable while all
    # interpretation remains centralized in this class/builder.
    @property
    def source_x0hat(self):
        return self.source.prior if self.video_mode == "daps" else self.source.propagated

    @property
    def convergence_x0hat(self):
        return self.convergence.prior if self.video_mode == "daps" else self.convergence.propagated

    @property
    def lens_light_x0hat(self):
        return self.lens_light.prior if self.video_mode == "daps" else self.lens_light.propagated

    @property
    def source_x0y(self):
        return self.source.endpoint if self.video_mode == "daps" else None

    @property
    def convergence_x0y(self):
        return self.convergence.endpoint if self.video_mode == "daps" else None

    @property
    def lens_light_x0y(self):
        return self.lens_light.endpoint if self.video_mode == "daps" else None

    @property
    def source_xt(self):
        return self.source.propagated if self.video_mode in {"daps", "dps"} else None

    @property
    def convergence_xt(self):
        return self.convergence.propagated if self.video_mode in {"daps", "dps"} else None

    @property
    def lens_light_xt(self):
        return self.lens_light.propagated if self.video_mode in {"daps", "dps"} else None

    @property
    def source_z(self):
        return self.source.endpoint if self.video_mode == "pnpdm" else None

    @property
    def convergence_z(self):
        return self.convergence.endpoint if self.video_mode == "pnpdm" else None

    @property
    def lens_light_z(self):
        return self.lens_light.endpoint if self.video_mode == "pnpdm" else None

    @property
    def y_hat(self):
        return self.likelihood.display_total_image


def _optional_transformed(tensor_data, key, transform):
    value = tensor_data.get(key)
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"trajectory tensor {key!r} must compile to a torch.Tensor")
    return transform(value)


def _optional_tensor(mapping, key):
    value = mapping.get(key)
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"trajectory series {key!r} must compile to a torch.Tensor")
    return value


def _optional_series(tensor_data, value_data, key):
    """Return one compiled trajectory series regardless of scalar storage class."""
    in_tensor = key in tensor_data
    in_value = key in value_data
    if in_tensor and in_value:
        raise ValueError(f"trajectory series {key!r} is duplicated in tensor_data and value_data")
    mapping = tensor_data if in_tensor else value_data
    return _optional_tensor(mapping, key) if key in mapping else None


def _measurement_identity(total, source, *, label):
    if not torch.is_tensor(total) or not torch.is_tensor(source):
        raise KeyError(f"trajectory is missing recorded total/source measurement identity for {label}")
    if tuple(total.shape) != tuple(source.shape):
        raise ValueError(
            f"trajectory {label} total/source measurement shapes differ: "
            f"{tuple(total.shape)} vs {tuple(source.shape)}"
        )
    return total, source, total - source


def build_strong_lensing_trajectory_view(
    tensor_data: Mapping[str, torch.Tensor],
    value_data: Mapping[str, torch.Tensor],
    *,
    sampler_mode: str,
    inference_mode: str,
    final_source: torch.Tensor,
    final_convergence: torch.Tensor,
    final_lens_light: Optional[torch.Tensor],
    inv_source_transform: TensorTransform,
    inv_convergence_transform: TensorTransform,
    inv_lens_light_transform: TensorTransform,
) -> StrongLensingTrajectoryView:
    """Build the authoritative semantic/likelihood/amplitude trajectory view."""

    sampler_mode = str(sampler_mode).strip().lower()
    base = build_two_field_trajectory_view(
        tensor_data,
        sampler_mode=sampler_mode,
        inference_mode=inference_mode,
        final_source=final_source,
        final_convergence=final_convergence,
        inv_source_transform=inv_source_transform,
        inv_convergence_transform=inv_convergence_transform,
    )

    has_lens = final_lens_light is not None or any(
        key in tensor_data
        for key in ("x0hat_lens_light", "x0y_lens_light", "z_lens_light", "x_lens_light")
    )
    if sampler_mode == "daps":
        source_state = SemanticComponentTrajectory(
            prior=base.source_x0hat,
            endpoint=base.source_x0y,
            propagated=base.source_xt,
        )
        conv_state = SemanticComponentTrajectory(
            prior=base.convergence_x0hat,
            endpoint=base.convergence_x0y,
            propagated=base.convergence_xt,
        )
        lens_state = SemanticComponentTrajectory(
            prior=_optional_transformed(tensor_data, "x0hat_lens_light", inv_lens_light_transform),
            endpoint=_optional_transformed(tensor_data, "x0y_lens_light", inv_lens_light_transform),
            propagated=_optional_transformed(tensor_data, "xt_lens_light", inv_lens_light_transform),
        )
        endpoint = _measurement_identity(
            _require_tensor(tensor_data, "y_hat_x0y", sampler_mode=sampler_mode, inference_mode=inference_mode),
            _require_tensor(tensor_data, "y_hat_source_only_x0y", sampler_mode=sampler_mode, inference_mode=inference_mode),
            label="DAPS endpoint",
        )
        prior = _measurement_identity(
            _require_tensor(tensor_data, "y_hat_x0hat", sampler_mode=sampler_mode, inference_mode=inference_mode),
            _require_tensor(tensor_data, "y_hat_source_only_x0hat", sampler_mode=sampler_mode, inference_mode=inference_mode),
            label="DAPS prior",
        )
        display = endpoint
    elif sampler_mode == "pnpdm":
        source_state = SemanticComponentTrajectory(
            prior=None,
            endpoint=base.source_z,
            propagated=base.source_x0hat,
        )
        conv_state = SemanticComponentTrajectory(
            prior=None,
            endpoint=base.convergence_z,
            propagated=base.convergence_x0hat,
        )
        lens_prior = _optional_transformed(tensor_data, "x_lens_light", inv_lens_light_transform)
        lens_endpoint = _optional_transformed(tensor_data, "z_lens_light", inv_lens_light_transform)
        lens_propagated = _optional_transformed(tensor_data, "x0hat_lens_light", inv_lens_light_transform)
        if has_lens and lens_prior is None:
            raise KeyError(
                "PnP-DM lens-light trajectory is missing required entering prior-side 'x_lens_light'"
            )
        lens_state = SemanticComponentTrajectory(
            prior=lens_prior,
            endpoint=lens_endpoint,
            propagated=lens_propagated,
        )
        endpoint = _measurement_identity(
            _require_tensor(tensor_data, "y_hat_z", sampler_mode=sampler_mode, inference_mode=inference_mode),
            _require_tensor(tensor_data, "y_hat_source_only_z", sampler_mode=sampler_mode, inference_mode=inference_mode),
            label="PnP-DM endpoint",
        )
        prior = _measurement_identity(
            _require_tensor(tensor_data, "y_hat_x", sampler_mode=sampler_mode, inference_mode=inference_mode),
            _require_tensor(tensor_data, "y_hat_source_only_x", sampler_mode=sampler_mode, inference_mode=inference_mode),
            label="PnP-DM downstream prior",
        )
        # Existing videos use x as the main PnP-DM panel and z as the auxiliary
        # likelihood panel.  Keep that display ordering while exposing z as the
        # authoritative likelihood endpoint above.
        display = prior
    else:
        source_state = SemanticComponentTrajectory(
            prior=base.source_x0hat,
            endpoint=None,
            propagated=base.source_xt,
        )
        conv_state = SemanticComponentTrajectory(
            prior=base.convergence_x0hat,
            endpoint=None,
            propagated=base.convergence_xt,
        )
        lens_state = SemanticComponentTrajectory(
            prior=_optional_transformed(tensor_data, "x0hat_lens_light", inv_lens_light_transform),
            endpoint=None,
            propagated=_optional_transformed(tensor_data, "xt_lens_light", inv_lens_light_transform),
        )
        total = _require_tensor(tensor_data, "y_hat", sampler_mode=sampler_mode, inference_mode=inference_mode)
        source = _optional_tensor(tensor_data, "y_hat_source_only")
        if source is None:
            source = torch.zeros_like(total)
        endpoint = _measurement_identity(total, source, label="DPS")
        prior = (None, None, None)
        display = endpoint

    if has_lens and lens_state.propagated is None and sampler_mode != "daps":
        raise KeyError(f"{sampler_mode} lens-light trajectory is missing propagated semantic lens state")
    if has_lens and sampler_mode == "daps" and (lens_state.prior is None or lens_state.endpoint is None):
        raise KeyError("DAPS lens-light trajectory is missing prior/endpoint semantic states")

    amp = AmplitudeTrajectory(
        source=_optional_series(tensor_data, value_data, "amp_a"),
        lens=_optional_series(tensor_data, value_data, "amp_b"),
        source_pre=_optional_series(tensor_data, value_data, "amp_pre_a"),
        lens_pre=_optional_series(tensor_data, value_data, "amp_pre_b"),
        source_post=_optional_series(tensor_data, value_data, "amp_post_a"),
        lens_post=_optional_series(tensor_data, value_data, "amp_post_b"),
    )
    provenance_value = value_data.get("lens_light_likelihood_external")
    if provenance_value is not None and not torch.is_tensor(provenance_value):
        raise TypeError("lens_light_likelihood_external must compile to a tensor")

    return StrongLensingTrajectoryView(
        video_mode=base.video_mode,
        gradient_storage_mode=_infer_gradient_storage_mode(tensor_data, value_data),
        source=source_state,
        convergence=conv_state,
        lens_light=lens_state,
        likelihood=LikelihoodTrajectory(
            endpoint_total_image=endpoint[0],
            endpoint_source_image=endpoint[1],
            endpoint_lens_image=endpoint[2],
            prior_total_image=prior[0],
            prior_source_image=prior[1],
            prior_lens_image=prior[2],
            display_total_image=display[0],
            display_source_image=display[1],
            display_lens_image=display[2],
        ),
        amplitude=amp,
        provenance=EndpointProvenanceTrajectory(lens_external=provenance_value),
        source_grad_f=_optional_tensor(tensor_data, "source_grad_f"),
        source_grad_l=_optional_tensor(tensor_data, "source_grad_l"),
        convergence_grad_f=_optional_tensor(tensor_data, "convergence_grad_f"),
        convergence_grad_l=_optional_tensor(tensor_data, "convergence_grad_l"),
        lens_light_grad_f=_optional_tensor(tensor_data, "lens_light_grad_f"),
        lens_light_grad_l=_optional_tensor(tensor_data, "lens_light_grad_l"),
        source_grad=_optional_tensor(tensor_data, "source_grad"),
        convergence_grad=_optional_tensor(tensor_data, "convergence_grad"),
        lens_light_grad=_optional_tensor(tensor_data, "lens_light_grad"),
    )
