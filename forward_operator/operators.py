from abc import ABC, abstractmethod
from dataclasses import replace
from contextlib import nullcontext
from typing import Optional
from .resizer import Resizer
import torch.nn.functional as F
from .fastmri_utils import fft2c_new
from .physical_model import PhysicalModel
from .geometry import SourceGridCenter, StrongLensingGeometry
from .source_planes import SourcePlaneGeometry
from .latent_mappings import (
    LatentMappingSpec,
    apply_inverse_latent_mapping,
    build_inv_latent_transforms_from_operator_config,
    latent_mapping_specs_to_dict,
    parse_operator_latent_mappings,
)
from .center_utils import resolve_center_yx, normalize_center_mode
from .masking import (
    LensLightCenterGradientMaskSpec,
    ObservationCenterSpec,
    collect_operator_mask_requirements,
)
from .lensed_source_masks import (
    LensedSourceMaskBundle,
    LensedSourceMaskConfig,
    validate_lensed_source_mask_bundle,
)
from .amplitude_utils import measurement_peak, measurement_peak_with_location, measurement_peak_mask
from .amplitude_config import AmplitudeInitConfig, LensLightMGEConfig, parse_amplitudes
from .source_amplitude_reference import resolve_arc_intensity_source_amplitude_reference
from .likelihoods import (
    evaluate_data_energy,
    model_dependent_variance,
    reference_variance_like,
)
from utils.pixel_validity import broadcast_valid_pixel_mask
from utils.diagnostic_artifacts import DiagnosticArtifactRegistry, fingerprint_payload
from utils.runtime_profiler import runtime_section, profile_mge_preparation
from utils.postprocess_guard import run_nonfatal_postprocess
from utils.regularizer_diagnostics import (
    render_central_exclusion_spatial_diagnostic,
    render_lens_light_radial_baseline_diagnostic,
    render_lens_light_pointwise_baseline_diagnostic,
    render_radial_regularizer_geometry,
    render_source_forbidden_flux_diagnostic,
    render_spatial_regularizer_diagnostic,
    render_two_anchor_mge_geometry,
)

from .lens_light_fit_mask import select_foreground_light_fit_mask, validate_core_admission_mode
from .lens_light_geometry import CANONICAL_LENS_LIGHT_PA_CONVENTION
from .lens_light_regularizer_mge import (
    array_sha256,
    central_smoothed_light_peak_yx,
    fit_two_anchor_profile,
    load_cached_profile,
    load_cached_profile_by_key,
    profile_cache_key,
    profile_fit_metadata,
    save_cached_profile,
)
from .lens_light_mge import (
    minimum_mge_fit_pixels,
    AMPLITUDE_REFERENCE_POLICY,
    compact_lens_light_mge_result,
    fit_elliptical_lens_light_mge,
    lens_light_mge_cache_key,
    load_persistent_lens_light_mge_result,
    materialize_lens_light_mge_diagnostic,
    resolve_lens_light_amplitude_reference,
    resolve_mge_amplitude_interval,
    save_lens_light_amplitude_diagnostic,
    save_persistent_lens_light_mge_result,
)

import torch
import torch.nn as nn
import scipy
import numpy as np
import yaml
import warnings
import math
import time
from pathlib import Path
from torch.autograd import grad

DTYPE = torch.float32

__OPERATOR__ = {}


def register_operator(name: str):
    def wrapper(cls):
        if __OPERATOR__.get(name, None):
            if __OPERATOR__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __OPERATOR__[name] = cls
        cls.name = name
        return cls
    return wrapper


def get_operator(name: str, **kwargs):
    if __OPERATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __OPERATOR__[name](**kwargs)




class Operator(ABC):
    """
    Abstract base class for operators in diffusion processes.

    Attributes:
        sigma (float): Standard deviation of measurement noise.
    """
    def __init__(self, sigma=0.05):
        """
        Initializes the operator with a noise standard deviation.

        Args:
            sigma (float, optional): Measurement noise level. Defaults to 0.05.
        """
        self.sigma = sigma

    @staticmethod
    def _sigma_like(ref: torch.Tensor, sigma):
        sigma_t = torch.as_tensor(sigma, dtype=ref.dtype, device=ref.device)
        if sigma_t.ndim == 0 or sigma_t.numel() == 1:
            return sigma_t.reshape(1, 1, 1, 1)
        B, C = ref.shape[:2]
        flat = sigma_t.reshape(-1)
        if flat.numel() == C:
            return flat.view(1, C, 1, 1)
        if flat.numel() == B:
            return flat.view(B, 1, 1, 1)
        if flat.numel() == B * C:
            return flat.view(B, C, 1, 1)
        if sigma_t.ndim == ref.ndim:
            return sigma_t
        raise ValueError(f"sigma with shape {tuple(sigma_t.shape)} is not broadcastable to measurement shape {tuple(ref.shape)}")

    @abstractmethod
    def __call__(self, x):
        """
        Abstract method: apply operator to input data.

        Args:
            x (torch.Tensor): Input data tensor.

        Returns:
            torch.Tensor: Output after applying the operator.
        """
        pass

    def measure(self, x, operator=True, return_sigma=False):
        """
        Measures input data by applying the operator and adding Gaussian noise.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Noisy measurement result.
        """
        if operator:
            y0 = self(x)
        else:
            y0 = x
        sigma = self._sigma_like(y0, getattr(self, "sigma", 0.0))
        if return_sigma:
            return y0 + sigma * torch.randn_like(y0), sigma
        return y0 + sigma * torch.randn_like(y0)

    def loss(self, x, y):
        """
        Computes squared-error loss between operator output and observed data.

        Args:
            x (torch.Tensor): Input data tensor.
            y (torch.Tensor): Observed measurement tensor.

        Returns:
            torch.Tensor: Loss values (one per sample).
        """
        return ((self(x) - y) ** 2).flatten(1).sum(-1)

    def gradient(self, x, y, return_loss=False):
        """
        Computes gradient of the loss with respect to input x.

        Args:
            x (torch.Tensor): Input tensor requiring gradient.
            y (torch.Tensor): Observed measurements.
            return_loss (bool, optional): If True, returns both gradient and loss. Defaults to False.

        Returns:
            torch.Tensor or tuple: Gradient tensor (and optionally the loss value).
        """
        x_tmp = x.clone().detach().requires_grad_(True)
        loss = self.loss(x_tmp, y).sum()
        x_grad = torch.autograd.grad(loss, x_tmp)[0]
        if return_loss:
            return x_grad, loss
        return x_grad

    def log_likelihood(self, x, y):
        return -self.loss(x, y) / 2 / self.sigma ** 2

    def likelihood(self, x, y):
        return torch.exp(self.log_likelihood(x, y))


# Linear Operator
@register_operator(name='down_sampling')
class DownSampling(Operator):
    def __init__(self, resolution=256, scale_factor=4, device='cuda', sigma=0.05):
        super().__init__(sigma)
        in_shape = [1, 3, resolution, resolution]
        self.down_sample = Resizer(in_shape, 1 / scale_factor).to(device)

    def __call__(self, x):
        return self.down_sample(x)


def random_sq_bbox(img, mask_shape, image_size=256, margin=(16, 16)):
    """Generate a random sqaure mask for inpainting
    """
    B, C, H, W = img.shape
    h, w = mask_shape
    margin_height, margin_width = margin
    maxt = image_size - margin_height - h
    maxl = image_size - margin_width - w

    # bb
    t = np.random.randint(margin_height, maxt)
    l = np.random.randint(margin_width, maxl)

    # make mask
    mask = torch.ones([B, C, H, W], device=img.device)
    mask[..., t:t + h, l:l + w] = 0

    return mask, t, t + h, l, l + w


class mask_generator:
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None,
                 image_size=256, margin=(32, 32)):
        """
        (mask_len_range): given in (min, max) tuple.
        Specifies the range of box size in each dimension
        (mask_prob_range): for the case of random masking,
        specify the probability of individual pixels being masked
        """
        assert mask_type in ['box', 'random', 'both', 'extreme']
        self.mask_type = mask_type
        self.mask_len_range = mask_len_range
        self.mask_prob_range = mask_prob_range
        self.image_size = image_size
        self.margin = margin

    def _retrieve_box(self, img):
        l, h = self.mask_len_range
        l, h = int(l), int(h)
        mask_h = np.random.randint(l, h)
        mask_w = np.random.randint(l, h)
        mask, t, tl, w, wh = random_sq_bbox(img,
                                            mask_shape=(mask_h, mask_w),
                                            image_size=self.image_size,
                                            margin=self.margin)
        return mask, t, tl, w, wh

    def _retrieve_random(self, img):
        total = self.image_size ** 2
        # random pixel sampling
        l, h = self.mask_prob_range
        prob = np.random.uniform(l, h)
        mask_vec = torch.ones([1, self.image_size * self.image_size])
        samples = np.random.choice(self.image_size * self.image_size, int(total * prob), replace=False)
        mask_vec[:, samples] = 0
        mask_b = mask_vec.view(1, self.image_size, self.image_size)
        mask_b = mask_b.repeat(3, 1, 1)
        mask = torch.ones_like(img, device=img.device)
        mask[:, ...] = mask_b
        return mask

    def __call__(self, img):
        if self.mask_type == 'random':
            mask = self._retrieve_random(img)
            return mask
        elif self.mask_type == 'box':
            mask, t, th, w, wl = self._retrieve_box(img)
            return mask
        elif self.mask_type == 'extreme':
            mask, t, th, w, wl = self._retrieve_box(img)
            mask = 1. - mask
            return mask


@register_operator(name='inpainting')
class Inpainting(Operator):
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None, resolution=256, device='cuda',
                 sigma=0.05):
        super().__init__(sigma)
        self.mask_gen = mask_generator(mask_type, mask_len_range, mask_prob_range, resolution)
        self.mask = None  # [B, 1, H, W]

    def __call__(self, x):
        if self.mask is None:
            self.mask = self.mask_gen(x)
            self.mask = self.mask[0:1, 0:1, :, :]
        return x * self.mask


class Blurkernel(nn.Module):
    def __init__(self, kernel_size=31, std=3.0, device=None):
        super().__init__()
        self.kernel_size = kernel_size
        self.std = std
        self.device = device
        self.seq = nn.Sequential(
            nn.ReflectionPad2d(self.kernel_size // 2),
            nn.Conv2d(3, 3, self.kernel_size, stride=1, padding=0, bias=False, groups=3)
        )

        self.weights_init()

    def forward(self, x):
        return self.seq(x)

    def weights_init(self):
        n = np.zeros((self.kernel_size, self.kernel_size))
        n[self.kernel_size // 2, self.kernel_size // 2] = 1
        k = scipy.ndimage.gaussian_filter(n, sigma=self.std)
        k = torch.from_numpy(k)
        self.k = k
        for _, parameter in self.named_parameters():
            parameter.data.copy_(k)

    def update_weights(self, k):
        if not torch.is_tensor(k):
            k = torch.from_numpy(k).to(self.device)
        for name, f in self.named_parameters():
            f.data.copy_(k)

    def get_kernel(self):
        return self.k


@register_operator(name='gaussian_blur')
class GaussianBlur(Operator):
    def __init__(self, kernel_size, intensity, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.kernel_size = kernel_size
        self.conv = Blurkernel(kernel_size=kernel_size,
                               std=intensity,
                               device=device).to(device)
        self.kernel = self.conv.get_kernel()
        self.conv.update_weights(self.kernel.type(torch.float32))
        self.conv.requires_grad_(False)

    def __call__(self, data):
        return self.conv(data)


# Non-linear Operator
@register_operator(name='phase_retrieval')
class PhaseRetrieval(Operator):
    def __init__(self, oversample=0.0, resolution=256, sigma=0.05):
        super().__init__(sigma)
        self.pad = int((oversample / 8.0) * resolution)

    def __call__(self, x):
        x = x * 0.5 + 0.5  # [-1, 1] -> [0, 1]
        x = F.pad(x, (self.pad, self.pad, self.pad, self.pad))
        if not torch.is_complex(x):
            x = x.type(torch.complex64)
        fft2_m = torch.view_as_complex(fft2c_new(torch.view_as_real(x)))
        amplitude = fft2_m.abs()
        # amplitude = (amplitude - amplitude.min()) / (amplitude.max() - amplitude.min())
        return amplitude


@register_operator(name='high_dynamic_range')
class HighDynamicRange(Operator):
    def __init__(self, device='cuda', scale=2, sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.scale = scale

    def __call__(self, data):
        return torch.clip((data * self.scale), -1, 1)


class LatentWrapper(Operator):
    def __init__(self, op, model):
        super().__init__(sigma=op.sigma)
        self.op = op
        self.model = model

    def __call__(self, x):
        decoded = self.model.decode(x)
        return self.op(decoded)


    def loss(self, pred, observation):
        decoded = self.model.decode(pred)
        return self.op.loss(decoded.float(), observation)

    def gradient(self, pred, observation, return_loss=False):
        pred_tmp = pred.clone().detach().requires_grad_(True)
        loss = self.loss(pred_tmp, observation).sum()
        pred_grad = grad(loss, pred_tmp)[0]
        pred_grad = pred_grad.to(pred.dtype)
        # clip the gradient
        pred_grad = torch.clamp(pred_grad, -1, 1)
        if return_loss:
            return pred_grad, loss
        else:
            return pred_grad

from scipy.stats import truncnorm
try:
    from scipy.signal.windows import tukey
except Exception:  # fallback for older SciPy versions
    from scipy.signal import tukey
from .physical_model import PhysicalModel
from .regularizers import REGULARIZERS, SpatialRegularizer, QuasarPairwiseOverlapRegularizer, LensLightConditionalRegularizer, CriticalCurveSupportRegularizer, EinsteinRadiusSupportRegularizer, CentralLensedSourceExclusionRegularizer, CentralSourceSuppressionRegularizer, regularizer_schedule_factor
try:
    from omegaconf import OmegaConf, DictConfig, ListConfig
except Exception:
    OmegaConf = None
    class DictConfig(dict):
        pass
    class ListConfig(list):
        pass
from collections.abc import Mapping

def _regularizer_diag_token(value) -> str:
    text = str(value).strip().lower()
    out = []
    prev_us = False
    for ch in text:
        ok = ch.isalnum() or ch in {"+", "-"}
        if ok:
            out.append(ch)
            prev_us = False
        else:
            if not prev_us:
                out.append("_")
                prev_us = True
    token = "".join(out).strip("_")
    return token or "regularizer"


def _regularizer_detail_key(target, config_id, name) -> str:
    """Return the machine-unique trajectory/profiler key for one config entry."""
    return f"{_regularizer_diag_token(target)}_{_regularizer_diag_token(config_id)}_{_regularizer_diag_token(name)}"


def _regularizer_display_label(*, name, diagnostic_id, target) -> str:
    """Return a concise human label without parsing the machine detail key."""
    name_token = str(name or "").strip().lower()
    diag_token = str(diagnostic_id or "").strip().lower()
    target_token = str(target or "").strip().lower()
    if name_token == "source_arc_support_from_backprojection":
        return "Source support"
    if name_token == "source_centroid_position":
        return "Source centroid"
    if name_token == "arc_backprojection_compactness":
        return "κ arc compactness"
    if name_token == "source_lens_light_swap":
        return "Source ↔ lens-light swap"
    if name_token == "lens_light_arc_clump_suppression":
        if "hole" in diag_token:
            return "Lens-light hole"
        if "clump" in diag_token:
            return "Lens-light clump"
        return "Lens-light arc profile"
    pretty = str(diagnostic_id or name or "regularizer").replace("_", " ").strip()
    if target_token == "kappa" and pretty.lower().startswith("kappa"):
        pretty = "κ" + pretty[5:]
    return pretty[:1].upper() + pretty[1:] if pretty else "Regularizer"

@register_operator(name='strong_lensing_multi')
class StrongLensingOperator_Multi(Operator):
    @property
    def pixels(self):
        return self.geometry.image_pixels

    @property
    def src_pixels(self):
        return self.geometry.source_pixels

    @property
    def kappa_pixels(self):
        return self.geometry.kappa_pixels

    @property
    def lens_light_pixels(self):
        return self.geometry.lens_light_pixels

    @property
    def image_fov(self):
        return self.geometry.image_fov

    @property
    def source_fov(self):
        return self.geometry.source_fov

    @property
    def source_grid_center(self):
        return self.geometry.source_grid_center

    @property
    def kappa_fov(self):
        return self.geometry.kappa_fov

    @property
    def lens_light_fov(self):
        return self.geometry.lens_light_fov

    def __init__(
        self,
        *,
        device="cuda",
        pixels,
        image_fov,
        source_fov,
        kappa_fov,
        lens_light_fov,
        grid_spacing_mode="legacy_center_span",
        image_pixel_scale_arcsec=None,
        source_pixel_scale_arcsec=None,
        kappa_pixel_scale_arcsec=None,
        lens_light_pixel_scale_arcsec=None,
        source_grid_center=None,
        geometry_mode=None,
        render_grid_mode=None,
        render_fov=None,
        render_pixels=None,
        render_center_x=0.0,
        render_center_y=0.0,
        measurement_center_x=0.0,
        measurement_center_y=0.0,
        method="fft",
        psf_cutout_size=19,
        psf_fwhm_min=0.06,
        psf_fwhm_max=0.3,
        psf_fwhm_mean=0.08,
        psf_fwhm_std=0.05,
        tukey_alpha=0.0,
        bands=None,
        source_planes=None,
        regularizer_channel_reduce="sum",
        video_bands=None,
        latent_mappings=None,
        # Mock-measurement amplitude controls live in task.operator so Hydra passes
        # them here, but they are consumed by the inference driver when building
        # synthetic observations, not by the forward operator itself.  Keep them
        # explicit to avoid unexpected-key failures while preserving strict mode
        # names.
        source_gt_amp_mode="uniform",
        source_gt_amp_value=1.0,
        source_gt_amp_min=1.0,
        source_gt_amp_max=3.0,
        lens_light_gt_amp_mode="uniform",
        lens_light_gt_amp_value=20.0,
        lens_light_gt_amp_min=5.0,
        lens_light_gt_amp_max=100.0,
        amplitudes=None,
        measurement_peak_mode="full_frame",
        measurement_peak_center_mode="image_center",
        measurement_peak_center_x=None,
        measurement_peak_center_y=None,
        measurement_peak_radius_pixels=None,
        measurement_peak_radius_arcsec=None,
        measurement_peak_positive_only=True,
        measurement_peak_floor=0.0,
        likelihood_band_weights=None,
        sigma=0.05,
        kappa_pixels,
        src_pixels,
        lens_light_pixels,
        regularizers=None,
        coupling_regularizers=None,
        noise_type="gaussian",
        noise_err=None,
        noise_err_path=None,
        noise_err_is_variance=False,
        poisson_rate=1.0,
        poisson_obs_in_count_space=False,
        poisson_background_counts=0.0,
        poisson_var_floor=0.0,
        poisson_extra_var=0.0,
        poisson_surrogate_fix=False,
        gradient_mask=None,
        valid_pixel_mask=None,
        use_variable_gradient_masks=False,
        source_gradient_mask=None,
        convergence_gradient_mask=None,
        convergence_center_gradient_mask=None,
        lens_light_gradient_mask=None,
        observation_center=None,
        foreground_mask_policy=None,
        lens_light_center_gradient_mask=None,
        source_mask_type="none",
        source_mask_downweight=0.0,
        source_mask_pixel_radius=None,
        source_mask_radius_arcsec=None,
        source_mask_exclude_default_arc=False,
        source_mask_center_mode="image_center",
        source_mask_center_x=None,
        source_mask_center_y=None,
        source_mask_center_search_radius_pixels=None,
        source_mask_center_search_radius_arcsec=None,
        # Mock truth mass-centre policy. This is intentionally independent of
        # all lens-light mask/aperture centres: ER and mass-domain geometry
        # must remain tied to the kappa-defined host even when stellar light is
        # physically offset from it.
        mock_mass_center_mode="gt_kappa_peak",
        mock_mass_center_x=None,
        mock_mass_center_y=None,
        mock_mass_center_search_radius_pixels=16,
        mock_mass_center_search_radius_arcsec=None,
        lens_light_mask_type="none",
        lens_light_arc_downweight=1.0,
        lens_light_mask_inner_er_ratio=None,
        lens_light_mask_outer_er_ratio=None,
        lens_light_mask_inner_pixel_radius=None,
        lens_light_mask_outer_pixel_radius=None,
        lens_light_mask_radius_er_ratio=None,
        lens_light_mask_pixel_radius=None,
        lens_light_mask_center_mode="kappa_peak",
        lens_light_mask_center_x=None,
        lens_light_mask_center_y=None,
        lens_light_mask_center_search_radius_pixels=None,
        lens_light_mask_center_search_radius_arcsec=None,
        lens_light_mask_er_source="current",
        lens_light_mask_gt_er_pixel_radius=None,
        # Canonical shared arc masks. Consumers can explicitly request
        # arc_mask_type='default_arc' or 'default_baseline_arc' instead of
        # repeating the same manual/GT/file mask geometry in every consumer.
        default_arc_mask_type=None,
        default_arc_mask_path=None,
        default_arc_mask_center_mode=None,
        default_arc_mask_center_x=None,
        default_arc_mask_center_y=None,
        default_arc_mask_center_search_radius_pixels=None,
        default_arc_mask_center_search_radius_arcsec=None,
        default_arc_mask_inner_radius_pixels=None,
        default_arc_mask_outer_radius_pixels=None,
        default_arc_mask_inner_radius_arcsec=None,
        default_arc_mask_outer_radius_arcsec=None,
        default_arc_mask_inner_er_ratio=None,
        default_arc_mask_outer_er_ratio=None,
        default_arc_mask_er_source=None,
        default_baseline_arc_mask_type=None,
        default_baseline_arc_mask_path=None,
        default_baseline_arc_mask_center_mode=None,
        default_baseline_arc_mask_center_x=None,
        default_baseline_arc_mask_center_y=None,
        default_baseline_arc_mask_center_search_radius_pixels=None,
        default_baseline_arc_mask_center_search_radius_arcsec=None,
        default_baseline_arc_mask_inner_radius_pixels=None,
        default_baseline_arc_mask_outer_radius_pixels=None,
        default_baseline_arc_mask_inner_radius_arcsec=None,
        default_baseline_arc_mask_outer_radius_arcsec=None,
        default_baseline_arc_mask_inner_er_ratio=None,
        default_baseline_arc_mask_outer_er_ratio=None,
        default_baseline_arc_mask_er_source=None,
        # Synthetic mock/replay masks are built once from the post-injection,
        # clean source-only image and materialized before sampler batching.
        synthetic_lensed_source_masks=None,
        mock_host_center_peak_exclusion=None,
        lens_light_regularizer_mge_source_mode="auto",
        lens_light_regularizer_mge_arc_exclusion_scope="outer_only",
        lens_light_regularizer_mge_non_nested_policy="error",
        # Explicit lens-light attribution/coupling regularizers used inside
        # the likelihood/MCMC loss.  These are independent of the diffusion
        # prior and are disabled by default.
        lens_light_coupling_masked_l2_weight=0.0,
        lens_light_coupling_source_arc_weight=0.0,
        lens_light_coupling_source_arc_threshold=0.05,
        lens_light_coupling_source_arc_softness=0.02,
        lens_light_coupling_source_arc_detach=True,
        lens_light_coupling_use_effective=True,
        lens_light_smooth_weight=0.0,
        lens_light_smooth_type="tv_l1",
        lens_light_smooth_use_effective=False,
        lens_light_center_weight=0.0,
        lens_light_center_detach_kappa=True,
        # Optional mass-light alignment terms. These compare lens-light morphology
        # to the current convergence map inside the likelihood/MCMC loss. They
        # are disabled by default and detach kappa by default so they mainly
        # constrain lens light rather than pushing the mass map.
        lens_light_mass_light_support_weight=0.0,
        lens_light_mass_light_radial_weight=0.0,
        lens_light_mass_light_quadrupole_weight=0.0,
        lens_light_mass_light_detach_kappa=True,
        lens_light_mass_light_use_effective=False,
        lens_light_mass_light_radial_bins=16,
        lens_light_mass_light_support_power=1.0,
        lens_light_mass_light_peak_percentile=None,
        save_component_diagnostics=False,
    ):
        super().__init__(sigma=sigma)
        self.geometry = StrongLensingGeometry(
            image_pixels=pixels,
            source_pixels=src_pixels,
            kappa_pixels=kappa_pixels,
            lens_light_pixels=lens_light_pixels,
            image_fov=image_fov,
            source_fov=source_fov,
            kappa_fov=kappa_fov,
            lens_light_fov=lens_light_fov,
            source_grid_center=SourceGridCenter.parse(source_grid_center),
            grid_spacing_mode=grid_spacing_mode,
            image_pixel_scale_arcsec=image_pixel_scale_arcsec,
            source_pixel_scale_arcsec=source_pixel_scale_arcsec,
            kappa_pixel_scale_arcsec=kappa_pixel_scale_arcsec,
            lens_light_pixel_scale_arcsec=lens_light_pixel_scale_arcsec,
        )
        self.geometry_mode = str(geometry_mode or "").strip().lower()
        self.render_grid_mode = str(render_grid_mode or "").strip().lower()
        self.render_fov = None if render_fov is None else float(render_fov)
        self.render_pixels = None if render_pixels is None else int(render_pixels)
        self.render_center_x = float(render_center_x or 0.0)
        self.render_center_y = float(render_center_y or 0.0)
        self.measurement_center_x = float(measurement_center_x or 0.0)
        self.measurement_center_y = float(measurement_center_y or 0.0)
        self._validate_geometry_config()
        self.device = device
        self.runtime_profiler = None
        self.method = method
        self._psf_is_custom = False
        self.bands = self._normalize_bands(bands)
        self.num_bands = len(self.bands)
        self.source_plane_geometry = SourcePlaneGeometry.parse(source_planes)
        self.source_planes_enabled = bool(self.source_plane_geometry.enabled)
        self.source_plane_count = int(self.source_plane_geometry.plane_count)
        self.source_plane_forbidden_masks = None
        if self.source_planes_enabled and self.num_bands != 1:
            raise ValueError(
                "task.operator.source_planes currently requires exactly one physical observation band; "
                f"got bands={self.bands}"
            )
        self.regularizer_channel_reduce = str(regularizer_channel_reduce or "sum").lower()
        if self.regularizer_channel_reduce not in {"mean", "sum"}:
            raise ValueError("regularizer_channel_reduce must be 'mean' or 'sum'")
        self.video_bands = video_bands

        self.noise_type = str(noise_type).lower()
        if noise_err_path is not None:
            noise_err = np.load(noise_err_path)
        self.noise_err = noise_err
        self.noise_err_is_variance = bool(noise_err_is_variance)
        # Detector/display noise is normally identical to likelihood noise.
        # Source-plane observation ingestion may replace it with the broader
        # detector-valid sigma map independently of any experiment-specific likelihood exclusions.
        self.detector_noise_err = noise_err
        self.poisson_rate = float(poisson_rate)
        self.poisson_obs_in_count_space = bool(poisson_obs_in_count_space)
        self.poisson_background_counts = float(poisson_background_counts)
        self.poisson_var_floor = float(poisson_var_floor)
        self.poisson_extra_var = float(poisson_extra_var)
        self.poisson_surrogate_fix = bool(poisson_surrogate_fix)
        self.model_variance_exposure_time = None
        self.model_variance_noise_correlation_factor = None
        self.model_variance_fixed_variance = None
        self.model_variance_variance_floor = 1.0e-12
        self.gradient_mask = gradient_mask
        self.valid_pixel_mask = valid_pixel_mask
        self._static_mask_file_cache = {}
        self._static_regularizer_mask_cache = {}

        # Optional variable-specific data-gradient masks. When disabled, only
        # the global gradient_mask is applied.
        self.use_variable_gradient_masks = bool(use_variable_gradient_masks)
        self.source_gradient_mask = source_gradient_mask
        self.convergence_gradient_mask = convergence_gradient_mask
        self.convergence_center_gradient_mask = LensLightCenterGradientMaskSpec.parse(
            convergence_center_gradient_mask,
            context="task.operator.convergence_center_gradient_mask",
        )
        self.lens_light_gradient_mask = lens_light_gradient_mask
        self.observation_center = ObservationCenterSpec.parse(observation_center)
        self.foreground_mask_policy = (
            None if foreground_mask_policy is None
            else dict(self._as_plain_container(foreground_mask_policy))
        )
        if self.foreground_mask_policy is not None:
            for component in ("center_search", "amplitude_mge", "regularizer_inner_mge", "regularizer_outer_mge"):
                setting = self.foreground_mask_policy[component]
                validate_core_admission_mode(setting["core_admission"])
                if not isinstance(setting["exclude_arcs"], bool):
                    raise ValueError(f"foreground_mask_policy.{component}.exclude_arcs must be boolean")
            radii = [self.foreground_mask_policy.get(k) for k in ("core_radius_pixels", "core_radius_arcsec")]
            if sum(r is not None for r in radii) != 1 or any(r is not None and (not np.isfinite(r) or r <= 0) for r in radii):
                raise ValueError("foreground_mask_policy requires exactly one positive finite core radius")
        self.lens_light_center_gradient_mask = LensLightCenterGradientMaskSpec.parse(
            lens_light_center_gradient_mask
        )
        if (
            self.convergence_center_gradient_mask is not None
            and self.convergence_center_gradient_mask.mode != "none"
        ):
            if self.observation_center is None:
                raise ValueError(
                    "task.operator.convergence_center_gradient_mask requires "
                    "task.operator.observation_center"
                )
            if not self.use_variable_gradient_masks:
                raise ValueError(
                    "task.operator.convergence_center_gradient_mask requires "
                    "task.operator.use_variable_gradient_masks=true"
                )
        if (
            self.lens_light_center_gradient_mask is not None
            and self.lens_light_center_gradient_mask.mode != "none"
        ):
            if self.observation_center is None:
                raise ValueError(
                    "task.operator.lens_light_center_gradient_mask requires "
                    "task.operator.observation_center"
                )
            if not self.use_variable_gradient_masks:
                raise ValueError(
                    "task.operator.lens_light_center_gradient_mask requires "
                    "task.operator.use_variable_gradient_masks=true"
                )
        self.source_mask_type = str(source_mask_type or "none").strip().lower()
        self.source_mask_downweight = float(source_mask_downweight)
        if not (0.0 <= self.source_mask_downweight <= 1.0):
            raise ValueError("source_mask_downweight must be in [0, 1]")
        self.source_mask_pixel_radius = source_mask_pixel_radius
        self.source_mask_radius_arcsec = source_mask_radius_arcsec
        self.source_mask_exclude_default_arc = bool(source_mask_exclude_default_arc)
        if self.source_mask_pixel_radius is not None and self.source_mask_radius_arcsec is not None:
            raise ValueError("source_mask_pixel_radius and source_mask_radius_arcsec are mutually exclusive")
        self.source_mask_center_mode = normalize_center_mode(source_mask_center_mode or "image_center")
        self.source_mask_center_x = source_mask_center_x
        self.source_mask_center_y = source_mask_center_y
        self.source_mask_center_search_radius_pixels = source_mask_center_search_radius_pixels
        self.source_mask_center_search_radius_arcsec = source_mask_center_search_radius_arcsec
        self.mock_mass_center_mode = normalize_center_mode(mock_mass_center_mode or "gt_kappa_peak")
        self.mock_mass_center_x = mock_mass_center_x
        self.mock_mass_center_y = mock_mass_center_y
        self.mock_mass_center_search_radius_pixels = mock_mass_center_search_radius_pixels
        self.mock_mass_center_search_radius_arcsec = mock_mass_center_search_radius_arcsec
        if (
            self.mock_mass_center_search_radius_pixels is not None
            and self.mock_mass_center_search_radius_arcsec is not None
        ):
            raise ValueError(
                "mock_mass_center_search_radius_pixels and "
                "mock_mass_center_search_radius_arcsec are mutually exclusive"
            )
        self.lens_light_mask_type = str(lens_light_mask_type or "none").lower()
        self.lens_light_arc_downweight = float(lens_light_arc_downweight)
        self._scheduled_lens_light_arc_downweight = None
        self._last_lens_light_arc_downweight_effective = self.lens_light_arc_downweight
        self.lens_light_mask_inner_er_ratio = lens_light_mask_inner_er_ratio
        self.lens_light_mask_outer_er_ratio = lens_light_mask_outer_er_ratio
        self.lens_light_mask_inner_pixel_radius = lens_light_mask_inner_pixel_radius
        self.lens_light_mask_outer_pixel_radius = lens_light_mask_outer_pixel_radius
        self.lens_light_mask_radius_er_ratio = lens_light_mask_radius_er_ratio
        self.lens_light_mask_pixel_radius = lens_light_mask_pixel_radius
        self.lens_light_mask_center_mode = normalize_center_mode(lens_light_mask_center_mode or "kappa_peak")
        self.lens_light_mask_center_x = lens_light_mask_center_x
        self.lens_light_mask_center_y = lens_light_mask_center_y
        self.lens_light_mask_center_search_radius_pixels = lens_light_mask_center_search_radius_pixels
        self.lens_light_mask_center_search_radius_arcsec = lens_light_mask_center_search_radius_arcsec
        self.lens_light_mask_er_source = str(lens_light_mask_er_source or "current").lower()
        self.lens_light_mask_gt_er_pixel_radius = lens_light_mask_gt_er_pixel_radius
        self.default_arc_mask_type = self._normalize_optional_token(default_arc_mask_type)
        self.default_arc_mask_path = default_arc_mask_path
        self.default_arc_mask_center_mode = self._normalize_optional_center_mode(default_arc_mask_center_mode)
        self.default_arc_mask_center_x = default_arc_mask_center_x
        self.default_arc_mask_center_y = default_arc_mask_center_y
        self.default_arc_mask_center_search_radius_pixels = default_arc_mask_center_search_radius_pixels
        self.default_arc_mask_center_search_radius_arcsec = default_arc_mask_center_search_radius_arcsec
        self.default_arc_mask_inner_radius_pixels = default_arc_mask_inner_radius_pixels
        self.default_arc_mask_outer_radius_pixels = default_arc_mask_outer_radius_pixels
        self.default_arc_mask_inner_radius_arcsec = default_arc_mask_inner_radius_arcsec
        self.default_arc_mask_outer_radius_arcsec = default_arc_mask_outer_radius_arcsec
        self.default_arc_mask_inner_er_ratio = default_arc_mask_inner_er_ratio
        self.default_arc_mask_outer_er_ratio = default_arc_mask_outer_er_ratio
        # Preserve an explicit null/none value for observation/file masks.
        # The function default remains "gt_einstein_radius" for mock masks when
        # the argument is omitted, but Hydra overrides of null/none must not be
        # converted back into a GT-Einstein-radius dependency.
        self.default_arc_mask_er_source = self._normalize_optional_token(default_arc_mask_er_source)
        self.default_baseline_arc_mask_type = self._normalize_optional_token(default_baseline_arc_mask_type)
        self.default_baseline_arc_mask_path = default_baseline_arc_mask_path
        self.default_baseline_arc_mask_center_mode = self._normalize_optional_center_mode(default_baseline_arc_mask_center_mode)
        self.default_baseline_arc_mask_center_x = default_baseline_arc_mask_center_x
        self.default_baseline_arc_mask_center_y = default_baseline_arc_mask_center_y
        self.default_baseline_arc_mask_center_search_radius_pixels = default_baseline_arc_mask_center_search_radius_pixels
        self.default_baseline_arc_mask_center_search_radius_arcsec = default_baseline_arc_mask_center_search_radius_arcsec
        self.default_baseline_arc_mask_inner_radius_pixels = default_baseline_arc_mask_inner_radius_pixels
        self.default_baseline_arc_mask_outer_radius_pixels = default_baseline_arc_mask_outer_radius_pixels
        self.default_baseline_arc_mask_inner_radius_arcsec = default_baseline_arc_mask_inner_radius_arcsec
        self.default_baseline_arc_mask_outer_radius_arcsec = default_baseline_arc_mask_outer_radius_arcsec
        self.default_baseline_arc_mask_inner_er_ratio = default_baseline_arc_mask_inner_er_ratio
        self.default_baseline_arc_mask_outer_er_ratio = default_baseline_arc_mask_outer_er_ratio
        # Preserve explicit null/none for observation/file baseline masks.
        self.default_baseline_arc_mask_er_source = self._normalize_optional_token(default_baseline_arc_mask_er_source)
        self.mock_host_center_peak_exclusion = mock_host_center_peak_exclusion
        if synthetic_lensed_source_masks is None:
            synthetic_lensed_source_masks = {"enabled": False}
        self.synthetic_lensed_source_mask_config = LensedSourceMaskConfig.parse(
            synthetic_lensed_source_masks
        )
        self._lensed_source_mask_bundle = None
        self.lens_light_regularizer_mge_source_mode = str(
            lens_light_regularizer_mge_source_mode or "auto"
        ).strip().lower()
        if self.lens_light_regularizer_mge_source_mode not in {
            "auto", "host_lens_light", "measurement_arc_excluded", "observation"
        }:
            raise ValueError(
                "lens_light_regularizer_mge_source_mode must be one of "
                "auto/host_lens_light/measurement_arc_excluded/observation"
            )
        self.lens_light_regularizer_mge_arc_exclusion_scope = str(
            lens_light_regularizer_mge_arc_exclusion_scope or "outer_only"
        ).strip().lower()
        if self.lens_light_regularizer_mge_arc_exclusion_scope not in {
            "outer_only", "all_anchors"
        }:
            raise ValueError(
                "lens_light_regularizer_mge_arc_exclusion_scope must be outer_only or all_anchors"
            )
        self.lens_light_regularizer_mge_non_nested_policy = str(
            lens_light_regularizer_mge_non_nested_policy or "error"
        ).strip().lower()
        if self.lens_light_regularizer_mge_non_nested_policy not in {
            "error", "single_outer"
        }:
            raise ValueError(
                "lens_light_regularizer_mge_non_nested_policy must be error or single_outer"
            )
        self._gt_kappa_er_pixels = None
        self._gt_kappa_center_yx = None
        self._gt_kappa_shape_hw = None
        self._gt_kappa_reference_image = None
        self._gt_lens_light_center_yx = None
        self._gt_lens_light_shape_hw = None
        self._gt_lens_light_reference_image = None
        self._reviewed_light_exclusion_mask = None
        self._lens_light_regularizer_mge_cache_directory = None
        self._lens_light_amplitude_mge_cache_directory = None
        self._lens_light_mge_cache_strict = False
        self._lens_light_regularizer_mge_profile = None
        self._lens_light_regularizer_mge_cache_summary = None
        self._lens_light_regularizer_mge_memory_cache = {}
        self._gt_kappa_er_warned = False
        self._gt_kappa_center_warned = False
        self.lens_light_coupling_masked_l2_weight = float(lens_light_coupling_masked_l2_weight or 0.0)
        self.lens_light_coupling_source_arc_weight = float(lens_light_coupling_source_arc_weight or 0.0)
        self.lens_light_coupling_source_arc_threshold = float(lens_light_coupling_source_arc_threshold)
        self.lens_light_coupling_source_arc_softness = float(lens_light_coupling_source_arc_softness)
        self.lens_light_coupling_source_arc_detach = bool(lens_light_coupling_source_arc_detach)
        self.lens_light_coupling_use_effective = bool(lens_light_coupling_use_effective)
        self.lens_light_smooth_weight = float(lens_light_smooth_weight or 0.0)
        self.lens_light_smooth_type = str(lens_light_smooth_type or "tv_l1").lower()
        self.lens_light_smooth_use_effective = bool(lens_light_smooth_use_effective)
        self.lens_light_center_weight = float(lens_light_center_weight or 0.0)
        self.lens_light_center_detach_kappa = bool(lens_light_center_detach_kappa)
        self.lens_light_mass_light_support_weight = float(lens_light_mass_light_support_weight or 0.0)
        self.lens_light_mass_light_radial_weight = float(lens_light_mass_light_radial_weight or 0.0)
        self.lens_light_mass_light_quadrupole_weight = float(lens_light_mass_light_quadrupole_weight or 0.0)
        self.lens_light_mass_light_detach_kappa = bool(lens_light_mass_light_detach_kappa)
        self.lens_light_mass_light_use_effective = bool(lens_light_mass_light_use_effective)
        self.lens_light_mass_light_radial_bins = int(lens_light_mass_light_radial_bins) if lens_light_mass_light_radial_bins is not None else 16
        self.lens_light_mass_light_support_power = float(lens_light_mass_light_support_power)
        self.lens_light_mass_light_peak_percentile = None if lens_light_mass_light_peak_percentile is None else float(lens_light_mass_light_peak_percentile)
        self.active_coupling_regularizers = []
        self._apply_coupling_regularizers_config(coupling_regularizers)

        # Modular cross-component regularizer. The public task.operator.*
        # attributes define the active Hydra-facing interface, while the actual
        # conditional loss terms live in forward_operator/regularizers.py.
        self.lens_light_conditional_regularizer = LensLightConditionalRegularizer(
            masked_l2_weight=self.lens_light_coupling_masked_l2_weight,
            source_arc_weight=self.lens_light_coupling_source_arc_weight,
            source_arc_threshold=self.lens_light_coupling_source_arc_threshold,
            source_arc_softness=self.lens_light_coupling_source_arc_softness,
            source_arc_detach=self.lens_light_coupling_source_arc_detach,
            use_effective=self.lens_light_coupling_use_effective,
            smooth_weight=self.lens_light_smooth_weight,
            smooth_type=self.lens_light_smooth_type,
            smooth_use_effective=self.lens_light_smooth_use_effective,
            center_weight=self.lens_light_center_weight,
            center_detach_kappa=self.lens_light_center_detach_kappa,
            mass_light_support_weight=self.lens_light_mass_light_support_weight,
            mass_light_radial_weight=self.lens_light_mass_light_radial_weight,
            mass_light_quadrupole_weight=self.lens_light_mass_light_quadrupole_weight,
            mass_light_detach_kappa=self.lens_light_mass_light_detach_kappa,
            mass_light_use_effective=self.lens_light_mass_light_use_effective,
            mass_light_radial_bins=self.lens_light_mass_light_radial_bins,
            mass_light_support_power=self.lens_light_mass_light_support_power,
            mass_light_peak_percentile=self.lens_light_mass_light_peak_percentile,
            channel_reduce=self.regularizer_channel_reduce,
        )
        self.save_component_diagnostics = bool(save_component_diagnostics)

        self.phys = self._build_physical_model().to(device)

        a = (psf_fwhm_min - psf_fwhm_mean) / psf_fwhm_std
        b = (psf_fwhm_max - psf_fwhm_mean) / psf_fwhm_std
        self.fwhm = truncnorm.rvs(
            a, b, loc=psf_fwhm_mean, scale=psf_fwhm_std, size=1, random_state=42
        )
        self.psf_cutout_size = psf_cutout_size
        self.psf = self.phys.psf_models(self.fwhm, cutout_size=psf_cutout_size)

        self.window = None
        if tukey_alpha != 0:
            window = tukey(pixels, alpha=tukey_alpha)
            window = np.outer(window, window)[np.newaxis, np.newaxis, ...]
            self.window = torch.tensor(window, dtype=DTYPE, device=device)

        operator_mapping_cfg = {"latent_mappings": latent_mappings}
        latent_specs = parse_operator_latent_mappings(operator_mapping_cfg)
        self.latent_mapping_specs = latent_specs
        self.latent_transform_specs = latent_mapping_specs_to_dict(latent_specs)
        self.source_gt_amp_mode = source_gt_amp_mode
        self.source_gt_amp_value = source_gt_amp_value
        self.source_gt_amp_min = source_gt_amp_min
        self.source_gt_amp_max = source_gt_amp_max
        self.lens_light_gt_amp_mode = lens_light_gt_amp_mode
        self.lens_light_gt_amp_value = lens_light_gt_amp_value
        self.lens_light_gt_amp_min = lens_light_gt_amp_min
        self.lens_light_gt_amp_max = lens_light_gt_amp_max

        self.amplitudes = parse_amplitudes(amplitudes)
        self.source_amplitude = self.amplitudes.source
        self.lens_light_amplitude = self.amplitudes.lens_light
        self.amplitude_fitting = self.amplitudes.fitting
        if self.source_planes_enabled:
            if self.source_plane_count > 1:
                if self.source_amplitude.parameterization != "per_source_plane_scalar":
                    raise ValueError(
                        "multi-source-plane inference requires "
                        "task.operator.amplitudes.source.parameterization='per_source_plane_scalar'"
                    )
            elif self.source_amplitude.parameterization not in {"shared_scalar", "per_source_plane_scalar"}:
                raise ValueError(
                    "single-source-plane inference requires source amplitude parameterization "
                    "'shared_scalar' (maintained single-image baseline) or 'per_source_plane_scalar'"
                )
            if self.lens_light_amplitude.parameterization != "shared_scalar":
                raise ValueError(
                    "task.operator.source_planes keeps one physical-band lens-light foreground and "
                    "requires amplitudes.lens_light.parameterization='shared_scalar'"
                )
        self._amp_current_step = None
        self._amp_current_stage = None
        self._amp_init_overrides = {}
        self.measurement_peak_mode = str(measurement_peak_mode or "full_frame")
        self.measurement_peak_center_mode = str(measurement_peak_center_mode or "image_center")
        self.measurement_peak_center_x = measurement_peak_center_x
        self.measurement_peak_center_y = measurement_peak_center_y
        self.measurement_peak_radius_pixels = measurement_peak_radius_pixels
        self.measurement_peak_radius_arcsec = measurement_peak_radius_arcsec
        self.measurement_peak_positive_only = bool(measurement_peak_positive_only)
        self.measurement_peak_floor = float(measurement_peak_floor)
        self.likelihood_band_weights = {} if likelihood_band_weights is None else dict(likelihood_band_weights)
        self.amp_run_index = None
        self._amplitude_batch_start = 0
        self._amplitude_batch_size = None
        self._amplitude_diagnostic_output_dir = None
        self._amplitude_diagnostic_data_name = None
        self._lens_light_mge_cache = None
        self._source_amplitude_reference_cache = None
        self._lens_light_mge_fit_cache = {}
        self._lens_light_mge_fit_cache_hits = 0
        self._lens_light_mge_fit_cache_misses = 0
        self._lens_light_mge_cache_policy = "prefer"
        self._lens_light_mge_cache_lookup = "content"
        self._lens_light_mge_cache_index = {}
        self._lens_light_mge_cache_sample_ids = None
        self._lens_light_mge_sample_curation = []
        self._validate_center_search_radius_pairs()
        self._validate_amp_fit_mask_config()
        self._validate_default_arc_mask_config()

        self.regularizers = {"source": [], "kappa": [], "lens_light": [], "image_plane": []}

        # amplitude state for optional source/lens-light mixture fitting
        self.last_amp_a = None
        self.last_amp_b = None
        self.last_amp_a_ls = None
        self.last_amp_b_ls = None
        self.last_amp_a_unclipped = None
        self.last_amp_b_unclipped = None
        self.last_amp_a_lower = None
        self.last_amp_a_upper = None
        self.last_amp_b_lower = None
        self.last_amp_b_upper = None
        self._amp_unclipped_a = None
        self._amp_unclipped_b = None
        self.last_amp_a_delta = None
        self.last_amp_b_delta = None
        self.last_amp_a_frozen = None
        self.last_amp_b_frozen = None
        self.last_amp_update_mode = None

        # Optional external component references.  Endpoint ownership is kept
        # separate from semantic prior-side latents: source references live in
        # the source plane and are re-ray-traced through the current convergence,
        # while lens-light references are fixed physical image-plane foregrounds.
        self._external_source_light_reference = None
        self._source_likelihood_source = "latent"
        self._lens_light_reference = None
        self._external_lens_light_reference = None
        self._lens_light_likelihood_source = "latent"

        # Detached outer-iteration image-plane history for causal temporal
        # regularizers. This state is reset by the sampler at each stage/run and
        # is never populated from inner Langevin/MCMC proposals.
        self._regularizer_temporal_state_token = 0
        self._regularizer_outer_context = {"stage": None, "outer_iter": None, "total_outer_steps": None}
        self._regularizer_outer_history = []
        self._regularizer_history_max_frames = 0
        # Detached image-plane lens-light reference produced by an auxiliary
        # fixed-sigma prior call.  This is inference state for regularization
        # only; it never replaces the semantic likelihood endpoint.
        self._fixed_sigma_prior_lens_light_reference = None
        self._fixed_sigma_prior_lens_light_reference_metadata = None

        # Static Gaussian/variance-map diagnostic noise is reused by temporal
        # regularizers throughout a measurement context. Poisson noise remains
        # dynamic because its variance depends on the current forward model.
        self._diagnostic_sigma_static_cache_key = None
        self._diagnostic_sigma_static_cache = None

        if OmegaConf is not None and isinstance(regularizers, (DictConfig, ListConfig)):
            print("regularizers (yaml):\n", OmegaConf.to_yaml(regularizers), flush=True)
        else:
            print("regularizers (python):", regularizers, flush=True)

        self.STATEFUL_REGULARIZERS = {
            "gaussian_covar",
            "exp_covar",
            "spatial",
            "gradient_l2",
            "gradient_l1",
            "laplacian_l2",
            "laplacian_l1",
            "neighbor_l2",
            "neighbor_l1",
            "prior_consistency",
            "radial_monotonic",
            "masked_radial_excess",
            "source_compactness",
            "source_main_component",
            "quasar_pairwise_cluster",
            "critical_curve_support",
            "einstein_radius_support",
            "einstein_radius_upper_bound",
            "central_lensed_source_exclusion",
            "central_source_suppression",
            "lensed_source_arc_coverage",
            "source_lensed_flux_outside_arc",
            "source_lensed_flux_in_invalid_pixels",
            "source_lensed_flux_in_forbidden_pixels",
            "arc_backprojection_compactness",
            "source_lens_light_arc_ownership",
            "source_lens_light_arc_competition",
            "lens_light_arc_clump_suppression",
            "lens_light_radial_curvature",
            "source_lens_light_swap",
            "source_lensed_flux_in_lens_light_holes",
            "source_centroid_position",
            "source_arc_support_from_backprojection",
            "multiband_morphology_consistency",
            "lens_light_outside_footprint_envelope",
        }
        common_scalar_regularizers = {
            "gaussian_covar",
            "exp_covar",
            "spatial",
            "gradient_l2",
            "gradient_l1",
            "laplacian_l2",
            "laplacian_l1",
            "neighbor_l2",
            "neighbor_l1",
            "prior_consistency",
        }
        self.SUPPORTED_REGULARIZER_TARGETS = {"source", "kappa", "lens_light", "image_plane"}
        self.VALID_REGULARIZERS_BY_TARGET = {
            "source": set(common_scalar_regularizers) | {"source_compactness", "source_main_component", "source_centroid_position", "multiband_morphology_consistency"},
            "kappa": set(common_scalar_regularizers) | {"quasar_pairwise_cluster", "critical_curve_support", "einstein_radius_support", "einstein_radius_upper_bound"},
            "lens_light": set(common_scalar_regularizers) | {"radial_monotonic", "masked_radial_excess", "multiband_morphology_consistency", "lens_light_outside_footprint_envelope"},
            "image_plane": {"central_lensed_source_exclusion", "central_source_suppression", "lensed_source_arc_coverage", "source_lensed_flux_outside_arc", "source_lensed_flux_in_invalid_pixels", "source_lensed_flux_in_forbidden_pixels", "arc_backprojection_compactness", "source_lens_light_arc_ownership", "source_lens_light_arc_competition", "lens_light_arc_clump_suppression", "lens_light_radial_curvature", "source_lens_light_swap", "source_lensed_flux_in_lens_light_holes", "source_arc_support_from_backprojection"},
        }
        # Optional per-regularizer mask controls. These keys are interpreted by
        # the operator wrapper around a regularizer, not by the regularizer
        # constructor itself. The naming mirrors amplitude-fit masks:
        # mask_mode selects the mask, mask_domain selects whether image-plane
        # masks are resampled into the regularizer field domain, and full
        # means no optional regularizer mask.
        self.REGULARIZER_MASK_CONFIG_KEYS = {
            "mask_mode",
            "mask_domain",
            "mask_normalize",
            "mask_min_value",
            "arc_mask_type",
            "arc_mask_path",
            "center_mode",
            "center_x",
            "center_y",
            "center_search_radius_pixels",
            "center_search_radius_arcsec",
            "arc_mask_inner_radius_pixels",
            "arc_mask_outer_radius_pixels",
            "arc_mask_inner_radius_arcsec",
            "arc_mask_outer_radius_arcsec",
            "arc_mask_inner_er_ratio",
            "arc_mask_outer_er_ratio",
            "arc_mask_er_source",
            "arc_mask_threshold_mode",
            "arc_mask_relative_threshold",
            "arc_mask_snr_threshold",
            "current_lensed_source_threshold_mode",
            "current_lensed_source_relative_threshold",
            "current_lensed_source_band_reduce",
            "current_lensed_source_dilation_pixels",
            "current_lensed_source_detach_mask",
            "arc_mask_ring_inner_percentile",
            "arc_mask_ring_outer_percentile",
            "arc_mask_ring_margin_pixels",
            "arc_mask_ring_band_reduce",
            "arc_mask_ring_min_radius_pixels",
            "arc_mask_ring_min_radius_arcsec",
            "arc_mask_pixels_min_radius_pixels",
            "arc_mask_pixels_min_radius_arcsec",
            "arc_mask_pixels_min_radius_er_ratio",
            "arc_mask_exclude_type",
            "arc_mask_exclude_path",
            "arc_mask_exclude_center_mode",
            "arc_mask_exclude_center_x",
            "arc_mask_exclude_center_y",
            "arc_mask_exclude_center_search_radius_pixels",
            "arc_mask_exclude_center_search_radius_arcsec",
            "arc_mask_exclude_inner_radius_pixels",
            "arc_mask_exclude_outer_radius_pixels",
            "arc_mask_exclude_inner_radius_arcsec",
            "arc_mask_exclude_outer_radius_arcsec",
            "arc_mask_exclude_inner_er_ratio",
            "arc_mask_exclude_outer_er_ratio",
            "arc_mask_exclude_er_source",
            "arc_mask_exclude_ring_min_radius_pixels",
            "arc_mask_exclude_ring_min_radius_arcsec",
            "arc_mask_exclude_pixels_min_radius_pixels",
            "arc_mask_exclude_pixels_min_radius_arcsec",
            "arc_mask_exclude_pixels_min_radius_er_ratio",
        }
        # Secondary mask controls for regularizers that compare target pixels
        # against an independently estimated baseline, for example lens-light
        # arc clump suppression. These use the same clean arc-mask vocabulary as
        # the primary regularizer mask, with a baseline_ prefix.
        self.REGULARIZER_BASELINE_MASK_CONFIG_KEYS = {
            "baseline_mask_mode",
            "baseline_mask_domain",
            "baseline_mask_normalize",
            "baseline_mask_min_value",
            "baseline_inner_support_mode",
            "baseline_arc_mask_type",
            "baseline_arc_mask_path",
            "baseline_center_mode",
            "baseline_center_x",
            "baseline_center_y",
            "baseline_center_search_radius_pixels",
            "baseline_center_search_radius_arcsec",
            "baseline_arc_mask_inner_radius_pixels",
            "baseline_arc_mask_outer_radius_pixels",
            "baseline_arc_mask_inner_radius_arcsec",
            "baseline_arc_mask_outer_radius_arcsec",
            "baseline_arc_mask_inner_er_ratio",
            "baseline_arc_mask_outer_er_ratio",
            "baseline_arc_mask_er_source",
            "baseline_arc_mask_ring_inner_percentile",
            "baseline_arc_mask_ring_outer_percentile",
            "baseline_arc_mask_ring_margin_pixels",
            "baseline_arc_mask_ring_band_reduce",
            "baseline_current_lensed_source_threshold_mode",
            "baseline_current_lensed_source_relative_threshold",
            "baseline_current_lensed_source_band_reduce",
            "baseline_current_lensed_source_dilation_pixels",
            "baseline_current_lensed_source_detach_mask",
            "baseline_arc_mask_ring_min_radius_pixels",
            "baseline_arc_mask_ring_min_radius_arcsec",
            "baseline_arc_mask_pixels_min_radius_pixels",
            "baseline_arc_mask_pixels_min_radius_arcsec",
            "baseline_arc_mask_pixels_min_radius_er_ratio",
            "baseline_arc_mask_exclude_type",
            "baseline_arc_mask_exclude_path",
            "baseline_arc_mask_exclude_center_mode",
            "baseline_arc_mask_exclude_center_x",
            "baseline_arc_mask_exclude_center_y",
            "baseline_arc_mask_exclude_center_search_radius_pixels",
            "baseline_arc_mask_exclude_center_search_radius_arcsec",
            "baseline_arc_mask_exclude_inner_radius_pixels",
            "baseline_arc_mask_exclude_outer_radius_pixels",
            "baseline_arc_mask_exclude_inner_radius_arcsec",
            "baseline_arc_mask_exclude_outer_radius_arcsec",
            "baseline_arc_mask_exclude_inner_er_ratio",
            "baseline_arc_mask_exclude_outer_er_ratio",
            "baseline_arc_mask_exclude_er_source",
            "baseline_arc_mask_exclude_ring_min_radius_pixels",
            "baseline_arc_mask_exclude_ring_min_radius_arcsec",
            "baseline_arc_mask_exclude_pixels_min_radius_pixels",
            "baseline_arc_mask_exclude_pixels_min_radius_arcsec",
            "baseline_arc_mask_exclude_pixels_min_radius_er_ratio",
        }
        # Per-regularizer schedule and target-variable controls are interpreted
        # by the operator wrapper, not by individual regularizer classes.  The
        # effective strength of one regularizer is ``weight * schedule(t)``.
        self.REGULARIZER_SCHEDULE_CONFIG_KEYS = {"schedule"}
        self.REGULARIZER_STAGE_CONFIG_KEYS = {"stage_weight"}
        self.REGULARIZER_TARGET_CONFIG_KEYS = {"target_variables"}
        # Optional operator-level name used only for diagnostics. This lets
        # multiple entries using the same regularizer class produce separate,
        # readable curves while preserving the list-based config schema.
        self.REGULARIZER_DIAGNOSTIC_CONFIG_KEYS = {"diagnostic_id"}
        self._init_regularizers(regularizers)

        print(
            f"latent_mappings: {self.latent_transform_specs}, "
            f"noise_type: {self.noise_type}, "
            f"poisson_rate: {self.poisson_rate}, "
            f"poisson_obs_in_count_space: {self.poisson_obs_in_count_space}, "
            f"poisson_background_counts: {self.poisson_background_counts}, "
            f"poisson_extra_var: {self.poisson_extra_var}, "
            f"noise_err_is_variance: {self.noise_err_is_variance}",
            flush=True,
        )

        self.quasar_theta_ij = None
        self.quasar_peak_values = None

    def _validate_geometry_config(self):
        allowed_geometry_modes = {"single_plane", "native_lens_measurement_grid"}
        allowed_render_modes = {
            "measurement",
            "prior_native",
            "full_model_matched_measurement_scale",
            "custom",
        }
        if self.geometry_mode not in allowed_geometry_modes:
            raise ValueError(
                f"task.operator.geometry_mode must be one of {sorted(allowed_geometry_modes)}, "
                f"got {self.geometry_mode!r}"
            )
        if self.render_grid_mode not in allowed_render_modes:
            raise ValueError(
                f"task.operator.render_grid_mode must be one of {sorted(allowed_render_modes)}, "
                f"got {self.render_grid_mode!r}"
            )
        if self.render_grid_mode != "measurement":
            raise NotImplementedError(
                "Only render_grid_mode='measurement' is implemented in this patch. "
                "The other modes are reserved for explicit future render/crop implementations and must not silently fall back."
            )
        if self.geometry_mode == "single_plane":
            if not (
                np.isclose(self.image_fov, self.kappa_fov)
                and np.isclose(self.image_fov, self.lens_light_fov)
            ):
                raise ValueError(
                    "geometry_mode='single_plane' requires image_fov == kappa_fov == lens_light_fov. "
                    f"Got image_fov={self.image_fov}, kappa_fov={self.kappa_fov}, "
                    f"lens_light_fov={self.lens_light_fov}."
                )
        elif self.geometry_mode == "native_lens_measurement_grid":
            if not np.isclose(self.kappa_fov, self.lens_light_fov):
                raise ValueError(
                    "geometry_mode='native_lens_measurement_grid' requires lens_light_fov == kappa_fov "
                    "for the current coupled lens mass-light prior. "
                    f"Got kappa_fov={self.kappa_fov}, lens_light_fov={self.lens_light_fov}."
                )
            tol = 1e-10 * max(1.0, float(self.image_fov), float(self.kappa_fov))
            if float(self.image_fov) > float(self.kappa_fov) + tol:
                raise ValueError(
                    "geometry_mode='native_lens_measurement_grid' requires the measurement FOV "
                    "to fit inside the native kappa/lens-light FOV. Cropping is an explicit "
                    "data operation; the operator will not silently zero-pad outside the lens grid. "
                    f"Got image_fov={self.image_fov}, kappa_fov={self.kappa_fov}."
                )

    @staticmethod
    def _normalize_bands(bands):
        if bands is None:
            return ["i"]
        if isinstance(bands, str):
            text = bands.strip()
            if text.startswith("[") and text.endswith("]"):
                body = text[1:-1].strip()
                return [x.strip().strip('"\'') for x in body.split(",") if x.strip()]
            return [text]
        return [str(b) for b in list(bands)]

    @property
    def source_pixel_scale(self):
        return self.geometry.source_pixel_scale

    @property
    def kappa_pixel_scale(self):
        return self.geometry.kappa_pixel_scale

    @property
    def image_pixel_scale(self):
        return self.geometry.image_pixel_scale

    @property
    def lens_light_pixel_scale(self):
        return self.geometry.lens_light_pixel_scale

    def _build_physical_model(self):
        return PhysicalModel(
            geometry=self.geometry,
            method=self.method,
            kappa_interp_mode="deflection",
        )

    @staticmethod
    def _validate_spatial_tensor(name, tensor, expected_pixels):
        if tensor is None:
            return
        if not torch.is_tensor(tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.ndim < 2:
            raise ValueError(f"{name} must have spatial dimensions, got shape {tuple(tensor.shape)}")
        h, w = int(tensor.shape[-2]), int(tensor.shape[-1])
        if h != w:
            raise ValueError(f"{name} must be square, got spatial shape {(h, w)}")
        if h != int(expected_pixels):
            raise ValueError(
                f"{name} spatial size {h} does not match configured immutable geometry "
                f"({expected_pixels} pixels)"
            )

    def _measurement_footprint_mask_on_model_grid(self, like: torch.Tensor, *, taper_pixels: float = 0.0):
        """Return the centered observed-image footprint on a lens-plane model grid."""
        if like is None or not torch.is_tensor(like):
            raise TypeError("measurement footprint mask requires a tensor reference")
        if like.ndim != 4:
            raise ValueError(f"measurement footprint mask expects [B,C,H,W] reference, got {tuple(like.shape)}")
        H, W = int(like.shape[-2]), int(like.shape[-1])
        if H != W:
            raise ValueError(f"measurement footprint mask requires square spatial tensors, got {(H, W)}")
        grid_fov = float(getattr(self, "lens_light_fov", getattr(self, "kappa_fov", self.image_fov)))
        footprint_fov = float(getattr(self, "image_fov", grid_fov))
        if footprint_fov >= grid_fov or np.isclose(footprint_fov, grid_fov):
            return torch.ones(1, 1, H, W, dtype=like.dtype, device=like.device)
        coords = torch.linspace(-0.5 * grid_fov, 0.5 * grid_fov, H, dtype=like.dtype, device=like.device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        half = 0.5 * footprint_fov
        inside_distance = half - torch.maximum(torch.abs(xx), torch.abs(yy))
        taper = float(taper_pixels or 0.0)
        if taper <= 0.0:
            mask = (inside_distance >= 0.0).to(dtype=like.dtype)
        else:
            pixel_scale = grid_fov / max(float(H - 1), 1.0)
            taper_arcsec = max(taper * pixel_scale, 1.0e-12)
            mask = ((inside_distance + taper_arcsec) / taper_arcsec).clamp(0.0, 1.0)
        return mask.view(1, 1, H, W)

    def lens_light_measurement_footprint_mask_like(self, like: torch.Tensor, *, taper_pixels: float = 0.0):
        return self._measurement_footprint_mask_on_model_grid(like, taper_pixels=taper_pixels)

    def lens_light_footprint_noise_scale_like(
        self,
        like: torch.Tensor,
        *,
        noise_floor: float,
        taper_pixels: float = 0.0,
    ):
        floor = float(noise_floor)
        if not (0.0 <= floor <= 1.0):
            raise ValueError(f"lens-light footprint noise_floor must be in [0, 1], got {floor}")
        footprint = self.lens_light_measurement_footprint_mask_like(like, taper_pixels=taper_pixels)
        return floor + (1.0 - floor) * footprint

    def validate_tensor_geometry(
        self,
        *,
        image=None,
        source=None,
        convergence=None,
        lens_light=None,
        context="",
    ):
        """Validate tensors against the immutable configured operator geometry."""
        prefix = f"[{context}] " if context else ""
        try:
            self._validate_spatial_tensor("measurement image", image, self.pixels)
            self._validate_spatial_tensor("source", source, self.src_pixels)
            self._validate_spatial_tensor("convergence", convergence, self.kappa_pixels)
            self._validate_spatial_tensor("lens light", lens_light, self.lens_light_pixels)
        except (TypeError, ValueError) as exc:
            raise type(exc)(prefix + str(exc)) from exc

    def _component_image_for_mask(self, field, ref: torch.Tensor, *, name: str):
        """Return a detached single-channel component map on the image-plane mask grid."""
        if field is None:
            return None
        if field.ndim == 3:
            field = field[:, None]
        if field.ndim != 4:
            raise ValueError(f"{name} component for mask must be [B,C,H,W], got {tuple(field.shape)}")
        out = field.detach().to(dtype=ref.dtype, device=ref.device)
        if out.shape[0] == 1 and ref.shape[0] > 1:
            out = out.expand(ref.shape[0], -1, -1, -1)
        elif out.shape[0] != ref.shape[0]:
            raise ValueError(
                f"{name} mask component batch dimension must be 1 or B={ref.shape[0]}, got {tuple(out.shape)}"
            )
        if out.shape[1] != 1:
            out = out.mean(dim=1, keepdim=True)
        if out.shape[-2:] != ref.shape[-2:]:
            out = F.interpolate(out, size=ref.shape[-2:], mode="bilinear", align_corners=True)
        return out

    def _as_plain_container(self, obj):
        if OmegaConf is not None and isinstance(obj, (DictConfig, ListConfig)):
            return OmegaConf.to_container(obj, resolve=True)
        return obj

    def _iter_cfg_list(self, obj):
        obj = self._as_plain_container(obj)
        if obj is None:
            return []
        if isinstance(obj, Mapping):
            if "name" in obj:
                return [obj]
            items = []
            for _, v in obj.items():
                if v is not None:
                    items.append(v)
            return items
        if isinstance(obj, (list, tuple)):
            return [v for v in obj if v is not None]
        return []

    def _apply_coupling_regularizers_config(self, coupling_regularizers):
        """Reject the removed top-level coupling regularizer schema.

        Coupling/image-plane losses now live under ``task.operator.regularizers``
        with explicit ``target_variables`` and per-regularizer ``schedule``.  This
        prevents ambiguous global coupling schedules and legacy aliases.
        """
        cfg = self._as_plain_container(coupling_regularizers)
        self.coupling_regularizers = None
        self.active_coupling_regularizers = []
        if cfg is None:
            return
        if isinstance(cfg, Mapping):
            nonempty = any(bool(v) for v in cfg.values())
            if not nonempty:
                return
        raise ValueError(
            "task.operator.coupling_regularizers has been removed. "
            "Use task.operator.regularizers.image_plane or regularizers with "
            "explicit target_variables and schedule instead."
        )

    def _regularizer_accepts_center_ctor_kwargs(self, name):
        """Return whether shared center fields should also reach the class constructor.

        Center fields have two distinct meanings in the regularizer system:
        they define the operator-built arc/file mask support, and for a small
        subset of stateful regularizers they also define an internal radial/core
        geometry. Regularizers such as arc_backprojection_compactness only need
        the center for their operator-built support mask and reject unknown
        constructor keys, so center fields must not be blindly passed through.
        """
        return str(name or "").lower() in {
            "critical_curve_support",
            "einstein_radius_support",
            "einstein_radius_upper_bound",
            "central_lensed_source_exclusion",
            "central_source_suppression",
            "lensed_source_arc_coverage",
            "lens_light_arc_clump_suppression",
            "lens_light_radial_curvature",
            "source_lens_light_swap",
            "source_lensed_flux_in_lens_light_holes",
        }

    def _split_regularizer_wrapper_kwargs(self, user_kwargs, *, name=None):
        """Separate operator-level wrapper kwargs from constructor kwargs."""
        wrapper_keys = set(getattr(self, "REGULARIZER_MASK_CONFIG_KEYS", set()))
        wrapper_keys |= set(getattr(self, "REGULARIZER_SCHEDULE_CONFIG_KEYS", set()))
        wrapper_keys |= set(getattr(self, "REGULARIZER_STAGE_CONFIG_KEYS", set()))
        wrapper_keys |= set(getattr(self, "REGULARIZER_TARGET_CONFIG_KEYS", set()))
        wrapper_keys |= set(getattr(self, "REGULARIZER_BASELINE_MASK_CONFIG_KEYS", set()))
        wrapper_keys |= set(getattr(self, "REGULARIZER_DIAGNOSTIC_CONFIG_KEYS", set()))
        wrapper_kwargs = {}
        ctor_kwargs = {}
        shared_center_keys = {
            "center_mode",
            "center_x",
            "center_y",
            "center_search_radius_pixels",
            "center_search_radius_arcsec",
        }
        share_center_with_ctor = self._regularizer_accepts_center_ctor_kwargs(name)
        for key, value in user_kwargs.items():
            if key in shared_center_keys:
                wrapper_kwargs[key] = value
                if share_center_with_ctor:
                    ctor_kwargs[key] = value
            elif key in wrapper_keys:
                wrapper_kwargs[key] = value
            else:
                ctor_kwargs[key] = value
        return ctor_kwargs, wrapper_kwargs

    @staticmethod
    def _regularizer_schedule_config_active(cfg):
        return isinstance(cfg, Mapping)

    @staticmethod
    def _regularizer_schedule_factor(cfg, ratio: float) -> float:
        return regularizer_schedule_factor(cfg, ratio, default_warmup_mode="zero")

    @staticmethod
    def _regularizer_schedule_is_nonconstant(cfg):
        if cfg is None:
            return False
        if not isinstance(cfg, Mapping):
            raise TypeError(f"regularizer schedule must be a mapping, got {type(cfg)}: {cfg!r}")
        start = float(cfg.get("start", 1.0))
        final = float(cfg.get("final", 1.0))
        scheme = str(cfg.get("scheme", "constant") or "constant").strip().lower()
        warmup = float(cfg.get("warmup_fraction", 0.0) or 0.0)
        hold = float(cfg.get("hold_fraction", 0.0) or 0.0)
        transitions = scheme not in {"constant", "none"} and hold < 1.0 and abs(start - final) > 0.0
        warmup_changes = warmup > 0.0 and abs(start) > 0.0
        return bool(transitions or warmup_changes)

    @staticmethod
    def _regularizer_finite_nonnegative_float(value, context):
        try:
            out = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{context} must be a finite non-negative number, got {value!r}")
        if not np.isfinite(out) or out < 0.0:
            raise ValueError(f"{context} must be a finite non-negative number, got {value!r}")
        return out

    def _normalize_regularizer_stage_weight(self, stage_weight, *, target, name, cfg_id, schedule_cfg=None):
        stage_weight = self._as_plain_container(stage_weight)
        if stage_weight is None:
            return None
        if not isinstance(stage_weight, Mapping):
            raise TypeError(
                f"regularizer {name!r} at regularizers[{target!r}][{cfg_id!r}] "
                f"stage_weight must be a mapping, got {type(stage_weight)}"
            )
        allowed_stages = {"daps", "pnpdm", "dps"}
        normalized = {}
        for raw_stage, raw_value in stage_weight.items():
            stage = str(raw_stage).strip().lower()
            if not stage:
                raise ValueError(f"regularizer {name!r} stage_weight contains an empty stage name")
            if stage not in allowed_stages:
                raise ValueError(
                    f"regularizer {name!r} stage_weight has unknown stage {raw_stage!r}; "
                    f"use one of {sorted(allowed_stages)}"
                )
            raw_value = self._as_plain_container(raw_value)
            if isinstance(raw_value, Mapping):
                unknown = set(str(k) for k in raw_value.keys()) - {"weight", "schedule"}
                if unknown:
                    raise ValueError(
                        f"regularizer {name!r} stage_weight.{stage} has unknown keys {sorted(unknown)}; "
                        "use weight and optional schedule"
                    )
                weight = self._regularizer_finite_nonnegative_float(
                    raw_value.get("weight", 1.0),
                    f"regularizer {name!r} stage_weight.{stage}.weight",
                )
                stage_schedule = raw_value.get("schedule", None)
                if stage_schedule is not None and not isinstance(stage_schedule, Mapping):
                    raise TypeError(f"regularizer {name!r} stage_weight.{stage}.schedule must be a mapping")
                if (
                    stage_schedule is not None
                    and schedule_cfg is not None
                    and self._regularizer_schedule_is_nonconstant(schedule_cfg)
                    and self._regularizer_schedule_is_nonconstant(stage_schedule)
                ):
                    raise ValueError(
                        f"regularizer {name!r} at regularizers[{target!r}][{cfg_id!r}] uses both a "
                        "nonconstant top-level schedule and a nonconstant stage_weight schedule; "
                        "put the active schedule in one place only"
                    )
                normalized[stage] = {"weight": weight, "schedule": stage_schedule}
            else:
                normalized[stage] = {
                    "weight": self._regularizer_finite_nonnegative_float(
                        raw_value, f"regularizer {name!r} stage_weight.{stage}"
                    ),
                    "schedule": None,
                }
        if not normalized:
            raise ValueError(f"regularizer {name!r} stage_weight must not be empty")
        return normalized

    def _regularizer_stage_factor_for_entry(self, reg, stage, ratio):
        stage_cfg = reg.get("stage_weight", None)
        if stage_cfg is None:
            return 1.0
        if stage is None:
            return 1.0
        stage_key = str(stage).strip().lower()
        if stage_key not in stage_cfg:
            return 0.0
        entry = stage_cfg[stage_key]
        factor = float(entry.get("weight", 1.0))
        sched = entry.get("schedule", None)
        if sched is not None:
            factor *= self._regularizer_schedule_factor(sched, ratio)
        return factor

    def _regularizer_effective_factor_for_entry(self, reg, ratio, stage=None):
        return self._regularizer_schedule_for_entry(reg, ratio) * self._regularizer_stage_factor_for_entry(reg, stage, ratio)

    def _regularizer_mask_config_active(self, cfg):
        if not cfg:
            return False
        mode = self._normalize_mask_mode(cfg.get("mask_mode", "full"))
        return mode != "full"

    @staticmethod
    def _freeze_static_mask_config(value):
        if isinstance(value, Mapping):
            return tuple(
                sorted(
                    (str(key), StrongLensingOperator_Multi._freeze_static_mask_config(item))
                    for key, item in value.items()
                )
            )
        if isinstance(value, (list, tuple)):
            return tuple(StrongLensingOperator_Multi._freeze_static_mask_config(item) for item in value)
        if torch.is_tensor(value) or isinstance(value, np.ndarray):
            raise TypeError("Tensor-valued regularizer mask configuration is not static")
        return value

    def _static_regularizer_mask_key(self, target_key, x, ref, cfg):
        mode = self._normalize_mask_mode(cfg.get("mask_mode", "full"))
        if mode not in {"arc", "outside_arc"}:
            return None

        def _arc_spec_is_static(prefix="arc_mask"):
            mask_type = str(cfg.get(f"{prefix}_type", "") or "").strip().lower()
            if mask_type == "file":
                return self._is_set_value(cfg.get(f"{prefix}_path", None))
            if mask_type not in {"annulus_pixel", "annulus_arcsec"}:
                return False
            center_prefix = "" if prefix == "arc_mask" else f"{prefix}_"
            center_mode = str(
                cfg.get(
                    f"{center_prefix}center_mode",
                    cfg.get("center_mode", "image_center"),
                )
                or "image_center"
            ).strip().lower()
            return center_mode in {"image_center", "given_pixel"}

        if not _arc_spec_is_static("arc_mask"):
            return None
        exclude_type = cfg.get("arc_mask_exclude_type", None)
        if self._is_set_value(exclude_type) and not _arc_spec_is_static("arc_mask_exclude"):
            return None
        try:
            frozen_cfg = self._freeze_static_mask_config(cfg)
        except TypeError:
            return None
        return (
            str(target_key),
            frozen_cfg,
            tuple(int(v) for v in ref.shape),
            tuple(int(v) for v in x.shape),
            str(x.device),
            str(x.dtype),
        )

    def _build_regularizer_mask_for_call(self, target_key, x, cfg, call_kwargs):
        """Build an optional per-regularizer mask in the tensor domain of ``x``.

        Clean per-regularizer mask format:
            mask_mode: full | source_gradient | convergence_gradient |
                       lens_light_gradient | arc | outside_arc |
                       invalid_observation_pixels | source_plane_forbidden_pixels
            mask_domain: image_plane | field
            mask_normalize: bool
            mask_min_value: float in [0,1]

        ``full`` means no regularizer mask. The explicit ``*_gradient`` modes
        reuse the corresponding data-gradient mask. ``arc`` and ``outside_arc``
        use the per-regularizer ``arc_mask_*`` construction fields. Optional
        ``arc_mask_exclude_*`` fields subtract a second arc mask from the
        selected region before it is resampled to the regularizer field.
        """
        if not self._regularizer_mask_config_active(cfg):
            return None, False, None

        target_key = str(target_key)
        mode = self._normalize_mask_mode(cfg.get("mask_mode", "full"))
        domain = self._normalize_mask_domain(cfg.get("mask_domain", "image_plane"))

        if domain == "field" or mode == "source_plane_forbidden_pixels":
            # Plane-specific forbidden masks are channel-aligned source ownership
            # and therefore must resolve against the [B,P,H,W] regularizer tensor,
            # not the one-channel total-measurement likelihood reference.
            ref = x
        else:
            ref = call_kwargs.get("mask_ref", None)
            if ref is None:
                ref = x

        cache_key = self._static_regularizer_mask_key(target_key, x, ref, cfg)
        if cache_key is not None:
            cached = self._static_regularizer_mask_cache.get(cache_key, None)
            if cached is not None:
                return cached, bool(cfg.get("mask_normalize", False)), cache_key

        comps = call_kwargs.get("mask_comps", None)
        mask = self._mask_from_mode(mode, ref, comps=comps, cfg=cfg)
        if mask is None:
            return None, False, None
        mask = mask.to(dtype=x.dtype, device=x.device)

        if mask.shape[-2:] != x.shape[-2:]:
            mask = F.interpolate(mask, size=x.shape[-2:], mode="nearest")
        if mask.shape[0] == 1 and x.shape[0] > 1:
            mask = mask.expand(x.shape[0], -1, -1, -1)
        elif mask.shape[0] != x.shape[0]:
            raise ValueError(
                f"Regularizer mask batch size {mask.shape[0]} is not broadcastable to regularizer batch {x.shape[0]}"
            )
        preserve_channels = bool(call_kwargs.get("preserve_regularizer_mask_channels", False))
        if preserve_channels:
            if int(mask.shape[1]) == 1 and int(x.shape[1]) > 1:
                mask = mask.expand(-1, int(x.shape[1]), -1, -1)
            elif int(mask.shape[1]) != int(x.shape[1]):
                raise ValueError(
                    f"Channel-aligned regularizer mask has C={int(mask.shape[1])}, "
                    f"expected C={int(x.shape[1])}"
                )
        elif mask.shape[1] != 1:
            mask = mask.mean(dim=1, keepdim=True)

        floor = float(cfg.get("mask_min_value", 0.0) or 0.0)
        if floor < 0.0 or floor > 1.0:
            raise ValueError("mask_min_value must be in [0, 1]")
        if floor > 0.0:
            mask = mask * (1.0 - floor) + floor
        mask = mask.detach()
        if cache_key is not None:
            self._static_regularizer_mask_cache[cache_key] = mask
        return mask, bool(cfg.get("mask_normalize", False)), cache_key

    def _call_local_regularizer_mask_identity(self, target_key, x, ref, cfg):
        """Return a deterministic mask identity valid for one aggregate loss call.

        Dynamic GT/current-component masks must not enter the persistent static
        mask cache.  They can still be identified inside the fresh per-call
        regularizer workspace when their complete mask configuration and tensor
        geometry match.  Consumers must compare the realized masks before reuse.
        """
        try:
            frozen_cfg = self._freeze_static_mask_config(cfg)
        except TypeError:
            return None
        return (
            "call_local_regularizer_mask",
            str(target_key),
            frozen_cfg,
            tuple(int(v) for v in ref.shape),
            tuple(int(v) for v in x.shape),
            str(x.device),
            str(x.dtype),
        )

    def _build_baseline_regularizer_mask_for_call(self, target_key, x, cfg, primary_mask_cfg, call_kwargs):
        """Resolve the empirical radial-reference mask, optionally admitting the protected core.

        A consumer may estimate its smooth foreground reference inside the same
        central region that it excludes from its penalty target. The source
        mask itself remains complete; this admission is local to the baseline.
        """
        if not cfg:
            return None, False, None
        translated = {}
        for key, value in cfg.items():
            key = str(key)
            if not key.startswith("baseline_"):
                raise ValueError(f"baseline mask config contains non-baseline key {key!r}")
            translated[key[len("baseline_"):]] = value
        if not translated:
            return None, False, None
        inner_support_mode = str(translated.pop("inner_support_mode", "none") or "none").strip().lower()
        if inner_support_mode not in {"none", "target_excluded_core"}:
            raise ValueError(
                "baseline_inner_support_mode must be 'none' or 'target_excluded_core'"
            )
        for center_key in (
            "center_mode",
            "center_x",
            "center_y",
            "center_search_radius_pixels",
            "center_search_radius_arcsec",
        ):
            if center_key not in translated and primary_mask_cfg and center_key in primary_mask_cfg:
                translated[center_key] = primary_mask_cfg[center_key]
        mode = self._normalize_mask_mode(translated.get("mask_mode", "full"))
        if mode == "full":
            if inner_support_mode != "none":
                raise ValueError("baseline_inner_support_mode requires a non-full baseline mask")
            return None, False, None

        mask, normalize, static_cache_key = self._build_regularizer_mask_for_call(
            target_key, x, translated, call_kwargs
        )
        if mask is None:
            return None, normalize, None

        domain = self._normalize_mask_domain(translated.get("mask_domain", "image_plane"))
        ref = x if domain == "field" else call_kwargs.get("mask_ref", x)
        identity = static_cache_key or self._call_local_regularizer_mask_identity(
            target_key, x, ref, translated
        )
        if inner_support_mode == "none":
            return mask, normalize, identity

        # The admitted area is the *same* physical foreground core that was
        # subtracted from the penalty target, never a separately configured
        # radius or a recreated canonical source mask.
        exclusion = self._arc_mask_exclude_cfg(primary_mask_cfg)
        has_outer_radius = exclusion is not None and any(
            self._is_set_value(exclusion.get(key)) for key in (
                "arc_mask_outer_radius_pixels", "arc_mask_outer_radius_arcsec"
            )
        )
        has_zero_inner_radius = exclusion is not None and all(
            float(exclusion.get(key, 0) or 0) == 0.0 for key in (
                "arc_mask_inner_radius_pixels", "arc_mask_inner_radius_arcsec"
            )
        )
        if (
            not primary_mask_cfg
            or self._normalize_mask_mode(primary_mask_cfg.get("mask_mode", "full")) != "arc"
            or domain != "image_plane"
            or self._normalize_mask_domain(primary_mask_cfg.get("mask_domain", "image_plane")) != domain
            or exclusion is None
            or exclusion.get("arc_mask_type") not in {"annulus_pixel", "annulus_arcsec"}
            or not has_outer_radius
            or not has_zero_inner_radius
        ):
            raise ValueError(
                "baseline_inner_support_mode='target_excluded_core' requires an image-plane "
                "arc target with a zero-inner-radius circular arc_mask_exclude_* core"
            )
        core_cfg = {"mask_mode": "arc", "mask_domain": domain, **exclusion}
        core, _, _ = self._build_regularizer_mask_for_call(
            target_key, x, core_cfg, call_kwargs
        )
        # Never admit invalid detector pixels. The canonical mask and its
        # cached tensor are not modified by this local composition.
        valid = self._hard_detector_valid_mask_like(ref).amin(dim=1, keepdim=True)
        valid = self._coerce_mask_like(valid, x)
        admitted_core = core * valid
        mask = torch.maximum(mask, admitted_core).clamp(0.0, 1.0).detach()
        identity = (
            "baseline_inner_support", inner_support_mode,
            identity, self._freeze_static_mask_config(exclusion),
        )
        return mask, normalize, identity

    def _default_regularizer_target_variables(self, target, name):
        if target == "source":
            return ["source"]
        if target == "kappa":
            return ["convergence"]
        if target == "lens_light":
            return ["lens_light"]
        if name in {"central_lensed_source_exclusion", "lensed_source_arc_coverage", "source_lensed_flux_outside_arc", "source_lensed_flux_in_invalid_pixels", "source_lens_light_arc_ownership", "source_lensed_flux_in_lens_light_holes", "source_arc_support_from_backprojection"}:
            return ["source"]
        if name == "source_lens_light_arc_competition":
            return ["lens_light"]
        if name == "central_source_suppression":
            return ["convergence"]
        if name in {"lens_light_arc_clump_suppression", "lens_light_radial_curvature"}:
            return ["lens_light"]
        if name == "source_lens_light_swap":
            return ["source", "lens_light"]
        if name == "arc_backprojection_compactness":
            return ["convergence"]
        return []

    @staticmethod
    def _normalize_regularizer_target_variables(value):
        if value is None:
            return None
        if isinstance(value, str):
            vals = [value]
        else:
            vals = list(value)
        out = []
        allowed = {"source", "convergence", "lens_light"}
        for v in vals:
            vv = str(v).strip().lower()
            if vv not in allowed:
                raise ValueError(
                    f"unknown regularizer target variable {v!r}; "
                    f"use one of {sorted(allowed)}"
                )
            if vv not in out:
                out.append(vv)
        return out

    def _regularizer_schedule_for_entry(self, reg, ratio):
        return self._regularizer_schedule_factor(reg.get("schedule"), ratio)

    def _entry_targets_variable(self, reg, variable):
        return str(variable).lower() in set(reg.get("target_variables", []))

    def _regularizer_disabled_by_external_likelihood(self, target_key, reg):
        """Whether endpoint ownership makes this regularizer target inactive.

        External source ownership disables source-targeted regularizers while
        convergence-targeted regularizers may still consume the effective
        external source through the normal forward-component context. External
        lens-light ownership retains the existing conservative name-based guard
        because some image-plane source regularizers derive masks/baselines from
        latent lens-light morphology without declaring lens_light as a target.
        """
        reg_name = str(reg.get("name", "") or "").lower()
        target = str(target_key).lower()
        target_vars = {str(v).lower() for v in (reg.get("target_variables", ()) or ())}
        if self.source_likelihood_uses_external and (target == "source" or "source" in target_vars):
            return True
        if self.lens_light_likelihood_uses_external:
            return target == "lens_light" or "lens_light" in target_vars or "lens_light" in reg_name
        return False

    def has_active_regularizers_for_variable(self, variable, ratio, stage=None):
        """Return True if any eligible per-entry schedule/stage factor is nonzero."""
        variable = str(variable).lower()
        for target_key, regs in self.regularizers.items():
            for reg in regs:
                if self._regularizer_disabled_by_external_likelihood(target_key, reg):
                    continue
                if self._entry_targets_variable(reg, variable):
                    if self._regularizer_effective_factor_for_entry(reg, ratio, stage=stage) != 0.0:
                        return True
        return False

    def _init_regularizers(self, regularizers):
        """
        Populate self.regularizers[target] with dicts of the form:
        - stateful:  {"func": <instance>, "kwargs": {}}
        - stateless: {"func": <callable>, "kwargs": {...}}
        """
        if not regularizers:
            return

        if OmegaConf is not None and isinstance(regularizers, (DictConfig, ListConfig)):
            regularizers = OmegaConf.to_container(regularizers, resolve=True)

        if not isinstance(regularizers, Mapping):
            raise TypeError(
                f"'regularizers' must be a dict mapping target -> dict/list configs, "
                f"got {type(regularizers)}: {regularizers!r}"
            )

        def _key_sort(k):
            try:
                return int(k)
            except Exception:
                return k

        allowed_targets = set(getattr(self, "SUPPORTED_REGULARIZER_TARGETS", {"source", "kappa", "lens_light"}))
        valid_by_target = getattr(self, "VALID_REGULARIZERS_BY_TARGET", {})

        for target, reg_dict in regularizers.items():
            target = str(target)
            if target not in allowed_targets:
                raise ValueError(
                    f"Unsupported regularizer target {target!r}. "
                    f"Supported targets are {sorted(allowed_targets)}. "
                    "deflection/potential regularizers are not active in the semantic pipeline; "
                    "implement an explicit loss branch before using those targets."
                )
            if not reg_dict:
                continue

            if isinstance(reg_dict, list):
                reg_dict = {str(i): cfg for i, cfg in enumerate(reg_dict)}
            if not isinstance(reg_dict, Mapping):
                raise TypeError(
                    f"regularizers['{target}'] must be a dict of id -> config, got {type(reg_dict)}"
                )

            for cfg_id, cfg in sorted(reg_dict.items(), key=lambda kv: _key_sort(kv[0])):
                if not isinstance(cfg, Mapping):
                    raise TypeError(
                        f"regularizers['{target}']['{cfg_id}'] must be a mapping, got {type(cfg)}"
                    )

                name = cfg.get("name")
                if not name:
                    raise ValueError(
                        f"Missing 'name' in regularizer config at regularizers['{target}']['{cfg_id}']"
                    )
                name = str(name).lower()
                if name not in REGULARIZERS:
                    raise ValueError(f"Unsupported regularizer {name!r} for target {target!r}")
                allowed_names = set(valid_by_target.get(target, set()))
                if allowed_names and name not in allowed_names:
                    raise ValueError(
                        f"Regularizer {name!r} is not valid for target {target!r}. "
                        f"Allowed regularizers for {target!r}: {sorted(allowed_names)}"
                    )

                forbidden_flat_schedule = [k for k in cfg.keys() if str(k).startswith("reg_")]
                if forbidden_flat_schedule:
                    raise ValueError(
                        f"regularizer {name!r} uses removed flat schedule keys {forbidden_flat_schedule}; "
                        "use schedule: {start, final, scheme, warmup_fraction, hold_fraction} instead"
                    )
                user_kwargs = {k: v for k, v in cfg.items() if k != "name"}
                user_kwargs, wrapper_kwargs = self._split_regularizer_wrapper_kwargs(user_kwargs, name=name)

                schedule_cfg = wrapper_kwargs.pop("schedule", None)
                if schedule_cfg is not None and not isinstance(schedule_cfg, Mapping):
                    raise TypeError(f"regularizer {name!r} schedule must be a mapping")
                stage_weight_cfg = wrapper_kwargs.pop("stage_weight", None)
                stage_weight_cfg = self._normalize_regularizer_stage_weight(
                    stage_weight_cfg,
                    target=target,
                    name=name,
                    cfg_id=cfg_id,
                    schedule_cfg=schedule_cfg,
                )
                diagnostic_id = wrapper_kwargs.pop("diagnostic_id", None)
                if diagnostic_id is not None:
                    diagnostic_id = str(diagnostic_id).strip()
                    if not diagnostic_id:
                        raise ValueError(f"regularizer {name!r} diagnostic_id must be non-empty when provided")
                # ``diag_key`` is owned by the config entry identity, not the
                # human-facing diagnostic ID. This allows DAPS/PnP-DM entries
                # to share one scientific artifact namespace while remaining
                # distinct in trajectory/profiler/status records.
                diag_cfg_id = cfg_id
                human_diagnostic_id = diagnostic_id if diagnostic_id is not None else name
                target_vars = wrapper_kwargs.pop("target_variables", None)
                target_vars = self._normalize_regularizer_target_variables(target_vars)
                if target_vars is None:
                    target_vars = self._default_regularizer_target_variables(target, name)
                if not target_vars:
                    raise ValueError(f"regularizer {name!r} at target {target!r} has no target_variables")

                # A zero-weight regularizer must be identical to an absent
                # regularizer: do not construct it and do not activate the
                # two-backward regularizer path.
                weight_value = user_kwargs.get("weight", None)
                if weight_value is not None:
                    try:
                        if float(weight_value) == 0.0:
                            continue
                    except (TypeError, ValueError):
                        pass

                if name in self.STATEFUL_REGULARIZERS:
                    if target == "source":
                        grid_pixels = self.src_pixels
                        px_scale = self.source_pixel_scale
                    elif target == "kappa":
                        grid_pixels = self.kappa_pixels
                        px_scale = self.kappa_pixel_scale
                    elif target == "lens_light":
                        grid_pixels = self.lens_light_pixels
                        px_scale = self.lens_light_pixel_scale
                    else:
                        grid_pixels = self.pixels
                        px_scale = self.image_pixel_scale

                    if name == "multiband_morphology_consistency":
                        base_kwargs = {}
                    else:
                        base_kwargs = {
                            "image_shape": (int(grid_pixels), int(grid_pixels)),
                            "pixel_scale": px_scale,
                            "device": self.device,
                        }

                    if name in ("gaussian_covar", "exp_covar"):
                        base_kwargs["kernel_type"] = name.split("_")[0]

                    if name == "source_centroid_position":
                        base_kwargs["source_grid_center_x_arcsec"] = self.geometry.source_center_x
                        base_kwargs["source_grid_center_y_arcsec"] = self.geometry.source_center_y

                    if name == "quasar_pairwise_cluster":
                        base_kwargs["physical_model"] = self.phys
                        px_scale_img = self.image_fov / (self.pixels - 1)
                        fwhm_val = float(np.asarray(self.fwhm).reshape(-1)[0])
                        sigma_img_pix_default = (fwhm_val / 2.355) / px_scale_img
                        base_kwargs["overlap_sigma_img_pix"] = user_kwargs.get(
                            "overlap_sigma_img_pix", sigma_img_pix_default
                        )

                    if name in {"critical_curve_support", "einstein_radius_support", "einstein_radius_upper_bound", "arc_backprojection_compactness", "source_arc_support_from_backprojection"}:
                        base_kwargs["physical_model"] = self.phys

                    if (
                        name in {"lens_light_arc_clump_suppression", "lens_light_radial_curvature"}
                        and "ellipse_mge_profile_non_nested_policy" not in user_kwargs
                    ):
                        user_kwargs["ellipse_mge_profile_non_nested_policy"] = (
                            self.lens_light_regularizer_mge_non_nested_policy
                        )

                    final_kwargs = {**user_kwargs, **base_kwargs}
                    diag_key = _regularizer_detail_key(target, diag_cfg_id, name)
                    instance = REGULARIZERS[name](**final_kwargs)
                    if hasattr(instance, "set_diagnostic_output_dir"):
                        instance.set_diagnostic_output_dir(
                            None,
                            diagnostic_id=human_diagnostic_id,
                            diagnostic_key=diag_key,
                        )
                    if target == "image_plane" and hasattr(instance, "set_channel_reduce"):
                        instance.set_channel_reduce(self.regularizer_channel_reduce)
                    self.regularizers[target].append({"name": name, "config_id": str(cfg_id), "diag_key": diag_key, "diagnostic_id": human_diagnostic_id, "func": instance, "kwargs": wrapper_kwargs, "schedule": schedule_cfg, "stage_weight": stage_weight_cfg, "target_variables": target_vars})
                    required_history = int(getattr(instance, "required_history_length", 0) or 0)
                    self._regularizer_history_max_frames = max(
                        int(getattr(self, "_regularizer_history_max_frames", 0) or 0),
                        required_history,
                    )
                else:
                    diag_key = _regularizer_detail_key(target, diag_cfg_id, name)
                    self.regularizers[target].append({"name": name, "config_id": str(cfg_id), "diag_key": diag_key, "diagnostic_id": human_diagnostic_id, "func": REGULARIZERS[name], "kwargs": {**user_kwargs, **wrapper_kwargs}, "schedule": schedule_cfg, "stage_weight": stage_weight_cfg, "target_variables": target_vars})

    def build_regularizer_diagnostic_catalog(self):
        """Return run-static metadata for semantic regularizer plot labels.

        Machine ``diag_key`` values remain stable config-entry identifiers;
        plotting and human-facing artifacts use explicit metadata instead of
        reverse-parsing those keys.
        """
        catalog = {}
        for target, regs in self.regularizers.items():
            for reg in regs:
                name = str(reg.get("name") or "regularizer")
                diagnostic_id = str(reg.get("diagnostic_id") or name)
                diag_key = str(reg.get("diag_key") or _regularizer_detail_key(
                    target, reg.get("config_id", "regularizer"), name
                ))
                catalog[diag_key] = {
                    "diagnostic_id": diagnostic_id,
                    "regularizer_name": name,
                    "target": str(target),
                    "config_id": str(reg.get("config_id", "")),
                    "display_label": _regularizer_display_label(
                        name=name, diagnostic_id=diagnostic_id, target=target
                    ),
                }
        return catalog

    def set_amplitude_diagnostic_output_dir(self, output_dir):
        self._amplitude_diagnostic_output_dir = None if output_dir is None else Path(output_dir)

    def set_runtime_diagnostic_sample_indices(self, sample_indices):
        """Restrict human-facing runtime diagnostics to local sample indices.

        ``None`` means render every sample; an empty iterable means render no
        per-sample figures. Scientific tensors, caches, and inference results
        are unaffected.
        """
        if sample_indices is None:
            selected = None
        else:
            selected = frozenset(int(v) for v in sample_indices)
            if any(v < 0 for v in selected):
                raise ValueError("runtime diagnostic sample indices must be non-negative")
        self._runtime_diagnostic_sample_indices = selected
        for regs in self.regularizers.values():
            for reg in regs:
                func = reg.get("func")
                if hasattr(func, "set_diagnostic_sample_indices"):
                    func.set_diagnostic_sample_indices(selected)

    def set_amplitude_diagnostic_context(self, *, data_name=None):
        normalized = None if data_name is None else str(data_name).strip().lower()
        previous = getattr(self, "_amplitude_diagnostic_data_name", None)
        self._amplitude_diagnostic_data_name = normalized
        if previous is not None and previous != normalized:
            self.clear_lens_light_mge_fit_cache()

    def clear_lens_light_mge_fit_cache(self):
        """Drop reusable MGE fits when the operator's data context changes."""
        self._lens_light_mge_fit_cache = {}
        self._lens_light_mge_fit_cache_hits = 0
        self._lens_light_mge_fit_cache_misses = 0
        self._lens_light_mge_cache = None
        self._source_amplitude_reference_cache = None

    def set_lens_light_mge_sample_curation(self, rows):
        """Attach reviewed per-sample MGE policies for the current logical batch.

        This runtime context is produced from the version-controlled mock
        curation registry.  It never changes the underlying image tensors; it
        only resolves approved per-phase fit settings.  Reference centres are
        owned independently by the reviewed light-centre resolver.
        """
        if rows is None:
            self._lens_light_mge_sample_curation = []
            return
        cleaned = []
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError("lens-light MGE sample curation rows must be mappings")
            cleaned.append(dict(row))
        self._lens_light_mge_sample_curation = cleaned

    def _lens_light_mge_curation_entry(self, section, sample_index, batch_size):
        rows = list(getattr(self, "_lens_light_mge_sample_curation", []) or [])
        if not rows:
            return {"reviewed": False, "action": "default", "scope": None}
        if len(rows) != int(batch_size):
            raise RuntimeError(
                "lens-light MGE curation row count does not match current batch: "
                f"rows={len(rows)} batch={int(batch_size)}"
            )
        entry = rows[int(sample_index)].get(section, {}) or {}
        if not isinstance(entry, dict):
            raise TypeError(f"lens-light MGE curation {section} entry must be a mapping")
        return dict(entry)

    @staticmethod
    def _lens_light_mge_config_with_curation(base, entry):
        if str(entry.get("action", "default")).strip().lower() != "use_settings":
            return base
        settings = dict(entry.get("settings", {}) or {})
        if not settings:
            return base
        allowed = set(LensLightMGEConfig.__dataclass_fields__)
        unknown = sorted(set(settings) - allowed)
        if unknown:
            raise ValueError(f"unsupported reviewed LensLightMGEConfig fields: {unknown}")
        return replace(base, **settings)

    def _foreground_support(self, component, valid, aperture, arc, reviewed, center_yx,
                            *, minimum_support=1, legacy_exclude_arcs=True):
        policy = getattr(self, "foreground_mask_policy", None)
        settings = {"exclude_arcs": legacy_exclude_arcs, "core_admission": "off"} if policy is None else policy[component]
        core = None
        if policy is not None:
            radius = policy.get("core_radius_pixels")
            if radius is None:
                radius = float(policy["core_radius_arcsec"]) * (valid.shape[-2] - 1) / self.image_fov
            yy, xx = torch.meshgrid(torch.arange(valid.shape[-2], device=valid.device),
                                    torch.arange(valid.shape[-1], device=valid.device), indexing="ij")
            core = (torch.hypot(yy - float(center_yx[0]), xx - float(center_yx[1])) <= float(radius)).reshape(valid.shape)
        return select_foreground_light_fit_mask(
            valid, aperture_mask=aperture, arc_exclusion_mask=arc if settings["exclude_arcs"] else None,
            reviewed_light_exclusion_mask=reviewed, protected_core_mask=core,
            admission_mode=settings["core_admission"], minimum_support=minimum_support,
            protected_core_center_yx=center_yx,
        )

    def restore_observation_center_state(self, state):
        """Restore materialized scientific input; workers must call this for every sample."""
        self._resolved_observation_center_yx = None
        self._resolved_observation_center_shape_hw = None
        self._observation_center_metadata = {}
        if state is not None:
            centres = torch.as_tensor(state["center_yx"], device=self.device)
            if centres.ndim != 2 or centres.shape[1] != 2 or not torch.isfinite(centres).all():
                raise ValueError("persisted observation centres must be finite [batch,2]")
            self._resolved_observation_center_yx = (centres[:, 0], centres[:, 1])
            self._resolved_observation_center_shape_hw = tuple(state["shape_hw"])
            self._observation_center_metadata = dict(state.get("metadata", {}))

    def restore_indexed_observation_centres(self, sample_ids, shape_hw):
        """Use precompute-owned centres for READY-gated inference, without another search."""
        states = []
        for sample_id in sample_ids:
            row = self._lens_light_mge_cache_index.get(int(sample_id))
            if row is None or row.get("observation_center") is None:
                raise RuntimeError(f"required persisted observation centre missing for global sample {sample_id}")
            state = row["observation_center"]
            if tuple(state["shape_hw"]) != tuple(shape_hw):
                raise ValueError("persisted observation centre grid differs from inference measurement")
            states.append(state)
        modes = {state["metadata"].get("center_mode") for state in states}
        if len(modes) != 1:
            raise ValueError("indexed observation centre policies differ within the batch")
        mode = modes.pop()
        if self.observation_center.mode == "mock_gt_lens_light" and mode != "mock_gt_lens_light":
            raise ValueError("GT-centred mock requires GT-centred materialized observation centres")
        metadata = {"center_source": "materialized_precompute", "center_mode": mode,
                    "truth_assisted": mode == "mock_gt_lens_light",
                    "center_search_performed": mode != "mock_gt_lens_light"}
        if all("foreground_support" in state["metadata"] for state in states):
            metadata["foreground_support"] = [state["metadata"]["foreground_support"][0] for state in states]
        self.restore_observation_center_state({"center_yx": [state["center_yx"][0] for state in states],
            "shape_hw": list(shape_hw), "metadata": metadata})

    def _resolved_gt_lens_light_center_yx(self, sample_index, batch_size):
        center = getattr(self, "_gt_lens_light_center_yx", None)
        if center is None:
            return None
        cy, cx = center
        cy = torch.as_tensor(cy).reshape(-1)
        cx = torch.as_tensor(cx).reshape(-1)
        if cy.numel() != int(batch_size) or cx.numel() != int(batch_size):
            raise RuntimeError(
                "GT lens-light centre batch does not match current MGE batch: "
                f"center={cy.numel()} batch={int(batch_size)}"
            )
        return float(cy[int(sample_index)].detach().cpu()), float(cx[int(sample_index)].detach().cpu())

    def _reviewed_light_exclusion_for_sample(self, sample_index, batch_size, ref_like):
        mask = getattr(self, "_reviewed_light_exclusion_mask", None)
        if mask is None:
            return torch.zeros_like(ref_like, dtype=torch.bool)
        mask = torch.as_tensor(mask, device=ref_like.device, dtype=torch.bool)
        if mask.ndim == 3:
            mask = mask[:, None]
        if mask.ndim != 4 or int(mask.shape[0]) != int(batch_size) or tuple(mask.shape[-2:]) != tuple(ref_like.shape[-2:]):
            raise RuntimeError(
                "reviewed light-exclusion mask does not match current MGE batch/spatial shape: "
                f"mask={tuple(mask.shape)} ref={tuple(ref_like.shape)}"
            )
        if int(mask.shape[1]) != 1:
            mask = mask.any(dim=1, keepdim=True)
        return mask[int(sample_index):int(sample_index)+1]

    def _lens_light_mge_curation_row(self, sample_index, batch_size):
        rows = list(getattr(self, "_lens_light_mge_sample_curation", []) or [])
        if not rows:
            return {}
        if len(rows) != int(batch_size):
            raise RuntimeError(
                "lens-light MGE curation row count does not match current batch: "
                f"rows={len(rows)} batch={int(batch_size)}"
            )
        return dict(rows[int(sample_index)])

    def set_lens_light_amplitude_mge_cache_directory(self, directory):
        """Set persistent scalar-amplitude MGE cache beside the defining data."""
        self._lens_light_amplitude_mge_cache_directory = (
            None if directory is None else Path(directory)
        )

    def set_lens_light_mge_cache_strict(self, strict: bool):
        """Control whether persistent MGE cache I/O errors are fatal.

        Normal inference keeps this false: cache files are an optimization and
        provenance aid, so a corrupt/unwritable cache must not stop sampling.
        Dedicated precompute jobs set this true because producing valid cache
        entries is their only purpose.
        """
        self._lens_light_mge_cache_strict = bool(strict)

    def _handle_lens_light_mge_cache_error(self, *, cache_kind: str, action: str, exc: Exception):
        message = f"Lens-light {cache_kind} MGE cache {action} failed: {exc}"
        if bool(getattr(self, "_lens_light_mge_cache_strict", False)):
            raise RuntimeError(message) from exc
        warnings.warn(message + "; treating as a cache miss and continuing", RuntimeWarning, stacklevel=2)

    def set_lens_light_regularizer_mge_cache_directory(self, directory):
        """Set the persistent two-anchor MGE cache directory for the current data source."""
        self._lens_light_regularizer_mge_cache_directory = (
            None if directory is None else Path(directory)
        )
        self._lens_light_regularizer_mge_profile = None

    def set_lens_light_mge_cache_lookup(self, index=None, *, policy="prefer", lookup="content"):
        """Configure persistent MGE lookup/fallback semantics.

        ``manifest_index`` resolves a stable logical sample ID to the exact
        sidecar key recorded by offline precompute.  ``require`` forbids SciPy
        fitting when that precomputed product cannot be resolved/loaded.
        """
        policy = str(policy or "prefer").strip().lower()
        lookup = str(lookup or "content").strip().lower()
        if policy not in {"prefer", "require", "off"}:
            raise ValueError(f"Unsupported MGE cache policy {policy!r}")
        if lookup not in {"content", "manifest_index"}:
            raise ValueError(f"Unsupported MGE cache lookup {lookup!r}")
        if policy == "require" and lookup != "manifest_index":
            raise ValueError("mge_cache.policy='require' requires lookup='manifest_index'")
        samples = {}
        if index is not None:
            samples = getattr(index, "samples", index)
            if not isinstance(samples, dict) and not hasattr(samples, "get"):
                raise TypeError("MGE cache index must provide a sample mapping")
        self._lens_light_mge_cache_policy = policy
        self._lens_light_mge_cache_lookup = lookup
        self._lens_light_mge_cache_index = samples
        self._lens_light_mge_cache_sample_ids = None
        self.set_lens_light_mge_cache_strict(policy == "require")

    def set_lens_light_mge_cache_sample_ids(self, sample_ids):
        """Bind the current execution batch to stable logical/global sample IDs."""
        if sample_ids is None:
            self._lens_light_mge_cache_sample_ids = None
            return
        self._lens_light_mge_cache_sample_ids = tuple(int(value) for value in sample_ids)

    def _indexed_lens_light_mge_key(self, cache_kind: str, sample_index: int):
        policy = str(getattr(self, "_lens_light_mge_cache_policy", "prefer"))
        if policy == "off":
            return None, None
        if str(getattr(self, "_lens_light_mge_cache_lookup", "content")) != "manifest_index":
            return None, None
        sample_ids = getattr(self, "_lens_light_mge_cache_sample_ids", None)
        if sample_ids is None or int(sample_index) >= len(sample_ids):
            if policy == "require":
                raise RuntimeError(
                    f"Required precomputed {cache_kind} MGE has no bound logical sample ID "
                    f"for batch position {sample_index}"
                )
            return None, None
        sample_id = int(sample_ids[int(sample_index)])
        row = getattr(self, "_lens_light_mge_cache_index", {}).get(sample_id)
        field = f"{cache_kind}_cache_key"
        key = None if row is None else row.get(field)
        if not key and policy == "require":
            raise RuntimeError(
                f"Required precomputed {cache_kind} MGE is not indexed for "
                f"global_sample_index={sample_id}"
            )
        return sample_id, (None if not key else str(key))

    def _raise_required_mge_cache_miss(self, *, cache_kind: str, sample_id, cache_key):
        if str(getattr(self, "_lens_light_mge_cache_policy", "prefer")) != "require":
            return
        raise RuntimeError(
            f"Required precomputed {cache_kind} MGE sidecar is unavailable for "
            f"global_sample_index={sample_id} expected_key={cache_key}; "
            "production inference is forbidden from refitting. Run the mock5000 "
            "MGE cache preflight/CPU resume before relaunching GPU inference."
        )

    def _lens_light_mge_profile_regularizers(self):
        out = []
        radial_names = {
            "lens_light_arc_clump_suppression",
            "lens_light_radial_curvature",
            "source_lens_light_swap",
        }
        for reg in self.regularizers.get("image_plane", []):
            if str(reg.get("name", "")) not in radial_names:
                continue
            func = reg.get("func")
            if (getattr(func, "radial_geometry", None) == "elliptical_mge_profile"
                    and getattr(func, "mode", None) != "pointwise_mge"):
                out.append(reg)
        return out

    def _static_regularizer_diagnostic_request(self, sample_index):
        """Build provenance/routing metadata for static regularizer diagnostics."""
        data_name = getattr(self, "_regularizer_diagnostic_data_name", None)
        request = {"sample_index": int(sample_index)}
        if data_name is not None:
            request["data_name"] = str(data_name)
        if str(data_name or "").strip().lower() == "fits_observation":
            request["scope"] = "shared"
        return request

    def _save_lens_light_regularizer_mge_diagnostics(
        self,
        *,
        measurement,
        reference_image,
        target_union,
        arc_exclusion,
        center_yx,
        valid_mask,
        profile,
        source_kind,
    ):
        """Render the authoritative prepared two-anchor MGE geometry and masks.

        This function never fits an MGE.  It consumes only the already-prepared
        runtime profile and the exact masks that define regularizer execution.
        """
        registry = getattr(self, "_diagnostic_artifact_registry", None)
        if registry is None:
            return []
        regs = self._lens_light_mge_profile_regularizers()
        if not regs:
            return []
        ref = torch.as_tensor(reference_image).detach().float().cpu()
        target_union_cpu = target_union.detach().bool().cpu()
        arc_exclusion_cpu = arc_exclusion.detach().bool().cpu()
        valid_cpu = valid_mask.detach().bool().cpu()
        center_cpu = center_yx.detach().float().cpu()
        radii_cpu = profile["radii_pixels"].detach().float().cpu()
        q_cpu = profile["axis_ratios"].detach().float().cpu()
        pa_cpu = profile["position_angles_deg"].detach().float().cpu()
        batch_start = int(getattr(self, "_amplitude_batch_start", 0) or 0)
        saved = []

        if getattr(self, "_lensed_source_mask_bundle", None) is not None:
            center_kwargs = {
                "gt_kappa_center_yx": (center_yx[:, 0], center_yx[:, 1]),
                "gt_kappa_shape_hw": tuple(int(v) for v in measurement.shape[-2:]),
            }
        else:
            center_kwargs = {}

        # Shared two-anchor fit diagnostic: one artifact per genuinely distinct
        # prepared input/profile, independent of how many regularizers reuse it.
        for b in range(int(ref.shape[0])):
            global_index = batch_start + b
            shared_payload = {
                "reference": ref[b : b + 1],
                "target_union": target_union_cpu[b : b + 1],
                "arc_exclusion": arc_exclusion_cpu[b : b + 1],
                "valid": valid_cpu[b : b + 1],
                "center": center_cpu[b : b + 1],
                "radii": radii_cpu[b : b + 1],
                "axis_ratios": q_cpu[b : b + 1],
                "position_angles_deg": pa_cpu[b : b + 1],
                "source_kind": source_kind,
            }
            fingerprint = fingerprint_payload(shared_payload)
            out_path, should_render = registry.reserve(
                kind="regularizers/mge_geometry",
                diagnostic_id="lens_light_two_anchor_mge",
                fingerprint=fingerprint,
                request=self._static_regularizer_diagnostic_request(global_index),
                metadata={"source_kind": source_kind},
            )
            if should_render:
                render_two_anchor_mge_geometry(
                    out_path,
                    reference=ref[b : b + 1],
                    target_union=target_union_cpu[b : b + 1],
                    arc_exclusion=arc_exclusion_cpu[b : b + 1],
                    valid_mask=valid_cpu[b : b + 1],
                    center_yx=center_cpu[b : b + 1],
                    radii_pixels=radii_cpu[b : b + 1],
                    axis_ratios=q_cpu[b : b + 1],
                    position_angles_deg=pa_cpu[b : b + 1],
                    source_kind=source_kind,
                )
            saved.append(str(out_path))

        # Per-regularizer target/baseline/bin geometry. Human diagnostic IDs
        # own the browsable namespace; identical payloads under the same ID are
        # deduplicated even when separate DAPS/PnP-DM config entries requested them.
        hard_valid = valid_mask.bool()
        mask_call_context = {"mask_ref": torch.as_tensor(measurement, device=self.device)}
        for reg in regs:
            func = reg["func"]
            diag_id = str(reg.get("diagnostic_id") or reg.get("name"))
            diag_key = str(reg.get("diag_key") or diag_id)
            if not (bool(getattr(func, "ellipse_save_diagnostic", False)) or bool(getattr(func, "mask_save_diagnostic", False))):
                continue
            wrapper = dict(reg.get("kwargs", {}))
            mask_cfg = {k: wrapper[k] for k in wrapper if k in self.REGULARIZER_MASK_CONFIG_KEYS}
            baseline_cfg = {k: wrapper[k] for k in wrapper if k in self.REGULARIZER_BASELINE_MASK_CONFIG_KEYS}
            target_mask, _n, _identity = self._build_regularizer_mask_for_call(
                "image_plane", torch.as_tensor(measurement, device=self.device), mask_cfg, mask_call_context
            )
            baseline_mask, _bn, _bid = self._build_baseline_regularizer_mask_for_call(
                "image_plane", torch.as_tensor(measurement, device=self.device), baseline_cfg, mask_cfg, mask_call_context
            )
            if target_mask is None or baseline_mask is None:
                continue
            target_mask = (target_mask > 0) & hard_valid
            baseline_mask = (baseline_mask > 0) & hard_valid
            if target_mask.shape[1] != 1:
                target_mask = target_mask.any(dim=1, keepdim=True)
            if baseline_mask.shape[1] != 1:
                baseline_mask = baseline_mask.any(dim=1, keepdim=True)
            _rr, bin_index = func._radial_bin_geometry(
                torch.as_tensor(measurement, device=self.device),
                baseline_mask.to(dtype=torch.as_tensor(measurement).dtype, device=self.device),
                ellipse_profile_runtime=profile,
                **center_kwargs,
            )
            target_cpu = target_mask.detach().cpu()
            baseline_cpu = baseline_mask.detach().cpu()
            bins_cpu = bin_index.detach().cpu()
            for b in range(int(target_cpu.shape[0])):
                global_index = batch_start + b
                payload = {
                    "reference": ref[b : b + 1],
                    "target": target_cpu[b : b + 1],
                    "baseline": baseline_cpu[b : b + 1],
                    "bin_index": bins_cpu[b : b + 1],
                    "center": center_cpu[b : b + 1],
                    "radii": radii_cpu[b : b + 1],
                    "axis_ratios": q_cpu[b : b + 1],
                    "position_angles_deg": pa_cpu[b : b + 1],
                    "central_exclusion_radius_pixels": getattr(func, "diagnostic_central_exclusion_radius_pixels", None),
                }
                fingerprint = fingerprint_payload(payload)
                out_path, should_render = registry.reserve(
                    kind="regularizers/mask_geometry",
                    diagnostic_id=diag_id,
                    fingerprint=fingerprint,
                    request={
                        **self._static_regularizer_diagnostic_request(global_index),
                        "diag_key": diag_key,
                    },
                    metadata={
                        "radial_geometry": "elliptical_mge_profile",
                        "regularizer_name": str(reg.get("name")),
                        "diag_key": diag_key,
                    },
                )
                if should_render:
                    render_radial_regularizer_geometry(
                        out_path,
                        reference=ref[b : b + 1],
                        target_mask=target_cpu[b : b + 1],
                        baseline_mask=baseline_cpu[b : b + 1],
                        radial_bin_index=bins_cpu[b : b + 1],
                        center_yx=center_cpu[b : b + 1],
                        regularizer_name=str(reg.get("name")),
                        diagnostic_id=diag_id,
                        central_exclusion_radius_pixels=getattr(
                            func, "diagnostic_central_exclusion_radius_pixels", None
                        ),
                    )
                saved.append(str(out_path))
        return saved

    def _save_lens_light_regularizer_mge_diagnostics_nonfatal(self, **kwargs):
        """Best-effort rendering for an already-authoritative MGE profile.

        The MGE fit/profile and masks can change inference and remain strict.
        Their PNG/manifest visualization is derived content and must never own
        whether the sampler may proceed.
        """
        registry = getattr(self, "_diagnostic_artifact_registry", None)
        root = None if registry is None else Path(registry.root).parent
        return run_nonfatal_postprocess(
            self._save_lens_light_regularizer_mge_diagnostics,
            root=root,
            stage="lens_light_regularizer_mge_diagnostics",
            default=[],
            **kwargs,
        )

    @profile_mge_preparation("regularizer")
    def prepare_lens_light_regularizer_mge_profile(self, measurement):
        """Fit/load one two-anchor MGE profile per current batch item.

        The outer anchor radius is the furthest pixel touched by the union of
        the configured clump/hole targets. Source-image selection and whether arc
        pixels are excluded from the outer anchor only or from both anchors are
        explicit operator policies. Historical synthetic runs default to the
        rendered clean host lens light, observations use the measured image, and
        the observation-matched mock profile opts into measured-image fitting with
        all-anchor arc exclusion.
        """
        regs = self._lens_light_mge_profile_regularizers()
        if not regs:
            self._lens_light_regularizer_mge_profile = None
            return None
        ref = torch.as_tensor(measurement, device=self.device)

        # A configured full lens-light reference owns the regularizer geometry.
        # This is not a failure fallback: if reference fitting was requested but
        # failed, orchestration raises before sampling and this branch is never
        # reached. With no full reference, the established two-anchor SciPy path
        # below remains the designed behavior.
        full_reference = getattr(self, "_lens_light_reference", None)
        derived_geometry = (
            None if full_reference is None else getattr(full_reference, "derived_geometry", None)
        )
        if derived_geometry is not None:
            metadata = dict(getattr(full_reference, "metadata", {}) or {})
            if metadata.get("source_kind") == "full_lens_light_fit" or metadata.get("fit_backend") is not None:
                convention = metadata.get("derived_position_angle_convention")
                if convention != CANONICAL_LENS_LIGHT_PA_CONVENTION:
                    raise RuntimeError(
                        "Full lens-light reference geometry PA convention is not canonical: "
                        f"expected={CANONICAL_LENS_LIGHT_PA_CONVENTION!r}, got={convention!r}. "
                        "Regenerate the derived lens-light reference geometry cache."
                    )
            radii_arcsec = derived_geometry["radii_arcsec"].to(
                device=ref.device, dtype=ref.dtype
            )
            axis_ratios = derived_geometry["axis_ratios"].to(
                device=ref.device, dtype=ref.dtype
            )
            position_angles = derived_geometry["position_angles_deg"].to(
                device=ref.device, dtype=ref.dtype
            )
            center_yx = derived_geometry.get("center_yx")
            if center_yx is None:
                raise RuntimeError(
                    "Full lens-light reference geometry is missing the fitted center_yx required "
                    "by elliptical_mge_profile"
                )
            center_yx = center_yx.to(device=ref.device, dtype=ref.dtype)
            if int(radii_arcsec.shape[0]) != int(ref.shape[0]) or tuple(center_yx.shape) != (int(ref.shape[0]), 2):
                raise RuntimeError(
                    "Full lens-light reference geometry batch/center does not match the current sampling batch"
                )
            profile = {
                "radii_pixels": radii_arcsec / float(self.image_pixel_scale),
                "axis_ratios": axis_ratios,
                "position_angles_deg": position_angles,
                "center_yx": center_yx,
            }
            # Validate the resolved profile using the regularizer's own strict
            # nested-isophote implementation rather than repairing it here.
            first = regs[0]["func"]
            first._radial_bin_geometry(
                ref,
                torch.ones_like(ref[:, :1]),
                ellipse_profile_runtime=profile,
            )
            self._lens_light_regularizer_mge_profile = profile
            # A persisted/full lens-light reference provides the MGE geometry
            # directly, so the fitting branch below is intentionally skipped.
            # Do not skip its diagnostic side effect, however: replay runs that
            # reuse a fitted reference still need the exact clump/hole target,
            # baseline and radial-bin geometry recorded for audit/QC.
            if getattr(self, "_diagnostic_artifact_registry", None) is not None:
                target_union = torch.zeros(
                    (ref.shape[0], 1, ref.shape[-2], ref.shape[-1]),
                    dtype=torch.bool,
                    device=ref.device,
                )
                arc_exclusion = torch.zeros_like(target_union)
                bundle = getattr(self, "_lensed_source_mask_bundle", None)
                if bundle is not None:
                    target_union = (bundle.arc_pixels | bundle.arc_ring).to(device=ref.device)
                    arc_exclusion = bundle.arc_pixels.to(device=ref.device)
                else:
                    mask_context = {"mask_ref": ref}
                    for reg in regs:
                        wrapper = dict(reg.get("kwargs", {}))
                        mask_cfg = {
                            key: wrapper[key]
                            for key in wrapper
                            if key in self.REGULARIZER_MASK_CONFIG_KEYS
                        }
                        mask, _normalize, _identity = self._build_regularizer_mask_for_call(
                            "image_plane", ref, mask_cfg, mask_context
                        )
                        if mask is None:
                            raise RuntimeError(
                                "elliptical_mge_profile requires explicit clump/hole target masks"
                            )
                        mask_bool = mask.to(device=ref.device) > 0
                        if mask_bool.shape[1] != 1:
                            mask_bool = mask_bool.any(dim=1, keepdim=True)
                        target_union |= mask_bool
                        if getattr(reg["func"], "residual_mode", None) in {"clump", "excess"}:
                            arc_exclusion |= mask_bool
                valid = self._hard_valid_mask_like(ref).amin(dim=1, keepdim=True) > 0
                target_union &= valid
                arc_exclusion &= valid
                reference_image = full_reference.measurement_pre_psf_physical.to(
                    device=ref.device, dtype=ref.dtype
                )
                self._save_lens_light_regularizer_mge_diagnostics_nonfatal(
                    measurement=ref,
                    reference_image=reference_image,
                    target_union=target_union,
                    arc_exclusion=arc_exclusion,
                    center_yx=center_yx,
                    valid_mask=valid,
                    profile=profile,
                    source_kind="full_lens_light_reference",
                )
            print(
                "[lens-light regularizer MGE] resolved_source=full_lens_light_reference "
                f"backend={metadata.get('fit_backend')} cache_key={metadata.get('fit_cache_key')}",
                flush=True,
            )
            return profile
        if ref.ndim != 4 or int(ref.shape[1]) != 1:
            raise RuntimeError(
                "elliptical_mge_profile currently requires a single-band NCHW measurement"
            )
        first = regs[0]["func"]
        recipe_signature = (
            float(first.ellipse_mge_profile_inner_radius_pixels),
            int(first.ellipse_mge_profile_num_gaussians),
            float(first.ellipse_mge_profile_sigma_min_pixels),
            first.ellipse_mge_profile_sigma_max_pixels,
            float(first.ellipse_mge_profile_center_half_width_pixels),
            float(first.ellipse_mge_profile_axis_ratio_min),
            bool(first.ellipse_mge_profile_cache),
        )
        for reg in regs[1:]:
            func = reg["func"]
            other = (
                float(func.ellipse_mge_profile_inner_radius_pixels),
                int(func.ellipse_mge_profile_num_gaussians),
                float(func.ellipse_mge_profile_sigma_min_pixels),
                func.ellipse_mge_profile_sigma_max_pixels,
                float(func.ellipse_mge_profile_center_half_width_pixels),
                float(func.ellipse_mge_profile_axis_ratio_min),
                bool(func.ellipse_mge_profile_cache),
            )
            if other != recipe_signature:
                raise ValueError("clump/hole elliptical_mge_profile configurations must match")

        target_union = torch.zeros((ref.shape[0], 1, ref.shape[-2], ref.shape[-1]), dtype=torch.bool, device=ref.device)
        arc_exclusion = torch.zeros_like(target_union)
        reviewed_light_exclusion = torch.zeros_like(target_union)
        stored_light_exclusion = getattr(self, "_reviewed_light_exclusion_mask", None)
        if stored_light_exclusion is not None:
            reviewed_light_exclusion = torch.as_tensor(
                stored_light_exclusion, device=ref.device, dtype=torch.bool
            )
            if reviewed_light_exclusion.ndim == 3:
                reviewed_light_exclusion = reviewed_light_exclusion[:, None]
            if tuple(reviewed_light_exclusion.shape) != tuple(target_union.shape):
                raise RuntimeError(
                    "reviewed light-exclusion mask does not match regularizer MGE measurement shape"
                )
        bundle = getattr(self, "_lensed_source_mask_bundle", None)
        if bundle is not None:
            target_union = (bundle.arc_pixels | bundle.arc_ring).to(device=ref.device)
            arc_exclusion = bundle.arc_pixels.to(device=ref.device)
            host_source_image = bundle.host_lens_light_image
            if host_source_image is None:
                raise RuntimeError("elliptical_mge_profile synthetic runs require host_lens_light_image")
            host_source_image = host_source_image.to(device=ref.device, dtype=ref.dtype)
            source_mode = getattr(self, "lens_light_regularizer_mge_source_mode", "auto")
            if source_mode == "auto":
                source_mode = "host_lens_light"
            if source_mode == "host_lens_light":
                source_image = host_source_image
                source_kind = "host_lens_light"
            elif source_mode == "measurement_arc_excluded":
                source_image = ref.detach()
                source_kind = "measurement_arc_excluded"
            else:
                raise RuntimeError(
                    f"Synthetic mask-bundle MGE cannot use source mode {source_mode!r}"
                )
            # Maintained mock campaigns materialize one reviewed clean-light centre
            # per sample.  It is authoritative for lens-light/MGE geometry and is
            # deliberately independent of the kappa/mass centre.
            gt_light_center = getattr(self, "_gt_lens_light_center_yx", None)
            if gt_light_center is not None:
                cy, cx = gt_light_center
                center = torch.stack(
                    (
                        torch.as_tensor(cy, device=ref.device, dtype=ref.dtype),
                        torch.as_tensor(cx, device=ref.device, dtype=ref.dtype),
                    ),
                    dim=1,
                )
                if tuple(center.shape) != (int(ref.shape[0]), 2):
                    raise RuntimeError(
                        "resolved GT light centres do not match regularizer MGE batch"
                    )
            else:
                # Generic/non-materialized callers retain the deterministic clean
                # light fallback; production mock precompute always supplies the
                # reviewed centre explicitly.
                center_rows = []
                valid_for_center = self._hard_valid_mask_like(ref).amin(dim=1, keepdim=True) > 0
                for center_index in range(int(ref.shape[0])):
                    light_np = host_source_image[center_index, 0].detach().cpu().numpy()
                    valid_np = valid_for_center[center_index, 0].detach().cpu().numpy()
                    center_rows.append(central_smoothed_light_peak_yx(light_np, valid_mask=valid_np))
                center = torch.as_tensor(center_rows, device=ref.device, dtype=ref.dtype)
        else:
            mask_context = {"mask_ref": ref}
            for reg in regs:
                wrapper = dict(reg.get("kwargs", {}))
                mask_cfg = {
                    key: wrapper[key]
                    for key in wrapper
                    if key in self.REGULARIZER_MASK_CONFIG_KEYS
                }
                mask, _normalize, _identity = self._build_regularizer_mask_for_call(
                    "image_plane", ref, mask_cfg, mask_context
                )
                if mask is None:
                    raise RuntimeError("elliptical_mge_profile requires explicit clump/hole target masks")
                mask_bool = mask.to(device=ref.device) > 0
                if mask_bool.shape[1] != 1:
                    mask_bool = mask_bool.any(dim=1, keepdim=True)
                target_union |= mask_bool
                if getattr(reg["func"], "residual_mode", None) in {"clump", "excess"}:
                    arc_exclusion |= mask_bool
            hard_valid = self._hard_valid_mask_like(ref).amin(dim=1, keepdim=True) > 0
            target_union &= hard_valid
            arc_exclusion &= hard_valid
            source_mode = getattr(self, "lens_light_regularizer_mge_source_mode", "auto")
            if source_mode not in {"auto", "observation"}:
                raise RuntimeError(
                    f"Observation-style MGE cannot use source mode {source_mode!r} without a synthetic mask bundle"
                )
            source_image = ref.detach()
            cy, cx = first._center_yx(
                int(ref.shape[0]), int(ref.shape[-2]), int(ref.shape[-1]), ref.dtype, ref.device,
                gt_kappa_center_yx=getattr(self, "_gt_kappa_center_yx", None),
                gt_kappa_shape_hw=getattr(self, "_gt_kappa_shape_hw", None),
                gt_lens_light_center_yx=getattr(self, "_gt_lens_light_center_yx", None),
                gt_lens_light_shape_hw=getattr(self, "_gt_lens_light_shape_hw", None),
                observation_center_yx=getattr(self, "_resolved_observation_center_yx", None),
                observation_center_shape_hw=getattr(self, "_resolved_observation_center_shape_hw", None),
                kappa_phys=None, lens_light_image=None,
                context="lens-light two-anchor MGE center",
            )
            center = torch.stack((cy, cx), dim=1)
            source_kind = "observation"

        if getattr(self, "foreground_mask_policy", None) is not None:
            cy_obs, cx_obs = self._observation_center_yx(ref)
            center = torch.stack((cy_obs, cx_obs), dim=1)
            if bundle is None:
                arc_exclusion = self._arc_mask_from_config(self._canonical_arc_mask_cfg("default_arc"), ref) > 0.5
                if arc_exclusion.shape[1] != 1:
                    arc_exclusion = arc_exclusion.any(dim=1, keepdim=True)

        valid = self._hard_valid_mask_like(ref).amin(dim=1, keepdim=True) > 0
        sigma = self._mge_noise_sigma_map(ref)
        # The two-anchor regularizer fit is a separate MGE call from scalar
        # amplitude initialization, but it must honor the same explicit MGE
        # failure policy.  This is especially important for large mock batches:
        # one difficult host-light geometry must not abort the batch when the
        # experiment has deliberately opted into failure_policy='robust'.
        amplitude_mge_config = getattr(
            getattr(self, "lens_light_amplitude", None), "mge", None
        )
        inner_config = LensLightMGEConfig(
            fit_radius_pixels=recipe_signature[0],
            num_gaussians=recipe_signature[1],
            sigma_min_pixels=recipe_signature[2],
            sigma_max_pixels=recipe_signature[3],
            center_half_width_pixels=recipe_signature[4],
            axis_ratio_min=recipe_signature[5],
            failure_policy=str(getattr(amplitude_mge_config, "failure_policy", "error")),
            extended_retry_maxiter=int(
                getattr(amplitude_mge_config, "extended_retry_maxiter", 180)
            ),
            fallback_mode=str(
                getattr(amplitude_mge_config, "fallback_mode", "measurement_peak")
            ),
        )
        yy, xx = torch.meshgrid(
            torch.arange(ref.shape[-2], device=ref.device, dtype=ref.dtype),
            torch.arange(ref.shape[-1], device=ref.device, dtype=ref.dtype),
            indexing="ij",
        )
        radii_rows, q_rows, pa_rows, fitted_center_rows, cache_keys = [], [], [], [], []
        cache_hits = 0
        cache_misses = 0
        memory_hits = 0
        persistent_hits = 0
        indexed_hits = 0
        content_hits = 0
        indexed_key_mismatches = 0
        fit_count = 0
        cache_dir = self._lens_light_regularizer_mge_cache_directory
        batch_size = int(ref.shape[0])
        progress_every = max(1, batch_size // 10)
        progress_started = time.monotonic()
        print(
            "[lens-light regularizer MGE] prepare start "
            f"batch={batch_size} cache_enabled={bool(first.ellipse_mge_profile_cache)} "
            f"policy={getattr(self, '_lens_light_mge_cache_policy', 'prefer')} "
            f"lookup={getattr(self, '_lens_light_mge_cache_lookup', 'content')} "
            f"cache_dir={cache_dir}",
            flush=True,
        )
        for index in range(batch_size):
            target_i = target_union[index, 0]
            if not bool(target_i.any()):
                raise RuntimeError("elliptical_mge_profile target union is empty")
            curation_entry = self._lens_light_mge_curation_entry(
                "regularizer_mge", index, batch_size
            )
            cy_i = float(center[index, 0].detach().cpu())
            cx_i = float(center[index, 1].detach().cpu())
            inner_config_i = self._lens_light_mge_config_with_curation(
                inner_config, curation_entry
            )
            rr_i = torch.sqrt((yy - cy_i) ** 2 + (xx - cx_i) ** 2)
            outer_radius = float(rr_i[target_i].max().detach().cpu())
            source_np = source_image[index, 0].detach().cpu().numpy()
            sigma_np = sigma[index, 0].detach().cpu().numpy()
            valid_np = valid[index, 0].detach().cpu().numpy()
            arc_np = arc_exclusion[index, 0].detach().cpu().numpy()
            light_exclusion_np = reviewed_light_exclusion[index, 0].detach().cpu().numpy()
            target_np = target_i.detach().cpu().numpy()
            inner_arc_np = None
            mask_policy = getattr(self, "foreground_mask_policy", None)
            support_kwargs = {}
            if mask_policy is not None:
                inner_setting = mask_policy["regularizer_inner_mge"]
                outer_setting = mask_policy["regularizer_outer_mge"]
                inner_arc_np = arc_np if inner_setting["exclude_arcs"] else np.zeros_like(arc_np)
                support_kwargs = {"inner_admission_mode": inner_setting["core_admission"],
                                  "outer_admission_mode": outer_setting["core_admission"],
                                  "outer_exclude_arcs": outer_setting["exclude_arcs"]}
                core_radius = mask_policy.get("core_radius_pixels")
                if core_radius is None:
                    core_radius = float(mask_policy["core_radius_arcsec"]) * (ref.shape[-2] - 1) / self.image_fov
            else:
                core_radius = 0.0
            rows_np, cols_np = np.indices(valid_np.shape)
            core_np = None if float(core_radius) == 0 else (
                np.hypot(rows_np - cy_i, cols_np - cx_i) <= float(core_radius)
            )
            psf_np = self._psf_2d_for_sample(
                self.psf, sample_index=index, batch_size=int(ref.shape[0])
            )
            metadata = profile_fit_metadata(
                source_kind=source_kind,
                source_image=source_np,
                noise_sigma=sigma_np,
                psf_kernel=psf_np,
                valid_mask=valid_np,
                arc_exclusion_mask=arc_np,
                inner_arc_exclusion_mask=inner_arc_np,
                protected_core_mask=core_np,
                **support_kwargs,
                reviewed_light_exclusion_mask=light_exclusion_np,
                target_union_mask=target_np,
                center_yx=(cy_i, cx_i),
                inner_config=inner_config_i,
                outer_radius_pixels=outer_radius,
                foreground_mask_policy=mask_policy,
                persistent_cache_enabled=bool(first.ellipse_mge_profile_cache),
                arc_exclusion_scope=getattr(self, "lens_light_regularizer_mge_arc_exclusion_scope", "outer_only"),
            )
            sample_id, indexed_key = self._indexed_lens_light_mge_key("regularizer", index)
            # Certified indexed inference consumes the precompute's authoritative
            # sidecar key; rehashing a separately rendered image is not its identity.
            content_key = None if indexed_key is not None else profile_cache_key(metadata)
            from .amplitude_mge_policy import selection_cache_key, resolve_apertures
            if content_cache_key is not None:
                content_cache_key = selection_cache_key(content_cache_key, mge_config)
            policy = str(getattr(self, "_lens_light_mge_cache_policy", "prefer"))
            use_persistent = policy != "off" and bool(first.ellipse_mge_profile_cache)
            key = indexed_key or content_key
            indexed_key_mismatch = indexed_key is not None and content_key is not None and indexed_key != content_key
            result = self._lens_light_regularizer_mge_memory_cache.get(key)
            memory_hit = result is not None
            persistent_hit = False
            indexed_hit = False
            content_hit = False
            if result is None and use_persistent and indexed_key is not None:
                try:
                    result = load_cached_profile_by_key(cache_dir, indexed_key)
                    persistent_hit = result is not None
                    indexed_hit = result is not None
                except Exception as exc:
                    self._handle_lens_light_mge_cache_error(
                        cache_kind="regularizer", action="indexed load", exc=exc
                    )
                    result = None
                if result is None:
                    self._raise_required_mge_cache_miss(
                        cache_kind="regularizer", sample_id=sample_id, cache_key=indexed_key
                    )
            if result is None and use_persistent and policy != "require":
                try:
                    result = load_cached_profile(cache_dir, metadata)
                    persistent_hit = result is not None
                    content_hit = result is not None
                    if result is not None:
                        key = content_key
                except Exception as exc:
                    self._handle_lens_light_mge_cache_error(
                        cache_kind="regularizer", action="content load", exc=exc
                    )
                    result = None
            if result is None:
                self._raise_required_mge_cache_miss(
                    cache_kind="regularizer", sample_id=sample_id, cache_key=indexed_key
                )
                result = fit_two_anchor_profile(
                    source_image=source_np,
                    noise_sigma=sigma_np,
                    psf_kernel=psf_np,
                    center_yx=(cy_i, cx_i),
                    valid_mask=valid_np,
                    arc_exclusion_mask=arc_np,
                    inner_arc_exclusion_mask=inner_arc_np,
                    protected_core_mask=core_np,
                    **support_kwargs,
                    reviewed_light_exclusion_mask=light_exclusion_np,
                    outer_radius_pixels=outer_radius,
                    inner_config=inner_config_i,
                    arc_exclusion_scope=getattr(self, "lens_light_regularizer_mge_arc_exclusion_scope", "outer_only"),
                )
                key = content_key
                self._lens_light_regularizer_mge_memory_cache[key] = result
                if use_persistent:
                    try:
                        saved = save_cached_profile(
                            cache_dir,
                            metadata,
                            result,
                            fit_provenance={
                                "fit_measurement_sha256": array_sha256(source_np),
                                "execution_device": str(ref.device),
                            },
                        )
                        if saved is not None:
                            result = load_cached_profile_by_key(cache_dir, key)
                            self._lens_light_regularizer_mge_memory_cache[key] = result
                    except Exception as exc:
                        self._handle_lens_light_mge_cache_error(
                            cache_kind="regularizer", action="write", exc=exc
                        )
                cache_misses += 1
                fit_count += 1
                action = "fit"
            else:
                self._lens_light_regularizer_mge_memory_cache[key] = result
                cache_hits += 1
                if memory_hit:
                    memory_hits += 1
                    action = "memory_hit"
                elif persistent_hit:
                    persistent_hits += 1
                    if indexed_hit:
                        indexed_hits += 1
                        action = "indexed_hit"
                    elif content_hit:
                        content_hits += 1
                        action = "content_hit"
                    else:
                        action = "persistent_hit"
                else:
                    action = "cache_hit"
                if indexed_key_mismatch:
                    indexed_key_mismatches += 1
            processed = index + 1
            if (
                processed == 1
                or processed == batch_size
                or processed % progress_every == 0
            ):
                print(
                    "[lens-light regularizer MGE] progress "
                    f"processed={processed}/{batch_size} memory_hits={memory_hits} "
                    f"persistent_hits={persistent_hits} indexed_hits={indexed_hits} "
                    f"content_hits={content_hits} fits={fit_count} "
                    f"last_action={action} elapsed_s={time.monotonic() - progress_started:.1f}",
                    flush=True,
                )
            cache_keys.append(key)
            radii_rows.append(result["radii_pixels"])
            q_rows.append(result["axis_ratios"])
            pa_rows.append(result["position_angles_deg"])
            fitted_center_rows.append(
                result.get("inner", {}).get("fitted_center_yx", [cy_i, cx_i])
            )

        profile = {
            "radii_pixels": torch.as_tensor(radii_rows, dtype=ref.dtype, device=ref.device),
            "axis_ratios": torch.as_tensor(q_rows, dtype=ref.dtype, device=ref.device),
            "position_angles_deg": torch.as_tensor(pa_rows, dtype=ref.dtype, device=ref.device),
            "center_yx": torch.as_tensor(fitted_center_rows, dtype=ref.dtype, device=ref.device),
        }
        self._lens_light_regularizer_mge_profile = profile
        self._lens_light_regularizer_mge_cache_summary = {
            "batch_size": int(ref.shape[0]),
            "cache_hits": int(cache_hits),
            "cache_misses": int(cache_misses),
            "memory_hits": int(memory_hits),
            "persistent_hits": int(persistent_hits),
            "indexed_hits": int(indexed_hits),
            "content_hits": int(content_hits),
            "indexed_key_mismatches": int(indexed_key_mismatches),
            "fits": int(fit_count),
            "cache_directory": None if cache_dir is None else str(cache_dir),
            "cache_keys": list(cache_keys),
            "source_kind": source_kind,
            "arc_exclusion_scope": getattr(self, "lens_light_regularizer_mge_arc_exclusion_scope", "outer_only"),
        }
        self._save_lens_light_regularizer_mge_diagnostics_nonfatal(
            measurement=ref,
            reference_image=source_image,
            target_union=target_union,
            arc_exclusion=arc_exclusion,
            center_yx=profile["center_yx"],
            valid_mask=valid,
            profile=profile,
            source_kind=source_kind,
        )
        print(
            "[lens-light regularizer MGE] two-anchor profile "
            f"batch={ref.shape[0]} cache_hits={cache_hits} cache_misses={cache_misses} "
            f"memory_hits={memory_hits} persistent_hits={persistent_hits} "
            f"indexed_hits={indexed_hits} content_hits={content_hits} "
            f"indexed_key_mismatches={indexed_key_mismatches} fits={fit_count} "
            f"cache_dir={cache_dir}",
            flush=True,
        )
        return profile

    def build_lens_light_regularizer_trajectory_context(self, measurement):
        """Return static raw-trajectory context for lens-light baseline studies.

        The context contains only quantities that are fixed for a sampling
        batch: observation/noise/validity, exact clump/hole/baseline masks, the
        prepared two-anchor MGE geometry, and the resulting radial-bin map.
        Dynamic DAPS temporal regularizer state is maintained separately at
        completed outer-iteration boundaries and is deliberately not embedded
        in this static context; raw trajectories record its lightweight
        per-regularizer diagnostics alongside the semantic/likelihood states.
        """
        regs = self._lens_light_mge_profile_regularizers()
        if not regs:
            return None

        ref = torch.as_tensor(measurement, device=self.device)
        if ref.ndim != 4 or int(ref.shape[1]) != 1:
            raise RuntimeError(
                "lens-light trajectory analysis context requires single-band NCHW measurement"
            )
        profile = getattr(self, "_lens_light_regularizer_mge_profile", None)
        if profile is None:
            raise RuntimeError(
                "lens-light trajectory analysis context requires a prepared two-anchor MGE profile"
            )

        hard_valid = self._hard_valid_mask_like(ref).amin(dim=1, keepdim=True) > 0
        bundle = getattr(self, "_lensed_source_mask_bundle", None)

        clump_target = None
        hole_target = None
        baseline_support = None

        if bundle is not None and getattr(self, "foreground_mask_policy", None) is None:
            clump_target = bundle.arc_pixels.to(device=ref.device, dtype=torch.bool) & hard_valid
            hole_target = bundle.arc_ring.to(device=ref.device, dtype=torch.bool) & hard_valid
            baseline_support = bundle.baseline_support.to(device=ref.device, dtype=torch.bool) & hard_valid
            center_yx = bundle.center_yx.to(device=ref.device, dtype=ref.dtype)
            gt_center_kwargs = {
                "gt_kappa_center_yx": (center_yx[:, 0], center_yx[:, 1]),
                "gt_kappa_shape_hw": tuple(int(v) for v in ref.shape[-2:]),
            }
        else:
            mask_call_context = {"mask_ref": ref}
            baseline_candidates = []
            for reg in regs:
                wrapper = dict(reg.get("kwargs", {}))
                mask_cfg = {
                    key: wrapper[key]
                    for key in wrapper
                    if key in self.REGULARIZER_MASK_CONFIG_KEYS
                }
                baseline_cfg = {
                    key: wrapper[key]
                    for key in wrapper
                    if key in self.REGULARIZER_BASELINE_MASK_CONFIG_KEYS
                }
                target_mask, _normalize, _identity = self._build_regularizer_mask_for_call(
                    "image_plane", ref, mask_cfg, mask_call_context
                )
                if target_mask is None:
                    raise RuntimeError(
                        "lens-light trajectory analysis requires explicit clump/hole target masks"
                    )
                target_mask = (target_mask > 0) & hard_valid
                if target_mask.shape[1] != 1:
                    target_mask = target_mask.any(dim=1, keepdim=True)

                baseline_mask, _baseline_normalize, _baseline_identity = (
                    self._build_baseline_regularizer_mask_for_call(
                        "image_plane", ref, baseline_cfg, mask_cfg, mask_call_context
                    )
                )
                if baseline_mask is None:
                    raise RuntimeError(
                        "lens-light trajectory analysis requires an explicit baseline-support mask"
                    )
                baseline_mask = (baseline_mask > 0) & hard_valid
                if baseline_mask.shape[1] != 1:
                    baseline_mask = baseline_mask.any(dim=1, keepdim=True)
                baseline_candidates.append(baseline_mask)

                residual_mode = str(getattr(reg["func"], "residual_mode", "")).strip().lower()
                if residual_mode in {"clump", "excess"}:
                    if clump_target is not None and not torch.equal(clump_target, target_mask):
                        raise RuntimeError("multiple different clump target masks found for lens-light trajectory context")
                    clump_target = target_mask
                elif residual_mode == "hole":
                    if hole_target is not None and not torch.equal(hole_target, target_mask):
                        raise RuntimeError("multiple different hole target masks found for lens-light trajectory context")
                    hole_target = target_mask

            if clump_target is None or hole_target is None:
                raise RuntimeError(
                    "lens-light trajectory analysis requires one clump and one hole regularizer"
                )
            baseline_support = baseline_candidates[0]
            for other in baseline_candidates[1:]:
                if not torch.equal(baseline_support, other):
                    raise RuntimeError(
                        "clump/hole baseline-support masks differ; raw trajectory context requires one shared baseline"
                    )
            gt_center_kwargs = {}

            first = regs[0]["func"]
            cy, cx = first._center_yx(
                int(ref.shape[0]),
                int(ref.shape[-2]),
                int(ref.shape[-1]),
                ref.dtype,
                ref.device,
                observation_center_yx=getattr(
                    self, "_resolved_observation_center_yx", None
                ),
                observation_center_shape_hw=getattr(
                    self, "_resolved_observation_center_shape_hw", None
                ),
                context="lens-light trajectory analysis center",
            )
            center_yx = torch.stack((cy, cx), dim=1)

        first = regs[0]["func"]
        _rr, bin_index = first._radial_bin_geometry(
            ref,
            baseline_support.to(dtype=ref.dtype),
            ellipse_profile_runtime=profile,
            **gt_center_kwargs,
        )
        if bin_index.shape[1] != 1:
            raise RuntimeError(
                "lens-light trajectory analysis expects a single shared radial-bin channel"
            )

        noise_sigma = self._diagnostic_sigma_map(ref, ref)
        return {
            "trajectory_analysis_schema_version": 1,
            "observation": ref.detach(),
            "noise_sigma": noise_sigma.detach(),
            "valid_mask": hard_valid.detach(),
            "lens_light_clump_target_mask": clump_target.detach(),
            "lens_light_hole_target_mask": hole_target.detach(),
            "lens_light_baseline_support_mask": baseline_support.detach(),
            "lens_light_radial_bin_index": bin_index.detach(),
            "lens_light_center_yx": center_yx.detach(),
            "lens_light_ellipse_profile_radii_pixels": profile["radii_pixels"].detach(),
            "lens_light_ellipse_profile_axis_ratios": profile["axis_ratios"].detach(),
            "lens_light_ellipse_profile_position_angles_deg": profile["position_angles_deg"].detach(),
            "image_pixel_scale": float(self.image_pixel_scale),
            "lens_light_radial_bins": int(first.radial_bins),
        }

    def set_amplitude_run_index(self, run_index):
        self.amp_run_index = None if run_index is None else int(run_index)

    def set_amplitude_batch_context(self, *, batch_start=0, batch_size=None):
        """Record the current slice of any full-dataset auxiliary tensors."""
        start = int(batch_start)
        if start < 0:
            raise ValueError("amplitude batch_start must be non-negative")
        self._amplitude_batch_start = start
        self._amplitude_batch_size = None if batch_size is None else int(batch_size)

    def _save_lens_light_amplitude_setup_diagnostic(
        self,
        setup,
        *,
        diagnostic=None,
        sample_index=0,
        multiple_measurements=False,
    ):
        """Best-effort save of one lens-light MGE amplitude setup figure.

        The fitted amplitude/MGE setup is already authoritative before this
        method is called.  Registry/fingerprint/rendering failures are therefore
        diagnostic-only and must not own whether inference may proceed.
        """
        output_dir = getattr(self, "_amplitude_diagnostic_output_dir", None)
        if output_dir is None:
            return None
        global_sample_index = int(getattr(self, "_amplitude_batch_start", 0) or 0) + int(sample_index)
        selected = getattr(self, "_runtime_diagnostic_sample_indices", None)
        if selected is not None and global_sample_index not in selected:
            return None
        registry = getattr(self, "_diagnostic_artifact_registry", None)
        root = (
            Path(registry.root).parent
            if registry is not None
            else Path(output_dir).parent.parent
        )
        return run_nonfatal_postprocess(
            self._save_lens_light_amplitude_setup_diagnostic_impl,
            setup,
            diagnostic=diagnostic,
            sample_index=sample_index,
            multiple_measurements=multiple_measurements,
            root=root,
            stage=(
                "lens_light_amplitude_setup_diagnostic."
                f"sample{global_sample_index:05d}"
            ),
            default=None,
        )

    def _save_lens_light_amplitude_setup_diagnostic_impl(
        self,
        setup,
        *,
        diagnostic=None,
        sample_index=0,
        multiple_measurements=False,
    ):
        """Save one content-addressed lens-light MGE amplitude setup figure.

        ``setup['cache_key']`` already fingerprints the exact measurement, noise,
        PSF, center, validity mask and MGE configuration used by the deterministic
        fit.  Reuse it as the diagnostic payload identity so repeated inference
        runs and repeated observation replicas alias one artifact, while a real
        change in the MGE inputs produces a distinct figure.
        """
        output_dir = getattr(self, "_amplitude_diagnostic_output_dir", None)
        if output_dir is None:
            return None
        run_index = int(getattr(self, "amp_run_index", 0) or 0)
        global_sample_index = int(getattr(self, "_amplitude_batch_start", 0) or 0) + int(sample_index)
        selected = getattr(self, "_runtime_diagnostic_sample_indices", None)
        if selected is not None and global_sample_index not in selected:
            return None
        cache_key = str(setup.get("cache_key", f"sample-{global_sample_index}"))
        registry = getattr(self, "_diagnostic_artifact_registry", None)
        if registry is None:
            registry = DiagnosticArtifactRegistry(Path(output_dir).parent)
            self._diagnostic_artifact_registry = registry
        fingerprint = fingerprint_payload({
            "mge_cache_key": cache_key,
            "setup": {k: v for k, v in setup.items() if k not in {"sample_index", "cache_hit"}},
        })
        path, should_render = registry.reserve(
            kind="amplitudes/lens_light_setup",
            diagnostic_id="lens_light_mge_amplitude_setup",
            fingerprint=fingerprint,
            request={
                "run": run_index,
                "sample_index": global_sample_index,
                "data_name": getattr(self, "_amplitude_diagnostic_data_name", None),
            },
            metadata={"mge_cache_key": cache_key},
        )
        if not should_render:
            return str(path)
        saved = save_lens_light_amplitude_diagnostic(
            path,
            setup=setup,
            mge_result=diagnostic,
        )
        print(f"saved lens-light amplitude setup diagnostic: {saved}", flush=True)
        return saved

    def set_diagnostic_artifact_registry(self, registry):
        if registry is not None and not isinstance(registry, DiagnosticArtifactRegistry):
            raise TypeError("diagnostic artifact registry must be DiagnosticArtifactRegistry or None")
        self._diagnostic_artifact_registry = registry
        for regs in self.regularizers.values():
            for reg in regs:
                func = reg.get("func")
                if hasattr(func, "set_diagnostic_registry"):
                    func.set_diagnostic_registry(registry)

    def set_regularizer_diagnostic_output_dir(self, output_dir):
        for regs in self.regularizers.values():
            for reg in regs:
                func = reg.get("func")
                if hasattr(func, "set_diagnostic_output_dir"):
                    func.set_diagnostic_output_dir(
                        output_dir,
                        diagnostic_id=reg.get("diagnostic_id") or reg.get("name"),
                        diagnostic_key=reg.get("diag_key"),
                    )

    def set_regularizer_diagnostic_batch_context(self, *, batch_start=0):
        for regs in self.regularizers.values():
            for reg in regs:
                func = reg.get("func")
                if hasattr(func, "set_diagnostic_batch_context"):
                    func.set_diagnostic_batch_context(batch_start=int(batch_start))

    def set_regularizer_diagnostic_context(self, *, data_name=None):
        data_name_norm = None if data_name is None else str(data_name).strip().lower()
        self._regularizer_diagnostic_data_name = data_name_norm
        for regs in self.regularizers.values():
            for reg in regs:
                func = reg.get("func")
                if hasattr(func, "set_diagnostic_context"):
                    func.set_diagnostic_context(data_name=data_name_norm)
        print(
            f"[regularizer diagnostics] data_name={data_name_norm or 'unknown'}; "
            "artifacts are content-addressed and deduplicated from their actual diagnostic inputs",
            flush=True,
        )

    def register_regularizer_stage_diagnostic_activity(
        self,
        *,
        stage_name,
        source_fully_external=False,
        lens_light_fully_external=False,
    ):
        """Record stage-wide regularizer inactivity caused by endpoint ownership.

        Only full-stage external ownership is registered as inactive.  Fractional
        external ownership can release a regularizer later in the same stage and
        therefore is not labelled stage-inactive here.
        """
        registry = getattr(self, "_diagnostic_artifact_registry", None)
        if registry is None:
            return
        stage = str(stage_name)
        for target_key, regs in self.regularizers.items():
            for reg in regs:
                reg_name = str(reg.get("name", "") or "")
                diag_id = str(reg.get("diagnostic_id") or reg_name)
                diag_key = str(reg.get("diag_key") or diag_id)
                target_vars = {str(v).lower() for v in (reg.get("target_variables", ()) or ())}
                target = str(target_key).lower()
                reasons = []
                if bool(source_fully_external) and (target == "source" or "source" in target_vars):
                    reasons.append("full-stage external source likelihood ownership")
                if bool(lens_light_fully_external) and (
                    target == "lens_light" or "lens_light" in target_vars or "lens_light" in reg_name.lower()
                ):
                    reasons.append("full-stage external lens-light likelihood ownership")
                stage_cfg = reg.get("stage_weight", None)
                if stage_cfg is not None:
                    stage_entry = stage_cfg.get(stage, None)
                    if stage_entry is None:
                        reasons.append("regularizer stage_weight does not enable this stage")
                    elif float(stage_entry.get("weight", 1.0)) == 0.0:
                        reasons.append("regularizer stage_weight is zero for this stage")
                registry.record_regularizer_status(
                    diagnostic_id=diag_id,
                    diagnostic_key=diag_key,
                    status="inactive" if reasons else "active",
                    reason="; ".join(reasons) if reasons else "configured for this stage; schedule may vary by outer iteration",
                    stage=stage,
                    metadata={
                        "regularizer_name": reg_name,
                        "diag_key": diag_key,
                        "target": target,
                        "target_variables": sorted(target_vars),
                    },
                )

    def save_regularizer_diagnostics(self):
        saved = []
        for regs in self.regularizers.values():
            for reg in regs:
                func = reg.get("func")
                if hasattr(func, "save_ellipse_moments_diagnostic"):
                    paths = func.save_ellipse_moments_diagnostic()
                    if paths is None:
                        continue
                    if isinstance(paths, (list, tuple)):
                        saved.extend(str(path) for path in paths)
                    else:
                        saved.append(str(paths))
        return saved

    @staticmethod
    def _coerce_postinfer_observation_batch(observation_image, ref):
        obs = observation_image
        if not torch.is_tensor(obs):
            obs = torch.as_tensor(obs, dtype=ref.dtype, device=ref.device)
        else:
            obs = obs.to(dtype=ref.dtype, device=ref.device)
        if obs.ndim == 2:
            obs = obs.view(1, 1, *obs.shape)
        elif obs.ndim == 3:
            if obs.shape[0] == ref.shape[1]:
                obs = obs.unsqueeze(0)
            elif ref.shape[1] == 1 and obs.shape[0] in {1, ref.shape[0]}:
                obs = obs.unsqueeze(1)
            else:
                raise ValueError(
                    "final regularizer diagnostic cannot infer a 3D observation layout; "
                    f"observation={tuple(obs.shape)}, reconstruction={tuple(ref.shape)}"
                )
        elif obs.ndim != 4:
            raise ValueError(
                f"final regularizer diagnostic observation must have rank 2-4, got {tuple(obs.shape)}"
            )
        if tuple(obs.shape[-2:]) != tuple(ref.shape[-2:]):
            raise ValueError(
                "final regularizer diagnostic observation spatial shape does not match the image grid: "
                f"{tuple(obs.shape[-2:])} versus {tuple(ref.shape[-2:])}"
            )
        if obs.shape[0] == 1 and ref.shape[0] > 1:
            obs = obs.expand(ref.shape[0], -1, -1, -1)
        elif obs.shape[0] != ref.shape[0]:
            raise ValueError(
                "final regularizer diagnostic observation batch is not broadcastable to the reconstruction: "
                f"{obs.shape[0]} versus {ref.shape[0]}"
            )
        if obs.shape[1] == 1 and ref.shape[1] > 1:
            obs = obs.expand(-1, ref.shape[1], -1, -1)
        elif obs.shape[1] != ref.shape[1]:
            raise ValueError(
                "final regularizer diagnostic observation channels do not match the reconstruction: "
                f"{obs.shape[1]} versus {ref.shape[1]}"
            )
        return obs

    def save_final_regularizer_diagnostics(
        self,
        *,
        source_physical,
        convergence_physical,
        observation_image,
        output_dir,
        lens_light_physical=None,
        source_amplitude=None,
        lens_light_amplitude=None,
        run_index=0,
        sample_offset=0,
        stage_name=None,
    ):
        """Save final dynamic regularizer diagnostics from physical states.

        Postprocessing receives physical reconstructed fields from
        ``sample_in_batch`` / inverse latent mappings. Passing them through a
        model-domain inverse mapping again corrupts the scientific geometry;
        this API therefore keeps the physical-domain contract explicit and
        calls the forward components with ``gt_input=True``.
        """
        supported_by_target = {
            "source": {"source_centroid_position", "spatial"},
            "image_plane": {
                "central_lensed_source_exclusion",
                "source_arc_support_from_backprojection",
                "arc_backprojection_compactness",
                "lens_light_arc_clump_suppression",
            "lens_light_radial_curvature",
                "source_lensed_flux_in_forbidden_pixels",
            },
        }
        regs = []
        for target_key, supported_names in supported_by_target.items():
            regs.extend(
                (target_key, reg)
                for reg in self.regularizers.get(target_key, [])
                if str(reg.get("name", "")) in supported_names
            )
        if not regs:
            return []
        if source_physical.ndim != 4 or convergence_physical.ndim != 4:
            raise ValueError(
                "final regularizer diagnostics require physical source/convergence [B,C,H,W] batches"
            )
        if source_physical.shape[0] != convergence_physical.shape[0]:
            raise ValueError(
                "final source/convergence diagnostic batches differ: "
                f"{source_physical.shape[0]} vs {convergence_physical.shape[0]}"
            )
        if lens_light_physical is not None and lens_light_physical.shape[0] != source_physical.shape[0]:
            raise ValueError(
                f"final lens-light diagnostic batch {lens_light_physical.shape[0]} "
                f"does not match source batch {source_physical.shape[0]}"
            )

        comps = self._forward_components(
            source_physical,
            convergence_physical,
            lens_light=lens_light_physical,
            gt_input=True,
            geometry_context="final regularizer diagnostic (physical domain)",
        )
        ref = comps["source_conv"]
        observation = self._coerce_postinfer_observation_batch(observation_image, ref)
        registry = getattr(self, "_diagnostic_artifact_registry", None)
        saved = []
        for target_key, reg in regs:
            reg_name = str(reg.get("name", ""))
            diag_id = reg.get("diagnostic_id") or reg_name
            diag_key = reg.get("diag_key") or diag_id
            if self._regularizer_disabled_by_external_likelihood(target_key, reg):
                if registry is not None:
                    registry.record_regularizer_status(
                        diagnostic_id=str(diag_id),
                        diagnostic_key=str(diag_key),
                        status="inactive",
                        reason="external likelihood ownership disables this regularizer target",
                        stage=str(stage_name),
                        metadata={"regularizer_name": reg_name, "diag_key": str(diag_key)},
                    )
                continue
            func = reg.get("func")

            if reg_name == "central_lensed_source_exclusion":
                observation_center = getattr(self, "_resolved_observation_center_yx", None)
                observation_center_shape = getattr(self, "_resolved_observation_center_shape_hw", None)
                if observation_center is None or observation_center_shape is None:
                    raise RuntimeError(
                        "final central-exclusion diagnostic requires the dataset-resolved observation center"
                    )
                if source_amplitude is None and bool(getattr(func, "use_amplitude_scaled_source", True)):
                    raise RuntimeError(
                        "final central-exclusion diagnostic requires the persisted source amplitude"
                    )

                with torch.enable_grad():
                    kappa_probe = convergence_physical.detach().clone().requires_grad_(True)
                    comps_probe = self._forward_components(
                        source_physical.detach(),
                        kappa_probe,
                        lens_light=None if lens_light_physical is None else lens_light_physical.detach(),
                        gt_input=True,
                        geometry_context="final central-exclusion physical-kappa diagnostic",
                    )
                    source_conv_probe = comps_probe["source_conv"]
                    if self.source_planes_enabled:
                        source_measurement_probe = self._source_plane_measurement_from_components(
                            comps_probe, source_amplitude
                        )
                    else:
                        if str(comps_probe.get("source_likelihood_source", "latent")) == "external":
                            amp_source_probe = self.external_source_reference_amplitude_for(source_conv_probe).to(
                                dtype=source_conv_probe.dtype, device=source_conv_probe.device
                            )
                        else:
                            amp_source_probe = self._broadcast_batch_scalar(
                                source_amplitude, int(source_conv_probe.shape[0]), source_conv_probe, default=1.0
                            ).to(dtype=source_conv_probe.dtype, device=source_conv_probe.device)
                        source_measurement_probe = amp_source_probe * source_conv_probe
                    light_conv_probe = comps_probe.get("light_conv", None)
                    if not torch.is_tensor(light_conv_probe):
                        light_measurement_probe = torch.zeros_like(source_measurement_probe)
                    elif str(comps_probe.get("lens_light_likelihood_source", "latent")) == "external":
                        light_measurement_probe = light_conv_probe
                    else:
                        amp_light_probe = self._broadcast_batch_scalar(
                            lens_light_amplitude, int(light_conv_probe.shape[0]), light_conv_probe, default=1.0
                        ).to(dtype=light_conv_probe.dtype, device=light_conv_probe.device)
                        light_measurement_probe = amp_light_probe * light_conv_probe
                    model_probe = source_measurement_probe + light_measurement_probe
                    likelihood_result_probe = self._measurement_data_energy_from_prediction(
                        prediction=model_probe,
                        observation=observation.to(dtype=model_probe.dtype, device=model_probe.device),
                        gradient_variable="convergence",
                        comps=comps_probe,
                        loss_mode="original",
                    )
                    data_grad = torch.autograd.grad(
                        likelihood_result_probe.data_energy_vec.sum(), kappa_probe, retain_graph=False
                    )[0]

                    kappa_reg_probe = convergence_physical.detach().clone().requires_grad_(True)
                    comps_reg = self._forward_components(
                        source_physical.detach(),
                        kappa_reg_probe,
                        lens_light=None if lens_light_physical is None else lens_light_physical.detach(),
                        gt_input=True,
                        geometry_context="final central-exclusion regularizer physical-kappa diagnostic",
                    )
                    source_conv_raw = comps_reg["source_conv"]
                    source_pre_psf_raw = comps_reg.get("source_image_pre_psf", None)
                    support_mode = str(getattr(func, "kappa_gradient_support_mode", "full"))
                    if support_mode == "full":
                        source_conv_reg = source_conv_raw
                        source_pre_psf_reg = source_pre_psf_raw
                        kappa_for_reg = kappa_reg_probe
                        support, _unused_center = func.kappa_gradient_support(kappa_reg_probe)
                    else:
                        localized = self._render_central_exclusion_with_localized_kappa_gradient(
                            func,
                            comps_reg,
                            observation_center_yx=observation_center,
                            observation_center_shape_hw=observation_center_shape,
                        )
                        source_conv_reg = localized["source_conv"]
                        source_pre_psf_reg = localized.get("source_image_pre_psf", None)
                        kappa_for_reg = localized["kappa_surrogate"]
                        support = localized["kappa_gradient_support"]

                    # Rebuild the operator-owned wrapper mask through the same path
                    # used during inference.  The regularizer then composes it with
                    # its own central core via central_image_mask().
                    wrapper = dict(reg.get("kwargs", {}))
                    mask_cfg = {
                        key: wrapper[key]
                        for key in wrapper
                        if key in getattr(self, "REGULARIZER_MASK_CONFIG_KEYS", set())
                    }
                    mask_context = {"mask_ref": observation, "mask_comps": comps_reg}
                    regularizer_mask, mask_normalize, _mask_identity = self._build_regularizer_mask_for_call(
                        "image_plane", source_conv_reg, mask_cfg, mask_context
                    )
                    hard_valid = self._hard_detector_valid_mask_like(observation).amin(dim=1, keepdim=True)
                    if regularizer_mask is None:
                        regularizer_mask = hard_valid.to(dtype=source_conv_reg.dtype, device=source_conv_reg.device)
                    else:
                        regularizer_mask = self._combine_masks(
                            observation,
                            regularizer_mask,
                            hard_valid.to(dtype=regularizer_mask.dtype, device=regularizer_mask.device),
                        )

                    observed_arc_mask = None
                    if self._normalize_mask_mode(mask_cfg.get("mask_mode", "full")) in {"arc", "outside_arc"}:
                        arc_cfg = dict(mask_cfg)
                        arc_cfg["mask_mode"] = "arc"
                        arc_cfg["mask_normalize"] = False
                        observed_arc_mask, _arc_norm, _arc_identity = self._build_regularizer_mask_for_call(
                            "image_plane", source_conv_reg, arc_cfg, mask_context
                        )
                        if observed_arc_mask is not None:
                            observed_arc_mask = self._combine_masks(
                                observation,
                                observed_arc_mask,
                                hard_valid.to(dtype=observed_arc_mask.dtype, device=observed_arc_mask.device),
                            )
                    source_floor_reference_mask = (
                        observed_arc_mask
                        if getattr(func, "source_floor_mode", "absolute") == "relative_arc_peak"
                        else None
                    )

                    schedule_factor = self._regularizer_schedule_for_entry(reg, 1.0)
                    stage_factor = self._regularizer_stage_factor_for_entry(reg, stage_name, 1.0)
                    effective_stage_multiplier = float(schedule_factor) * float(stage_factor)

                    def _central_diag_loss(source_conv_value, source_pre_psf_value, kappa_value):
                        return func(
                            source_conv_value,
                            reduce="sum",
                            amp_a=source_amplitude,
                            lens_light_image=self._rendered_lens_light_from_comps(comps_reg),
                            regularizer_mask=regularizer_mask,
                            mask_normalize=mask_normalize,
                            source_floor_reference_mask=source_floor_reference_mask,
                            source_image_pre_psf=source_pre_psf_value,
                            current_variable="convergence",
                            kappa_phys=kappa_value,
                            observation_center_yx=observation_center,
                            observation_center_shape_hw=observation_center_shape,
                        ) * effective_stage_multiplier

                    # Raw means the unrestricted physical-kappa gradient of the same
                    # scalar central loss.  Historical support-localized variants then
                    # obtain their actual effective gradient through their value-preserving
                    # surrogate; the new policies transform the raw gradient directly.
                    raw_loss = _central_diag_loss(source_conv_raw, source_pre_psf_raw, kappa_reg_probe)
                    raw_reg_grad = torch.autograd.grad(
                        raw_loss, kappa_reg_probe, retain_graph=(support_mode != "full"), allow_unused=True
                    )[0]
                    if raw_reg_grad is None:
                        raw_reg_grad = torch.zeros_like(kappa_reg_probe)

                    policy_meta = {
                        "policy": str(getattr(func, "kappa_gradient_policy", "raw")),
                        "center_yx": None,
                        "basis": None,
                        "projection_coefficient": None,
                    }
                    if support_mode != "full":
                        effective_loss = _central_diag_loss(source_conv_reg, source_pre_psf_reg, kappa_for_reg)
                        reg_grad = torch.autograd.grad(
                            effective_loss, kappa_reg_probe, retain_graph=False, allow_unused=True
                        )[0]
                        if reg_grad is None:
                            reg_grad = torch.zeros_like(kappa_reg_probe)
                    else:
                        reg_grad, policy_meta = func.transform_kappa_gradient(
                            raw_reg_grad,
                            kappa_reg_probe.detach(),
                            observation_center_yx=observation_center,
                            observation_center_shape_hw=observation_center_shape,
                        )

                    selected_source_reg = (
                        source_pre_psf_raw
                        if str(getattr(func, "source_field_domain", "post_psf")) == "pre_psf"
                        else source_conv_raw
                    )
                    if not torch.is_tensor(selected_source_reg):
                        raise RuntimeError("central-exclusion diagnostic selected source field is unavailable")
                    source_measurement_reg = selected_source_reg
                    if bool(getattr(func, "use_amplitude_scaled_source", True)) and source_amplitude is not None:
                        amp_diag = self._broadcast_batch_scalar(
                            source_amplitude, int(selected_source_reg.shape[0]), selected_source_reg, default=1.0
                        ).to(dtype=selected_source_reg.dtype, device=selected_source_reg.device)
                        source_measurement_reg = amp_diag * selected_source_reg

                # Build display payloads from detached authoritative physical states.
                source_measurement = source_measurement_reg.detach()
                model = model_probe.detach()
                raw_central_core = func.central_image_mask(
                    source_measurement,
                    kappa_phys=comps_probe["kappa_phys"].detach(),
                    lens_light_image=self._rendered_lens_light_from_comps(comps_probe),
                    observation_center_yx=observation_center,
                    observation_center_shape_hw=observation_center_shape,
                ).detach()
                central_mask = func.central_image_mask(
                    source_measurement,
                    regularizer_mask=regularizer_mask.detach(),
                    mask_normalize=mask_normalize,
                    kappa_phys=comps_probe["kappa_phys"].detach(),
                    lens_light_image=self._rendered_lens_light_from_comps(comps_probe),
                    observation_center_yx=observation_center,
                    observation_center_shape_hw=observation_center_shape,
                ).detach()
                loss_density = func.central_loss_density(
                    source_measurement,
                    central_mask,
                    source_floor_reference_mask=source_floor_reference_mask,
                ).detach() * effective_stage_multiplier
                effective_source_floor = func.effective_source_floor(
                    source_measurement, source_floor_reference_mask
                ).detach()
                source_floor_reference_peak = func.source_floor_reference_peak(
                    source_measurement, source_floor_reference_mask
                )
                if source_floor_reference_peak is not None:
                    source_floor_reference_peak = source_floor_reference_peak.detach()
                support = support.detach()
                support_center = func.kappa_gradient_center_yx(
                    convergence_physical.detach(),
                    observation_center_yx=observation_center,
                    observation_center_shape_hw=observation_center_shape,
                )
                profile_metadata = func.profile_state_metadata() if hasattr(func, "profile_state_metadata") else {}
                profile_center = policy_meta.get("center_yx", None)
                profile_basis = policy_meta.get("basis", None)
                profile_projection_coefficient = policy_meta.get("projection_coefficient", None)
                obs_k_center = resolve_center_yx(
                    center_mode="observation_center", center_x=None, center_y=None,
                    batch_size=int(convergence_physical.shape[0]),
                    height=int(convergence_physical.shape[-2]), width=int(convergence_physical.shape[-1]),
                    dtype=convergence_physical.dtype, device=convergence_physical.device,
                    observation_center_yx=observation_center,
                    observation_center_shape_hw=observation_center_shape,
                    context="final central-exclusion observation center on kappa grid",
                )
                obs_img_center = resolve_center_yx(
                    center_mode="observation_center", center_x=None, center_y=None,
                    batch_size=int(source_measurement.shape[0]),
                    height=int(source_measurement.shape[-2]), width=int(source_measurement.shape[-1]),
                    dtype=source_measurement.dtype, device=source_measurement.device,
                    observation_center_yx=observation_center,
                    observation_center_shape_hw=observation_center_shape,
                    context="final central-exclusion observation center on image grid",
                )
                kappa_pixel_scale = float(self.kappa_fov) / max(int(convergence_physical.shape[-1]) - 1, 1)
                batch = int(convergence_physical.shape[0])
                observed_arc_mask = None if observed_arc_mask is None else observed_arc_mask.detach()
                light_center_image_yx = None
                light_profile = getattr(self, "_lens_light_regularizer_mge_profile", None)
                if isinstance(light_profile, Mapping) and light_profile.get("center_yx", None) is not None:
                    light_center_image_yx = torch.as_tensor(
                        light_profile["center_yx"], dtype=source_measurement.dtype, device=source_measurement.device
                    )
                    if light_center_image_yx.ndim == 1:
                        light_center_image_yx = light_center_image_yx.view(1, 2)
                    if light_center_image_yx.shape[0] == 1 and batch > 1:
                        light_center_image_yx = light_center_image_yx.expand(batch, -1)
                    if light_center_image_yx.shape != (batch, 2):
                        light_center_image_yx = None
                center_metadata = dict(getattr(self, "_observation_center_metadata", {}) or {})
                for b in range(batch):
                    sample_index = int(sample_offset) + b
                    artifact_payload = {
                        "kappa": convergence_physical[b:b+1],
                        "support": support[b:b+1],
                        "source_measurement": source_measurement[b:b+1],
                        "raw_central_core": raw_central_core[b:b+1],
                        "central_mask": central_mask[b:b+1],
                        "observed_arc_mask": None if observed_arc_mask is None else observed_arc_mask[b:b+1],
                        "loss_density": loss_density[b:b+1],
                        "observation": observation[b:b+1],
                        "model": model[b:b+1],
                        "data_grad": data_grad[b:b+1],
                        "reg_grad_raw": raw_reg_grad[b:b+1],
                        "reg_grad_effective": reg_grad[b:b+1],
                        "profile_basis": None if profile_basis is None else profile_basis[b:b+1],
                        "profile_center_yx": (
                            None
                            if profile_center is None
                            else torch.stack([profile_center[0][b:b+1], profile_center[1][b:b+1]], dim=1)
                        ),
                        "profile_projection_coefficient": (
                            None
                            if profile_projection_coefficient is None
                            else profile_projection_coefficient[b:b+1]
                        ),
                        "fitted_light_center_image_yx": (
                            None if light_center_image_yx is None else light_center_image_yx[b:b+1]
                        ),
                        "center_source": center_metadata.get("center_source"),
                        "center_search_radius_pixels": center_metadata.get("center_search_radius_pixels"),
                        "effective_source_floor": effective_source_floor[b:b+1],
                        "source_floor_reference_peak": (
                            None if source_floor_reference_peak is None else source_floor_reference_peak[b:b+1]
                        ),
                        "observation_center_image_yx": torch.stack(
                            [obs_img_center[0][b:b+1], obs_img_center[1][b:b+1]], dim=1
                        ),
                        "observation_center_kappa_yx": torch.stack(
                            [obs_k_center[0][b:b+1], obs_k_center[1][b:b+1]], dim=1
                        ),
                        "support_center_yx": torch.stack(
                            [support_center[0][b:b+1], support_center[1][b:b+1]], dim=1
                        ),
                    }
                    fingerprint = fingerprint_payload(artifact_payload)
                    if registry is not None:
                        out_path, should_render = registry.reserve(
                            kind="regularizers/central_exclusion_final",
                            diagnostic_id=str(diag_id),
                            fingerprint=fingerprint,
                            request={"run": int(run_index), "sample": sample_index, "stage": stage_name, "diag_key": str(diag_key)},
                            metadata={
                                "dynamic": True,
                                "regularizer_name": reg_name,
                                "kappa_gradient_support_mode": getattr(func, "kappa_gradient_support_mode", "full"),
                                "kappa_gradient_center_mode": getattr(func, "kappa_gradient_center_mode", "observation_center"),
                                "source_field_domain": getattr(func, "source_field_domain", "post_psf"),
                                "kappa_gradient_policy": getattr(func, "kappa_gradient_policy", "raw"),
                                "kappa_profile_center_update_mode": getattr(
                                    func, "kappa_profile_center_update_mode", "fixed_pre_mcmc"
                                ),
                            },
                        )
                    else:
                        out_root = Path(output_dir); out_root.mkdir(parents=True, exist_ok=True)
                        out_path = out_root / (
                            "final_central_exclusion_%s_run%04d_sample%04d.png"
                            % (str(diag_id), int(run_index), sample_index)
                        )
                        should_render = True
                    npz_path = Path(out_path).with_suffix(".npz")
                    if should_render:
                        _png, rendered_npz = render_central_exclusion_spatial_diagnostic(
                            out_path,
                            kappa=artifact_payload["kappa"],
                            kappa_gradient_support=artifact_payload["support"],
                            source_measurement=artifact_payload["source_measurement"],
                            raw_central_core_mask=artifact_payload["raw_central_core"],
                            central_image_mask=artifact_payload["central_mask"],
                            observed_arc_mask=artifact_payload["observed_arc_mask"],
                            loss_density=artifact_payload["loss_density"],
                            observation=artifact_payload["observation"],
                            model=artifact_payload["model"],
                            data_gradient_kappa=artifact_payload["data_grad"],
                            regularizer_gradient_kappa_raw=artifact_payload["reg_grad_raw"],
                            regularizer_gradient_kappa_effective=artifact_payload["reg_grad_effective"],
                            observation_center_image_yx=artifact_payload["observation_center_image_yx"],
                            observation_center_kappa_yx=artifact_payload["observation_center_kappa_yx"],
                            support_center_kappa_yx=artifact_payload["support_center_yx"],
                            support_full_radius_pixels=float(getattr(func, "kappa_gradient_full_radius_pixels", 0.0)),
                            support_zero_radius_pixels=float(getattr(func, "kappa_gradient_zero_radius_pixels", 0.0)),
                            kappa_pixel_scale_arcsec=kappa_pixel_scale,
                            kappa_gradient_support_mode=str(getattr(func, "kappa_gradient_support_mode", "full")),
                            source_field_domain=str(getattr(func, "source_field_domain", "post_psf")),
                            kappa_gradient_policy=str(getattr(func, "kappa_gradient_policy", "raw")),
                            kappa_gradient_gaussian_sigma_pixels=float(
                                getattr(func, "kappa_gradient_gaussian_sigma_pixels", 1.0)
                            ),
                            profile_center_update_mode=str(
                                getattr(func, "kappa_profile_center_update_mode", "fixed_pre_mcmc")
                            ),
                            profile_center_kappa_yx=artifact_payload["profile_center_yx"],
                            profile_basis=artifact_payload["profile_basis"],
                            profile_reference_stage=profile_metadata.get("reference_stage"),
                            profile_reference_outer_iter=profile_metadata.get("reference_outer_iter"),
                            profile_center_search_radius_pixels=float(
                                getattr(func, "kappa_profile_center_search_radius_pixels", 5.0)
                            ),
                            profile_center_smoothing_sigma_pixels=float(
                                getattr(func, "kappa_profile_center_smoothing_sigma_pixels", 1.0)
                            ),
                            profile_full_radius_pixels=float(
                                getattr(func, "kappa_profile_full_radius_pixels", 2.0)
                            ),
                            profile_zero_radius_pixels=float(
                                getattr(func, "kappa_profile_zero_radius_pixels", 4.0)
                            ),
                            profile_projection_coefficient=artifact_payload["profile_projection_coefficient"],
                            fitted_light_center_image_yx=artifact_payload["fitted_light_center_image_yx"],
                            center_source=artifact_payload["center_source"],
                            center_search_radius_pixels=artifact_payload["center_search_radius_pixels"],
                            core_radius_pixels=getattr(func, "core_radius_pixels", None),
                            source_floor_mode=str(getattr(func, "source_floor_mode", "absolute")),
                            source_floor_absolute=float(getattr(func, "source_floor", 0.0)),
                            source_floor_relative_arc_peak=float(
                                getattr(func, "source_floor_relative_arc_peak", 0.0)
                            ),
                            effective_source_floor=artifact_payload["effective_source_floor"],
                            source_floor_reference_peak=artifact_payload["source_floor_reference_peak"],
                            regularizer_weight=float(getattr(func, "weight", 1.0)),
                            effective_stage_multiplier=float(effective_stage_multiplier),
                            penalty_type=str(getattr(func, "penalty_type", "l2")),
                            normalize_by_mask=bool(getattr(func, "normalize_by_mask", True)),
                            mask_mode=str(mask_cfg.get("mask_mode", "none")),
                            regularizer_name=reg_name,
                            diagnostic_id=str(diag_id),
                        )
                        if Path(rendered_npz) != npz_path:
                            npz_path.write_bytes(Path(rendered_npz).read_bytes())
                    saved.extend([str(out_path), str(npz_path)])
                continue

            if reg_name == "source_lensed_flux_in_forbidden_pixels":
                plane_pre_psf = comps.get("source_plane_image_pre_psf", None)
                if not torch.is_tensor(plane_pre_psf):
                    raise RuntimeError(
                        "final forbidden-source diagnostic requires the raw per-plane "
                        "pre-PSF source rendering"
                    )
                display_context = getattr(self, "display_observation", None)
                if torch.is_tensor(display_context):
                    display_context = self._coerce_postinfer_observation_batch(
                        display_context, comps["source_conv"]
                    )
                else:
                    display_context = observation
                reg_kwargs = dict(reg.get("kwargs", {}))
                mask_cfg = {
                    key: reg_kwargs[key]
                    for key in list(reg_kwargs.keys())
                    if key in getattr(self, "REGULARIZER_MASK_CONFIG_KEYS", set())
                }
                mask_call_context = {
                    "mask_ref": observation,
                    "mask_comps": comps,
                    "preserve_regularizer_mask_channels": True,
                }
                forbidden_mask, _mask_normalize, mask_cache_key = self._build_regularizer_mask_for_call(
                    target_key, plane_pre_psf, mask_cfg, mask_call_context
                )
                if forbidden_mask is None:
                    raise RuntimeError(
                        "final forbidden-source diagnostic requires a source-plane forbidden mask"
                    )
                payload = func.final_masked_flux_diagnostic_payload(
                    source_image_pre_psf=plane_pre_psf,
                    regularizer_mask=forbidden_mask,
                    amp_a=source_amplitude,
                )
                batch = int(plane_pre_psf.shape[0])
                planes = int(plane_pre_psf.shape[1])
                for b in range(batch):
                    sample_index = int(sample_offset) + b
                    for pidx in range(planes):
                        plane_diag_id = (
                            str(diag_id)
                            if planes == 1
                            else f"{diag_id}_plane{pidx}"
                        )
                        artifact_payload = {
                            "observation": display_context[b : b + 1],
                            "source_flux": payload["source_flux"][b : b + 1, pidx : pidx + 1],
                            "forbidden_mask": payload["forbidden_mask"][b : b + 1, pidx : pidx + 1],
                            "forbidden_source_flux": payload["forbidden_source_flux"][b : b + 1, pidx : pidx + 1],
                            "mask_cache_key": mask_cache_key,
                            "plane_index": int(pidx),
                        }
                        fingerprint = fingerprint_payload(artifact_payload)
                        if registry is not None:
                            out_path, should_render = registry.reserve(
                                kind="regularizers/source_forbidden_pixels_final",
                                diagnostic_id=plane_diag_id,
                                fingerprint=fingerprint,
                                request={
                                    "run": int(run_index),
                                    "sample": sample_index,
                                    "stage": stage_name,
                                    "diag_key": str(diag_key),
                                    "source_plane": int(pidx),
                                },
                                metadata={
                                    "dynamic": True,
                                    "regularizer_name": reg_name,
                                    "mask_mode": "source_plane_forbidden_pixels",
                                    "source_plane": int(pidx),
                                },
                            )
                        else:
                            out_root = Path(output_dir)
                            out_root.mkdir(parents=True, exist_ok=True)
                            out_path = out_root / (
                                "final_source_forbidden_%s_run%04d_sample%04d.png"
                                % (plane_diag_id, int(run_index), sample_index)
                            )
                            should_render = True
                        if should_render:
                            render_source_forbidden_flux_diagnostic(
                                out_path,
                                observation=artifact_payload["observation"],
                                source_flux=artifact_payload["source_flux"],
                                forbidden_mask=artifact_payload["forbidden_mask"],
                                forbidden_source_flux=artifact_payload["forbidden_source_flux"],
                                regularizer_name=reg_name,
                                diagnostic_id=plane_diag_id,
                                plane_index=pidx,
                            )
                        saved.append(str(out_path))
                continue

            if reg_name == "spatial":
                source_field = comps.get("source_phys", None)
                if not torch.is_tensor(source_field):
                    raise RuntimeError(
                        "final source spatial diagnostic requires the final physical source field"
                    )
                reg_kwargs = dict(reg.get("kwargs", {}))
                mask_cfg = {
                    key: reg_kwargs[key]
                    for key in list(reg_kwargs.keys())
                    if key in getattr(self, "REGULARIZER_MASK_CONFIG_KEYS", set())
                }
                mask_call_context = {
                    "mask_ref": observation,
                    "mask_comps": comps,
                    "preserve_regularizer_mask_channels": True,
                }
                regularizer_mask, mask_normalize, mask_cache_key = self._build_regularizer_mask_for_call(
                    target_key, source_field, mask_cfg, mask_call_context
                )
                final_multiplier = self._regularizer_effective_factor_for_entry(
                    reg, 1.0, stage=stage_name
                )
                payload = func.final_diagnostic_payload(
                    source_field,
                    regularizer_mask=regularizer_mask,
                    mask_normalize=mask_normalize,
                    final_multiplier=final_multiplier,
                    gt_source_reference=getattr(self, "_gt_source_reference_image", None),
                    gt_source_pixel_scale=getattr(self, "_gt_source_pixel_scale", None),
                )
                batch = int(source_field.shape[0])
                channels = int(source_field.shape[1])
                tensor_keys = {
                    "field",
                    "raw_penalty",
                    "spatial_weights",
                    "regularizer_mask",
                    "effective_support",
                    "weighted_penalty",
                    "raw_penalty_sum",
                    "weighted_penalty_sum",
                    "support_fraction",
                    "loss_fraction_50",
                    "loss_fraction_90",
                }
                for b in range(batch):
                    sample_index = int(sample_offset) + b
                    for c in range(channels):
                        channel_diag_id = str(diag_id) if channels == 1 else f"{diag_id}_channel{c}"
                        artifact_payload = {}
                        for key, value in payload.items():
                            if key in tensor_keys and torch.is_tensor(value):
                                if value.ndim >= 4:
                                    artifact_payload[key] = value[b : b + 1, c : c + 1]
                                elif value.ndim == 2:
                                    artifact_payload[key] = value[b : b + 1, c : c + 1]
                                else:
                                    artifact_payload[key] = value
                            else:
                                artifact_payload[key] = value
                        artifact_payload["mask_cache_key"] = mask_cache_key
                        artifact_payload["channel_index"] = int(c)
                        fingerprint = fingerprint_payload(artifact_payload)
                        request = {
                            "run": int(run_index),
                            "sample": sample_index,
                            "stage": stage_name,
                            "diag_key": str(diag_key),
                            "source_channel": int(c),
                        }
                        metadata = {
                            "dynamic": True,
                            "regularizer_name": reg_name,
                            "penalty_type": str(payload["penalty_type"]),
                            "norm": str(payload["norm"]),
                            "spatial_mode": str(payload["spatial_mode"]),
                            "final_multiplier": float(final_multiplier),
                        }
                        if registry is not None:
                            png_path, render_png = registry.reserve(
                                kind="regularizers/source_spatial_final",
                                diagnostic_id=channel_diag_id,
                                fingerprint=fingerprint,
                                request=request,
                                metadata=metadata,
                            )
                            npz_fingerprint = fingerprint_payload({
                                "spatial_payload": artifact_payload,
                                "artifact": "npz",
                            })
                            npz_path, render_npz = registry.reserve(
                                kind="regularizers/source_spatial_final_data",
                                diagnostic_id=channel_diag_id,
                                fingerprint=npz_fingerprint,
                                extension=".npz",
                                request=request,
                                metadata=metadata,
                            )
                        else:
                            out_root = Path(output_dir)
                            out_root.mkdir(parents=True, exist_ok=True)
                            png_path = out_root / (
                                "final_source_spatial_%s_run%04d_sample%04d.png"
                                % (channel_diag_id, int(run_index), sample_index)
                            )
                            npz_path = png_path.with_suffix(".npz")
                            render_png = True
                            render_npz = True
                        if render_png or render_npz:
                            rendered_png, rendered_npz = render_spatial_regularizer_diagnostic(
                                png_path,
                                field=artifact_payload["field"],
                                raw_penalty=artifact_payload["raw_penalty"],
                                spatial_weights=artifact_payload["spatial_weights"],
                                regularizer_mask=artifact_payload["regularizer_mask"],
                                effective_support=artifact_payload["effective_support"],
                                weighted_penalty=artifact_payload["weighted_penalty"],
                                raw_penalty_sum=artifact_payload["raw_penalty_sum"],
                                weighted_penalty_sum=artifact_payload["weighted_penalty_sum"],
                                support_fraction=artifact_payload["support_fraction"],
                                loss_fraction_50=artifact_payload["loss_fraction_50"],
                                loss_fraction_90=artifact_payload["loss_fraction_90"],
                                effective_weight=payload["effective_weight"],
                                base_weight=payload["base_weight"],
                                pixel_scale_weight_factor=payload["pixel_scale_weight_factor"],
                                final_multiplier=payload["final_multiplier"],
                                penalty_type=payload["penalty_type"],
                                norm=payload["norm"],
                                spatial_mode=payload["spatial_mode"],
                                regularizer_name=reg_name,
                                diagnostic_id=channel_diag_id,
                                channel_index=(None if channels == 1 else c),
                            )
                            if Path(rendered_npz) != Path(npz_path):
                                Path(npz_path).write_bytes(Path(rendered_npz).read_bytes())
                        saved.extend([str(png_path), str(npz_path)])
                continue

            if reg_name == "lens_light_arc_clump_suppression":
                lens_image = comps.get("lens_light_image", None)
                if not torch.is_tensor(lens_image):
                    raise RuntimeError(
                        "final lens-light radial-baseline diagnostic requires the latent "
                        "pre-PSF image-plane lens light"
                    )
                reg_kwargs = dict(reg.get("kwargs", {}))
                mask_cfg = {
                    key: reg_kwargs[key]
                    for key in list(reg_kwargs.keys())
                    if key in getattr(self, "REGULARIZER_MASK_CONFIG_KEYS", set())
                }
                baseline_cfg = {
                    key: reg_kwargs[key]
                    for key in list(reg_kwargs.keys())
                    if key in getattr(self, "REGULARIZER_BASELINE_MASK_CONFIG_KEYS", set())
                }
                mask_call_context = {"mask_ref": observation, "mask_comps": comps}
                target_mask, _mask_normalize, _target_identity = self._build_regularizer_mask_for_call(
                    target_key, ref, mask_cfg, mask_call_context
                )
                baseline_mask, _baseline_normalize, _baseline_identity = self._build_baseline_regularizer_mask_for_call(
                    target_key, ref, baseline_cfg, mask_cfg, mask_call_context
                )
                if target_mask is None or baseline_mask is None:
                    raise RuntimeError(
                        "final lens-light radial-baseline diagnostic requires both target and baseline masks"
                    )
                hard_valid = self._hard_detector_valid_mask_like(observation).to(dtype=observation.dtype)
                hard_valid_single = hard_valid.amin(dim=1, keepdim=True)
                target_mask = self._combine_masks(observation, target_mask, hard_valid_single)
                baseline_mask = self._combine_masks(observation, baseline_mask, hard_valid_single)

                profile = None
                if (getattr(func, "radial_geometry", None) == "elliptical_mge_profile"
                    and getattr(func, "mode", None) != "pointwise_mge"):
                    profile = getattr(self, "_lens_light_regularizer_mge_profile", None)
                    if profile is None:
                        raise RuntimeError(
                            "final lens-light radial-baseline diagnostic requires the prepared "
                            "elliptical_mge_profile"
                        )

                center_kwargs = {}
                gt_kappa_center = getattr(self, "_gt_kappa_center_yx", None)
                if gt_kappa_center is not None:
                    center_kwargs["gt_kappa_center_yx"] = gt_kappa_center
                    gt_kappa_shape = getattr(self, "_gt_kappa_shape_hw", None)
                    if gt_kappa_shape is not None:
                        center_kwargs["gt_kappa_shape_hw"] = gt_kappa_shape
                gt_lens_center = getattr(self, "_gt_lens_light_center_yx", None)
                if gt_lens_center is not None:
                    center_kwargs["gt_lens_light_center_yx"] = gt_lens_center
                    gt_lens_shape = getattr(self, "_gt_lens_light_shape_hw", None)
                    if gt_lens_shape is not None:
                        center_kwargs["gt_lens_light_shape_hw"] = gt_lens_shape
                materialized_masks = getattr(self, "_lensed_source_mask_bundle", None)
                if materialized_masks is not None:
                    center_kwargs["gt_kappa_center_yx"] = self._synthetic_lensed_source_center_yx(ref)
                    center_kwargs["gt_kappa_shape_hw"] = tuple(
                        int(value) for value in materialized_masks.arc_pixels.shape[-2:]
                    )

                fixed_prior_ref = getattr(
                    self, "_fixed_sigma_prior_lens_light_reference", None
                )
                full_reference = getattr(self, "_lens_light_reference", None)
                full_reference_image = (
                    None
                    if full_reference is None
                    else full_reference.measurement_pre_psf_physical.to(
                        device=ref.device, dtype=ref.dtype
                    ).detach()
                )
                if func.mode == "pointwise_mge":
                    payload = func.final_pointwise_baseline_diagnostic_payload(
                        ref, lens_light_image=lens_image, regularizer_mask=target_mask,
                        lens_light_reference_image=full_reference_image, amp_b=lens_light_amplitude)
                    for b in range(lens_image.shape[0]):
                        for c in range(lens_image.shape[1]):
                            item = {k: (v[b:b+1,c:c+1] if torch.is_tensor(v) else v)
                                    for k,v in payload.items()}
                            band_id = str(diag_id) if lens_image.shape[1] == 1 else f"{diag_id}_band{c}"
                            if registry is not None:
                                path, render = registry.reserve(
                                    kind="regularizers/lens_light_pointwise_baseline",
                                    diagnostic_id=band_id, fingerprint=fingerprint_payload(item),
                                    request=dict(run=int(run_index),sample=int(sample_offset)+b,
                                                 stage=stage_name,diag_key=str(diag_key)),
                                    metadata=dict(dynamic=True,mode="pointwise_mge"))
                            else:
                                path = Path(output_dir) / f"pointwise_{band_id}_run{run_index:04d}_sample{sample_offset+b:04d}.png"
                                render = True
                            if render:
                                render_lens_light_pointwise_baseline_diagnostic(path, **item)
                            saved.extend([str(path), str(Path(path).with_suffix(".npz"))])
                    continue
                payload = func.final_radial_baseline_diagnostic_payload(
                    ref,
                    lens_light_image=lens_image,
                    regularizer_mask=target_mask,
                    baseline_regularizer_mask=baseline_mask,
                    observation_image=observation,
                    source_image=comps.get("source_conv"),
                    amp_a=source_amplitude,
                    amp_b=lens_light_amplitude,
                    kappa_phys=comps.get("kappa_phys"),
                    ellipse_profile_runtime=profile,
                    fixed_sigma_prior_lens_light_image=fixed_prior_ref,
                    lens_light_reference_image=full_reference_image,
                    **center_kwargs,
                )
                if payload is None:
                    if registry is not None:
                        registry.record_regularizer_status(
                            diagnostic_id=str(diag_id),
                            diagnostic_key=str(diag_key),
                            status="inactive",
                            reason=(
                                "final radial-baseline diagnostic supports instantaneous "
                                "radial_bin_mean only"
                            ),
                            stage=str(stage_name),
                            metadata={"regularizer_name": reg_name, "diag_key": str(diag_key)},
                        )
                    continue

                batch = int(payload["current_profile"].shape[0])
                channels = int(payload["current_profile"].shape[1])
                for b in range(batch):
                    sample_index = int(sample_offset) + b
                    for c in range(channels):
                        band_diag_id = str(diag_id) if channels == 1 else "%s_band%d" % (diag_id, c)
                        artifact_payload = {
                            key: (
                                value[b : b + 1]
                                if key == "center_yx"
                                and torch.is_tensor(value)
                                and value.ndim == 2
                                and int(value.shape[0]) == batch
                                else (
                                    value[b : b + 1, c : c + 1]
                                    if torch.is_tensor(value)
                                    and value.ndim >= 2
                                    and int(value.shape[0]) == batch
                                    else value
                                )
                            )
                            for key, value in payload.items()
                        }
                        fingerprint = fingerprint_payload(artifact_payload)

                        # Keep the mask / radial-bin geometry as a separate
                        # artifact instead of making the radial profile choose
                        # between spatial context and readable 1-D scale.  The
                        # bin index is the exact tensor produced by the loss.
                        geometry_payload = {
                            "reference": payload["current_lens_light_image"][b : b + 1, c : c + 1],
                            "target": payload["target_mask"][b : b + 1, c : c + 1],
                            "baseline": payload["baseline_mask"][b : b + 1, c : c + 1],
                            "radial_bin_index": payload["radial_bin_index"][b : b + 1, c : c + 1],
                            "center_yx": payload["center_yx"][b : b + 1],
                            "central_exclusion_radius_pixels": getattr(
                                func, "diagnostic_central_exclusion_radius_pixels", None
                            ),
                        }
                        geometry_fingerprint = fingerprint_payload(geometry_payload)
                        if registry is not None:
                            geometry_path, render_geometry = registry.reserve(
                                kind="regularizers/lens_light_radial_geometry",
                                diagnostic_id=band_diag_id,
                                fingerprint=geometry_fingerprint,
                                request={
                                    "run": int(run_index),
                                    "sample": sample_index,
                                    "stage": stage_name,
                                    "diag_key": str(diag_key),
                                },
                                metadata={
                                    "dynamic": True,
                                    "regularizer_name": reg_name,
                                    "radial_geometry": str(getattr(func, "radial_geometry", "unknown")),
                                },
                            )
                        else:
                            out_root = Path(output_dir)
                            out_root.mkdir(parents=True, exist_ok=True)
                            geometry_path = out_root / (
                                "final_lens_light_radial_geometry_%s_run%04d_sample%04d.png"
                                % (band_diag_id, int(run_index), sample_index)
                            )
                            render_geometry = True
                        if render_geometry:
                            render_radial_regularizer_geometry(
                                geometry_path,
                                reference=geometry_payload["reference"],
                                target_mask=geometry_payload["target"],
                                baseline_mask=geometry_payload["baseline"],
                                radial_bin_index=geometry_payload["radial_bin_index"],
                                center_yx=geometry_payload["center_yx"],
                                regularizer_name=reg_name,
                                diagnostic_id=band_diag_id,
                                central_exclusion_radius_pixels=geometry_payload[
                                    "central_exclusion_radius_pixels"
                                ],
                            )
                        saved.append(str(geometry_path))

                        if registry is not None:
                            out_path, should_render = registry.reserve(
                                kind="regularizers/lens_light_radial_baseline",
                                diagnostic_id=band_diag_id,
                                fingerprint=fingerprint,
                                request={
                                    "run": int(run_index),
                                    "sample": sample_index,
                                    "stage": stage_name,
                                    "diag_key": str(diag_key),
                                },
                                metadata={
                                    "dynamic": True,
                                    "regularizer_name": reg_name,
                                    "baseline_reference": str(getattr(func, "baseline_reference", "unknown")),
                                },
                            )
                        else:
                            out_root = Path(output_dir)
                            out_root.mkdir(parents=True, exist_ok=True)
                            out_path = out_root / (
                                "final_lens_light_radial_baseline_%s_run%04d_sample%04d.png"
                                % (band_diag_id, int(run_index), sample_index)
                            )
                            should_render = True
                        if should_render:
                            png_path, npz_path = render_lens_light_radial_baseline_diagnostic(
                                out_path,
                                radius_pixels=payload["radius_pixels"][b : b + 1, c : c + 1],
                                current_profile=payload["current_profile"][b : b + 1, c : c + 1],
                                raw_reference_profile=payload["raw_reference_profile"][b : b + 1, c : c + 1],
                                effective_baseline_profile=payload["effective_baseline_profile"][b : b + 1, c : c + 1],
                                lower_threshold=payload["lower_threshold"][b : b + 1, c : c + 1],
                                upper_threshold=payload["upper_threshold"][b : b + 1, c : c + 1],
                                direct_valid_bins=payload["direct_valid_bins"][b : b + 1, c : c + 1],
                                supported_bins=payload["supported_bins"][b : b + 1, c : c + 1],
                                target_bin_coverage=payload["target_bin_coverage"][b : b + 1, c : c + 1],
                                baseline_reference=payload["baseline_reference_image"][b : b + 1, c : c + 1],
                                current_lens_light=payload["current_lens_light_image"][b : b + 1, c : c + 1],
                                target_mask=payload["target_mask"][b : b + 1, c : c + 1],
                                baseline_mask=payload["baseline_mask"][b : b + 1, c : c + 1],
                                regularizer_name=reg_name,
                                diagnostic_id=band_diag_id,
                                baseline_reference_name=str(getattr(func, "baseline_reference", "unknown")),
                                pixel_scale_arcsec=float(self.image_pixel_scale),
                                baseline_profile_evaluation=payload["baseline_profile_evaluation"],
                                profile_knot_radius_pixels=payload["profile_knot_radius_pixels"][b:b+1,c:c+1],
                                evaluated_baseline_image=payload["evaluated_baseline_image"][b:b+1,c:c+1],
                                evaluated_lower_threshold_image=payload["evaluated_lower_threshold_image"][b:b+1,c:c+1],
                                evaluated_upper_threshold_image=payload["evaluated_upper_threshold_image"][b:b+1,c:c+1],
                                continuous_radius_image=payload["continuous_radius_image"][b:b+1,c:c+1],
                            )
                            saved.extend([str(png_path), str(npz_path)])
                        else:
                            saved.append(str(out_path))
                continue

            if reg_name == "source_centroid_position":
                if not hasattr(func, "save_final_position_diagnostic"):
                    continue
                paths = func.save_final_position_diagnostic(
                    output_dir=output_dir,
                    diagnostic_id=diag_id,
                    diagnostic_key=diag_key,
                    source_phys=comps.get("source_phys"),
                    run_index=run_index,
                    sample_offset=sample_offset,
                    stage_name=stage_name,
                    registry=registry,
                )
                if paths:
                    saved.extend(str(path) for path in paths)
                continue

            if not hasattr(func, "save_final_backprojection_diagnostic"):
                continue
            reg_kwargs = dict(reg.get("kwargs", {}))
            mask_cfg = {
                key: reg_kwargs[key]
                for key in list(reg_kwargs.keys())
                if key in getattr(self, "REGULARIZER_MASK_CONFIG_KEYS", set())
            }
            mask_call_context = {"mask_ref": observation, "mask_comps": comps}
            regularizer_mask, _mask_normalize, mask_cache_key = self._build_regularizer_mask_for_call(
                target_key, ref, mask_cfg, mask_call_context
            )
            hard_valid = self._hard_detector_valid_mask_like(observation).to(dtype=observation.dtype)
            hard_valid_single = hard_valid.amin(dim=1, keepdim=True)
            regularizer_mask = (
                hard_valid_single
                if regularizer_mask is None
                else self._combine_masks(observation, regularizer_mask, hard_valid_single)
            )
            common = dict(
                output_dir=output_dir,
                diagnostic_id=diag_id,
                diagnostic_key=diag_key,
                observation_image=observation,
                source_phys=comps.get("source_phys"),
                source_pixel_i=self._backprojection_coordinates_from_components(
                    comps, int(comps.get("source_phys").shape[1])
                )[0],
                source_pixel_j=self._backprojection_coordinates_from_components(
                    comps, int(comps.get("source_phys").shape[1])
                )[1],
                regularizer_mask=regularizer_mask,
                regularizer_mask_cache_key=mask_cache_key,
                run_index=run_index,
                sample_offset=sample_offset,
                stage_name=stage_name,
                registry=registry,
            )
            if reg_name == "source_arc_support_from_backprojection":
                # Real operators always own the variable-mask controls.  Tiny
                # diagnostic harnesses used by tests may omit them; in that
                # case the hard-valid weight is still the exact likelihood
                # support available to the harness.
                if hasattr(self, "use_variable_gradient_masks"):
                    source_gradient_mask = self._resolve_gradient_mask_for_variable(
                        "source", ref, comps=comps
                    )
                else:
                    source_gradient_mask = None
                source_gradient_weight = self._hard_valid_mask_like(ref).to(
                    dtype=ref.dtype, device=ref.device
                )
                if hasattr(self, "likelihood_band_weights"):
                    source_gradient_weight = source_gradient_weight * self._likelihood_band_weight_map(
                        "source", ref
                    ).to(dtype=ref.dtype, device=ref.device)
                if source_gradient_mask is not None:
                    source_gradient_weight = source_gradient_weight * source_gradient_mask.to(
                        dtype=ref.dtype, device=ref.device
                    )
                common["source_likelihood_gradient_weight"] = source_gradient_weight.detach()
            if reg_name == "source_arc_support_from_backprojection":
                if getattr(func, "source_support_mode", None) == "flux_mean":
                    lens_forward = comps.get("light_conv", None)
                    if torch.is_tensor(lens_forward):
                        if str(comps.get("lens_light_likelihood_source", "latent")) != "external":
                            amp_b = lens_light_amplitude
                            if not torch.is_tensor(amp_b):
                                raise RuntimeError(
                                    "final flux_mean source-backprojection diagnostic requires "
                                    "the explicit final latent lens-light amplitude"
                                )
                            lens_forward = amp_b.to(
                                dtype=lens_forward.dtype,
                                device=lens_forward.device,
                            ) * lens_forward
                        common["source_flux_proxy"] = torch.relu(
                            observation - lens_forward.detach()
                        ).detach()
                    else:
                        common["source_flux_proxy"] = torch.relu(observation).detach()
                common.update(
                    gt_source_reference=getattr(self, "_gt_source_reference_image", None),
                    gt_source_pixel_scale=getattr(self, "_gt_source_pixel_scale", None),
                )
            elif reg_name == "arc_backprojection_compactness":
                common["source_image"] = comps.get("source_conv")
            paths = func.save_final_backprojection_diagnostic(**common)
            if paths:
                saved.extend(str(path) for path in paths)
        return saved

    @staticmethod
    def _rendered_lens_light_from_comps(comps_ctx):
        """Return an image-plane lens-light tensor from a forward-component dict.

        Image-plane regularizers and center finders must use rendered lens light
        on the observation grid.  Do not fall back to ``lens_light_phys`` here:
        that key is intentionally reserved for the model-grid lens-light field.
        """
        if not isinstance(comps_ctx, Mapping):
            return None
        if comps_ctx.get("light_conv", None) is not None:
            return comps_ctx.get("light_conv")
        return comps_ctx.get("lens_light_image", None)

    def prepare_central_exclusion_profile_state(
        self,
        convergence_latent,
        *,
        stage,
        regularizer_ratio,
        outer_iter,
    ):
        """Prepare profile-mode central regularizer state once before an outer MCMC.

        The sampler owns the pre-MCMC timing; the regularizer owns centre/profile
        semantics.  Inactive stages/schedules are strict no-ops.
        """
        observation_center = getattr(self, "_resolved_observation_center_yx", None)
        observation_center_shape = getattr(self, "_resolved_observation_center_shape_hw", None)
        if observation_center is None or observation_center_shape is None:
            return []
        kappa_phys = self._prepare_kappa_latent(convergence_latent, gt_input=False).detach()
        prepared = []
        for reg in self.regularizers.get("image_plane", []):
            if str(reg.get("name", "")) != "central_lensed_source_exclusion":
                continue
            if not self._entry_targets_variable(reg, "convergence"):
                continue
            func = reg.get("func")
            if getattr(func, "kappa_gradient_policy", "raw") != "profile_mode":
                continue
            if self._regularizer_disabled_by_external_likelihood("image_plane", reg):
                continue
            factor = self._regularizer_effective_factor_for_entry(
                reg, float(regularizer_ratio), stage=stage
            )
            if factor == 0.0:
                continue
            metadata = func.prepare_profile_reference(
                kappa_phys,
                observation_center_yx=observation_center,
                observation_center_shape_hw=observation_center_shape,
                state_token=int(getattr(self, "_regularizer_temporal_state_token", 0)),
                stage=stage,
                outer_iter=outer_iter,
            )
            prepared.append({
                "diag_key": reg.get("diag_key"),
                "effective_factor": float(factor),
                "metadata": metadata,
            })
        return prepared

    def _active_transformed_central_kappa_regularizers(self, reg_scales):
        ratio = 1.0
        stage = None
        if reg_scales is not None:
            ratio = float(reg_scales.get("regularizer_ratio", reg_scales.get("ratio", 1.0)))
            stage = reg_scales.get("regularizer_stage", None)
        active = []
        for reg in self.regularizers.get("image_plane", []):
            if str(reg.get("name", "")) != "central_lensed_source_exclusion":
                continue
            if not self._entry_targets_variable(reg, "convergence"):
                continue
            func = reg.get("func")
            if getattr(func, "kappa_gradient_policy", "raw") == "raw":
                continue
            if self._regularizer_disabled_by_external_likelihood("image_plane", reg):
                continue
            if self._regularizer_effective_factor_for_entry(reg, ratio, stage=stage) == 0.0:
                continue
            active.append(reg)
        return active

    def _render_central_exclusion_with_localized_kappa_gradient(
        self,
        func,
        comps_ctx,
        *,
        observation_center_yx=None,
        observation_center_shape_hw=None,
    ):
        """Re-render only central-exclusion source light through a value-preserving κ surrogate."""
        if not isinstance(comps_ctx, Mapping):
            raise ValueError(
                "localized central_lensed_source_exclusion requires current forward-component context"
            )
        source_phys = comps_ctx.get("source_phys", None)
        kappa_phys = comps_ctx.get("kappa_phys", None)
        if not torch.is_tensor(source_phys) or not torch.is_tensor(kappa_phys):
            raise ValueError(
                "localized central_lensed_source_exclusion requires source_phys and kappa_phys "
                "from the canonical forward components"
            )
        kappa_surrogate, support, support_center_yx = func.kappa_gradient_surrogate(
            kappa_phys,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
        )
        rendered_pre_psf, rendered_conv, _raytraces = self._render_source_planes_physical(
            source_phys, kappa_surrogate
        )
        if self.source_planes_enabled:
            masks = comps_ctx.get("source_plane_allowed_masks", None)
            if not torch.is_tensor(masks):
                masks = self._source_plane_allowed_masks_like(rendered_conv)
            masks = masks.to(dtype=rendered_conv.dtype, device=rendered_conv.device)
            source_conv = (rendered_conv * masks).sum(dim=1, keepdim=True)
            source_pre_psf = (rendered_pre_psf * masks).sum(dim=1, keepdim=True)
        else:
            source_conv = rendered_conv
            source_pre_psf = rendered_pre_psf
        # The surrogate is numerically identical to physical κ.  The following
        # exact check catches accidental future changes that would alter the
        # scientific forward value instead of only the backward support.
        if not torch.equal(kappa_surrogate.detach(), kappa_phys.detach()):
            raise RuntimeError(
                "central_lensed_source_exclusion κ-gradient surrogate changed physical κ values"
            )
        return {
            "source_conv": source_conv,
            "source_image_pre_psf": source_pre_psf,
            "kappa_surrogate": kappa_surrogate,
            "kappa_gradient_support": support,
            "kappa_gradient_center_yx": support_center_yx,
        }

    def _reg_loss_and_decay_map(
        self,
        target_key: str,
        x: torch.Tensor,
        *,
        verbose: bool = False,
        log_prefix: str = "",
        reduce: str = "none",
        current_variable=None,
        return_details: bool = False,
        **kwargs,
    ):
        regs = self.regularizers.get(target_key, [])
        reg_loss = torch.as_tensor(0.0, dtype=x.dtype, device=x.device)
        details = []
        # Per-call workspace for radial baseline profiles shared by compatible
        # clump/hole regularizers.  It lives only for this aggregate loss
        # evaluation, so graph-connected profile tensors cannot leak across
        # inference steps.
        radial_baseline_workspace = {}

        # ``kwargs`` are call-time physical-domain context supplied by the
        # operator, e.g. kappa_phys for lens-light regularizers centered on the
        # mass peak. Per-regularizer kwargs come from the config. Keep them
        # separate and merge for each call; do not shadow/drop call-time context.
        call_kwargs = dict(kwargs)
        call_kwargs.pop("reduce", None)
        regularizer_ratio = float(call_kwargs.pop("regularizer_ratio", 1.0))
        regularizer_stage = call_kwargs.pop("regularizer_stage", None)
        prior_consistency_ref = call_kwargs.pop("prior_consistency_ref", None)

        def _vprint(msg):
            if verbose:
                print(msg, flush=True)

        for reg in regs:
            # While the external reference owns the lens-light likelihood endpoint,
            # lens-targeted likelihood regularizers are inactive. Source/kappa
            # regularizers remain unchanged; latent lens regularizers resume only
            # after endpoint ownership returns to the latent likelihood.
            if self._regularizer_disabled_by_external_likelihood(target_key, reg):
                continue
            if current_variable is not None and not self._entry_targets_variable(reg, current_variable):
                continue
            func = reg["func"]
            reg_kwargs = dict(reg.get("kwargs", {}))
            reg_kwargs.pop("reduce", None)
            merged_kwargs = {**reg_kwargs, **call_kwargs}
            base_schedule_factor = self._regularizer_schedule_for_entry(reg, regularizer_ratio)
            stage_factor = self._regularizer_stage_factor_for_entry(reg, regularizer_stage, regularizer_ratio)
            schedule_factor = base_schedule_factor * stage_factor
            if schedule_factor == 0.0:
                if return_details:
                    zero = torch.zeros(
                        x.shape[0] if torch.is_tensor(x) and x.ndim > 0 else 1,
                        dtype=x.dtype if torch.is_tensor(x) else torch.float32,
                        device=x.device if torch.is_tensor(x) else self.device,
                    )
                    zero_diagnostics = {
                        str(name): zero.clone()
                        for name in tuple(getattr(func, "diagnostic_names", ()) or ())
                    }
                    details.append({
                        "key": reg.get("diag_key", _regularizer_detail_key(target_key, reg.get("config_id", "regularizer"), reg.get("name", "regularizer"))),
                        "target": target_key,
                        "name": reg.get("name", "regularizer"),
                        "loss": zero,
                        "schedule_factor": zero,
                        "base_schedule_factor": zero,
                        "stage_factor": zero,
                        "regularizer_stage": regularizer_stage,
                        "diagnostics": zero_diagnostics,
                    })
                continue

            mask_cfg = {
                k: merged_kwargs.pop(k)
                for k in list(merged_kwargs.keys())
                if k in getattr(self, "REGULARIZER_MASK_CONFIG_KEYS", set())
            }
            baseline_mask_cfg = {
                k: merged_kwargs.pop(k)
                for k in list(merged_kwargs.keys())
                if k in getattr(self, "REGULARIZER_BASELINE_MASK_CONFIG_KEYS", set())
            }
            # These are operator-only context fields for generated regularizer
            # masks.  They must not leak into regularizer constructors/calls.
            op_only_mask_context = {}
            for k in ("mask_ref", "mask_comps", "lens_light_amp_b"):
                if k in merged_kwargs:
                    op_only_mask_context[k] = merged_kwargs.pop(k)

            mask_call_context = {**call_kwargs, **op_only_mask_context}
            reg_name_for_mask = str(reg.get("name", "") or "")
            backprojection_regularizer = reg_name_for_mask in {
                "arc_backprojection_compactness",
                "source_arc_support_from_backprojection",
            }
            source_plane_image_regularizer = reg_name_for_mask in {
                "source_lensed_flux_in_invalid_pixels",
                "source_lensed_flux_in_forbidden_pixels",
            }
            regularizer_x = x
            comps_for_channels = mask_call_context.get("mask_comps", None)
            if backprojection_regularizer:
                mask_call_context["preserve_regularizer_mask_channels"] = True
                if isinstance(comps_for_channels, Mapping):
                    plane_image = comps_for_channels.get("source_plane_conv", None)
                    if torch.is_tensor(plane_image):
                        regularizer_x = plane_image
            elif source_plane_image_regularizer and isinstance(comps_for_channels, Mapping):
                mask_call_context["preserve_regularizer_mask_channels"] = True
                # The ordinary image-plane source component is the one-channel
                # likelihood sum.  Invalid-detector-pixel regularization must
                # instead retain one pre-PSF contribution per source plane so
                # independent plane amplitudes act on their matching component.
                plane_pre_psf = comps_for_channels.get("source_plane_image_pre_psf", None)
                if torch.is_tensor(plane_pre_psf):
                    regularizer_x = plane_pre_psf
            if self._regularizer_mask_config_active(mask_cfg):
                reg_mask, reg_mask_normalize, reg_mask_cache_key = self._build_regularizer_mask_for_call(
                    target_key,
                    regularizer_x,
                    mask_cfg,
                    mask_call_context,
                )
                if reg_mask is not None:
                    merged_kwargs["regularizer_mask"] = reg_mask
                    merged_kwargs["mask_normalize"] = reg_mask_normalize
                    if reg_mask_cache_key is not None:
                        merged_kwargs["regularizer_mask_cache_key"] = reg_mask_cache_key
            if baseline_mask_cfg:
                baseline_mask, _baseline_mask_normalize, baseline_mask_identity = self._build_baseline_regularizer_mask_for_call(
                    target_key,
                    regularizer_x,
                    baseline_mask_cfg,
                    mask_cfg,
                    mask_call_context,
                )
                if baseline_mask is not None:
                    merged_kwargs["baseline_regularizer_mask"] = baseline_mask
                    merged_kwargs["baseline_regularizer_mask_identity"] = baseline_mask_identity

            # Hard observation validity is applied only to measurement/image-plane
            # supports.  Latent-only regularizers are deliberately unchanged.
            mask_ref_for_validity = mask_call_context.get("mask_ref", None)
            hard_valid = None
            hard_valid_single = None
            primary_mask_mode = self._normalize_mask_mode(mask_cfg.get("mask_mode", "full"))
            targets_outside_likelihood_validity = primary_mask_mode in {
                "invalid_observation_pixels",
                "source_plane_forbidden_pixels",
            }
            radial_lens_regularizer = reg.get("name") in {
                "lens_light_arc_clump_suppression",
                "lens_light_radial_curvature",
                "source_lens_light_swap",
            }
            if (
                torch.is_tensor(mask_ref_for_validity)
                and (target_key == "image_plane" or radial_lens_regularizer)
                and not targets_outside_likelihood_validity
            ):
                hard_valid = self._hard_detector_valid_mask_like(mask_ref_for_validity).to(dtype=mask_ref_for_validity.dtype)
                hard_valid_single = hard_valid.amin(dim=1, keepdim=True)
                existing_regularizer_mask = merged_kwargs.get("regularizer_mask", None)
                if backprojection_regularizer and existing_regularizer_mask is not None:
                    detector_valid = hard_valid_single
                    if tuple(detector_valid.shape[-2:]) != tuple(existing_regularizer_mask.shape[-2:]):
                        detector_valid = F.interpolate(
                            detector_valid, size=existing_regularizer_mask.shape[-2:], mode="nearest"
                        )
                    if detector_valid.shape[0] == 1 and existing_regularizer_mask.shape[0] > 1:
                        detector_valid = detector_valid.expand(existing_regularizer_mask.shape[0], -1, -1, -1)
                    if detector_valid.shape[1] == 1 and existing_regularizer_mask.shape[1] > 1:
                        detector_valid = detector_valid.expand(-1, existing_regularizer_mask.shape[1], -1, -1)
                    merged_kwargs["regularizer_mask"] = existing_regularizer_mask * detector_valid
                else:
                    merged_kwargs["regularizer_mask"] = (
                        hard_valid_single
                        if existing_regularizer_mask is None
                        else self._combine_masks(mask_ref_for_validity, existing_regularizer_mask, hard_valid_single)
                    )
                if radial_lens_regularizer:
                    existing_baseline_mask = merged_kwargs.get("baseline_regularizer_mask", None)
                    merged_kwargs["baseline_regularizer_mask"] = (
                        hard_valid_single
                        if existing_baseline_mask is None
                        else self._combine_masks(mask_ref_for_validity, existing_baseline_mask, hard_valid_single)
                    )

            if reg.get("name") == "lens_light_radial_curvature":
                # The curvature loss uses the full detector-valid annular
                # profile. Clump/hole baseline support deliberately excludes
                # arcs and must NOT be recycled as curvature support.
                if hard_valid_single is None:
                    raise ValueError(
                        "lens_light_radial_curvature requires detector-valid image-plane context"
                    )
                merged_kwargs["curvature_profile_support_mask"] = hard_valid_single

            cls_name = getattr(func, "__class__", type(func)).__name__
            reg_name = str(reg.get("name", "") or "")
            source_flux_proxy = merged_kwargs.pop("source_flux_proxy", None)

            # Add explicit physical/mask context required by center-aware and
            # image-plane regularizers.  GT-kappa and GT-lens-light centers are
            # distinct caches; do not reuse one as an alias for the other.
            comps_ctx = merged_kwargs.get("mask_comps") or call_kwargs.get("mask_comps") or {}
            if isinstance(comps_ctx, Mapping):
                if comps_ctx.get("source_phys", None) is not None:
                    merged_kwargs["source_phys"] = comps_ctx.get("source_phys")
                if comps_ctx.get("source_conv", None) is not None:
                    merged_kwargs["source_image"] = comps_ctx.get("source_conv")
                if reg_name in {"source_lensed_flux_in_invalid_pixels", "source_lensed_flux_in_forbidden_pixels"}:
                    plane_pre_psf = comps_ctx.get("source_plane_image_pre_psf", None)
                    source_pre_psf = (
                        plane_pre_psf
                        if torch.is_tensor(plane_pre_psf)
                        else comps_ctx.get("source_image_pre_psf", None)
                    )
                    if source_pre_psf is not None:
                        merged_kwargs["source_image_pre_psf"] = source_pre_psf
                elif comps_ctx.get("source_image_pre_psf", None) is not None:
                    merged_kwargs["source_image_pre_psf"] = comps_ctx.get("source_image_pre_psf")
                if comps_ctx.get("kappa_phys", None) is not None:
                    merged_kwargs["kappa_phys"] = comps_ctx.get("kappa_phys")
                lens_img = self._rendered_lens_light_from_comps(comps_ctx)
                if lens_img is not None:
                    merged_kwargs["lens_light_image"] = lens_img

            if reg_name in {"arc_backprojection_compactness", "source_arc_support_from_backprojection"}:
                if not isinstance(comps_ctx, Mapping):
                    raise ValueError(f"{reg_name} requires current forward-component context")
                source_pixel_i, source_pixel_j = self._backprojection_coordinates_from_components(
                    comps_ctx, int(regularizer_x.shape[1])
                )
                merged_kwargs["source_pixel_i"] = source_pixel_i
                merged_kwargs["source_pixel_j"] = source_pixel_j
                if reg_name == "source_arc_support_from_backprojection" and source_flux_proxy is not None:
                    merged_kwargs["source_flux_proxy"] = source_flux_proxy

            if "amp_a" in call_kwargs:
                merged_kwargs["amp_a"] = call_kwargs.get("amp_a")
            if "amp_b" in call_kwargs:
                merged_kwargs["amp_b"] = call_kwargs.get("amp_b")
            if "observation_image" in call_kwargs:
                merged_kwargs["observation_image"] = call_kwargs.get("observation_image")
            if current_variable is not None:
                merged_kwargs["current_variable"] = current_variable
            if "kappa_phys" in call_kwargs:
                merged_kwargs["kappa_phys"] = call_kwargs.get("kappa_phys")
            gt_source_ref = getattr(self, "_gt_source_reference_image", None)
            if gt_source_ref is not None:
                merged_kwargs["gt_source_reference"] = gt_source_ref
                merged_kwargs["gt_source_pixel_scale"] = getattr(self, "_gt_source_pixel_scale", None)

            gt_kappa_center = getattr(self, "_gt_kappa_center_yx", None)
            if gt_kappa_center is not None:
                merged_kwargs["gt_kappa_center_yx"] = gt_kappa_center
                gt_kappa_shape = getattr(self, "_gt_kappa_shape_hw", None)
                if gt_kappa_shape is not None:
                    merged_kwargs["gt_kappa_shape_hw"] = gt_kappa_shape
            gt_lens_light_center = getattr(self, "_gt_lens_light_center_yx", None)
            if gt_lens_light_center is not None:
                merged_kwargs["gt_lens_light_center_yx"] = gt_lens_light_center
                gt_lens_light_shape = getattr(self, "_gt_lens_light_shape_hw", None)
                if gt_lens_light_shape is not None:
                    merged_kwargs["gt_lens_light_shape_hw"] = gt_lens_light_shape
            gt_er = getattr(self, "_gt_kappa_er_pixels", None)
            if gt_er is not None:
                merged_kwargs["gt_einstein_radius_pixels"] = gt_er

            if reg_name == "central_lensed_source_exclusion":
                observation_center = getattr(self, "_resolved_observation_center_yx", None)
                observation_center_shape = getattr(self, "_resolved_observation_center_shape_hw", None)
                if observation_center is not None:
                    merged_kwargs["observation_center_yx"] = observation_center
                if observation_center_shape is not None:
                    merged_kwargs["observation_center_shape_hw"] = observation_center_shape

                if getattr(func, "source_floor_mode", "absolute") == "relative_arc_peak":
                    if self._normalize_mask_mode(mask_cfg.get("mask_mode", "full")) not in {"arc", "outside_arc"}:
                        raise ValueError(
                            "central_lensed_source_exclusion source_floor_mode='relative_arc_peak' requires "
                            "an explicit arc/outside_arc mask configuration"
                        )
                    arc_reference_cfg = dict(mask_cfg)
                    arc_reference_cfg["mask_mode"] = "arc"
                    arc_reference_cfg["mask_normalize"] = False
                    source_floor_reference_mask, _ref_norm, _ref_identity = self._build_regularizer_mask_for_call(
                        target_key,
                        regularizer_x,
                        arc_reference_cfg,
                        mask_call_context,
                    )
                    if source_floor_reference_mask is None:
                        raise ValueError(
                            "central_lensed_source_exclusion relative_arc_peak floor could not build the "
                            "arc reference mask"
                        )
                    if hard_valid_single is not None:
                        source_floor_reference_mask = self._combine_masks(
                            mask_ref_for_validity, source_floor_reference_mask, hard_valid_single
                        )
                    merged_kwargs["source_floor_reference_mask"] = source_floor_reference_mask

                if (
                    str(current_variable or "").lower() == "convergence"
                    and getattr(func, "convergence_update_mode", None) == "raytrace"
                    and getattr(func, "kappa_gradient_support_mode", "full") != "full"
                ):
                    localized = self._render_central_exclusion_with_localized_kappa_gradient(
                        func,
                        comps_ctx,
                        observation_center_yx=observation_center,
                        observation_center_shape_hw=observation_center_shape,
                    )
                    regularizer_x = localized["source_conv"]
                    merged_kwargs["source_image_pre_psf"] = localized["source_image_pre_psf"]
                    merged_kwargs["kappa_phys"] = localized["kappa_surrogate"]
                    merged_kwargs["kappa_gradient_support"] = localized["kappa_gradient_support"]
                    merged_kwargs["kappa_gradient_center_yx"] = localized["kappa_gradient_center_yx"]

            if reg_name in {"lens_light_arc_clump_suppression", "lens_light_radial_curvature", "source_lens_light_swap"}:
                materialized_masks = getattr(self, "_lensed_source_mask_bundle", None)
                if materialized_masks is not None:
                    # The radial profile and ellipse use the same fixed pre-injection
                    # host centre that owns the materialized synthetic masks.
                    merged_kwargs["gt_kappa_center_yx"] = self._synthetic_lensed_source_center_yx(x)
                    merged_kwargs["gt_kappa_shape_hw"] = tuple(
                        int(value) for value in materialized_masks.arc_pixels.shape[-2:]
                    )

            if reg_name == "lens_light_outside_footprint_envelope":
                if target_key != "lens_light":
                    raise ValueError("lens_light_outside_footprint_envelope must be configured under regularizers.lens_light")
                merged_kwargs["measurement_footprint_mask"] = self.lens_light_measurement_footprint_mask_like(x, taper_pixels=0.0)
                merged_kwargs["amp_b"] = op_only_mask_context.get("lens_light_amp_b", None)

            if reg_name in {"lens_light_arc_clump_suppression", "lens_light_radial_curvature", "source_lens_light_swap"}:
                if (getattr(func, "radial_geometry", None) == "elliptical_mge_profile"
                    and getattr(func, "mode", None) != "pointwise_mge"):
                    profile = getattr(self, "_lens_light_regularizer_mge_profile", None)
                    if profile is None:
                        raise RuntimeError(
                            "elliptical_mge_profile requires prepare_lens_light_regularizer_mge_profile() "
                            "before sampling"
                        )
                    merged_kwargs["ellipse_profile_runtime"] = profile
                if op_only_mask_context.get("lens_light_amp_b", None) is not None:
                    merged_kwargs["amp_b"] = op_only_mask_context.get("lens_light_amp_b")
                materialized_masks = getattr(self, "_lensed_source_mask_bundle", None)
                if materialized_masks is not None and materialized_masks.host_lens_light_image is not None:
                    merged_kwargs["host_lens_light_image"] = materialized_masks.host_lens_light_image.to(
                        device=x.device, dtype=x.dtype
                    )
                merged_kwargs["radial_baseline_workspace"] = radial_baseline_workspace
                fixed_prior_ref = getattr(
                    self, "_fixed_sigma_prior_lens_light_reference", None
                )
                if fixed_prior_ref is not None:
                    merged_kwargs["fixed_sigma_prior_lens_light_image"] = (
                        fixed_prior_ref.to(dtype=x.dtype, device=x.device)
                    )
                full_reference = getattr(self, "_lens_light_reference", None)
                if full_reference is not None:
                    merged_kwargs["lens_light_reference_image"] = (
                        full_reference.measurement_pre_psf_physical.to(
                            dtype=x.dtype, device=x.device
                        ).detach()
                    )

            if int(getattr(func, "required_history_length", 0) or 0) > 0:
                temporal = getattr(self, "_regularizer_outer_context", {}) or {}
                # Temporal context is capability-based: any stateful regularizer
                # that declares a causal history requirement receives the same
                # authoritative completed-outer-iteration context.
                merged_kwargs["regularizer_stage"] = regularizer_stage
                merged_kwargs["regularizer_outer_history"] = tuple(getattr(self, "_regularizer_outer_history", ()))
                merged_kwargs["regularizer_temporal_state_token"] = int(getattr(self, "_regularizer_temporal_state_token", 0))
                merged_kwargs["regularizer_outer_iter"] = temporal.get("outer_iter", None)
                merged_kwargs["regularizer_outer_total"] = temporal.get("total_outer_steps", None)

            if reg_name == "source_lens_light_swap":
                if not torch.is_tensor(mask_ref_for_validity):
                    raise RuntimeError("source_lens_light_swap requires a measurement-plane reference")
                obs_for_noise = call_kwargs.get("observation_image", mask_ref_for_validity)
                merged_kwargs["noise_sigma"] = self._diagnostic_sigma_map(
                    mask_ref_for_validity, obs_for_noise
                ).detach()
                merged_kwargs["noise_sigma_static"] = str(
                    getattr(self, "noise_type", "gaussian")
                ).lower() in {"gaussian", "gaussian_varmap", "poisson_gaussian_model_var"}

            if reg_name == "central_source_suppression":
                if not isinstance(comps_ctx, Mapping):
                    raise ValueError("central_source_suppression requires forward-component context")
                source_phys = comps_ctx.get("source_phys", None)
                kappa_phys = comps_ctx.get("kappa_phys", None)
                if source_phys is None or kappa_phys is None:
                    raise ValueError(
                        "central_source_suppression requires source_phys and kappa_phys "
                        "from the forward components"
                    )
                source_sampling_grid = comps_ctx.get("source_sampling_grid", None)
                if source_sampling_grid is None:
                    raise ValueError("central_source_suppression requires source_sampling_grid from forward components")
                source_detached = source_phys.detach()
                central_unlensed = F.grid_sample(
                    source_detached,
                    source_sampling_grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                merged_kwargs["source_image_detached_source"] = self.phys.convolve_with_psf(central_unlensed, self.psf)

            if reg_name == "einstein_radius_support":
                if "kappa_prior_ref" in call_kwargs:
                    merged_kwargs["kappa_prior_ref"] = call_kwargs.get("kappa_prior_ref")
                if "kappa_likelihood_ref" in call_kwargs:
                    merged_kwargs["kappa_likelihood_ref"] = call_kwargs.get("kappa_likelihood_ref")

            if reg_name == "prior_consistency":
                merged_kwargs["prior_consistency_ref"] = prior_consistency_ref

            diagnostic_key = str(
                reg.get(
                    "diag_key",
                    _regularizer_detail_key(
                        target_key,
                        reg.get("config_id", "regularizer"),
                        reg.get("name", "regularizer"),
                    ),
                )
            )
            profile_regularizers = bool(
                getattr(getattr(self, "runtime_profiler", None), "regularizer_breakdown", False)
            )
            profile_context = (
                runtime_section(
                    self,
                    f"regularizer_forward/{diagnostic_key}",
                    detail=True,
                )
                if profile_regularizers
                else nullcontext()
            )
            with profile_context:
                if isinstance(func, QuasarPairwiseOverlapRegularizer):
                    theta_ij = getattr(self, "quasar_theta_ij", None)
                    if theta_ij is None:
                        _vprint(f"{log_prefix}[{target_key}] {cls_name}: skipped (no quasar theta_ij)")
                        continue
                    comp_loss = func(x, theta_ij=theta_ij, reduce=reduce)
                else:
                    # Existing source/lens-light regularizers are per-band by default.
                    # For C>1, call them on each band independently and reduce over
                    # channels only after each per-band spatial/profile loss is formed.
                    if (
                        target_key in {"source", "lens_light"}
                        and reg_name not in {
                            "multiband_morphology_consistency",
                            "arc_backprojection_compactness",
                            "source_arc_support_from_backprojection",
                        }
                        and torch.is_tensor(x)
                        and x.ndim == 4
                        and x.shape[1] > 1
                    ):
                        per_band = []
                        for c in range(int(x.shape[1])):
                            per_band.append(func(x[:, c:c + 1], reduce="none", **merged_kwargs))
                        vals = torch.stack(per_band, dim=1)  # [B,C]
                        if self.regularizer_channel_reduce == "sum":
                            per_sample = vals.sum(dim=1)
                        else:
                            per_sample = vals.mean(dim=1)
                        if reduce == "sum":
                            comp_loss = per_sample.sum()
                        elif reduce == "mean":
                            comp_loss = per_sample.mean()
                        else:
                            comp_loss = per_sample
                    else:
                        comp_loss = func(regularizer_x, reduce=reduce, **merged_kwargs)

            if schedule_factor != 1.0:
                comp_loss = comp_loss * schedule_factor
            if return_details:
                func_diagnostics = {}
                raw_diagnostics = getattr(func, "last_diagnostics", {})
                if isinstance(raw_diagnostics, Mapping):
                    for diag_name, diag_value in raw_diagnostics.items():
                        if torch.is_tensor(diag_value):
                            value = diag_value.detach().to(dtype=x.dtype, device=x.device)
                            if value.ndim == 0:
                                value = value.expand(x.shape[0])
                            if value.ndim == 1 and int(value.shape[0]) == int(x.shape[0]):
                                func_diagnostics[str(diag_name)] = value
                details.append({
                    "key": reg.get("diag_key", _regularizer_detail_key(target_key, reg.get("config_id", "regularizer"), reg.get("name", "regularizer"))),
                    "target": target_key,
                    "name": reg.get("name", "regularizer"),
                    "loss": comp_loss,
                    "schedule_factor": torch.as_tensor(float(schedule_factor), dtype=x.dtype, device=x.device).expand(x.shape[0] if torch.is_tensor(x) and x.ndim > 0 else 1),
                    "base_schedule_factor": torch.as_tensor(float(base_schedule_factor), dtype=x.dtype, device=x.device).expand(x.shape[0] if torch.is_tensor(x) and x.ndim > 0 else 1),
                    "stage_factor": torch.as_tensor(float(stage_factor), dtype=x.dtype, device=x.device).expand(x.shape[0] if torch.is_tensor(x) and x.ndim > 0 else 1),
                    "regularizer_stage": regularizer_stage,
                    "diagnostics": func_diagnostics,
                })
            reg_loss = reg_loss + comp_loss
            _vprint(
                f"{log_prefix}[{target_key}] {cls_name}: "
                f"sched={schedule_factor:.4g} stage={regularizer_stage or 'all'} "
                f"stage_factor={stage_factor:.4g} loss={comp_loss.detach().cpu().numpy()}"
            )

        return reg_loss, (details if return_details else None)


    def _prepare_source_latent(self, source, *, gt_input: bool = False):
        source = source.to(self.device)
        if not gt_input:
            source = apply_inverse_latent_mapping(source, self.latent_mapping_specs["source"])
        if self.window is not None:
            source = source * self.window
        return source

    def _prepare_kappa_latent(self, convergence, *, gt_input: bool = False):
        convergence = convergence.to(self.device)
        if not gt_input:
            convergence = apply_inverse_latent_mapping(convergence, self.latent_mapping_specs["convergence"])
        return convergence

    def _prepare_lens_light_latent(self, lens_light, *, gt_input: bool = False):
        if lens_light is None:
            return None
        lens_light = lens_light.to(self.device)
        if not gt_input:
            lens_light = apply_inverse_latent_mapping(lens_light, self.latent_mapping_specs["lens_light"])
        return lens_light

    # ------------------------------------------------------------------
    # Variable-specific gradient mask helpers
    # ------------------------------------------------------------------
    def _coerce_mask_like(self, mask, ref: torch.Tensor):
        """Return ``mask`` as [B,1,H,W] on ref's device/dtype, or None."""
        if mask is None:
            return None
        if isinstance(mask, str):
            if mask.strip().lower() in {"", "none", "null"}:
                return None
            path = str(Path(mask).expanduser().resolve())
            spatial_context = getattr(self, "_observation_spatial_context", None)
            context_key = None if spatial_context is None else (
                spatial_context.y_start, spatial_context.y_stop,
                spatial_context.x_start, spatial_context.x_stop,
            )
            cache_key = (path, str(ref.device), str(ref.dtype), context_key)
            if cache_key not in self._static_mask_file_cache:
                correction = getattr(self, "_observation_arc_mask_correction", None)
                if correction is not None and path == correction["metadata"]["path"]:
                    arr = correction["effective"].copy()
                else:
                    arr = np.asarray(np.load(path))
                if spatial_context is not None:
                    original_hw = (
                        spatial_context.original_height,
                        spatial_context.original_width,
                    )
                    cropped_hw = (spatial_context.crop_height, spatial_context.crop_width)
                    if tuple(arr.shape[-2:]) == original_hw:
                        arr = arr[..., spatial_context.y_start:spatial_context.y_stop, spatial_context.x_start:spatial_context.x_stop]
                    elif tuple(arr.shape[-2:]) != cropped_hw:
                        raise ValueError(
                            f"Observation file mask {path} has trailing shape {tuple(arr.shape[-2:])}; "
                            f"expected original shape {original_hw} or resolved cropped shape {cropped_hw}. "
                            "Observation file masks are cropped exactly and are never resized to imitate a crop."
                        )
                self._static_mask_file_cache[cache_key] = torch.as_tensor(
                    np.asarray(arr),
                    dtype=ref.dtype,
                    device=ref.device,
                )
            mask_t = self._static_mask_file_cache[cache_key]
        elif torch.is_tensor(mask):
            mask_t = mask.to(dtype=ref.dtype, device=ref.device)
        else:
            mask_t = torch.as_tensor(mask, dtype=ref.dtype, device=ref.device)

        if mask_t.ndim == 2:
            mask_t = mask_t[None, None]
        elif mask_t.ndim == 3:
            if mask_t.shape[0] == ref.shape[0]:
                mask_t = mask_t[:, None]
            else:
                mask_t = mask_t[None]
        elif mask_t.ndim == 4:
            pass
        else:
            raise ValueError(f"Gradient mask must be 2D/3D/4D, got shape {tuple(mask_t.shape)}")

        if mask_t.shape[-2:] != ref.shape[-2:]:
            mask_t = F.interpolate(mask_t, size=ref.shape[-2:], mode="nearest")
        if mask_t.shape[1] != 1:
            if mask_t.shape[1] == ref.shape[1]:
                mask_t = mask_t.mean(dim=1, keepdim=True)
            else:
                raise ValueError(f"Mask channel dimension must be 1 or match ref; got {tuple(mask_t.shape)} vs {tuple(ref.shape)}")
        if mask_t.shape[0] == 1 and ref.shape[0] > 1:
            mask_t = mask_t.expand(ref.shape[0], -1, -1, -1)
        elif mask_t.shape[0] != ref.shape[0]:
            raise ValueError(f"Mask batch dimension must be 1 or B={ref.shape[0]}, got {tuple(mask_t.shape)}")
        return mask_t

    def reset_regularizer_temporal_state(self, *, stage=None):
        """Reset detached outer-iteration history for one sampler stage/run."""
        self._regularizer_temporal_state_token = int(
            getattr(self, "_regularizer_temporal_state_token", 0)
        ) + 1
        self._regularizer_outer_history = []
        self._fixed_sigma_prior_lens_light_reference = None
        self._fixed_sigma_prior_lens_light_reference_metadata = None
        self._regularizer_outer_context = {
            "stage": None if stage is None else str(stage).lower(),
            "outer_iter": None,
            "total_outer_steps": None,
        }

    def fixed_sigma_prior_lens_light_reference_request(self, *, stage, ratio):
        """Return one consistent active auxiliary prior-reference request.

        The request is owned by configured lens-light hole regularizers; the
        sampler owns the actual diffusion-prior call.  Multiple active
        regularizers may share the same request, but conflicting fixed sigmas
        or noise scales are rejected explicitly.
        """
        requests = []
        for reg in self.regularizers.get("image_plane", []):
            if str(reg.get("name", "")) != "lens_light_arc_clump_suppression":
                continue
            if self._regularizer_effective_factor_for_entry(reg, float(ratio), stage=stage) == 0.0:
                continue
            func = reg.get("func", None)
            request_fn = getattr(func, "fixed_sigma_prior_reference_request", None)
            if not callable(request_fn):
                continue
            request = request_fn()
            if request is not None:
                requests.append(dict(request))
        if not requests:
            return None
        first = requests[0]
        for other in requests[1:]:
            if (
                not np.isclose(float(first["sigma"]), float(other["sigma"]))
                or not np.isclose(float(first["noise_scale"]), float(other["noise_scale"]))
                or str(first.get("first_step_policy", "error"))
                != str(other.get("first_step_policy", "error"))
            ):
                raise ValueError(
                    "Active fixed-sigma lens-light baseline regularizers request conflicting "
                    f"prior references: {requests}"
                )
        return first

    def lens_light_semantic_to_image_grid(self, lens_light_semantic):
        """Render one semantic lens-light latent to the pre-PSF measurement grid."""
        if lens_light_semantic is None or not torch.is_tensor(lens_light_semantic):
            raise TypeError("lens_light_semantic_to_image_grid requires a tensor")
        lens_light_phys = self._prepare_lens_light_latent(lens_light_semantic, gt_input=False)
        return self.phys.lens_light_to_image_grid(lens_light_phys)

    def set_fixed_sigma_prior_lens_light_reference(
        self,
        reference_image,
        *,
        sigma,
        noise_scale,
        outer_iter,
        reference_outer_iter=None,
    ):
        """Attach one detached fixed-sigma prior reference for the current outer step."""
        if not torch.is_tensor(reference_image) or reference_image.ndim != 4:
            raise ValueError(
                "fixed-sigma prior lens-light reference must be a [B,C,H,W] tensor"
            )
        self._fixed_sigma_prior_lens_light_reference = reference_image.detach().clone()
        self._fixed_sigma_prior_lens_light_reference_metadata = {
            "sigma": float(sigma),
            "noise_scale": float(noise_scale),
            "outer_iter": int(outer_iter),
            "reference_outer_iter": (
                None if reference_outer_iter is None else int(reference_outer_iter)
            ),
        }

    @property
    def fixed_sigma_prior_lens_light_reference_metadata(self):
        metadata = self._fixed_sigma_prior_lens_light_reference_metadata
        return None if metadata is None else dict(metadata)

    def set_regularizer_outer_iteration_context(self, *, stage, outer_iter, total_outer_steps):
        stage_name = str(stage or "").strip().lower()
        if stage_name not in {"daps", "pnpdm"}:
            raise ValueError(f"unknown regularizer temporal stage {stage!r}")
        step = int(outer_iter)
        total = int(total_outer_steps)
        if total <= 0 or step < 0 or step >= total:
            raise ValueError(
                f"invalid regularizer outer context step={step} total_outer_steps={total}"
            )
        current = getattr(self, "_regularizer_outer_context", {}) or {}
        if step == 0 and (current.get("stage") != stage_name or current.get("outer_iter") is not None):
            self.reset_regularizer_temporal_state(stage=stage_name)
        self._regularizer_outer_context = {
            "stage": stage_name,
            "outer_iter": step,
            "total_outer_steps": total,
        }

    def commit_regularizer_outer_state(
        self,
        *,
        stage,
        outer_iter,
        source_image,
        lens_light_image,
    ):
        """Commit one completed likelihood endpoint for future causal losses."""
        max_frames = int(getattr(self, "_regularizer_history_max_frames", 0) or 0)
        if max_frames <= 0:
            return
        stage_name = str(stage or "").strip().lower()
        if stage_name != "daps":
            # First production temporal regularizers are intentionally DAPS-only.
            return
        if not torch.is_tensor(source_image) or not torch.is_tensor(lens_light_image):
            raise RuntimeError("temporal regularizers require tensor source/lens likelihood components")
        if tuple(source_image.shape) != tuple(lens_light_image.shape):
            raise RuntimeError(
                "temporal regularizer source/lens endpoint shapes differ: "
                f"{tuple(source_image.shape)} vs {tuple(lens_light_image.shape)}"
            )
        entry = {
            "stage": stage_name,
            "outer_iter": int(outer_iter),
            "source_image": source_image.detach().clone(),
            "lens_light_image": lens_light_image.detach().clone(),
        }
        history = list(getattr(self, "_regularizer_outer_history", []) or [])
        if history and int(history[-1].get("outer_iter", -1)) >= int(outer_iter):
            raise RuntimeError(
                "temporal regularizer history must be committed once in strictly increasing outer-iteration order"
            )
        history.append(entry)
        if len(history) > max_frames:
            history = history[-max_frames:]
        self._regularizer_outer_history = history

    def set_observation_center_metadata(self, metadata):
        """Attach non-scientific provenance for the dataset-owned observation centre."""
        if metadata is None:
            self._observation_center_metadata = {}
            return
        if not isinstance(metadata, Mapping):
            raise TypeError("observation center metadata must be a mapping")
        keys = (
            "center_mode",
            "center_source",
            "center_search_radius_pixels",
            "center_search_radius_arcsec",
            "center_exclude_arcs",
            "center_arc_mask_path",
            "arc_mask_correction",
            "center_search_anchor",
            "center_search_anchor_yx_pixel",
            "global_brightest_valid_yx_pixel",
            "native_center_yx_pixel",
            "center_yx_pixel",
        )
        self._observation_center_metadata = {key: metadata.get(key) for key in keys if key in metadata}

    def set_observation_center_from_mock_gt_light(self, measurement, *, light_center_yx,
                                                valid_pixel_mask=None, reviewed_light_exclusion_mask=None):
        """Persist reviewed GT host coordinates for the explicitly truth-assisted mock."""
        if self.observation_center is None or self.observation_center.mode != "mock_gt_lens_light":
            raise ValueError("GT observation centre requires mode='mock_gt_lens_light'")
        image = torch.as_tensor(measurement, device=self.device)
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("GT-centred mock requires a single-band NCHW measurement")
        if light_center_yx is None:
            raise ValueError("GT-centred mock requires reviewed light centres")
        centres = torch.as_tensor(light_center_yx, device=self.device, dtype=image.dtype)
        if tuple(centres.shape) != (len(image), 2) or not torch.isfinite(centres).all():
            raise ValueError("reviewed GT light centres must be finite [batch,2]")
        height, width = image.shape[-2:]
        if ((centres < 0).any() or (centres[:, 0] > height - 1).any()
                or (centres[:, 1] > width - 1).any()):
            raise ValueError("reviewed GT light centre lies outside the measurement")
        valid = broadcast_valid_pixel_mask(valid_pixel_mask, image, name="mock_gt_centre_valid_mask") & torch.isfinite(image)
        reviewed = torch.zeros_like(valid) if reviewed_light_exclusion_mask is None else broadcast_valid_pixel_mask(
            reviewed_light_exclusion_mask, image, name="mock_gt_centre_reviewed_mask")
        pixels = torch.floor(centres + .5).long()
        for i, (cy, cx) in enumerate(pixels.tolist()):
            if not bool(valid[i, 0, cy, cx]) or bool(reviewed[i, 0, cy, cx]):
                raise ValueError(f"reviewed GT light centre is invalid or companion-excluded for sample {i}")
        self.restore_observation_center_state({"center_yx": centres,
            "shape_hw": [height, width], "metadata": {
                "center_mode": "mock_gt_lens_light", "center_source": "reviewed_gt_foreground_host",
                "center_search_performed": False, "truth_assisted": True,
                "center_yx_pixel": centres.detach().cpu().tolist()}})
        return centres

    def set_observation_center_from_measurement(self, measurement, *, valid_pixel_mask=None,
                                                arc_exclusion_mask=None, reviewed_light_exclusion_mask=None,
                                                supplied_light_center_yx=None):
        """Resolve a batched observation centre from the configured measurement peak.

        Ordinary mocks do not have a :class:`ObservationSpatialContext`, but the
        maintained observation-style inference controls still need one
        data-derived centre per physical measurement.  This method deliberately
        reuses the operator's existing ``measurement_peak_*`` configuration and
        the shared :func:`measurement_peak_with_location` helper rather than
        introducing a second peak-finding implementation.

        The resolved centre is owned by ``observation_center.mode=data_center``
        exactly like FITS observations.  A measurement-peak search centred on
        ``observation_center`` would be circular and is therefore rejected.
        """
        spec = self.observation_center
        if spec is None or spec.mode != "data_center":
            raise ValueError(
                "set_observation_center_from_measurement requires "
                "task.operator.observation_center.mode='data_center'"
            )

        measurement_t = torch.as_tensor(measurement, device=self.device)
        if measurement_t.ndim == 3:
            measurement_t = measurement_t[:, None]
        if measurement_t.ndim != 4:
            raise ValueError(
                "measurement-derived observation center requires an NCHW or BHW tensor; "
                f"got shape {tuple(measurement_t.shape)}"
            )
        if int(measurement_t.shape[1]) != 1:
            raise ValueError(
                "measurement-derived observation center currently requires one measurement band; "
                f"got C={int(measurement_t.shape[1])}"
            )

        center_mode = str(self.measurement_peak_center_mode or "image_center").strip().lower()
        if center_mode == "observation_center":
            raise ValueError(
                "measurement_peak_center_mode='observation_center' is circular when "
                "observation_center.mode='data_center' is resolved from the measurement peak"
            )
        if center_mode not in {"image_center", "manual"}:
            raise ValueError(
                "measurement-derived observation center requires measurement_peak_center_mode "
                "to be 'image_center' or 'manual'"
            )

        valid = broadcast_valid_pixel_mask(
            valid_pixel_mask,
            measurement_t,
            name="observation_center_valid_pixel_mask",
        )
        valid = valid & torch.isfinite(measurement_t)
        policy = getattr(self, "foreground_mask_policy", None)
        exclude_arcs = False if policy is None else policy["center_search"]["exclude_arcs"]
        if exclude_arcs and arc_exclusion_mask is None:
            raise ValueError("arc-excluded observation centre requires the canonical arc mask")
        arc = torch.zeros_like(valid) if arc_exclusion_mask is None else broadcast_valid_pixel_mask(
            arc_exclusion_mask, measurement_t, name="observation_center_arc_mask")
        reviewed = torch.zeros_like(valid) if reviewed_light_exclusion_mask is None else broadcast_valid_pixel_mask(
            reviewed_light_exclusion_mask, measurement_t, name="observation_center_reviewed_mask")
        search = measurement_peak_mask(
            measurement_t, mode=self.measurement_peak_mode, center_mode=center_mode,
            center_x=self.measurement_peak_center_x, center_y=self.measurement_peak_center_y,
            radius_pixels=self.measurement_peak_radius_pixels,
            radius_arcsec=self.measurement_peak_radius_arcsec, image_fov=float(self.image_fov),
        )
        # A spatial search circle may be shared as [1,1,H,W]. Expand it
        # before per-sample slicing so every batch row receives its aperture.
        search = search.expand_as(valid)
        admission = []
        supports = []
        if supplied_light_center_yx is not None:
            supplied_light_center_yx = torch.as_tensor(supplied_light_center_yx)
            if tuple(supplied_light_center_yx.shape) != (len(measurement_t), 2) or not torch.isfinite(supplied_light_center_yx).all():
                raise ValueError("supplied centre-search light centres must be finite [batch,2]")
        for i in range(len(measurement_t)):
            light_center = self._resolved_gt_lens_light_center_yx(i, len(measurement_t)) if supplied_light_center_yx is None else supplied_light_center_yx[i].tolist()
            if policy is not None and policy["center_search"]["core_admission"] != "off" and light_center is None:
                raise ValueError("mock centre admission requires a supplied resolved GT-light centre")
            support, info = self._foreground_support("center_search", valid[i:i+1], search[i:i+1],
                arc[i:i+1], reviewed[i:i+1], light_center or (0, 0), legacy_exclude_arcs=exclude_arcs)
            info["eligible_indices"] = torch.where(support.flatten())[0].cpu().tolist()
            supports.append(support)
            admission.append(info)
        valid = torch.cat(supports)
        eligible_counts = (valid & search).flatten(1).sum(dim=1)
        failed = torch.where(eligible_counts == 0)[0].detach().cpu().tolist()
        if failed:
            self._resolved_observation_center_yx = None
            self._resolved_observation_center_shape_hw = None
            self._observation_center_metadata = {
                "status": "review_required", "failed_sample_indices": failed,
                "eligible_pixel_counts": eligible_counts.detach().cpu().tolist(),
                "foreground_support": admission,
                "center_search_radius_pixels": self.measurement_peak_radius_pixels,
                "center_search_radius_arcsec": self.measurement_peak_radius_arcsec,
            }
            raise ValueError(f"No valid pixels remain for observation-centre search; sample indices={failed}; review required")
        centers = []
        for sample_index in range(int(measurement_t.shape[0])):
            _peak, center_yx = measurement_peak_with_location(
                measurement_t[sample_index : sample_index + 1],
                valid_mask=valid[sample_index : sample_index + 1],
                mode=self.measurement_peak_mode,
                center_mode=center_mode,
                center_x=self.measurement_peak_center_x,
                center_y=self.measurement_peak_center_y,
                radius_pixels=self.measurement_peak_radius_pixels,
                radius_arcsec=self.measurement_peak_radius_arcsec,
                image_fov=float(self.image_fov),
                positive_only=self.measurement_peak_positive_only,
                floor=self.measurement_peak_floor,
            )
            centers.append(center_yx)

        center_tensor = torch.as_tensor(
            centers,
            dtype=measurement_t.dtype,
            device=measurement_t.device,
        )
        self._resolved_observation_center_yx = (
            center_tensor[:, 0].contiguous(),
            center_tensor[:, 1].contiguous(),
        )
        self._resolved_observation_center_shape_hw = (
            int(measurement_t.shape[-2]),
            int(measurement_t.shape[-1]),
        )
        self._observation_center_metadata = {
            "center_mode": "measurement_peak",
            "center_source": "mock_noisy_measurement",
            "center_exclude_default_arc": exclude_arcs,
            "foreground_support": admission,
            "eligible_pixel_counts": eligible_counts.detach().cpu().tolist(),
            "center_search_radius_pixels": self.measurement_peak_radius_pixels,
            "center_search_radius_arcsec": self.measurement_peak_radius_arcsec,
            "center_search_anchor": center_mode,
            "center_yx_pixel": center_tensor.detach().cpu().tolist(),
        }
        return center_tensor

    def resolved_observation_center_state(self):
        """Return a CPU-serializable snapshot of the resolved centre, if present."""
        center = getattr(self, "_resolved_observation_center_yx", None)
        shape_hw = getattr(self, "_resolved_observation_center_shape_hw", None)
        if center is None or shape_hw is None:
            return None
        cy = torch.as_tensor(center[0]).detach().cpu().reshape(-1)
        cx = torch.as_tensor(center[1]).detach().cpu().reshape(-1)
        if cy.numel() != cx.numel():
            raise RuntimeError("resolved observation-center y/x batch sizes differ")
        return {
            "center_yx": torch.stack([cy, cx], dim=1).contiguous(),
            "shape_hw": [int(shape_hw[0]), int(shape_hw[1])],
            "metadata": dict(getattr(self, "_observation_center_metadata", {}) or {}),
        }

    def set_observation_spatial_context(self, spatial_context):
        """Attach the dataset-resolved observation crop and its authoritative center."""
        self._observation_spatial_context = spatial_context
        self._resolved_observation_center_yx = None
        self._resolved_observation_center_shape_hw = None
        if spatial_context is None:
            return
        self._resolved_observation_center_yx = (
            float(spatial_context.cropped_center_y),
            float(spatial_context.cropped_center_x),
        )
        self._resolved_observation_center_shape_hw = (
            int(spatial_context.crop_height),
            int(spatial_context.crop_width),
        )
        expected_hw = (int(self.pixels), int(self.pixels))
        actual_hw = (int(spatial_context.crop_height), int(spatial_context.crop_width))
        if actual_hw != expected_hw:
            raise ValueError(
                "Observation spatial context shape does not match task.operator.pixels: "
                f"context={actual_hw}, operator={expected_hw}."
            )
        if actual_hw[0] != actual_hw[1]:
            raise ValueError(
                f"Strong-lensing observation grids must be square, got {actual_hw}."
            )
        expected_scale = float(self.image_fov) / float(max(int(self.pixels) - 1, 1))
        if not np.isclose(
            expected_scale,
            float(spatial_context.pixel_scale_arcsec),
            rtol=0.0,
            atol=1e-8,
        ):
            raise ValueError(
                "Observation pixel scale is inconsistent with task.operator image geometry: "
                f"data={spatial_context.pixel_scale_arcsec:g} arcsec/pixel, "
                f"operator={expected_scale:g} arcsec/pixel from image_fov={self.image_fov} "
                f"and pixels={self.pixels}."
            )

    def set_source_plane_forbidden_masks(self, masks):
        """Attach per-plane image pixels that each source is forbidden to explain.

        Forbidden masks are source-component ownership, not detector validity and
        not the global observation likelihood. They may overlap freely (for
        example every plane is forbidden on genuinely invalid detector pixels).
        The dataset owns global likelihood support independently.
        """
        if not self.source_planes_enabled:
            if masks is not None:
                raise ValueError(
                    "source-plane forbidden masks require task.operator.source_planes.enabled=true"
                )
            self.source_plane_forbidden_masks = None
            return
        mask = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim != 3:
            raise ValueError(
                f"source-plane forbidden masks must be [P,H,W], got {tuple(mask.shape)}"
            )
        expected = (self.source_plane_count, int(self.pixels), int(self.pixels))
        if tuple(int(v) for v in mask.shape) != expected:
            raise ValueError(
                f"source-plane forbidden masks must have shape {expected}, got {tuple(mask.shape)}"
            )
        allowed_counts = (~mask).flatten(1).sum(dim=1)
        if torch.any(allowed_counts <= 0):
            raise ValueError(
                "every source plane must retain at least one allowed image pixel; "
                f"counts={allowed_counts.tolist()}"
            )
        self.source_plane_forbidden_masks = mask.detach().clone()

    def _source_plane_forbidden_masks_like(self, reference: torch.Tensor) -> torch.Tensor:
        if not self.source_planes_enabled:
            raise RuntimeError("source-plane masks requested while source-plane mode is disabled")
        mask = getattr(self, "source_plane_forbidden_masks", None)
        if mask is None:
            raise RuntimeError(
                "task.operator.source_planes is enabled but no source-plane forbidden masks were attached"
            )
        if reference.ndim != 4 or int(reference.shape[1]) != self.source_plane_count:
            raise ValueError(
                "source-plane mask reference must be [B,P,H,W] with "
                f"P={self.source_plane_count}, got {tuple(reference.shape)}"
            )
        return mask.to(device=reference.device).unsqueeze(0).expand(
            int(reference.shape[0]), -1, -1, -1
        )

    def _source_plane_allowed_masks_like(self, reference: torch.Tensor) -> torch.Tensor:
        return ~self._source_plane_forbidden_masks_like(reference)

    def set_measurement_context(
        self,
        *,
        noise_err=None,
        noise_err_is_variance=False,
        valid_pixel_mask=None,
        model_variance_exposure_time=None,
        model_variance_noise_correlation_factor=None,
        model_variance_fixed_variance=None,
        model_variance_variance_floor=1.0e-12,
    ):
        """Attach one measurement context without reusing scientific gradient masks.

        ``valid_pixel_mask`` is hard boolean data validity.  ``gradient_mask``
        remains an independent soft/scientific likelihood weighting interface.
        """
        self._diagnostic_sigma_static_cache_key = None
        self._diagnostic_sigma_static_cache = None
        if noise_err is not None:
            noise_t = torch.as_tensor(noise_err, device=self.device)
            if not bool(torch.isfinite(noise_t).all()):
                raise ValueError("noise_err must be finite before attaching the measurement context")
            if not bool((noise_t > 0).all()):
                raise ValueError("noise_err must be positive everywhere after observation sanitization")
            self.noise_err = noise_t
        else:
            self.noise_err = None
        self.noise_err_is_variance = bool(noise_err_is_variance)
        self.valid_pixel_mask = None if valid_pixel_mask is None else torch.as_tensor(
            valid_pixel_mask, device=self.device, dtype=torch.bool
        )
        # Detector/display validity/noise are separate from likelihood support in
        # source-plane experiments. Default them to the likelihood context for all
        # existing callers; observation ingestion may replace them with the broader
        # detector-valid measurement context after explicitly recovering known-good
        # pixels.
        self.detector_valid_pixel_mask = self.valid_pixel_mask
        self.detector_noise_err = self.noise_err

        def _optional_context_tensor(value, *, name, positive=False, nonnegative=False):
            if value is None:
                return None
            out = torch.as_tensor(value, device=self.device)
            if not bool(torch.isfinite(out).all()):
                raise ValueError(f"{name} must be finite")
            if positive and not bool((out > 0).all()):
                raise ValueError(f"{name} must be positive")
            if nonnegative and not bool((out >= 0).all()):
                raise ValueError(f"{name} must be non-negative")
            return out

        self.model_variance_exposure_time = _optional_context_tensor(
            model_variance_exposure_time,
            name="model_variance_exposure_time",
            positive=True,
        )
        self.model_variance_noise_correlation_factor = _optional_context_tensor(
            model_variance_noise_correlation_factor,
            name="model_variance_noise_correlation_factor",
            positive=True,
        )
        self.model_variance_fixed_variance = _optional_context_tensor(
            model_variance_fixed_variance,
            name="model_variance_fixed_variance",
            nonnegative=True,
        )
        floor = float(model_variance_variance_floor)
        if not np.isfinite(floor) or floor <= 0.0:
            raise ValueError(
                "model_variance_variance_floor must be finite and positive, "
                f"got {model_variance_variance_floor!r}"
            )
        self.model_variance_variance_floor = floor

    def _hard_valid_mask_like(self, ref: torch.Tensor) -> torch.Tensor:
        return broadcast_valid_pixel_mask(
            getattr(self, "valid_pixel_mask", None),
            ref,
            name="valid_pixel_mask",
        )

    def _hard_detector_valid_mask_like(self, ref: torch.Tensor) -> torch.Tensor:
        return broadcast_valid_pixel_mask(
            getattr(self, "detector_valid_pixel_mask", getattr(self, "valid_pixel_mask", None)),
            ref,
            name="detector_valid_pixel_mask",
        )

    def _combine_masks(self, ref: torch.Tensor, *masks):
        out = None
        for mask in masks:
            mt = self._coerce_mask_like(mask, ref)
            if mt is None:
                continue
            out = mt if out is None else out * mt
        return out

    def _peak_center_yx(self, img: torch.Tensor):
        """Return per-batch [B] y and x pixel centers from a [B,1,H,W] image."""
        B, _, H, W = img.shape
        flat_idx = img.detach().flatten(1).argmax(dim=1)
        cy = (flat_idx // W).to(dtype=img.dtype, device=img.device)
        cx = (flat_idx % W).to(dtype=img.dtype, device=img.device)
        return cy, cx

    def _center_inputs_from_comps(self, comps, ref):
        comps = comps if isinstance(comps, Mapping) else {}
        kappa_img = None
        for key in ("kappa_phys", "kappa", "convergence", "kappa_gt", "gt_kappa", "kappa_phys_gt"):
            if comps.get(key, None) is not None:
                kappa_img = comps.get(key)
                break
        lens_img = None
        for key in ("light_conv", "lens_light_image", "lens_light"):
            if comps.get(key, None) is not None:
                lens_img = comps.get(key)
                break
        return kappa_img, lens_img

    def _mask_center_yx(self, ref: torch.Tensor, comps=None):
        B, _, H, W = ref.shape
        kappa_img, lens_img = self._center_inputs_from_comps(comps, ref)
        pixel_scale = float(getattr(self, "image_fov", 1.0)) / max(float(max(H, W) - 1), 1.0)
        return resolve_center_yx(
            center_mode=self.lens_light_mask_center_mode,
            center_x=self.lens_light_mask_center_x,
            center_y=self.lens_light_mask_center_y,
            center_search_radius_pixels=self.lens_light_mask_center_search_radius_pixels,
            center_search_radius_arcsec=self.lens_light_mask_center_search_radius_arcsec,
            pixel_scale=pixel_scale,
            batch_size=B,
            height=H,
            width=W,
            dtype=ref.dtype,
            device=ref.device,
            gt_kappa_center_yx=getattr(self, "_gt_kappa_center_yx", None),
            gt_kappa_shape_hw=getattr(self, "_gt_kappa_shape_hw", None),
            gt_lens_light_center_yx=getattr(self, "_gt_lens_light_center_yx", None),
            gt_lens_light_shape_hw=getattr(self, "_gt_lens_light_shape_hw", None),
            kappa_image=kappa_img,
            lens_light_image=lens_img,
            observation_center_yx=getattr(self, "_resolved_observation_center_yx", None),
            observation_center_shape_hw=getattr(self, "_resolved_observation_center_shape_hw", None),
            context="lens_light_mask_center",
        )

    def _gt_er_center_yx(self, kappa_phys: torch.Tensor):
        """Return the kappa-defined mass centre used for GT ER geometry."""
        B, _, H, W = kappa_phys.shape
        mode = self.mock_mass_center_mode
        kappa_img = kappa_phys if mode in {"kappa_peak", "gt_kappa_peak"} else None
        pixel_scale = float(getattr(self, "kappa_fov", getattr(self, "image_fov", 1.0))) / max(float(max(H, W) - 1), 1.0)
        return resolve_center_yx(
            center_mode=("kappa_peak" if mode == "gt_kappa_peak" else mode),
            center_x=self.mock_mass_center_x,
            center_y=self.mock_mass_center_y,
            center_search_radius_pixels=self.mock_mass_center_search_radius_pixels,
            center_search_radius_arcsec=self.mock_mass_center_search_radius_arcsec,
            pixel_scale=pixel_scale,
            batch_size=B,
            height=H,
            width=W,
            dtype=kappa_phys.dtype,
            device=kappa_phys.device,
            gt_kappa_center_yx=None,
            gt_kappa_shape_hw=None,
            kappa_image=kappa_img,
            lens_light_image=None,
            observation_center_yx=getattr(self, "_resolved_observation_center_yx", None),
            observation_center_shape_hw=getattr(self, "_resolved_observation_center_shape_hw", None),
            allow_lens_light=False,
            context="GT Einstein-radius center",
        )

    @torch.no_grad()
    def set_gt_kappa_reference(self, kappa_phys: torch.Tensor, *, center_yx=None):
        """Cache GT-kappa center and Einstein radii for GT-anchored masks.

        ``center_yx`` optionally supplies the authoritative pre-injection host
        center as ``[2]`` or ``[B,2]`` rows on the kappa grid.  Mock
        substructure runs use this path so a high-kappa injected satellite
        cannot redefine the host center when the GT cache is attached later in
        the inference pipeline.  Without an explicit center, the configured
        center policy is resolved exactly as before.
        """
        if kappa_phys is None:
            self.clear_gt_kappa_reference()
            return None
        kappa = kappa_phys.detach().to(device=self.device if hasattr(self, "device") else kappa_phys.device)
        if kappa.ndim == 3:
            kappa = kappa[:, None]
        if kappa.ndim != 4 or kappa.shape[1] != 1:
            raise ValueError(f"Expected GT kappa with shape [B,1,H,W] or [B,H,W], got {tuple(kappa.shape)}")
        if center_yx is None:
            cy, cx = self._gt_er_center_yx(kappa)
        else:
            center = torch.as_tensor(center_yx, device=kappa.device, dtype=kappa.dtype)
            if center.ndim == 1 and int(center.numel()) == 2:
                center = center.reshape(1, 2)
            if center.ndim != 2 or int(center.shape[1]) != 2:
                raise ValueError(
                    "GT-kappa center_yx must have shape [2], [1,2], or [B,2]; "
                    f"got {tuple(center.shape)}."
                )
            if int(center.shape[0]) == 1 and int(kappa.shape[0]) > 1:
                center = center.expand(int(kappa.shape[0]), 2)
            if int(center.shape[0]) != int(kappa.shape[0]):
                raise ValueError(
                    "GT-kappa center_yx batch size does not match kappa: "
                    f"{int(center.shape[0])} vs {int(kappa.shape[0])}."
                )
            if not bool(torch.isfinite(center).all()):
                raise ValueError("GT-kappa center_yx must be finite.")
            height, width = map(int, kappa.shape[-2:])
            if bool(
                ((center[:, 0] < 0.0) | (center[:, 0] > height - 1) |
                 (center[:, 1] < 0.0) | (center[:, 1] > width - 1)).any()
            ):
                raise ValueError(
                    "GT-kappa center_yx must lie inside the kappa grid; "
                    f"got {center.detach().cpu().tolist()} for shape {(height, width)}."
                )
            cy, cx = center[:, 0], center[:, 1]
        er = self._estimate_einstein_radius_pixels(kappa, cy, cx).detach()
        self._gt_kappa_er_pixels = er
        self._gt_kappa_center_yx = (cy.detach(), cx.detach())
        self._gt_kappa_shape_hw = (int(kappa.shape[-2]), int(kappa.shape[-1]))
        self._gt_kappa_reference_image = kappa.detach()
        self._gt_kappa_er_warned = False
        self._gt_kappa_center_warned = False
        return er

    def clear_gt_kappa_reference(self):
        self._gt_kappa_er_pixels = None
        self._gt_kappa_center_yx = None
        self._gt_kappa_shape_hw = None
        self._gt_kappa_reference_image = None
        self._gt_kappa_er_warned = False
        self._gt_kappa_center_warned = False

    def set_runtime_profiler(self, profiler):
        """Attach or clear the shared production runtime profiler."""
        self.runtime_profiler = profiler

    @torch.no_grad()
    def set_gt_lens_light_reference(
        self,
        lens_light_phys: torch.Tensor,
        *,
        center_yx=None,
        reviewed_exclusion_mask=None,
    ):
        """Cache clean GT lens light plus its authoritative reviewed light centre."""
        if lens_light_phys is None:
            self.clear_gt_lens_light_reference()
            return None
        light = lens_light_phys.detach().to(
            device=self.device if hasattr(self, "device") else lens_light_phys.device
        )
        if light.ndim == 3:
            light = light[:, None]
        if light.ndim != 4:
            raise ValueError(
                f"Expected GT lens light with shape [B,C,H,W] or [B,H,W], got {tuple(light.shape)}"
            )
        score = light if light.shape[1] == 1 else light.max(dim=1, keepdim=True).values
        B, _, H, W = score.shape
        if center_yx is None:
            flat_idx = score.flatten(1).argmax(dim=1)
            cy = (flat_idx // W).to(dtype=light.dtype, device=light.device)
            cx = (flat_idx % W).to(dtype=light.dtype, device=light.device)
        else:
            center = torch.as_tensor(center_yx, device=light.device, dtype=light.dtype)
            if center.ndim == 1 and center.numel() == 2 and B == 1:
                center = center.reshape(1, 2)
            if tuple(center.shape) != (int(B), 2):
                raise ValueError(
                    f"GT lens-light center_yx must have shape ({int(B)},2), got {tuple(center.shape)}"
                )
            if bool((~torch.isfinite(center)).any()):
                raise ValueError("GT lens-light center_yx contains non-finite values")
            cy, cx = center[:, 0], center[:, 1]
        self._gt_lens_light_center_yx = (cy.detach(), cx.detach())
        self._gt_lens_light_shape_hw = (int(H), int(W))
        self._gt_lens_light_reference_image = light.detach()
        if reviewed_exclusion_mask is None:
            self._reviewed_light_exclusion_mask = torch.zeros(
                (int(B), 1, int(H), int(W)), dtype=torch.bool, device=light.device
            )
        else:
            mask = torch.as_tensor(reviewed_exclusion_mask, device=light.device, dtype=torch.bool)
            if mask.ndim == 3:
                mask = mask[:, None]
            if mask.ndim != 4 or int(mask.shape[0]) != int(B) or tuple(mask.shape[-2:]) != (int(H), int(W)):
                raise ValueError(
                    "reviewed light-exclusion mask must match GT lens-light batch/spatial shape: "
                    f"mask={tuple(mask.shape)} light={tuple(light.shape)}"
                )
            if int(mask.shape[1]) != 1:
                mask = mask.any(dim=1, keepdim=True)
            self._reviewed_light_exclusion_mask = mask.detach()
        return self._gt_lens_light_center_yx

    def clear_gt_lens_light_reference(self):
        self._gt_lens_light_center_yx = None
        self._gt_lens_light_shape_hw = None
        self._gt_lens_light_reference_image = None
        self._reviewed_light_exclusion_mask = None

    @torch.no_grad()
    def set_gt_source_reference(self, source_phys: torch.Tensor, *, pixel_scale: float):
        """Cache the mock GT source and its mock source-plane pixel scale.

        This is used only by source-plane regularizers that explicitly request a
        GT source support area, e.g. spatial low_flux protected_area_auto.  The
        pixel scale must correspond to the operator that generated the mock
        observation, not necessarily the inference source grid.
        """
        if source_phys is None:
            self.clear_gt_source_reference()
            return None
        if pixel_scale is None or float(pixel_scale) <= 0.0:
            raise ValueError("set_gt_source_reference requires a positive mock source pixel_scale")
        src = source_phys.detach().to(device=self.device if hasattr(self, "device") else source_phys.device)
        if src.ndim == 3:
            src = src[:, None]
        if src.ndim != 4:
            raise ValueError(f"Expected GT source with shape [B,C,H,W] or [B,H,W], got {tuple(src.shape)}")
        self._gt_source_reference_image = src.detach()
        self._gt_source_pixel_scale = float(pixel_scale)
        self._gt_source_shape_hw = (int(src.shape[-2]), int(src.shape[-1]))
        return self._gt_source_reference_image

    def clear_gt_source_reference(self):
        self._gt_source_reference_image = None
        self._gt_source_pixel_scale = None
        self._gt_source_shape_hw = None

    @staticmethod
    def _scalar_from_optional(value, default=None):
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def set_lensed_source_mask_bundle(self, bundle: LensedSourceMaskBundle):
        """Attach one already-materialized synthetic mask bundle to this batch."""
        if not isinstance(bundle, LensedSourceMaskBundle):
            raise TypeError("bundle must be a LensedSourceMaskBundle")
        validate_lensed_source_mask_bundle(bundle)
        device = self.device if hasattr(self, "device") else bundle.source_only_image.device
        self._lensed_source_mask_bundle = bundle.to(device=device, dtype=torch.float32)
        return None

    def clear_lensed_source_mask_bundle(self):
        self._lensed_source_mask_bundle = None

    def required_lensed_source_mask_bundle(self):
        """Return whether any configured consumer requires the materialized bundle."""
        return bool(self.mask_cache_requirements().synthetic_lensed_source_bundle)

    def _require_lensed_source_mask_bundle(self, ref: torch.Tensor) -> LensedSourceMaskBundle:
        bundle = getattr(self, "_lensed_source_mask_bundle", None)
        if bundle is None:
            raise RuntimeError(
                "A synthetic lensed-source mask consumer is configured, but no materialized "
                "LensedSourceMaskBundle was attached for this batch."
            )
        if bundle.batch_size != int(ref.shape[0]):
            raise ValueError(
                f"Synthetic mask bundle batch size {bundle.batch_size} does not match B={ref.shape[0]}"
            )
        if tuple(bundle.arc_pixels.shape[-2:]) != tuple(ref.shape[-2:]):
            raise ValueError(
                "Synthetic mask bundle geometry does not match the current image: "
                f"{tuple(bundle.arc_pixels.shape[-2:])} != {tuple(ref.shape[-2:])}"
            )
        return bundle

    def _synthetic_lensed_source_mask_like(self, ref: torch.Tensor, kind: str) -> torch.Tensor:
        bundle = self._require_lensed_source_mask_bundle(ref)
        mapping = {
            "arc": bundle.arc_pixels,
            "ring": bundle.arc_ring,
            "baseline": bundle.baseline_support,
        }
        if kind not in mapping:
            raise ValueError(f"Unknown synthetic mask kind {kind!r}")
        mask = mapping[kind].to(device=ref.device, dtype=ref.dtype)
        if int(mask.shape[1]) == 1 and int(ref.shape[1]) > 1:
            mask = mask.expand(int(ref.shape[0]), int(ref.shape[1]), *ref.shape[-2:])
        elif int(mask.shape[1]) != int(ref.shape[1]):
            raise ValueError(
                f"Synthetic mask channels {mask.shape[1]} do not match reference channels {ref.shape[1]}"
            )
        return mask

    def _synthetic_lensed_source_center_yx(self, ref: torch.Tensor):
        bundle = self._require_lensed_source_mask_bundle(ref)
        center = bundle.center_yx.to(device=ref.device, dtype=ref.dtype)
        return center[:, 0], center[:, 1]

    def mask_cache_requirements(self):
        """Return the declarative GT-cache requirements for all masks/regularizers."""
        return collect_operator_mask_requirements(self)

    def required_gt_kappa_cache(self):
        """Return whether mock GT-kappa center/Einstein-radius caches are needed."""
        return bool(self.mask_cache_requirements().gt_kappa)

    def required_gt_lens_light_cache(self):
        """Return whether mock GT lens-light peak caches are needed."""
        if bool(self.mask_cache_requirements().gt_lens_light):
            return True
        # Defensive declaration for stateful regularizers whose internal radial
        # geometry uses center_mode=gt_lens_light_peak.  The centralized mask
        # requirement collector should normally catch this through the regularizer
        # instance, but keeping the operator-level predicate explicit prevents a
        # runtime center lookup from discovering an undeclared GT dependency.
        for regs in getattr(self, "regularizers", {}).values():
            for reg in regs:
                if not isinstance(reg, Mapping):
                    continue
                cfg = reg.get("kwargs", {}) if isinstance(reg.get("kwargs", {}), Mapping) else {}
                func = reg.get("func", None)
                modes = [cfg.get("center_mode", None), getattr(func, "center_mode", None)]
                for mode in modes:
                    if str(mode or "").strip().lower() == "gt_lens_light_peak":
                        return True
        return False

    def required_gt_source_cache(self):
        """Return whether mock GT-source support-area caches are needed."""
        return bool(self.mask_cache_requirements().gt_source)

    def _manual_or_cached_gt_er_pixels(self, ref: torch.Tensor):
        """Return manual/cached GT ER pixels as [B,1,1,1], or None."""
        B = ref.shape[0]
        value = getattr(self, "lens_light_mask_gt_er_pixel_radius", None)
        if value is not None:
            er = torch.as_tensor(value, dtype=ref.dtype, device=ref.device).reshape(-1)
            if er.numel() == 1:
                er = er.repeat(B)
            elif er.numel() != B:
                raise ValueError(
                    f"lens_light_mask_gt_er_pixel_radius must be scalar or batch-sized ({B}), got {er.numel()} values"
                )
            return er.view(B, 1, 1, 1).clamp_min(1.0)
        er = getattr(self, "_gt_kappa_er_pixels", None)
        if er is None:
            return None
        er = er.to(dtype=ref.dtype, device=ref.device).reshape(-1)
        if er.numel() == 1:
            er = er.repeat(B)
        elif er.numel() != B:
            raise ValueError(f"Cached GT ER batch size {er.numel()} does not match current batch size {B}")
        cached_hw = getattr(self, "_gt_kappa_shape_hw", None)
        if cached_hw is not None:
            h0, w0 = cached_hw
            scale = 0.5 * (float(ref.shape[-2] - 1) / max(float(h0 - 1), 1.0) + float(ref.shape[-1] - 1) / max(float(w0 - 1), 1.0))
            er = er * scale
        return er.view(B, 1, 1, 1).clamp_min(1.0)

    def _estimate_einstein_radius_pixels(self, kappa_phys: torch.Tensor, cy: torch.Tensor, cx: torch.Tensor):
        """Approximate theta_E in image pixels from <kappa(<r)> ~= 1.

        This is deliberately a lightweight diagnostic/masking estimate. If the
        enclosed-mean criterion is ill-defined, it falls back to one quarter of
        the image width rather than failing a run.
        """
        if kappa_phys is None:
            B = cy.shape[0]
            H = W = self.pixels
            return torch.full((B,), max(1.0, min(H, W) / 4.0), dtype=cy.dtype, device=cy.device)
        kappa = kappa_phys.detach().to(dtype=cy.dtype, device=cy.device)
        B, _, H, W = kappa.shape
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=cy.dtype, device=cy.device),
            torch.arange(W, dtype=cy.dtype, device=cy.device),
            indexing="ij",
        )
        rmax = int(max(2, min(H, W) // 2))
        radii = []
        for b in range(B):
            rr = torch.sqrt((yy - cy[b]) ** 2 + (xx - cx[b]) ** 2)
            kval = kappa[b, 0]
            best_r = None
            best_err = None
            for r in range(1, rmax + 1):
                sel = rr <= float(r)
                if not bool(sel.any()):
                    continue
                mean_k = kval[sel].mean()
                if not torch.isfinite(mean_k):
                    continue
                err = torch.abs(mean_k - 1.0)
                if best_err is None or bool(err < best_err):
                    best_err = err
                    best_r = float(r)
            if best_r is None:
                best_r = max(1.0, min(H, W) / 4.0)
            radii.append(torch.as_tensor(best_r, dtype=cy.dtype, device=cy.device))
        return torch.stack(radii).clamp_min(1.0)

    def set_lens_light_mask_downweight(self, value=None):
        """Set or clear the scheduled lens-light generated-mask downweight.

        ``None`` clears the schedule and restores the static
        ``lens_light_arc_downweight`` configured on the operator.  A numeric
        value is clamped to [0, 1] and used as the multiplier inside the
        generated annulus/center mask.
        """
        if value is None:
            self._scheduled_lens_light_arc_downweight = None
            self._last_lens_light_arc_downweight_effective = float(self.lens_light_arc_downweight)
            return None
        v = float(value)
        v = max(0.0, min(1.0, v))
        self._scheduled_lens_light_arc_downweight = v
        self._last_lens_light_arc_downweight_effective = v
        return v

    def clear_lens_light_mask_downweight(self):
        return self.set_lens_light_mask_downweight(None)

    def _effective_lens_light_arc_downweight(self):
        scheduled = getattr(self, "_scheduled_lens_light_arc_downweight", None)
        value = self.lens_light_arc_downweight if scheduled is None else scheduled
        value = float(max(0.0, min(1.0, value)))
        self._last_lens_light_arc_downweight_effective = value
        return value

    def _source_mask_center_yx(self, ref: torch.Tensor, comps=None):
        """Resolve the center used by generated source data-gradient masks."""
        B, _, H, W = ref.shape
        kappa_img, lens_img = self._center_inputs_from_comps(comps, ref)
        pixel_scale = float(getattr(self, "image_fov", 1.0)) / max(float(max(H, W) - 1), 1.0)
        return resolve_center_yx(
            center_mode=self.source_mask_center_mode,
            center_x=self.source_mask_center_x,
            center_y=self.source_mask_center_y,
            center_search_radius_pixels=self.source_mask_center_search_radius_pixels,
            center_search_radius_arcsec=self.source_mask_center_search_radius_arcsec,
            pixel_scale=pixel_scale,
            batch_size=B,
            height=H,
            width=W,
            dtype=ref.dtype,
            device=ref.device,
            gt_kappa_center_yx=getattr(self, "_gt_kappa_center_yx", None),
            gt_kappa_shape_hw=getattr(self, "_gt_kappa_shape_hw", None),
            gt_lens_light_center_yx=getattr(self, "_gt_lens_light_center_yx", None),
            gt_lens_light_shape_hw=getattr(self, "_gt_lens_light_shape_hw", None),
            kappa_image=kappa_img,
            lens_light_image=lens_img,
            observation_center_yx=getattr(self, "_resolved_observation_center_yx", None),
            observation_center_shape_hw=getattr(self, "_resolved_observation_center_shape_hw", None),
            context="source_mask_center",
        )

    def _observation_center_yx(self, ref: torch.Tensor):
        spec = self.observation_center
        if spec is None:
            raise ValueError("task.operator.observation_center is required for this inference control")
        B, _, H, W = ref.shape
        if spec.mode in {"data_center", "mock_gt_lens_light"}:
            center = getattr(self, "_resolved_observation_center_yx", None)
            center_shape = getattr(self, "_resolved_observation_center_shape_hw", None)
            if center is None or center_shape is None:
                raise ValueError(
                    f"task.operator.observation_center.mode={spec.mode!r} requires "
                    "a materialized centre before inference"
                )
            return resolve_center_yx(
                center_mode="observation_center",
                observation_center_yx=center,
                observation_center_shape_hw=center_shape,
                pixel_scale=float(getattr(self, "image_fov", 1.0)) / max(float(max(H, W) - 1), 1.0),
                batch_size=B,
                height=H,
                width=W,
                dtype=ref.dtype,
                device=ref.device,
                allow_current_kappa=False,
                allow_lens_light=False,
                context="observation_center",
            )
        pixel_scale = float(getattr(self, "image_fov", 1.0)) / max(float(max(H, W) - 1), 1.0)
        return resolve_center_yx(
            center_mode=spec.mode,
            center_x=spec.x,
            center_y=spec.y,
            pixel_scale=pixel_scale,
            batch_size=B,
            height=H,
            width=W,
            dtype=ref.dtype,
            device=ref.device,
            allow_current_kappa=False,
            allow_lens_light=False,
            context="observation_center",
        )

    def _center_circle_weight_mask(
        self,
        ref: torch.Tensor,
        *,
        center_yx,
        radius_pixels=None,
        radius_arcsec=None,
        weight: float,
        return_selected: bool = False,
    ):
        """Build a measurement-grid circular weight mask around an explicit centre.

        Source and lens-light centre-gradient routing share this geometry helper;
        their centre resolution and strict configuration remain component-specific.
        """
        if (radius_pixels is None) == (radius_arcsec is None):
            raise ValueError(
                "center-circle masks require exactly one of radius_pixels or radius_arcsec"
            )
        B, _, H, W = ref.shape
        if radius_pixels is not None:
            radius = float(radius_pixels)
        else:
            pixel_scale = float(getattr(self, "image_fov", 1.0)) / max(
                float(max(H, W) - 1),
                1.0,
            )
            radius = float(radius_arcsec) / pixel_scale
        if radius < 0.0:
            raise ValueError("center-circle mask radius must be non-negative")
        cy, cx = center_yx
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=ref.dtype, device=ref.device),
            torch.arange(W, dtype=ref.dtype, device=ref.device),
            indexing="ij",
        )
        rr = torch.sqrt(
            (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
            + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
        )
        selected = rr <= torch.as_tensor(radius, dtype=ref.dtype, device=ref.device)
        mask = torch.ones((B, 1, H, W), dtype=ref.dtype, device=ref.device)
        mask = torch.where(
            selected,
            torch.as_tensor(weight, dtype=ref.dtype, device=ref.device),
            mask,
        )
        if return_selected:
            return mask, selected.to(dtype=ref.dtype)
        return mask

    def _central_gradient_weight_mask(
        self,
        ref: torch.Tensor,
        *,
        center_yx,
        radius_pixels=None,
        radius_arcsec=None,
        weight=0.0,
        exclude_default_arc=False,
        comps=None,
        return_selected=False,
    ):
        """Build a central likelihood-gradient mask, optionally preserving arc pixels.

        ``exclude_default_arc`` means the central downweight applies only to
        central non-arc pixels.  Arc pixels retain unit likelihood-gradient
        weight so genuine lensed-source structure crossing the centre remains
        informative.
        """
        mask, selected = self._center_circle_weight_mask(
            ref,
            center_yx=center_yx,
            radius_pixels=radius_pixels,
            radius_arcsec=radius_arcsec,
            weight=weight,
            return_selected=True,
        )
        if exclude_default_arc:
            arc_cfg = self._canonical_arc_mask_cfg("default_arc")
            arc = self._arc_mask_from_config(arc_cfg, ref, comps=comps) > 0.5
            selected_bool = (selected > 0.5) & (~arc)
            mask = torch.ones_like(mask)
            mask = torch.where(
                selected_bool,
                torch.as_tensor(weight, dtype=ref.dtype, device=ref.device),
                mask,
            )
            selected = selected_bool.to(dtype=ref.dtype)
        return (mask, selected) if return_selected else mask

    def _convergence_center_gradient_generated_mask(self, ref: torch.Tensor, comps=None):
        """Return the optional central convergence likelihood-gradient mask.

        This is independent of the source gradient mask and modifies only the
        convergence data gradient.  The forward model and likelihood value are
        unchanged.
        """
        spec = getattr(self, "convergence_center_gradient_mask", None)
        if spec is None or spec.mode == "none":
            return None
        if spec.mode != "center_circle":  # pragma: no cover - strict parser enforces this.
            raise ValueError(f"Unsupported convergence center gradient mask mode {spec.mode!r}")
        mask, selected = self._central_gradient_weight_mask(
            ref,
            center_yx=self._observation_center_yx(ref),
            radius_pixels=spec.radius_pixels,
            radius_arcsec=spec.radius_arcsec,
            weight=spec.weight,
            exclude_default_arc=spec.exclude_default_arc,
            comps=comps,
            return_selected=True,
        )
        if not bool(selected.flatten(1).any(dim=1).all()):
            raise ValueError(
                "task.operator.convergence_center_gradient_mask selected no pixels; "
                "check observation_center and radius"
            )
        return mask

    def _lens_light_center_gradient_generated_mask(self, ref: torch.Tensor):
        """Return the optional central lens-light likelihood-gradient mask.

        This mask is independent of the existing arc/ring lens-light mask and
        is multiplied into the lens-light likelihood gradient only.  The full
        likelihood and the source/convergence gradients are unchanged.
        """
        spec = self.lens_light_center_gradient_mask
        if spec is None or spec.mode == "none":
            return None
        if spec.mode != "center_circle":  # pragma: no cover - strict parser enforces this.
            raise ValueError(f"Unsupported lens-light center gradient mask mode {spec.mode!r}")
        mask, selected = self._center_circle_weight_mask(
            ref,
            center_yx=self._observation_center_yx(ref),
            radius_pixels=spec.radius_pixels,
            radius_arcsec=spec.radius_arcsec,
            weight=spec.weight,
            return_selected=True,
        )
        if not bool(selected.flatten(1).any(dim=1).all()):
            raise ValueError(
                "task.operator.lens_light_center_gradient_mask selected no pixels; "
                "check observation_center and radius"
            )
        return mask

    def _source_generated_mask(self, ref: torch.Tensor, comps=None, *, return_selected: bool = False):
        """Build the generated source data-gradient mask.

        ``source_mask_type='center_circle'`` assigns ``source_mask_downweight``
        inside the selected central circle and leaves all other pixels at 1.
        This is a source-gradient-only guard against central lens-light leakage.
        """
        mask_type = str(self.source_mask_type or "none").lower()
        if mask_type in {"", "none", "null"}:
            if return_selected:
                return None, None
            return None
        if mask_type != "center_circle":
            raise ValueError("source_mask_type must be one of: none, center_circle")
        if self.source_mask_pixel_radius is None and self.source_mask_radius_arcsec is None:
            raise ValueError("source_mask_type='center_circle' requires source_mask_pixel_radius or source_mask_radius_arcsec")
        if self.source_mask_pixel_radius is not None and self.source_mask_radius_arcsec is not None:
            raise ValueError("source_mask_pixel_radius and source_mask_radius_arcsec are mutually exclusive")
        return self._central_gradient_weight_mask(
            ref,
            center_yx=self._source_mask_center_yx(ref, comps=comps),
            radius_pixels=self.source_mask_pixel_radius,
            radius_arcsec=self.source_mask_radius_arcsec,
            weight=self.source_mask_downweight,
            exclude_default_arc=bool(getattr(self, "source_mask_exclude_default_arc", False)),
            comps=comps,
            return_selected=return_selected,
        )

    def _lens_light_generated_mask(self, ref: torch.Tensor, comps=None, *, return_selected: bool = False):
        """Build the generated lens-light likelihood-gradient weight mask."""
        mask_type = str(self.lens_light_mask_type or "none").strip().lower()
        if mask_type in {"", "none", "null"}:
            return (None, None) if return_selected else None
        allowed = {
            "annulus",
            "center_circle",
            "default_arc",
            "default_baseline_arc",
            "synthetic_lensed_source_arc",
            "synthetic_lensed_source_ring",
            "synthetic_lensed_source_baseline",
        }
        if mask_type not in allowed:
            raise ValueError(
                "lens_light_mask_type must be one of %s, got %r"
                % (sorted(allowed | {"none"}), mask_type)
            )

        B, _, H, W = ref.shape
        if mask_type in {"default_arc", "default_baseline_arc"}:
            selected = self._arc_mask_from_config(
                {"arc_mask_type": mask_type}, ref, comps=comps
            ) > 0.5
        elif mask_type.startswith("synthetic_lensed_source_"):
            kind = mask_type[len("synthetic_lensed_source_") :]
            selected = self._synthetic_lensed_source_mask_like(ref, kind) > 0.5
        else:
            cy, cx = self._mask_center_yx(ref, comps=comps)
            yy, xx = torch.meshgrid(
                torch.arange(H, dtype=ref.dtype, device=ref.device),
                torch.arange(W, dtype=ref.dtype, device=ref.device),
                indexing="ij",
            )
            rr = torch.sqrt(
                (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
                + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
            )
            need_er = any(
                value is not None
                for value in (
                    self.lens_light_mask_inner_er_ratio,
                    self.lens_light_mask_outer_er_ratio,
                    self.lens_light_mask_radius_er_ratio,
                )
            )
            er_pix = None
            if need_er:
                er_source = str(
                    getattr(self, "lens_light_mask_er_source", "current") or "current"
                ).lower()
                if er_source in {"gt", "ground_truth", "truth", "fixed", "manual"}:
                    er_pix = self._manual_or_cached_gt_er_pixels(ref)
                    if er_pix is None:
                        raise ValueError(
                            "lens_light_mask_er_source='gt' requires cached or manual host Einstein radius"
                        )
                elif er_source in {"current", "kappa", "reconstructed", "recon", "dynamic"}:
                    kappa_for_mask = None
                    if comps is not None and comps.get("kappa_phys", None) is not None:
                        kappa_for_mask = self._component_image_for_mask(
                            comps.get("kappa_phys", None), ref, name="kappa_phys"
                        )
                    er_pix = self._estimate_einstein_radius_pixels(
                        kappa_for_mask, cy, cx
                    ).view(B, 1, 1, 1).to(dtype=ref.dtype, device=ref.device)
                else:
                    raise ValueError(
                        "lens_light_mask_er_source must be current or gt/manual"
                    )

            def pixel_radius(value, default):
                return torch.as_tensor(
                    float(default if value is None else value),
                    dtype=ref.dtype,
                    device=ref.device,
                )

            def er_radius(ratio, default):
                if ratio is None:
                    return pixel_radius(None, default)
                if er_pix is None:
                    raise ValueError(
                        "ER-ratio lens-light mask radius requested without an Einstein radius"
                    )
                return float(ratio) * er_pix

            max_radius = float(max(H, W))
            if mask_type == "center_circle":
                rin = (
                    pixel_radius(self.lens_light_mask_pixel_radius, min(H, W) / 8.0)
                    if self.lens_light_mask_pixel_radius is not None
                    else er_radius(self.lens_light_mask_radius_er_ratio, min(H, W) / 8.0)
                )
                rout = pixel_radius(None, max_radius)
            else:
                rin = (
                    pixel_radius(self.lens_light_mask_inner_pixel_radius, 0.0)
                    if self.lens_light_mask_inner_pixel_radius is not None
                    else er_radius(self.lens_light_mask_inner_er_ratio, 0.0)
                )
                rout = (
                    pixel_radius(self.lens_light_mask_outer_pixel_radius, max_radius)
                    if self.lens_light_mask_outer_pixel_radius is not None
                    else er_radius(self.lens_light_mask_outer_er_ratio, max_radius)
                )
            selected = (rr >= rin) & (rr <= rout)

        mask = torch.ones_like(selected, dtype=ref.dtype)
        mask = torch.where(
            selected,
            torch.as_tensor(
                self._effective_lens_light_arc_downweight(),
                dtype=ref.dtype,
                device=ref.device,
            ),
            mask,
        )
        return (mask, selected.to(dtype=ref.dtype)) if return_selected else mask

    def _resolve_gradient_mask_for_variable(self, variable: str, ref: torch.Tensor, comps=None):
        """Resolve the pixel mask used for one variable's likelihood gradient."""
        if not self.use_variable_gradient_masks:
            return self._combine_masks(ref, self.gradient_mask)

        variable = str(variable or "").lower()
        base = self._combine_masks(ref, self.gradient_mask)
        if variable == "source":
            generated = self._source_generated_mask(ref, comps=comps)
            return self._combine_masks(ref, base, self.source_gradient_mask, generated)
        if variable == "convergence":
            generated = self._convergence_center_gradient_generated_mask(ref, comps=comps)
            return self._combine_masks(ref, base, self.convergence_gradient_mask, generated)
        if variable == "lens_light":
            generated = self._lens_light_generated_mask(ref, comps=comps)
            center_generated = self._lens_light_center_gradient_generated_mask(ref)
            return self._combine_masks(
                ref,
                base,
                self.lens_light_gradient_mask,
                generated,
                center_generated,
            )
        return base

    def _diagnostic_arc_mask(self, ref: torch.Tensor, comps=None):
        """Binary arc mask for component diagnostics."""
        if str(self.lens_light_mask_type or "none").lower() in {"annulus", "default_arc", "default_baseline_arc"}:
            _, selected = self._lens_light_generated_mask(ref, comps=comps, return_selected=True)
            if selected is not None:
                return selected.to(dtype=ref.dtype, device=ref.device)
        return torch.ones((ref.shape[0], 1, ref.shape[-2], ref.shape[-1]), dtype=ref.dtype, device=ref.device)

    def measurement_likelihood_sigma_ratio_map(
        self,
        prediction: torch.Tensor,
        *,
        context_index: Optional[int] = None,
    ):
        """Return sigma_likelihood / sigma_reference for model-variance diagnostics.

        The supplied HST variance remains the reference used by common
        reconstruction diagnostics.  This helper exposes only the additional
        heteroscedastic likelihood sigma and deliberately returns ``None`` for
        every other likelihood mode.  ``context_index`` selects one observation
        from a full-batch measurement context when ``prediction`` is a
        trajectory whose leading dimension is time.
        """
        if str(getattr(self, "noise_type", "gaussian")).lower() != "poisson_gaussian_model_var":
            return None

        def _select_context(value):
            if value is None or context_index is None or not torch.is_tensor(value):
                return value
            if value.ndim >= 4 and int(value.shape[0]) > 1:
                index = int(context_index)
                if index < 0 or index >= int(value.shape[0]):
                    raise IndexError(
                        f"measurement context index {index} is outside batch size {int(value.shape[0])}"
                    )
                return value[index:index + 1]
            return value

        variance_floor = float(getattr(self, "model_variance_variance_floor", 1.0e-12))
        reference_variance = reference_variance_like(
            _select_context(getattr(self, "noise_err", None)),
            prediction,
            noise_err_is_variance=bool(getattr(self, "noise_err_is_variance", False)),
            variance_floor=variance_floor,
        )
        effective_variance = model_dependent_variance(
            prediction,
            fixed_variance=_select_context(getattr(self, "model_variance_fixed_variance", None)),
            exposure_time=_select_context(getattr(self, "model_variance_exposure_time", None)),
            noise_correlation_factor=_select_context(
                getattr(self, "model_variance_noise_correlation_factor", None)
            ),
            variance_floor=variance_floor,
        )
        return torch.sqrt(effective_variance / reference_variance)

    def _diagnostic_sigma_map(self, y_hat: torch.Tensor, y_obs: torch.Tensor, eps: float = 1e-12):
        noise_type = str(getattr(self, "noise_type", "gaussian")).lower()
        shape_signature = (tuple(y_hat.shape), str(y_hat.device), str(y_hat.dtype))

        if noise_type == "gaussian":
            sigma_cfg = getattr(self, "sigma", 1.0)
            if torch.is_tensor(sigma_cfg):
                sigma_signature = (
                    int(sigma_cfg.data_ptr()),
                    int(sigma_cfg.storage_offset()),
                    tuple(sigma_cfg.shape),
                    tuple(sigma_cfg.stride()),
                    str(sigma_cfg.device),
                    str(sigma_cfg.dtype),
                )
            else:
                sigma_signature = repr(sigma_cfg)
            cache_key = ("gaussian", shape_signature, sigma_signature)
            if (
                cache_key == getattr(self, "_diagnostic_sigma_static_cache_key", None)
                and torch.is_tensor(getattr(self, "_diagnostic_sigma_static_cache", None))
            ):
                return self._diagnostic_sigma_static_cache
            sigma = self._sigma_like(y_hat, sigma_cfg).to(dtype=y_hat.dtype, device=y_hat.device)
            out = torch.ones_like(y_hat) * sigma
            self._diagnostic_sigma_static_cache_key = cache_key
            self._diagnostic_sigma_static_cache = out.detach()
            return self._diagnostic_sigma_static_cache

        if noise_type in {"gaussian_varmap", "poisson_gaussian_model_var"} and getattr(self, "noise_err", None) is not None:
            noise_err = getattr(self, "noise_err")
            if torch.is_tensor(noise_err):
                noise_signature = (
                    int(noise_err.data_ptr()),
                    int(noise_err.storage_offset()),
                    tuple(noise_err.shape),
                    tuple(noise_err.stride()),
                    str(noise_err.device),
                    str(noise_err.dtype),
                )
            else:
                noise_signature = (id(noise_err), getattr(noise_err, "shape", None))
            cache_key = (
                noise_type,
                shape_signature,
                noise_signature,
                bool(getattr(self, "noise_err_is_variance", False)),
            )
            if (
                cache_key == getattr(self, "_diagnostic_sigma_static_cache_key", None)
                and torch.is_tensor(getattr(self, "_diagnostic_sigma_static_cache", None))
            ):
                return self._diagnostic_sigma_static_cache
            var = torch.as_tensor(noise_err, dtype=y_hat.dtype, device=y_hat.device)
            if not bool(getattr(self, "noise_err_is_variance", False)):
                var = var ** 2
            while var.ndim < y_hat.ndim:
                var = var.unsqueeze(0)
            if var.shape[0] == 1 and y_hat.shape[0] > 1:
                var = var.expand(y_hat.shape[0], *var.shape[1:])
            out = torch.sqrt(torch.clamp(var, min=eps)).detach()
            self._diagnostic_sigma_static_cache_key = cache_key
            self._diagnostic_sigma_static_cache = out
            return out

        if noise_type in {"poisson_exact", "poisson_surrogate"}:
            rate = torch.as_tensor(getattr(self, "poisson_rate", 1.0), dtype=y_hat.dtype, device=y_hat.device).clamp_min(eps)
            bg = torch.as_tensor(getattr(self, "poisson_background_counts", 0.0), dtype=y_hat.dtype, device=y_hat.device).clamp_min(0.0)
            var = torch.clamp(rate * torch.clamp(y_hat, min=0.0) + bg, min=eps) / (rate ** 2)
            return torch.sqrt(var)
        return torch.ones_like(y_hat)


    def _lens_light_coupling_regularizer(self, comps, *, y_hat=None, y_obs=None, amp_a=None, amp_b=None, return_components=False, **kwargs):
        """Return per-sample explicit lens-light attribution regularizer.

        The implementation lives in forward_operator/regularizers.py as
        LensLightConditionalRegularizer.  This operator method only provides
        operator-specific callbacks for radial masks and center selection.
        """
        reg = getattr(self, "lens_light_conditional_regularizer", None)
        if reg is None:
            ref = y_hat if y_hat is not None else comps.get("source_conv", None)
            if ref is None:
                z = torch.as_tensor(0.0)
                return (z, {}) if return_components else z
            z = torch.zeros(ref.shape[0], dtype=ref.dtype, device=ref.device)
            return (z, {}) if return_components else z

        return reg(
            comps,
            y_hat=y_hat,
            y_obs=y_obs,
            amp_a=amp_a,
            amp_b=amp_b,
            mask_fn=self._lens_light_generated_mask,
            center_fn=self._mask_center_yx,
            return_components=return_components,
            **kwargs,
        )

    @torch.no_grad()
    def component_diagnostics(self, source, convergence, y, lens_light=None, **kwargs):
        """Return arc component fractions and arc chi2 without changing gradients/loss."""
        if y is None:
            return {}
        old_a = getattr(self, "last_amp_a", None)
        old_b = getattr(self, "last_amp_b", None)
        old_a_ls = getattr(self, "last_amp_a_ls", None)
        old_b_ls = getattr(self, "last_amp_b_ls", None)
        old_a_unclipped = getattr(self, "last_amp_a_unclipped", None)
        old_b_unclipped = getattr(self, "last_amp_b_unclipped", None)
        old_a_lower = getattr(self, "last_amp_a_lower", None)
        old_a_upper = getattr(self, "last_amp_a_upper", None)
        old_b_lower = getattr(self, "last_amp_b_lower", None)
        old_b_upper = getattr(self, "last_amp_b_upper", None)
        old_a_delta = getattr(self, "last_amp_a_delta", None)
        old_b_delta = getattr(self, "last_amp_b_delta", None)
        old_a_frozen = getattr(self, "last_amp_a_frozen", None)
        old_b_frozen = getattr(self, "last_amp_b_frozen", None)
        old_update_mode = getattr(self, "last_amp_update_mode", None)
        try:
            comps = self._forward_components(source, convergence, lens_light=lens_light, gt_input=False, **kwargs)
            y_obs = y.to(dtype=comps["source_conv"].dtype, device=comps["source_conv"].device)
            y_hat, amp_a, amp_b = self._compose_measurement(
                comps,
                y_obs=y_obs,
                update_amp=False,
                **{**kwargs, "update_ab": False},
            )
            light_conv = comps.get("light_conv", None)
            if light_conv is None:
                light_conv = torch.zeros_like(comps["source_conv"])
            M = self._diagnostic_arc_mask(y_hat, comps=comps)
            denom = (M * y_obs).flatten(1).sum(-1).clamp_min(1e-12)
            source_diag = (
                self._source_plane_measurement_from_components(comps, amp_a)
                if self.source_planes_enabled
                else amp_a * comps["source_conv"]
            )
            src_arc = (M * source_diag).flatten(1).sum(-1) / denom
            light_arc = (M * amp_b * light_conv).flatten(1).sum(-1) / denom
            sigma_map = self._diagnostic_sigma_map(y_hat, y_obs)
            arc_chi2 = (M * ((y_hat - y_obs) / sigma_map) ** 2).flatten(1).sum(-1)
            return {
                "arc_frac_source": src_arc.detach().cpu(),
                "arc_frac_lens_light": light_arc.detach().cpu(),
                "arc_chi2": arc_chi2.detach().cpu(),
                "amp_a": amp_a.flatten().detach().cpu(),
                "amp_b": amp_b.flatten().detach().cpu(),
            }
        finally:
            self.last_amp_a = old_a
            self.last_amp_b = old_b
            self.last_amp_a_ls = old_a_ls
            self.last_amp_b_ls = old_b_ls
            self.last_amp_a_unclipped = old_a_unclipped
            self.last_amp_b_unclipped = old_b_unclipped
            self.last_amp_a_lower = old_a_lower
            self.last_amp_a_upper = old_a_upper
            self.last_amp_b_lower = old_b_lower
            self.last_amp_b_upper = old_b_upper
            self.last_amp_a_delta = old_a_delta
            self.last_amp_b_delta = old_b_delta
            self.last_amp_a_frozen = old_a_frozen
            self.last_amp_b_frozen = old_b_frozen
            self.last_amp_update_mode = old_update_mode

    def _broadcast_batch_scalar(self, val, batch_size, ref_like, default=0.0):
        """Broadcast a scalar/list/tensor amplitude to the requested reference channels.

        The current amplitude parameterization is shared_scalar, so callers pass
        a one-channel reference tensor and receive [B,1,1,1]. A 1D list is
        interpreted as run-cycled scalar initializers before this helper is
        called, not as per-band amplitudes.
        """
        if val is None:
            val = default
        B = int(batch_size)
        C = int(ref_like.shape[1]) if torch.is_tensor(ref_like) and ref_like.ndim >= 2 else 1
        t = torch.as_tensor(val, dtype=ref_like.dtype, device=ref_like.device)
        if t.ndim == 0 or t.numel() == 1:
            return t.reshape(1, 1, 1, 1).expand(B, C, 1, 1).clone()
        if t.ndim >= 4:
            while t.ndim > 4 and t.shape[0] == 1:
                t = t.squeeze(0)
            if t.shape[0] == 1 and B > 1:
                t = t.expand(B, *t.shape[1:])
            if t.shape[1] == 1 and C > 1:
                t = t.expand(t.shape[0], C, *t.shape[2:])
            if t.shape[0] != B or t.shape[1] != C:
                raise ValueError(f"Expected amplitude broadcastable to [B={B},C={C},1,1], got {tuple(t.shape)}")
            return t[..., :1, :1]
        flat = t.reshape(-1)
        if flat.numel() == C:
            return flat.view(1, C, 1, 1).expand(B, C, 1, 1).clone()
        if flat.numel() == B:
            return flat.view(B, 1, 1, 1).expand(B, C, 1, 1).clone()
        if flat.numel() == B * C:
            return flat.view(B, C, 1, 1).clone()
        raise ValueError(f"Expected scalar, C={C}, B={B}, or B*C={B*C} amplitude, got shape {tuple(t.shape)}")

    def _amp_bound(self, val, ref_like, default):
        return self._broadcast_batch_scalar(val, ref_like.shape[0], ref_like, default=default)

    @staticmethod
    def _log_amp_stats(name, amp):
        if amp is None or not torch.is_tensor(amp):
            return
        a = amp.detach().float()
        print(f"{name}: min={a.min().item():.6g}, mean={a.mean().item():.6g}, max={a.max().item():.6g}, shape={list(a.shape)}", flush=True)

    @staticmethod
    def _normalize_mask_mode(value):
        """Normalize a strict mask mode.

        Allowed values:
            full | source_gradient | convergence_gradient | lens_light_gradient |
            arc | outside_arc | invalid_observation_pixels |
            source_plane_forbidden_pixels

        No alternate or unset/null spelling is accepted; use ``full`` for no mask.
        """
        if value is None:
            raise ValueError("mask_mode must be set explicitly; use 'full' for no mask")
        token = str(value).strip().lower()
        allowed = {
            "full",
            "source_gradient",
            "convergence_gradient",
            "lens_light_gradient",
            "arc",
            "outside_arc",
            "invalid_observation_pixels",
            "source_plane_forbidden_pixels",
        }
        if token not in allowed:
            raise ValueError(
                "mask_mode must be one of: full, source_gradient, convergence_gradient, "
                f"lens_light_gradient, arc, outside_arc, invalid_observation_pixels, "
                f"source_plane_forbidden_pixels; got {token!r}"
            )
        return token

    @staticmethod
    def _normalize_optional_token(value):
        if value is None:
            return None
        token = str(value).strip().lower()
        if token in {"", "none", "null"}:
            return None
        return token

    @staticmethod
    def _normalize_optional_center_mode(value):
        token = StrongLensingOperator_Multi._normalize_optional_token(value)
        return None if token is None else normalize_center_mode(token)

    @staticmethod
    def _is_set_value(value):
        if value is None:
            return False
        if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
            return False
        return True

    def _validate_center_search_radius_pairs(self):
        for prefix in (
            "lens_light_mask_center",
            "default_arc_mask_center",
            "default_baseline_arc_mask_center",
        ):
            pix_attr = f"{prefix}_search_radius_pixels"
            arc_attr = f"{prefix}_search_radius_arcsec"
            if self._is_set_value(getattr(self, pix_attr, None)) and self._is_set_value(getattr(self, arc_attr, None)):
                raise ValueError(f"{pix_attr} and {arc_attr} are mutually exclusive")

    def _validate_default_arc_mask_config(self):
        for prefix in ("default_arc_mask", "default_baseline_arc_mask"):
            for left, right in (
                ("inner_radius_pixels", "inner_radius_arcsec"),
                ("outer_radius_pixels", "outer_radius_arcsec"),
            ):
                left_attr = f"{prefix}_{left}"
                right_attr = f"{prefix}_{right}"
                if self._is_set_value(getattr(self, left_attr, None)) and self._is_set_value(getattr(self, right_attr, None)):
                    raise ValueError(f"{left_attr} and {right_attr} are mutually exclusive")

    def _ensure_mutually_exclusive_cfg(self, cfg, left_key, right_key, *, context):
        if self._is_set_value(cfg.get(left_key, None)) and self._is_set_value(cfg.get(right_key, None)):
            raise ValueError(f"{context}: {left_key} and {right_key} are mutually exclusive")

    def _radius_pixels_from_cfg(self, cfg, pixels_key, arcsec_key, ref: torch.Tensor, *, context, default=None):
        self._ensure_mutually_exclusive_cfg(cfg, pixels_key, arcsec_key, context=context)
        pix_val = cfg.get(pixels_key, None)
        arcsec_val = cfg.get(arcsec_key, None)
        if self._is_set_value(pix_val):
            return float(pix_val)
        if self._is_set_value(arcsec_val):
            pix_scale = float(self.image_fov) / max(float(ref.shape[-1] - 1), 1.0)
            return float(arcsec_val) / pix_scale
        return default

    @staticmethod
    def _amp_component_name(which):
        token = str(which or "joint").lower()
        if token in {"a", "source"}:
            return "source"
        if token in {"b", "lens_light"}:
            return "lens_light"
        if token == "joint":
            return "joint"
        raise ValueError(f"Amplitude variable must be source, lens_light, or joint; got {which!r}")

    def _amp_component_config(self, which):
        name = self._amp_component_name(which)
        if name == "source":
            return self.source_amplitude
        if name == "lens_light":
            return self.lens_light_amplitude
        raise ValueError("joint does not have a component amplitude config")

    def _amp_fit_mask_cfg(self, variable="joint"):
        name = self._amp_component_name(variable)
        if name == "source":
            return self.source_amplitude.fit_mask
        if name == "lens_light":
            return self.lens_light_amplitude.fit_mask
        return self.amplitude_fitting.joint_fit_mask

    def _amp_fit_arc_mask_cfg(self, variable="joint"):
        """Return the explicit amplitude-fit arc-mask config for arc/outside_arc.

        The fitting mask is configured under task.operator.amplitudes.*.fit_mask
        or task.operator.amplitudes.fitting.joint_fit_mask. It intentionally
        does not fall back to regularizer masks or lens-light masks.
        """
        mask_cfg = self._amp_fit_mask_cfg(variable)
        arc_cfg = mask_cfg.get("arc_mask", None)
        if arc_cfg is None:
            raise ValueError(
                f"Amplitude fit mask for {self._amp_component_name(variable)!r} uses "
                f"mode={mask_cfg.get('mode')!r} and has no arc_mask config"
            )
        out = {key: value for key, value in arc_cfg.items() if value is not None}
        if out.get("center_mode") == "given_pixel" and (
            not self._is_set_value(out.get("center_x", None)) or not self._is_set_value(out.get("center_y", None))
        ):
            raise ValueError("amplitude fit mask center_mode='given_pixel' requires center_x and center_y")
        return out

    def _validate_amp_fit_mask_config(self):
        for variable in ("source", "lens_light", "joint"):
            mask_cfg = self._amp_fit_mask_cfg(variable)
            mode = self._normalize_mask_mode(mask_cfg.get("mode"))
            if mode in {"arc", "outside_arc"}:
                cfg = self._amp_fit_arc_mask_cfg(variable)
                for left, right in (
                    ("center_search_radius_pixels", "center_search_radius_arcsec"),
                    ("arc_mask_inner_radius_pixels", "arc_mask_inner_radius_arcsec"),
                    ("arc_mask_outer_radius_pixels", "arc_mask_outer_radius_arcsec"),
                    ("arc_mask_ring_min_radius_pixels", "arc_mask_ring_min_radius_arcsec"),
                    ("arc_mask_pixels_min_radius_pixels", "arc_mask_pixels_min_radius_arcsec"),
                ):
                    self._ensure_mutually_exclusive_cfg(cfg, left, right, context=f"amplitudes.{variable}.fit_mask.arc_mask")

    @staticmethod
    def _normalize_mask_domain(value):
        if value is None:
            return "image_plane"
        token = str(value).strip().lower()
        if token == "image_plane":
            return "image_plane"
        if token == "field":
            return "field"
        raise ValueError(f"mask_domain must be image_plane or field, got {token!r}")

    def _selected_region_mask(self, ref: torch.Tensor, comps=None, *, invert: bool = False):
        """Return the binary selected annulus/ring mask from lens_light_mask_* geometry."""
        _, selected = self._lens_light_generated_mask(ref, comps=comps, return_selected=True)
        if selected is None:
            raise ValueError(
                "A selected mask region was requested, but lens_light_mask_type does not define one. "
                "Use lens_light_mask_type='annulus', 'center_circle', 'default_arc', "
                "'default_baseline_arc', or one of the synthetic_lensed_source_* bundle masks."
            )
        selected = selected.to(dtype=ref.dtype, device=ref.device)
        return 1.0 - selected if invert else selected

    def _component_gradient_mask(self, variable: str, ref: torch.Tensor, comps=None):
        """Return the existing data-gradient mask for one component."""
        return self._resolve_gradient_mask_for_variable(variable, ref, comps=comps)

    def _center_yx_from_cfg(self, cfg, ref: torch.Tensor, comps=None):
        B, _, H, W = ref.shape
        kappa_img, lens_img = self._center_inputs_from_comps(comps, ref)
        pixel_scale = float(getattr(self, "image_fov", 1.0)) / max(float(max(H, W) - 1), 1.0)
        return resolve_center_yx(
            center_mode=cfg.get("center_mode", "image_center"),
            center_x=cfg.get("center_x", None),
            center_y=cfg.get("center_y", None),
            center_search_radius_pixels=cfg.get("center_search_radius_pixels", None),
            center_search_radius_arcsec=cfg.get("center_search_radius_arcsec", None),
            pixel_scale=pixel_scale,
            batch_size=B,
            height=H,
            width=W,
            dtype=ref.dtype,
            device=ref.device,
            gt_kappa_center_yx=getattr(self, "_gt_kappa_center_yx", None),
            gt_kappa_shape_hw=getattr(self, "_gt_kappa_shape_hw", None),
            gt_lens_light_center_yx=getattr(self, "_gt_lens_light_center_yx", None),
            gt_lens_light_shape_hw=getattr(self, "_gt_lens_light_shape_hw", None),
            kappa_image=kappa_img,
            lens_light_image=lens_img,
            observation_center_yx=getattr(self, "_resolved_observation_center_yx", None),
            observation_center_shape_hw=getattr(self, "_resolved_observation_center_shape_hw", None),
            context="regularizer arc mask center",
        )

    def _canonical_arc_mask_cfg(self, which="default_arc"):
        """Return the operator-level default arc-mask specification.

        ``default_arc`` and ``default_baseline_arc`` are explicit named mask
        sources. The baseline source falls back to ``default_arc`` when its own
        type is not set, which lets a script define one shared observation
        annulus while still allowing a distinct baseline mask when needed.
        """
        which = str(which or "default_arc").strip().lower()
        if which not in {"default_arc", "default_baseline_arc"}:
            raise ValueError(f"unknown canonical arc mask {which!r}")
        prefix = "default_baseline_arc_mask" if which == "default_baseline_arc" else "default_arc_mask"
        mask_type = self._normalize_optional_token(getattr(self, f"{prefix}_type", None))
        if mask_type is None and which == "default_baseline_arc":
            return self._canonical_arc_mask_cfg("default_arc")
        if mask_type is None:
            raise ValueError(
                "arc_mask_type='default_arc' requires task.operator.default_arc_mask_type to be set"
            )
        center_mode = self._normalize_optional_center_mode(getattr(self, f"{prefix}_center_mode", None))
        cfg = {
            "arc_mask_type": mask_type,
            "arc_mask_path": getattr(self, f"{prefix}_path", None),
            "center_mode": center_mode,
            "center_x": getattr(self, f"{prefix}_center_x", None),
            "center_y": getattr(self, f"{prefix}_center_y", None),
            "center_search_radius_pixels": getattr(self, f"{prefix}_center_search_radius_pixels", None),
            "center_search_radius_arcsec": getattr(self, f"{prefix}_center_search_radius_arcsec", None),
            "arc_mask_inner_radius_pixels": getattr(self, f"{prefix}_inner_radius_pixels", None),
            "arc_mask_outer_radius_pixels": getattr(self, f"{prefix}_outer_radius_pixels", None),
            "arc_mask_inner_radius_arcsec": getattr(self, f"{prefix}_inner_radius_arcsec", None),
            "arc_mask_outer_radius_arcsec": getattr(self, f"{prefix}_outer_radius_arcsec", None),
            "arc_mask_inner_er_ratio": getattr(self, f"{prefix}_inner_er_ratio", None),
            "arc_mask_outer_er_ratio": getattr(self, f"{prefix}_outer_er_ratio", None),
            "arc_mask_er_source": getattr(self, f"{prefix}_er_source", None),
        }
        if cfg["center_mode"] == "given_pixel" and (
            not self._is_set_value(cfg.get("center_x", None)) or not self._is_set_value(cfg.get("center_y", None))
        ):
            raise ValueError(f"{prefix}_center_mode='given_pixel' requires {prefix}_center_x and {prefix}_center_y")
        return {key: value for key, value in cfg.items() if value is not None}

    def _expand_canonical_arc_mask_cfg(self, cfg):
        cfg = dict(cfg or {})
        mask_type = str(cfg.get("arc_mask_type", "annulus_pixel") or "annulus_pixel").strip().lower()
        if mask_type in {"default_arc", "default_baseline_arc"}:
            # The named default chooses the base source/geometry only. Keep
            # per-consumer post-resolution exclusions instead of discarding
            # them while expanding the alias.
            base = self._canonical_arc_mask_cfg(mask_type)
            base.update({
                key: value for key, value in cfg.items()
                if key.startswith("arc_mask_exclude_") and value is not None
            })
            return base
        return cfg

    def _arc_mask_exclude_cfg(self, cfg):
        exclude_type = self._normalize_optional_token((cfg or {}).get("arc_mask_exclude_type", None))
        if exclude_type is None:
            return None
        mapping = {
            "arc_mask_exclude_type": "arc_mask_type",
            "arc_mask_exclude_path": "arc_mask_path",
            "arc_mask_exclude_center_mode": "center_mode",
            "arc_mask_exclude_center_x": "center_x",
            "arc_mask_exclude_center_y": "center_y",
            "arc_mask_exclude_center_search_radius_pixels": "center_search_radius_pixels",
            "arc_mask_exclude_center_search_radius_arcsec": "center_search_radius_arcsec",
            "arc_mask_exclude_inner_radius_pixels": "arc_mask_inner_radius_pixels",
            "arc_mask_exclude_outer_radius_pixels": "arc_mask_outer_radius_pixels",
            "arc_mask_exclude_inner_radius_arcsec": "arc_mask_inner_radius_arcsec",
            "arc_mask_exclude_outer_radius_arcsec": "arc_mask_outer_radius_arcsec",
            "arc_mask_exclude_inner_er_ratio": "arc_mask_inner_er_ratio",
            "arc_mask_exclude_outer_er_ratio": "arc_mask_outer_er_ratio",
            "arc_mask_exclude_er_source": "arc_mask_er_source",
            "arc_mask_exclude_ring_min_radius_pixels": "arc_mask_ring_min_radius_pixels",
            "arc_mask_exclude_ring_min_radius_arcsec": "arc_mask_ring_min_radius_arcsec",
            "arc_mask_exclude_pixels_min_radius_pixels": "arc_mask_pixels_min_radius_pixels",
            "arc_mask_exclude_pixels_min_radius_arcsec": "arc_mask_pixels_min_radius_arcsec",
            "arc_mask_exclude_pixels_min_radius_er_ratio": "arc_mask_pixels_min_radius_er_ratio",
        }
        out = {"arc_mask_type": exclude_type}
        for src_key, dst_key in mapping.items():
            if src_key == "arc_mask_exclude_type":
                continue
            value = (cfg or {}).get(src_key, None)
            if self._is_set_value(value):
                out[dst_key] = value
        return out

    def _finalize_arc_mask(self, selected, cfg, ref: torch.Tensor, comps=None, *, invert=False, allow_exclude=True):
        mask = 1.0 - selected if invert else selected
        if not allow_exclude:
            return mask
        exclude_cfg = self._arc_mask_exclude_cfg(cfg or {})
        if exclude_cfg is None:
            return mask
        exclude = self._arc_mask_from_config(
            exclude_cfg,
            ref,
            comps=comps,
            invert=False,
            allow_exclude=False,
        )
        exclude = (exclude > 0.5).to(dtype=mask.dtype, device=mask.device)
        return (mask * (1.0 - exclude)).clamp(0.0, 1.0)

    @staticmethod
    def _bool_from_config(value, default=False):
        if value is None:
            return bool(default)
        if isinstance(value, str):
            token = value.strip().lower()
            if token in {"true", "1", "yes", "y", "on"}:
                return True
            if token in {"false", "0", "no", "n", "off", "none", "null", ""}:
                return False
        return bool(value)

    def _current_lensed_source_pixels_mask(self, ref: torch.Tensor, cfg, comps=None):
        if comps is None or not isinstance(comps, Mapping) or comps.get("source_conv", None) is None:
            raise ValueError(
                "arc_mask_type='current_lensed_source_pixels' requires current forward-component "
                "context containing source_conv"
            )
        mode_raw = cfg.get("current_lensed_source_threshold_mode", None)
        if mode_raw is None:
            raise ValueError(
                "arc_mask_type='current_lensed_source_pixels' requires "
                "current_lensed_source_threshold_mode"
            )
        mode = str(mode_raw).strip().lower()
        if mode not in {"relative", "relative_peak"}:
            raise ValueError(
                "current_lensed_source_threshold_mode must be relative or relative_peak, "
                f"got {mode!r}"
            )
        rel_raw = cfg.get("current_lensed_source_relative_threshold", None)
        if rel_raw is None:
            raise ValueError(
                "arc_mask_type='current_lensed_source_pixels' requires "
                "current_lensed_source_relative_threshold"
            )
        rel = float(rel_raw)
        if not np.isfinite(rel) or rel < 0.0:
            raise ValueError(
                "current_lensed_source_relative_threshold must be a finite non-negative float, "
                f"got {rel_raw!r}"
            )
        band_reduce = str(cfg.get("current_lensed_source_band_reduce", "max") or "max").strip().lower()
        if band_reduce not in {"max", "sum", "mean"}:
            raise ValueError(
                "current_lensed_source_band_reduce must be max, sum, or mean, "
                f"got {band_reduce!r}"
            )
        dilation = int(cfg.get("current_lensed_source_dilation_pixels", 0) or 0)
        if dilation < 0:
            raise ValueError("current_lensed_source_dilation_pixels must be non-negative")

        src = comps["source_conv"]
        if self._bool_from_config(cfg.get("current_lensed_source_detach_mask", True), default=True):
            src = src.detach()
        src = src.to(dtype=ref.dtype, device=ref.device).clamp_min(0.0)
        if src.shape[-2:] != ref.shape[-2:]:
            src = F.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        if src.shape[0] == 1 and ref.shape[0] > 1:
            src = src.expand(ref.shape[0], -1, -1, -1)
        elif src.shape[0] != ref.shape[0]:
            raise ValueError(
                f"current_lensed_source_pixels batch size {src.shape[0]} does not match B={ref.shape[0]}"
            )

        if band_reduce == "max":
            det = src.amax(dim=1, keepdim=True)
        elif band_reduce == "sum":
            det = src.sum(dim=1, keepdim=True)
        else:
            det = src.mean(dim=1, keepdim=True)
        peak = det.flatten(2).amax(dim=-1).view(det.shape[0], 1, 1, 1).clamp_min(1.0e-12)
        selected = det >= (rel * peak)
        if dilation > 0:
            kernel = 2 * dilation + 1
            selected = F.max_pool2d(selected.to(dtype=ref.dtype), kernel_size=kernel, stride=1, padding=dilation) > 0.5
        return selected.to(dtype=ref.dtype)

    def _arc_mask_from_config(self, cfg, ref: torch.Tensor, comps=None, *, invert=False, allow_exclude=True):
        cfg = self._expand_canonical_arc_mask_cfg(cfg)
        mask_type = str(cfg.get("arc_mask_type", "annulus_pixel") or "annulus_pixel").strip().lower()
        allowed = {
            "annulus_pixel",
            "annulus_arcsec",
            "annulus_er_ratio",
            "current_lensed_source_pixels",
            "file",
            "synthetic_lensed_source_arc",
            "synthetic_lensed_source_ring",
            "synthetic_lensed_source_baseline",
        }
        if mask_type not in allowed:
            raise ValueError(
                f"arc_mask_type must be one of {sorted(allowed)} or default_arc/default_baseline_arc, "
                f"got {mask_type!r}"
            )

        for pixels_key, arcsec_key in (
            ("arc_mask_inner_radius_pixels", "arc_mask_inner_radius_arcsec"),
            ("arc_mask_outer_radius_pixels", "arc_mask_outer_radius_arcsec"),
            ("arc_mask_ring_min_radius_pixels", "arc_mask_ring_min_radius_arcsec"),
            ("arc_mask_pixels_min_radius_pixels", "arc_mask_pixels_min_radius_arcsec"),
            ("arc_mask_exclude_inner_radius_pixels", "arc_mask_exclude_inner_radius_arcsec"),
            ("arc_mask_exclude_outer_radius_pixels", "arc_mask_exclude_outer_radius_arcsec"),
            ("arc_mask_exclude_ring_min_radius_pixels", "arc_mask_exclude_ring_min_radius_arcsec"),
            ("arc_mask_exclude_pixels_min_radius_pixels", "arc_mask_exclude_pixels_min_radius_arcsec"),
        ):
            self._ensure_mutually_exclusive_cfg(cfg, pixels_key, arcsec_key, context="arc mask")

        if mask_type == "file":
            path = cfg.get("arc_mask_path", None)
            if path is None:
                raise ValueError("arc_mask_type='file' requires arc_mask_path")
            if isinstance(path, (list, tuple)):
                if len(path) < 1:
                    raise ValueError("arc_mask_path list must contain at least one path")
                parts = []
                for item in path:
                    part = self._coerce_mask_like(str(item), ref[:, :1])
                    if part is None or int(part.shape[1]) != 1:
                        raise ValueError("each arc_mask_path list entry must resolve to one mask channel")
                    parts.append((part > 0).to(dtype=ref.dtype))
                selected = torch.cat(parts, dim=1)
            else:
                selected = (self._coerce_mask_like(str(path), ref) > 0).to(dtype=ref.dtype)
            return self._finalize_arc_mask(
                selected, cfg, ref, comps=comps, invert=invert, allow_exclude=allow_exclude
            )

        if mask_type == "current_lensed_source_pixels":
            selected = self._current_lensed_source_pixels_mask(ref, cfg, comps=comps)
            return self._finalize_arc_mask(
                selected, cfg, ref, comps=comps, invert=invert, allow_exclude=allow_exclude
            )

        if mask_type.startswith("synthetic_lensed_source_"):
            obsolete_geometry = [
                key
                for key, value in cfg.items()
                if self._is_set_value(value)
                and (
                    key == "arc_mask_path"
                    or key.startswith("arc_mask_inner_")
                    or key.startswith("arc_mask_outer_")
                    or key.startswith("arc_mask_ring_")
                    or key.startswith("arc_mask_pixels_")
                    or key.startswith("arc_mask_er_")
                )
            ]
            if obsolete_geometry:
                raise ValueError(
                    "%s is a materialized canonical mask and does not accept independent "
                    "construction geometry: %s"
                    % (mask_type, sorted(obsolete_geometry))
                )
            # A canonical source/ring/baseline mask cannot be rebuilt with new
            # geometry. A consumer may nevertheless subtract an *independent*
            # region (e.g. the clump/hole regularizer's protected light core),
            # just as it can from a file-backed observation mask. Do not mutate
            # the stored bundle or apply this exclusion to other consumers.
            exclude_fields = [
                key for key, value in cfg.items()
                if key.startswith("arc_mask_exclude_") and self._is_set_value(value)
            ]
            if exclude_fields and not self._is_set_value(cfg.get("arc_mask_exclude_type", None)):
                raise ValueError(
                    "%s has arc_mask_exclude_* fields but no arc_mask_exclude_type"
                    % mask_type
                )
            kind = mask_type[len("synthetic_lensed_source_") :]
            selected = self._synthetic_lensed_source_mask_like(ref, kind)
            selected = selected.to(dtype=ref.dtype, device=ref.device)
            composed = self._finalize_arc_mask(
                selected, cfg, ref, comps=comps, invert=invert, allow_exclude=allow_exclude
            )
            return composed * self._hard_valid_mask_like(ref).amin(dim=1, keepdim=True).to(dtype=ref.dtype)

        cy, cx = self._center_yx_from_cfg(cfg, ref, comps=comps)
        B, _, H, W = ref.shape
        cy = cy.view(B, 1, 1, 1)
        cx = cx.view(B, 1, 1, 1)
        if mask_type == "annulus_pixel":
            rin_val = cfg.get("arc_mask_inner_radius_pixels", None)
            rout_val = cfg.get("arc_mask_outer_radius_pixels", None)
            if self._is_set_value(cfg.get("arc_mask_inner_radius_arcsec", None)) or self._is_set_value(
                cfg.get("arc_mask_outer_radius_arcsec", None)
            ):
                raise ValueError("arc_mask_type='annulus_pixel' does not accept arcsec radii")
            if rin_val is None or rout_val is None:
                raise ValueError("arc_mask_type='annulus_pixel' requires inner/outer pixel radii")
            rin = torch.full_like(cy, float(rin_val))
            rout = torch.full_like(cy, float(rout_val))
        elif mask_type == "annulus_arcsec":
            rin_val = cfg.get("arc_mask_inner_radius_arcsec", None)
            rout_val = cfg.get("arc_mask_outer_radius_arcsec", None)
            if self._is_set_value(cfg.get("arc_mask_inner_radius_pixels", None)) or self._is_set_value(
                cfg.get("arc_mask_outer_radius_pixels", None)
            ):
                raise ValueError("arc_mask_type='annulus_arcsec' does not accept pixel radii")
            if rin_val is None or rout_val is None:
                raise ValueError("arc_mask_type='annulus_arcsec' requires inner/outer arcsec radii")
            pixel_scale = float(self.image_fov) / max(float(W - 1), 1.0)
            rin = torch.full_like(cy, float(rin_val) / pixel_scale)
            rout = torch.full_like(cy, float(rout_val) / pixel_scale)
        else:
            inner = cfg.get("arc_mask_inner_er_ratio", None)
            outer = cfg.get("arc_mask_outer_er_ratio", None)
            if inner is None or outer is None:
                raise ValueError("arc_mask_type='annulus_er_ratio' requires inner/outer ER ratios")
            er_source = str(cfg.get("arc_mask_er_source", "") or "").strip().lower()
            if er_source == "gt_einstein_radius":
                er = self._manual_or_cached_gt_er_pixels(ref)
                if er is None:
                    raise ValueError(
                        "arc_mask_er_source='gt_einstein_radius' requires cached GT Einstein radius"
                    )
            elif er_source == "current_einstein_radius":
                if comps is None or comps.get("kappa_phys", None) is None:
                    raise ValueError(
                        "arc_mask_er_source='current_einstein_radius' requires current kappa"
                    )
                er = self._estimate_einstein_radius_pixels(
                    comps["kappa_phys"], cy.view(-1), cx.view(-1)
                ).view(B, 1, 1, 1)
            elif er_source == "manual":
                er = self._manual_or_cached_gt_er_pixels(ref)
                if er is None:
                    raise ValueError(
                        "arc_mask_er_source='manual' requires lens_light_mask_gt_er_pixel_radius"
                    )
            else:
                raise ValueError(
                    "arc_mask_er_source must be gt_einstein_radius, current_einstein_radius, or manual"
                )
            rin = float(inner) * er
            rout = float(outer) * er

        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=ref.dtype, device=ref.device),
            torch.arange(W, dtype=ref.dtype, device=ref.device),
            indexing="ij",
        )
        radius = torch.sqrt(
            (yy.view(1, 1, H, W) - cy) ** 2 + (xx.view(1, 1, H, W) - cx) ** 2
        )
        selected = ((radius >= rin) & (radius <= rout)).to(dtype=ref.dtype)
        return self._finalize_arc_mask(
            selected, cfg, ref, comps=comps, invert=invert, allow_exclude=allow_exclude
        )

    def _mask_from_mode(self, mode, ref: torch.Tensor, *, comps=None, cfg=None):
        """Resolve an independent explicit mask mode."""
        mode = self._normalize_mask_mode(mode)
        if mode == "full":
            return None
        if mode == "source_gradient":
            return self._component_gradient_mask("source", ref, comps=comps)
        if mode == "convergence_gradient":
            return self._component_gradient_mask("convergence", ref, comps=comps)
        if mode == "lens_light_gradient":
            return self._component_gradient_mask("lens_light", ref, comps=comps)
        if mode == "arc":
            if cfg is None:
                raise ValueError("mask_mode='arc' requires an explicit arc-mask config")
            return self._arc_mask_from_config(cfg, ref, comps=comps, invert=False)
        if mode == "outside_arc":
            if cfg is None:
                raise ValueError("mask_mode='outside_arc' requires an explicit arc-mask config")
            return self._arc_mask_from_config(cfg, ref, comps=comps, invert=True)
        if mode == "source_plane_forbidden_pixels":
            if not self.source_planes_enabled:
                raise ValueError(
                    "mask_mode='source_plane_forbidden_pixels' requires task.operator.source_planes.enabled=true"
                )
            if ref.ndim != 4 or int(ref.shape[1]) != self.source_plane_count:
                raise ValueError(
                    "source-plane forbidden mask reference must be [B,P,H,W] with "
                    f"P={self.source_plane_count}, got {tuple(ref.shape)}"
                )
            return self._source_plane_forbidden_masks_like(ref).to(dtype=ref.dtype)
        if mode == "invalid_observation_pixels":
            if (
                getattr(self, "detector_valid_pixel_mask", None) is None
                and getattr(self, "valid_pixel_mask", None) is None
            ):
                raise ValueError(
                    "mask_mode='invalid_observation_pixels' requires an explicit observation valid_pixel_mask"
                )
            # Invalid-pixel regularization is a detector-domain hypothesis, not
            # the complement of a scientific likelihood support.  In ordinary
            # single-image runs detector validity defaults to valid_pixel_mask;
            # source-plane observations can attach a broader detector-valid mask
            # while the global likelihood independently excludes unmodelled structures.
            hard_valid = self._hard_detector_valid_mask_like(ref).to(dtype=ref.dtype)
            hard_valid_single = hard_valid.amin(dim=1, keepdim=True)
            return (1.0 - hard_valid_single).clamp(0.0, 1.0)
        raise AssertionError(f"Unhandled mask mode {mode!r}")



    def _amp_weight_map(self, y_ref: torch.Tensor, *, comps=None, variable="joint", mask_mode=None, **kwargs):
        eps = float(self.amplitude_fitting.eps)
        mask_cfg_outer = self._amp_fit_mask_cfg(variable)
        if mask_mode is None:
            mask_mode = mask_cfg_outer.get("mode")
        mask_mode = self._normalize_mask_mode(mask_mode)
        if mask_mode in {"invalid_observation_pixels", "source_plane_forbidden_pixels"}:
            raise ValueError(
                f"amplitude-fit masks cannot use mask_mode={mask_mode!r}; "
                "use an explicit amplitude-fit region such as each source ring"
            )
        mask_cfg = None
        if mask_mode in {"arc", "outside_arc"}:
            mask_cfg = self._amp_fit_arc_mask_cfg(variable)
        mask = self._mask_from_mode(mask_mode, y_ref, comps=comps, cfg=mask_cfg)
        noise_type = str(getattr(self, "noise_type", "gaussian")).lower()
        w = None

        if noise_type == "gaussian":
            sigma = self._sigma_like(y_ref, getattr(self, "sigma", 1.0)).to(dtype=y_ref.dtype, device=y_ref.device)
            w = torch.ones_like(y_ref) / torch.clamp(sigma, min=eps).pow(2)
        elif noise_type in {"gaussian_varmap", "poisson_gaussian_model_var"}:
            noise_err = getattr(self, "noise_err", None)
            if noise_err is not None:
                var = torch.as_tensor(noise_err, dtype=y_ref.dtype, device=y_ref.device)
                if not bool(getattr(self, "noise_err_is_variance", False)):
                    var = var ** 2
                var = torch.clamp(var, min=eps)
                if var.ndim == 0 or var.numel() == 1:
                    w = torch.full_like(y_ref, float(1.0 / var.reshape(-1)[0]))
                else:
                    while var.ndim < y_ref.ndim:
                        var = var.unsqueeze(0)
                    if var.shape[0] == 1 and y_ref.shape[0] > 1:
                        var = var.expand(y_ref.shape[0], *var.shape[1:])
                    w = torch.ones_like(y_ref) / var

        if w is None:
            w = torch.ones_like(y_ref)
        w = w * self._hard_valid_mask_like(y_ref).to(dtype=y_ref.dtype)
        if mask is not None:
            w = w * mask
        if variable != "joint":
            w = w * self._amp_fit_band_weight_map(variable, y_ref, step=self._amp_current_step)
        return w

    def _amp_reduce_pixels(self, value: torch.Tensor, *, parameterization: str) -> torch.Tensor:
        if parameterization == "shared_scalar":
            return value.flatten(1).sum(dim=1, keepdim=True).view(value.shape[0], 1, 1)
        if parameterization == "per_band_scalar":
            if int(value.shape[1]) <= 1:
                raise ValueError("per_band_scalar amplitude fitting requires C>1; use shared_scalar for single-band inference.")
            return value.flatten(2).sum(dim=2).unsqueeze(-1)
        if parameterization == "per_source_plane_scalar":
            return value.flatten(2).sum(dim=2).unsqueeze(-1)
        raise ValueError(f"Unsupported amplitude parameterization {parameterization!r}")

    def _joint_amp_parameterization(self):
        source_param = self.source_amplitude.parameterization
        light_param = self.lens_light_amplitude.parameterization
        if source_param != light_param:
            raise ValueError(
                "Joint source/lens-light amplitude fitting requires matching parameterization; "
                f"got source={source_param!r}, lens_light={light_param!r}."
            )
        return source_param

    def _weighted_amp_sums(self, source_basis, light_basis, y_obs, weight, *, parameterization):
        K = source_basis
        L = light_basis
        Y = y_obs
        W = weight

        def _sum(x):
            return self._amp_reduce_pixels(x, parameterization=parameterization)

        return {
            "sKK": _sum(W * K * K),
            "sLL": _sum(W * L * L),
            "sKL": _sum(W * K * L),
            "sKY": _sum(W * K * Y),
            "sLY": _sum(W * L * Y),
            "sYY": _sum(W * Y * Y),
        }

    def _clear_amplitude_cache(self):
        self.last_amp_a = None
        self.last_amp_b = None
        self.last_amp_a_ls = None
        self.last_amp_b_ls = None
        self.last_amp_a_unclipped = None
        self.last_amp_b_unclipped = None
        self.last_amp_a_lower = None
        self.last_amp_a_upper = None
        self.last_amp_b_lower = None
        self.last_amp_b_upper = None
        self._amp_unclipped_a = None
        self._amp_unclipped_b = None
        self.last_amp_a_delta = None
        self.last_amp_b_delta = None
        self.last_amp_a_frozen = None
        self.last_amp_b_frozen = None
        self.last_amp_update_mode = None
        # Release amplitude is stage/batch-local state. Independent batches and
        # explicit transferred-stage amplitude states must not inherit it.
        self._lens_light_release_amplitude = None

    def reset_amplitude_state(self):
        """Clear amplitude caches before a new independent run or batch."""
        self._clear_amplitude_cache()
        self._amp_reference_y_obs = None
        self._runtime_frozen_amplitudes = frozenset()
        self._lens_light_mge_cache = None

    def set_amplitude_stage(self, stage, total_steps=None):
        if stage is None:
            self._amp_current_stage = None
            self._amp_current_total_steps = None
            return
        token = str(stage).strip().lower()
        if token not in {"daps", "pnpdm", "dps"}:
            raise ValueError("amplitude stage must be one of ['daps', 'dps', 'pnpdm']")
        if total_steps is None:
            total = None
        else:
            try:
                total = int(total_steps)
            except Exception as exc:
                raise ValueError("amplitude stage total_steps must be an integer") from exc
            if total <= 0:
                raise ValueError("amplitude stage total_steps must be positive")
        self._amp_current_stage = token
        self._amp_current_total_steps = total

    def set_runtime_frozen_amplitudes(self, components=None):
        """Set sampler-owned amplitude locks for the current inference phase.

        This is intentionally runtime state rather than task configuration.  It
        lets PnP-DM freeze one component after a configured outer iteration while
        retaining the existing stage policy for all earlier iterations.
        """
        if components is None:
            frozen = frozenset()
        elif isinstance(components, str):
            frozen = frozenset({components.strip().lower()})
        else:
            try:
                frozen = frozenset(str(item).strip().lower() for item in components)
            except TypeError as exc:
                raise TypeError(
                    "runtime frozen amplitudes must be null, a component name, or an iterable"
                ) from exc
        allowed = {"source", "lens_light"}
        unknown = sorted(frozen - allowed)
        if unknown:
            raise ValueError(f"Unknown runtime frozen amplitude components: {unknown}")
        self._runtime_frozen_amplitudes = frozen

    def get_amplitude_state(self):
        return {
            "source": None if self.last_amp_a is None else self.last_amp_a.detach().clone(),
            "lens_light": None if self.last_amp_b is None else self.last_amp_b.detach().clone(),
        }

    @staticmethod
    def _coerce_amplitude_state_tensor(value, *, name):
        if value is None:
            return None
        if not torch.is_tensor(value):
            raise TypeError(f"Amplitude state {name!r} must be a torch.Tensor, got {type(value).__name__}")
        if value.ndim not in (1, 2, 4):
            raise ValueError(f"Amplitude state {name!r} must have rank 1, 2, or 4, got shape {tuple(value.shape)}")
        return value.detach().clone()

    def set_amplitude_state(self, state, *, strict=True):
        if state is None:
            if strict:
                raise ValueError("Amplitude state is required")
            return
        if not isinstance(state, dict):
            raise TypeError("Amplitude state must be a mapping with 'source' and/or 'lens_light' tensors")
        allowed = {"source", "lens_light"}
        unknown = sorted(set(state.keys()) - allowed)
        if unknown:
            raise ValueError(f"Amplitude state has unknown keys: {unknown}")
        if "source" in state:
            src = self._coerce_amplitude_state_tensor(state["source"], name="source")
            if src is None and strict:
                raise ValueError("Amplitude state 'source' must not be null")
            self.last_amp_a = src
            self.last_amp_a_ls = None
            self.last_amp_a_unclipped = None
            self.last_amp_a_lower = None
            self.last_amp_a_upper = None
            self.last_amp_a_delta = None
        if "lens_light" in state:
            light = self._coerce_amplitude_state_tensor(state["lens_light"], name="lens_light")
            if light is None and strict:
                raise ValueError("Amplitude state 'lens_light' must not be null")
            self.last_amp_b = light
            self.last_amp_b_ls = None
            self.last_amp_b_unclipped = None
            self.last_amp_b_lower = None
            self.last_amp_b_upper = None
            self.last_amp_b_delta = None
            self._lens_light_release_amplitude = None
        self.last_amp_update_mode = "transferred_stage_state"

    def set_amp_observation(self, y_obs, *, reset_cached=True):
        """Cache the current measurement for amplitude initialization.

        Inference always has a measurement, but some trajectory/diagnostic
        forward calls do not pass it explicitly to ``operator.forward``.  This
        per-batch cache lets ``amplitudes.lens_light.init.mode='auto'`` resolve to the current
        measurement peak without reusing amplitudes from a previous batch.
        """
        self._amp_reference_y_obs = None if y_obs is None else y_obs.detach()
        if reset_cached:
            self._clear_amplitude_cache()
            self._lens_light_mge_cache = None
            self._source_amplitude_reference_cache = None

    def set_amp_init_overrides(self, overrides):
        """Set explicit run-resolved amplitude initializer overrides.

        The operator only receives typed initializer objects for the current run.
        Experiment-level cycling is resolved before this method is called.
        """
        cleaned = {}
        if overrides is not None:
            for key, value in dict(overrides).items():
                name = self._amp_component_name(key)
                if value is None:
                    continue
                if isinstance(value, AmplitudeInitConfig):
                    cleaned[name] = value
                elif isinstance(value, dict):
                    mode = str(value.get("mode", "")).strip().lower()
                    if mode != "constant":
                        raise ValueError(
                            "Run-resolved amplitude init overrides must be constant scalar initializers; "
                            f"got mode={mode!r} for {name!r}"
                        )
                    cleaned[name] = AmplitudeInitConfig(mode="constant", value=value.get("value"))
                else:
                    raise ValueError(
                        "Run-resolved amplitude init overrides must be typed mappings, "
                        f"got {type(value).__name__} for {name!r}"
                    )
        self._amp_init_overrides = cleaned
        self.reset_amplitude_state()

    def _amp_init_config_for_component(self, name):
        canonical = self._amp_component_name(name)
        return self._amp_init_overrides.get(canonical, self._amp_component_config(canonical).init)

    def _per_band_values_tensor(self, values, ref_like, *, context):
        B, C = int(ref_like.shape[0]), int(ref_like.shape[1])
        if C <= 1:
            raise ValueError(f"{context} uses per_band_scalar but the current image has C={C}; use shared_scalar.")
        if isinstance(values, dict):
            if self.bands is None:
                raise ValueError(f"{context}.values is a band-name mapping but task.operator.bands is not set")
            vals = []
            missing = []
            for band in list(self.bands):
                key = str(band)
                if key not in values:
                    missing.append(key)
                else:
                    vals.append(values[key])
            if missing:
                raise ValueError(f"{context}.values is missing bands {missing}")
        elif isinstance(values, (list, tuple, ListConfig)):
            vals = list(values)
            if len(vals) != C:
                raise ValueError(f"{context}.values length must match C={C}, got {len(vals)}")
        else:
            raise ValueError(f"{context}.values must be a band-name mapping or list")
        try:
            vals = [float(v) for v in vals]
        except Exception as exc:
            raise ValueError(f"{context}.values entries must be numeric") from exc
        t = torch.as_tensor(vals, dtype=ref_like.dtype, device=ref_like.device)
        return t.view(1, C, 1, 1).expand(B, C, 1, 1).clone()

    def _per_source_plane_values_tensor(self, values, ref_like, *, context):
        B, C = int(ref_like.shape[0]), int(ref_like.shape[1])
        if not self.source_planes_enabled:
            raise ValueError(f"{context} requires task.operator.source_planes.enabled=true")
        if C != self.source_plane_count:
            raise ValueError(
                f"{context} expects {self.source_plane_count} source planes, got C={C}"
            )
        if not isinstance(values, (list, tuple, ListConfig)):
            raise ValueError(f"{context}.values must be a list with one value per source plane")
        vals = list(values)
        if len(vals) != C:
            raise ValueError(f"{context}.values length must match source planes P={C}, got {len(vals)}")
        try:
            vals = [float(v) for v in vals]
        except Exception as exc:
            raise ValueError(f"{context}.values entries must be numeric") from exc
        t = torch.as_tensor(vals, dtype=ref_like.dtype, device=ref_like.device)
        return t.view(1, C, 1, 1).expand(B, C, 1, 1).clone()

    def _amp_ref_like_for_component(self, name, ref_like):
        spec = self._amp_component_config(name)
        if not torch.is_tensor(ref_like) or ref_like.ndim < 2:
            raise ValueError("Amplitude reference must be an image-like tensor with a channel dimension")
        if spec.parameterization == "shared_scalar":
            return ref_like[:, :1]
        if spec.parameterization == "per_band_scalar":
            if int(ref_like.shape[1]) <= 1:
                raise ValueError(
                    f"task.operator.amplitudes.{name}.parameterization='per_band_scalar' "
                    "requires a multiband image with C>1; use shared_scalar for single-band inference."
                )
            return ref_like
        if spec.parameterization == "per_source_plane_scalar":
            if name != "source" or not self.source_planes_enabled:
                raise ValueError("per_source_plane_scalar is only valid for source-plane source amplitudes")
            if int(ref_like.shape[1]) != self.source_plane_count:
                raise ValueError(
                    f"source amplitude reference must have P={self.source_plane_count} channels, "
                    f"got {tuple(ref_like.shape)}"
                )
            return ref_like
        raise ValueError(f"Unsupported amplitude parameterization {spec.parameterization!r}")

    def _scheduled_band_weights(self, cfg, ref: torch.Tensor, *, step=None):
        C = int(ref.shape[1])
        if cfg is None:
            return torch.ones((1, C, 1, 1), dtype=ref.dtype, device=ref.device)
        start = torch.as_tensor(cfg["start"], dtype=ref.dtype, device=ref.device)
        final = torch.as_tensor(cfg["final"], dtype=ref.dtype, device=ref.device)
        if start.numel() != C or final.numel() != C:
            raise ValueError(
                f"Amplitude fit_band_weights length must match measurement channels C={C}; "
                f"got start={start.numel()}, final={final.numel()}"
            )
        scheme = str(cfg["scheme"]).lower()
        if scheme == "constant":
            w = start
        else:
            step_val = 0 if step is None else int(step)
            t0 = int(cfg["transition_start"])
            t1 = int(cfg["transition_end"])
            if t1 <= t0:
                alpha = 1.0 if step_val >= t1 else 0.0
            else:
                alpha = min(max((step_val - t0) / float(t1 - t0), 0.0), 1.0)
            if scheme == "cosine":
                alpha = 0.5 - 0.5 * math.cos(math.pi * alpha)
            elif scheme != "linear":
                raise ValueError(f"Unsupported fit band-weight scheme {scheme!r}")
            w = (1.0 - alpha) * start + alpha * final
        if torch.all(w <= 0):
            raise ValueError("Amplitude fit_band_weights must select at least one band")
        return w.view(1, C, 1, 1)

    def _amp_fit_band_weight_map(self, name, ref: torch.Tensor, *, step=None):
        spec = self._amp_component_config(name)
        return self._scheduled_band_weights(spec.fit_band_weights, ref, step=step)

    def _likelihood_band_weight_map(self, variable, ref: torch.Tensor):
        key = str(variable or "joint").lower()
        if key == "kappa":
            key = "convergence"
        if key == "light":
            key = "lens_light"
        cfg = self.likelihood_band_weights.get(key, None)
        if cfg is None:
            cfg = self.likelihood_band_weights.get("joint", None)
        return self._scheduled_band_weights(cfg, ref, step=self._amp_current_step)

    def _collapse_amp_channels(self, name, value: torch.Tensor, ref: torch.Tensor, *, step=None):
        spec = self._amp_component_config(name)
        if spec.parameterization in {"per_band_scalar", "per_source_plane_scalar"}:
            return value
        if spec.parameterization != "shared_scalar":  # pragma: no cover - parser enforces this.
            raise ValueError(f"Unsupported amplitude parameterization {spec.parameterization!r}")
        if value.shape[1] == 1:
            return value
        weights = self._amp_fit_band_weight_map(name, ref, step=step).to(dtype=value.dtype, device=value.device)
        denom = weights.flatten(1).sum(dim=1).view(1, 1, 1, 1).clamp_min(float(self.amplitude_fitting.eps))
        return (value * weights).sum(dim=1, keepdim=True) / denom

    def _amp_stage_policy(self, name):
        spec = self._amp_component_config(name)
        stage_policy = getattr(spec, "stage_policy", {}) or {}
        if not stage_policy:
            return None
        stage = getattr(self, "_amp_current_stage", None)
        if stage is None:
            raise RuntimeError(
                f"task.operator.amplitudes.{spec.name}.stage_policy is configured, but no amplitude stage is set. "
                "Call operator.set_amplitude_stage('daps'/'pnpdm'/'dps') before inference."
            )
        stage = str(stage).strip().lower()
        if stage not in stage_policy:
            raise RuntimeError(
                f"task.operator.amplitudes.{spec.name}.stage_policy has no entry for current stage {stage!r}"
            )
        return stage_policy[stage]

    def _last_amp_for_component(self, name):
        return getattr(self, f"last_amp_{'a' if self._amp_component_name(name) == 'source' else 'b'}", None)

    def _previous_stage_amp_value(self, name, batch_size, ref_like):
        spec = self._amp_component_config(name)
        amp_ref = self._amp_ref_like_for_component(name, ref_like)
        last = self._last_amp_for_component(name)
        if last is None:
            stage = getattr(self, "_amp_current_stage", None)
            raise RuntimeError(
                f"task.operator.amplitudes.{spec.name}.stage_policy.{stage}.initial_value='previous_stage' "
                "requires an amplitude tensor transferred from the previous sampler stage."
            )
        try:
            return self._broadcast_batch_scalar(
                last.detach().to(device=ref_like.device, dtype=ref_like.dtype),
                batch_size,
                amp_ref,
                default=1.0,
            )
        except ValueError as exc:
            stage = getattr(self, "_amp_current_stage", None)
            raise RuntimeError(
                f"Transferred amplitude tensor for task.operator.amplitudes.{spec.name} is not broadcastable "
                f"to current stage {stage!r} batch shape."
            ) from exc

    def _slice_amplitude_image_like(self, value, ref_obs, *, name, dtype=None):
        """Resolve shared, current-batch, or full-dataset image-like auxiliaries."""
        tensor = torch.as_tensor(
            value,
            dtype=(ref_obs.dtype if dtype is None else dtype),
            device=ref_obs.device,
        )
        B, C, H, W = (int(v) for v in ref_obs.shape)
        if tensor.ndim == 2:
            tensor = tensor.view(1, 1, H, W)
        elif tensor.ndim == 3:
            if tuple(tensor.shape[-2:]) != (H, W):
                raise RuntimeError(
                    f"{name} spatial shape {tuple(tensor.shape[-2:])} does not match {(H, W)}"
                )
            if C != 1:
                raise RuntimeError(
                    f"Ambiguous 3D {name} for multiband measurement C={C}: {tuple(tensor.shape)}"
                )
            tensor = tensor.unsqueeze(1)
        elif tensor.ndim != 4:
            raise RuntimeError(
                f"{name} must be scalar or image-like with rank 2-4, got {tuple(tensor.shape)}"
            )

        if tuple(tensor.shape[-2:]) != (H, W):
            raise RuntimeError(
                f"{name} spatial shape {tuple(tensor.shape[-2:])} does not match {(H, W)}"
            )
        if int(tensor.shape[1]) == 1 and C > 1:
            tensor = tensor.expand(int(tensor.shape[0]), C, H, W)
        elif int(tensor.shape[1]) != C:
            raise RuntimeError(
                f"{name} channel count {int(tensor.shape[1])} does not match C={C}"
            )

        auxiliary_batch = int(tensor.shape[0])
        if auxiliary_batch == 1:
            return tensor.expand(B, C, H, W)
        if auxiliary_batch == B:
            return tensor

        start = int(getattr(self, "_amplitude_batch_start", 0) or 0)
        end = start + B
        if auxiliary_batch >= end:
            return tensor[start:end]
        raise RuntimeError(
            f"{name} batch size {auxiliary_batch} cannot provide current slice "
            f"[{start}:{end}] for measurement batch {B}"
        )

    def _mge_noise_sigma_map(self, ref_obs):
        noise_type = str(getattr(self, "noise_type", "gaussian")).strip().lower()
        if noise_type == "gaussian":
            sigma = self._sigma_like(ref_obs, getattr(self, "sigma", 1.0))
            return sigma.to(dtype=ref_obs.dtype, device=ref_obs.device).expand_as(ref_obs)
        if noise_type in {"gaussian_varmap", "poisson_gaussian_model_var"}:
            # Lens-light MGE initialization is foreground setup. In source-plane
            # observations its reference image is the full detector-valid science
            # field, so its sigma must come from the matching detector context too;
            # the likelihood sigma is sanitized to 1 outside the active ring masks.
            noise_err = (
                getattr(self, "detector_noise_err", None)
                if self.source_planes_enabled
                else getattr(self, "noise_err", None)
            )
            if noise_err is None:
                noise_err = getattr(self, "noise_err", None)
            if noise_err is None:
                raise RuntimeError(
                    f"lens-light MGE initialization with noise_type={noise_type!r} requires noise_err"
                )
            sigma = torch.as_tensor(noise_err, dtype=ref_obs.dtype, device=ref_obs.device)
            if bool(getattr(self, "noise_err_is_variance", False)):
                sigma = torch.sqrt(torch.clamp(sigma, min=float(self.amplitude_fitting.eps)))
            return self._slice_amplitude_image_like(
                sigma,
                ref_obs,
                name="noise_err",
            )
        raise RuntimeError(
            "lens-light MGE initialization supports gaussian, gaussian_varmap, or "
            "poisson_gaussian_model_var noise; "
            f"got {noise_type!r}"
        )

    def _psf_2d_for_sample(self, psf, *, sample_index, batch_size):
        """Resolve one single-band PSF without assuming it is batch-invariant."""
        if psf is None:
            raise RuntimeError("lens-light MGE initialization requires the configured PSF")
        psf_t = torch.as_tensor(psf).detach().cpu()
        sample_index = int(sample_index)
        batch_size = int(batch_size)

        if psf_t.ndim == 2:
            selected = psf_t
        elif psf_t.ndim == 3:
            if int(psf_t.shape[0]) == 1:
                selected = psf_t[0]
            elif int(psf_t.shape[0]) == batch_size:
                selected = psf_t[sample_index]
            elif int(psf_t.shape[0]) > int(getattr(self, "_amplitude_batch_start", 0) or 0) + sample_index:
                selected = psf_t[int(getattr(self, "_amplitude_batch_start", 0) or 0) + sample_index]
            else:
                raise RuntimeError(
                    "Could not interpret 3D PSF shape as shared or per-sample for "
                    f"batch size {batch_size}: {tuple(psf_t.shape)}"
                )
        elif psf_t.ndim == 4:
            if int(psf_t.shape[1]) != 1:
                raise RuntimeError(
                    "lens-light MGE initialization requires a single-band PSF; "
                    f"got shape {tuple(psf_t.shape)}"
                )
            if int(psf_t.shape[0]) == 1:
                selected = psf_t[0, 0]
            elif int(psf_t.shape[0]) == batch_size:
                selected = psf_t[sample_index, 0]
            elif int(psf_t.shape[0]) > int(getattr(self, "_amplitude_batch_start", 0) or 0) + sample_index:
                selected = psf_t[int(getattr(self, "_amplitude_batch_start", 0) or 0) + sample_index, 0]
            else:
                raise RuntimeError(
                    "Could not interpret 4D PSF shape as shared or per-sample for "
                    f"batch size {batch_size}: {tuple(psf_t.shape)}"
                )
        else:
            raise RuntimeError(
                f"Could not resolve a 2D PSF from shape {tuple(psf_t.shape)}"
            )

        if selected.ndim != 2:
            raise RuntimeError(
                f"Resolved PSF is not 2D: shape {tuple(selected.shape)}"
            )
        return selected.numpy()

    def _measurement_peak_center_args(self, ref):
        mode = str(self.measurement_peak_center_mode or "image_center").strip().lower()
        if mode != "observation_center":
            return mode, self.measurement_peak_center_x, self.measurement_peak_center_y
        cy, cx = self._observation_center_yx(ref)
        if not torch.allclose(cy, cy[:1].expand_as(cy)) or not torch.allclose(cx, cx[:1].expand_as(cx)):
            raise RuntimeError(
                "measurement_peak_center_mode='observation_center' requires one shared observation center per batch"
            )
        return "manual", float(cx[0].detach().cpu()), float(cy[0].detach().cpu())


    @profile_mge_preparation("amplitude")
    def _lens_light_mge_initial_value(self, batch_size, ref_like, ref_obs):
        """Resolve one deterministic lens-light amplitude per measurement.

        Normal operation uses the production SciPy MGE fit, then converts its
        raw intrinsic peak into a bounded scalar amplitude reference using the
        fitted post-PSF peak. The post-PSF peak comparison is QC only and does
        not invalidate a finite raw MGE fit. When the explicit MGE recipe opts
        into ``failure_policy='robust'``, genuine numerical fit failure receives
        an extended retry, followed by foreground-peak fallback if no usable MGE
        candidate exists.
        """
        if self.lens_light_amplitude.parameterization != "shared_scalar":
            raise RuntimeError("lens-light MGE initialization requires parameterization='shared_scalar'")
        if int(ref_obs.shape[1]) != 1:
            raise RuntimeError(
                "lens-light MGE initialization currently requires a single-band measurement; "
                f"got C={int(ref_obs.shape[1])}"
            )
        if int(ref_obs.shape[0]) != int(batch_size):
            raise RuntimeError("MGE amplitude batch size does not match the current measurement batch")

        cache = getattr(self, "_lens_light_mge_cache", None)
        if cache is not None:
            peak_tensor = cache.get("peak_tensor")
            if peak_tensor is not None and int(peak_tensor.shape[0]) == int(batch_size):
                return peak_tensor.to(dtype=ref_like.dtype, device=ref_like.device)

        sigma_map = self._mge_noise_sigma_map(ref_obs)
        # Lens-light amplitude initialization is an observation/foreground setup
        # step, not a source-arc likelihood operation. In source-plane runs the
        # hard likelihood mask is restricted to one or more rings, while the MGE
        # peak/fit must retain ordinary detector validity.
        detector_valid = getattr(self, "detector_valid_pixel_mask", None)
        if detector_valid is not None:
            amplitude_valid = self._slice_amplitude_image_like(
                detector_valid,
                ref_obs,
                name="detector_valid_pixel_mask",
                dtype=torch.bool,
            )
        else:
            amplitude_valid = self._hard_valid_mask_like(ref_obs)
        valid_mask = (
            torch.isfinite(ref_obs)
            & torch.isfinite(sigma_map)
            & (sigma_map > 0)
            & amplitude_valid
        )
        # Compatibility branch for legacy callers that supplied observation
        # validity through gradient_mask before valid_pixel_mask existed.
        if getattr(self, "valid_pixel_mask", None) is None:
            evaluation_mask = getattr(self, "gradient_mask", None)
            if evaluation_mask is not None:
                evaluation_mask = self._slice_amplitude_image_like(
                    evaluation_mask,
                    ref_obs,
                    name="gradient_mask",
                    dtype=torch.bool,
                )
                valid_mask &= evaluation_mask

        fit_cache = getattr(self, "_lens_light_mge_fit_cache", None)
        if fit_cache is None:
            fit_cache = {}
            self._lens_light_mge_fit_cache = fit_cache
        if not hasattr(self, "_lens_light_mge_fit_cache_hits"):
            self._lens_light_mge_fit_cache_hits = 0
        if not hasattr(self, "_lens_light_mge_fit_cache_misses"):
            self._lens_light_mge_fit_cache_misses = 0

        peak_values = []
        measurement_peak_values = []
        summaries = []
        diagnostics = []
        cache_keys = []
        diagnostic_keys = set()
        batch_hits = 0
        batch_misses = 0
        memory_hits = 0
        persistent_hits = 0
        indexed_hits = 0
        content_hits = 0
        indexed_key_mismatches = 0
        fit_count = 0
        want_diagnostic = getattr(self, "_amplitude_diagnostic_output_dir", None) is not None

        persistent_cache_dir = getattr(self, "_lens_light_amplitude_mge_cache_directory", None)
        progress_every = max(1, int(batch_size) // 10)
        progress_started = time.monotonic()
        print(
            "[lens-light MGE] prepare start "
            f"batch={int(batch_size)} "
            f"policy={getattr(self, '_lens_light_mge_cache_policy', 'prefer')} "
            f"lookup={getattr(self, '_lens_light_mge_cache_lookup', 'content')} "
            f"cache_dir={persistent_cache_dir}",
            flush=True,
        )

        for sample_index in range(int(batch_size)):
            sample_obs = ref_obs[sample_index : sample_index + 1, 0:1]
            sample_sigma = sigma_map[sample_index : sample_index + 1, 0:1]
            sample_valid = valid_mask[sample_index : sample_index + 1, 0:1]
            curation_entry = self._lens_light_mge_curation_entry(
                "amplitude_mge", sample_index, batch_size
            )
            mge_config = self._lens_light_mge_config_with_curation(
                self.lens_light_amplitude.mge, curation_entry
            )
            if getattr(self, "foreground_mask_policy", None) is not None:
                cy_obs, cx_obs = self._observation_center_yx(ref_obs)
                fit_center_yx = (float(cy_obs[sample_index]), float(cx_obs[sample_index]))
            else:
                fit_center_yx = self._resolved_gt_lens_light_center_yx(sample_index, batch_size)
            bundle = getattr(self, "_lensed_source_mask_bundle", None)
            if fit_center_yx is None:
                if bundle is not None:
                    raise RuntimeError(
                        "synthetic amplitude MGE requires resolved GT light_center_yx"
                    )
                peak_center_mode, peak_center_x, peak_center_y = self._measurement_peak_center_args(sample_obs)
                _, fallback_center = measurement_peak_with_location(
                    sample_obs, valid_mask=sample_valid, mode=self.measurement_peak_mode,
                    center_mode=peak_center_mode, center_x=peak_center_x, center_y=peak_center_y,
                    radius_pixels=self.measurement_peak_radius_pixels,
                    radius_arcsec=self.measurement_peak_radius_arcsec, image_fov=self.image_fov,
                    positive_only=self.measurement_peak_positive_only, floor=self.measurement_peak_floor,
                )
                fit_center_yx = tuple(float(v) for v in fallback_center)

            reviewed_exclusion = self._reviewed_light_exclusion_for_sample(
                sample_index, batch_size, sample_obs
            )
            arc_exclusion = torch.zeros_like(sample_valid, dtype=torch.bool)
            if bundle is not None:
                arc_batch = bundle.arc_pixels.to(device=sample_obs.device, dtype=torch.bool)
                if int(arc_batch.shape[0]) != int(batch_size):
                    raise RuntimeError("synthetic arc mask batch does not match amplitude MGE batch")
                arc_exclusion = arc_batch[sample_index:sample_index + 1]
                if int(arc_exclusion.shape[1]) != 1:
                    arc_exclusion = arc_exclusion.any(dim=1, keepdim=True)

            elif getattr(self, "foreground_mask_policy", None) is not None:
                full_arc = self._arc_mask_from_config(self._canonical_arc_mask_cfg("default_arc"), ref_obs) > 0.5
                arc_exclusion = full_arc[sample_index:sample_index+1].any(dim=1, keepdim=True)

            yy_fit, xx_fit = torch.meshgrid(
                torch.arange(sample_obs.shape[-2], device=sample_obs.device, dtype=sample_obs.dtype),
                torch.arange(sample_obs.shape[-1], device=sample_obs.device, dtype=sample_obs.dtype),
                indexing="ij",
            )
            rr_fit = torch.hypot(yy_fit - float(fit_center_yx[0]), xx_fit - float(fit_center_yx[1]))
            sample_valid = sample_valid & torch.isfinite(sample_obs) & torch.isfinite(sample_sigma) & (sample_sigma > 0)
            foreground_fit_mask = support_info = measurement_peak_yx = None
            measurement_peak_value = None
            def _prepare_aperture(stage_config):
                nonlocal foreground_fit_mask, support_info, measurement_peak_yx, measurement_peak_value
                foreground_fit_mask, support_info = self._foreground_support(
                    "amplitude_mge", sample_valid, rr_fit[None, None] <= float(stage_config.fit_radius_pixels),
                    arc_exclusion, reviewed_exclusion, fit_center_yx,
                    minimum_support=minimum_mge_fit_pixels(stage_config.num_gaussians),
                    legacy_exclude_arcs=bundle is not None,
                )
                if not bool(foreground_fit_mask.any()):
                    raise RuntimeError("amplitude MGE foreground fit mask is empty")
                peak_tensor, measurement_peak_yx = measurement_peak_with_location(
                    sample_obs,
                    valid_mask=foreground_fit_mask,
                    mode="full_frame",
                    center_mode="image_center",
                    center_x=None,
                    center_y=None,
                    radius_pixels=None,
                    radius_arcsec=None,
                    image_fov=self.image_fov,
                    positive_only=self.measurement_peak_positive_only,
                    floor=self.measurement_peak_floor,
                )
                measurement_peak_value = float(peak_tensor.item())
                return foreground_fit_mask
            _prepare_aperture(mge_config)
            psf_2d = self._psf_2d_for_sample(
                getattr(self, "psf", None), sample_index=sample_index, batch_size=batch_size
            )
            image_np = sample_obs[0, 0].detach().cpu().numpy()
            sigma_np = sample_sigma[0, 0].detach().cpu().numpy()
            valid_np = sample_valid[0, 0].detach().cpu().numpy()
            fit_np = foreground_fit_mask[0, 0].detach().cpu().numpy()
            peak_qc_sigma_threshold = float(getattr(mge_config, "peak_qc_sigma", 3.0))
            sample_id, indexed_cache_key = self._indexed_lens_light_mge_key(
                "amplitude", sample_index
            )
            # A certified manifest index already provides the precompute-owned
            # content key. Only content-lookup/fitting paths build their own.
            content_cache_key = None if indexed_cache_key is not None else lens_light_mge_cache_key(
                measurement=image_np,
                noise_sigma=sigma_np,
                psf_kernel=psf_2d,
                center_yx=fit_center_yx,
                valid_mask=valid_np,
                mge_config=mge_config,
                fit_mask_override=fit_np,
                foreground_mask_policy=getattr(self, "foreground_mask_policy", None),
            )
            from .amplitude_mge_policy import selection_cache_key, resolve_apertures
            if content_cache_key is not None:
                content_cache_key = selection_cache_key(content_cache_key, mge_config)
            policy = str(getattr(self, "_lens_light_mge_cache_policy", "prefer"))
            cache_key = indexed_cache_key or content_cache_key
            indexed_key_mismatch = (
                indexed_cache_key is not None and content_cache_key is not None and indexed_cache_key != content_cache_key
            )
            compact = fit_cache.get(cache_key)
            cache_hit = compact is not None
            persistent_cache_hit = False
            indexed_cache_hit = False
            content_cache_hit = False
            if compact is None and policy != "off" and indexed_cache_key is not None:
                try:
                    compact = load_persistent_lens_light_mge_result(
                        persistent_cache_dir, indexed_cache_key
                    )
                except Exception as exc:
                    self._handle_lens_light_mge_cache_error(
                        cache_kind="amplitude", action="indexed load", exc=exc
                    )
                    compact = None
                if compact is not None:
                    fit_cache[indexed_cache_key] = compact
                    cache_hit = True
                    persistent_cache_hit = True
                    indexed_cache_hit = True
                else:
                    self._raise_required_mge_cache_miss(
                        cache_kind="amplitude",
                        sample_id=sample_id,
                        cache_key=indexed_cache_key,
                    )
            if compact is None and policy not in {"off", "require"}:
                cache_key = content_cache_key
                try:
                    compact = load_persistent_lens_light_mge_result(
                        persistent_cache_dir, content_cache_key
                    )
                except Exception as exc:
                    self._handle_lens_light_mge_cache_error(
                        cache_kind="amplitude", action="content load", exc=exc
                    )
                    compact = None
                if compact is not None:
                    fit_cache[content_cache_key] = compact
                    cache_hit = True
                    persistent_cache_hit = True
                    content_cache_hit = True
            if compact is None:
                self._raise_required_mge_cache_miss(
                    cache_kind="amplitude",
                    sample_id=sample_id,
                    cache_key=indexed_cache_key,
                )
                cache_key = content_cache_key

            def _decorate_peak_diagnostic(fitted, *, method, initial_failure=None):
                candidate = compact_lens_light_mge_result(fitted)
                candidate["amplitude_init_method"] = str(method)
                candidate["is_mge_result"] = True
                if initial_failure is not None:
                    candidate["initial_mge_failure"] = str(initial_failure)

                diagnostic_candidate = materialize_lens_light_mge_diagnostic(
                    measurement=image_np,
                    noise_sigma=sigma_np,
                    psf_kernel=psf_2d,
                    valid_mask=valid_np,
                    compact_result=candidate,
                    fit_mask_override=fit_np,
                )
                model_t = torch.as_tensor(
                    diagnostic_candidate["convolved_model"],
                    device=sample_obs.device,
                    dtype=sample_obs.dtype,
                ).view(1, 1, *diagnostic_candidate["convolved_model"].shape)
                model_peak_tensor, model_peak_yx = measurement_peak_with_location(
                    model_t,
                    valid_mask=foreground_fit_mask,
                    mode="full_frame",
                    center_mode="image_center",
                    center_x=None,
                    center_y=None,
                    radius_pixels=None,
                    radius_arcsec=None,
                    image_fov=self.image_fov,
                    positive_only=True,
                    floor=0.0,
                )
                model_peak_value = float(model_peak_tensor.item())
                peak_noise_sigma = float(
                    sample_sigma[0, 0, measurement_peak_yx[0], measurement_peak_yx[1]].item()
                )
                if not np.isfinite(peak_noise_sigma) or peak_noise_sigma <= 0.0:
                    raise ValueError(
                        f"invalid noise sigma at measurement peak {measurement_peak_yx}: {peak_noise_sigma}"
                    )
                signed_peak_deficit = float(measurement_peak_value - model_peak_value)
                peak_deficit_sigma = max(0.0, signed_peak_deficit) / peak_noise_sigma
                peak_qc_passed = bool(peak_deficit_sigma <= peak_qc_sigma_threshold)
                candidate.update(
                    {
                        "measurement_peak": float(measurement_peak_value),
                        "measurement_peak_yx": tuple(int(v) for v in measurement_peak_yx),
                        "psf_convolved_model_peak": float(model_peak_value),
                        "psf_convolved_model_peak_yx": tuple(int(v) for v in model_peak_yx),
                        "peak_noise_sigma": float(peak_noise_sigma),
                        "peak_deficit_sigma": float(peak_deficit_sigma),
                        "peak_qc_sigma_threshold": float(peak_qc_sigma_threshold),
                        "peak_qc_passed": bool(peak_qc_passed),
                    }
                )
                return candidate, diagnostic_candidate

            if compact is None:
                def prepare_stage(stage_config):
                    nonlocal fit_np
                    _prepare_aperture(stage_config)
                    fit_np = foreground_fit_mask[0,0].detach().cpu().numpy()
                    return dict(image=image_np,sigma=sigma_np,psf=psf_2d,center=fit_center_yx,
                        valid=valid_np,mask=fit_np,peak=measurement_peak_value,
                        peak_yx=measurement_peak_yx,support=support_info,
                        indices=np.flatnonzero(fit_np).tolist())
                def stage_key(stage_config, context):
                    return lens_light_mge_cache_key(measurement=image_np,noise_sigma=sigma_np,
                        psf_kernel=psf_2d,center_yx=fit_center_yx,valid_mask=valid_np,
                        mge_config=stage_config,fit_mask_override=context['mask'],
                        foreground_mask_policy=getattr(self, 'foreground_mask_policy', None))
                compact = resolve_apertures(mge_config, prepare=prepare_stage,
                    decorate=_decorate_peak_diagnostic, raw_key=stage_key,
                    cache_dir=persistent_cache_dir,use_cache=policy != 'off',
                    fitter=fit_elliptical_lens_light_mge)

                actual_fit_evaluations = int(compact.pop("_new_fit_evaluations", 0))
                cache_key = content_cache_key
                fit_cache[cache_key] = compact
                try:
                    saved = save_persistent_lens_light_mge_result(
                        persistent_cache_dir, cache_key, compact
                    )
                    if saved is not None:
                        compact = load_persistent_lens_light_mge_result(persistent_cache_dir, cache_key)
                        fit_cache[cache_key] = compact
                except Exception as exc:
                    self._handle_lens_light_mge_cache_error(
                        cache_kind="amplitude", action="write", exc=exc
                    )
                batch_misses += 1
                fit_count += actual_fit_evaluations
                action = "fit" if actual_fit_evaluations else "resolve_cached_fits"
                self._lens_light_mge_fit_cache_misses += 1

                method = str(compact.get("amplitude_init_method", "mge_converged"))
                if method != "mge_converged":
                    details = ""
                    warning_candidate = compact if bool(compact.get("is_mge_result", False)) else compact.get("rejected_mge_candidate")
                    if isinstance(warning_candidate, dict):
                        details = (
                            f" acceptance={warning_candidate.get('optimizer_restart_acceptance')}"
                            f" rel_amplitude={warning_candidate.get('optimizer_restart_amplitude_peak_relative_difference')}"
                            f" rel_psf_correction={warning_candidate.get('optimizer_restart_psf_correction_relative_difference')}"
                            f" rel_dchi2={warning_candidate.get('optimizer_restart_relative_chi2_difference')}"
                            f" center_diff={warning_candidate.get('optimizer_restart_center_difference_pixels')}"
                            f" dq={warning_candidate.get('optimizer_restart_q_difference')}"
                            f" dPA={warning_candidate.get('optimizer_restart_pa_difference_degrees')}"
                            f" peak_deficit_sigma={warning_candidate.get('peak_deficit_sigma')}"
                        )
                    warnings.warn(
                        "Lens-light amplitude initializer used "
                        f"{method} for batch sample {sample_index}.{details}"
                    )
            else:
                batch_hits += 1
                if persistent_cache_hit:
                    persistent_hits += 1
                    if indexed_cache_hit:
                        indexed_hits += 1
                        action = "indexed_hit"
                    elif content_cache_hit:
                        content_hits += 1
                        action = "content_hit"
                    else:
                        action = "persistent_hit"
                else:
                    memory_hits += 1
                    action = "memory_hit"
                if indexed_key_mismatch:
                    indexed_key_mismatches += 1
                self._lens_light_mge_fit_cache_hits += 1

            if compact.get('selected_fit_radius_pixels') is not None:
                _prepare_aperture(replace(mge_config,fit_radius_pixels=float(compact['selected_fit_radius_pixels']),recovery_radius_pixels=None))
                fit_np=foreground_fit_mask[0,0].detach().cpu().numpy()
            if compact.get('measurement_peak') is not None:
                measurement_peak_value=float(compact['measurement_peak'])
                measurement_peak_yx=tuple(compact['measurement_peak_yx'])
            raw_candidate = compact if bool(compact.get("is_mge_result", False)) else None
            if raw_candidate is not None:
                method = str(raw_candidate.get("amplitude_init_method", "mge_converged"))
                raw_mge_peak = float(raw_candidate["amplitude_peak"])
                amplitude_reference = resolve_lens_light_amplitude_reference(
                    measurement_peak=measurement_peak_value,
                    raw_mge_pre_psf_peak=raw_mge_peak,
                    raw_mge_post_psf_peak=float(raw_candidate["psf_convolved_model_peak"]),
                    max_scale_factor=float(mge_config.amplitude_reference_max_scale),
                )
                init_peak = float(amplitude_reference["amplitude_reference"])
            else:
                method = str(compact.get("amplitude_init_method", "measurement_peak_fallback"))
                raw_mge_peak = None
                amplitude_reference = None
                init_peak = float(measurement_peak_value)

            diagnostic = None
            diagnostic_source = raw_candidate
            if isinstance(diagnostic_source, dict) and want_diagnostic and cache_key not in diagnostic_keys:
                diagnostic = materialize_lens_light_mge_diagnostic(
                    measurement=image_np,
                    noise_sigma=sigma_np,
                    psf_kernel=psf_2d,
                    valid_mask=valid_np,
                    compact_result=diagnostic_source,
                    fit_mask_override=fit_np,
                )
                diagnostic_keys.add(cache_key)

            peak_values.append(init_peak)
            measurement_peak_values.append(measurement_peak_value)
            cache_keys.append(cache_key)
            diagnostics.append(diagnostic)

            qc_source = raw_candidate or {}
            summary = {
                **{key: qc_source.get(key) for key in (
                    "optimizer_restart_acceptance", "optimizer_restart_objective_agreement",
                    "optimizer_restart_amplitude_relative_tolerance",
                    "optimizer_restart_amplitude_peak_relative_difference",
                    "optimizer_restart_psf_correction_relative_difference",
                    "optimizer_restart_amplitude_agreement")},
                "aperture_policy": compact.get("aperture_policy"),
                "selected_fit_cache_key": compact.get("selected_fit_cache_key", cache_key),
                "selected_fit_radius_pixels": compact.get("selected_fit_radius_pixels", compact.get("fit_radius_pixels", mge_config.fit_radius_pixels)),
                "aperture_attempts": compact.get("aperture_attempts", []),
                "sample_index": int(sample_index),
                "cache_key": cache_key,
                "cache_hit": bool(cache_hit),
                "persistent_cache_hit": bool(persistent_cache_hit),
                "indexed_cache_hit": bool(indexed_cache_hit),
                "content_cache_hit": bool(content_cache_hit),
                "indexed_key_mismatch": bool(indexed_key_mismatch),
                "global_sample_index": None if sample_id is None else int(sample_id),
                "amplitude_init_method": method,
                "measurement_peak": measurement_peak_value,
                "measurement_peak_yx": tuple(int(v) for v in measurement_peak_yx),
                "fit_aperture_center_yx": [float(fit_center_yx[0]), float(fit_center_yx[1])],
                "foreground_support": support_info,
                "fit_support_indices": torch.where(foreground_fit_mask.flatten())[0].cpu().tolist(),
                "foreground_fit_pixel_count": int(foreground_fit_mask.sum().item()),
                "admitted_core_arc_pixel_count": support_info["admitted_core_arc_pixels"],
                "foreground_fit_mask_sha256": array_sha256(fit_np.astype(np.uint8)),
                "arc_excluded_pixel_count": int(arc_exclusion.sum().item()),
                "reviewed_light_excluded_pixel_count": int(reviewed_exclusion.sum().item()),
                "init_peak": float(init_peak),
                "mge_peak": raw_mge_peak,
                "amplitude_reference_policy": (
                    AMPLITUDE_REFERENCE_POLICY if amplitude_reference is not None else None
                ),
                "amplitude_reference": (
                    None if amplitude_reference is None else float(amplitude_reference["amplitude_reference"])
                ),
                "amplitude_reference_raw_requested_scale": (
                    None if amplitude_reference is None else float(amplitude_reference["raw_requested_scale"])
                ),
                "amplitude_reference_required_scale": (
                    None if amplitude_reference is None else float(amplitude_reference["required_scale"])
                ),
                "amplitude_reference_applied_scale": (
                    None if amplitude_reference is None else float(amplitude_reference["applied_scale"])
                ),
                "amplitude_reference_max_scale": (
                    None if amplitude_reference is None else float(amplitude_reference["max_scale_factor"])
                ),
                "amplitude_reference_scale_clipped": (
                    None if amplitude_reference is None else bool(amplitude_reference["scale_clipped"])
                ),
                "init_peak_clamped_to_measurement": False,
                "psf_convolved_model_peak": qc_source.get("psf_convolved_model_peak"),
                "peak_noise_sigma": qc_source.get("peak_noise_sigma"),
                "peak_deficit_sigma": qc_source.get("peak_deficit_sigma"),
                "peak_qc_sigma_threshold": float(peak_qc_sigma_threshold),
                "peak_qc_passed": qc_source.get("peak_qc_passed"),
                "fallback_reason": None if raw_candidate is not None else compact.get("fallback_reason"),
                "mge_rejection_reason": compact.get("mge_rejection_reason"),
                "optimizer_status": qc_source.get("optimizer_status", compact.get("optimizer_status")),
                "optimizer_success": qc_source.get("optimizer_success", compact.get("optimizer_success")),
                "optimizer_message": qc_source.get("optimizer_message", compact.get("optimizer_message")),
                "optimizer_nfev": qc_source.get("optimizer_nfev", compact.get("optimizer_nfev")),
                "optimizer_maxiter": qc_source.get("optimizer_maxiter", compact.get("optimizer_maxiter")),
                "optimizer_restart_agreement": qc_source.get("optimizer_restart_agreement"),
                "optimizer_restart_geometry_agreement": qc_source.get("optimizer_restart_geometry_agreement"),
                "optimizer_restart_relative_chi2_difference": qc_source.get("optimizer_restart_relative_chi2_difference"),
                "optimizer_restart_center_difference_pixels": qc_source.get("optimizer_restart_center_difference_pixels"),
                "optimizer_restart_q_difference": qc_source.get("optimizer_restart_q_difference"),
                "optimizer_restart_pa_difference_degrees": qc_source.get("optimizer_restart_pa_difference_degrees"),
            }
            if isinstance(qc_source, dict) and qc_source.get("axis_ratio") is not None:
                summary.update(
                    {
                        "axis_ratio": float(qc_source["axis_ratio"]),
                        "angle_degrees": float(qc_source["angle_degrees"]),
                        "chi2_per_pixel": float(qc_source["chi2_per_pixel"]),
                        "reference_center_yx": tuple(qc_source["reference_center_yx"]),
                        "center_yx": tuple(qc_source["center_yx"]),
                        "center_shift_pixels": float(qc_source["center_shift_pixels"]),
                        "fit_radius_pixels": float(qc_source["fit_radius_pixels"]),
                        "num_gaussians": int(qc_source["num_gaussians"]),
                        "sigma_min_pixels": float(qc_source["sigma_min_pixels"]),
                        "sigma_max_pixels": qc_source["sigma_max_pixels"],
                        "resolved_sigma_max_pixels": float(qc_source["resolved_sigma_max_pixels"]),
                    }
                )
            else:
                summary.update(
                    {
                        "axis_ratio": None,
                        "angle_degrees": None,
                        "chi2_per_pixel": None,
                        "reference_center_yx": None,
                        "center_yx": None,
                        "center_shift_pixels": None,
                        "fit_radius_pixels": None,
                        "num_gaussians": None,
                        "sigma_min_pixels": None,
                        "sigma_max_pixels": None,
                        "resolved_sigma_max_pixels": None,
                    }
                )
            summaries.append(summary)
            processed = sample_index + 1
            if processed == 1 or processed == int(batch_size) or processed % progress_every == 0:
                print(
                    "[lens-light MGE] progress "
                    f"processed={processed}/{int(batch_size)} memory_hits={memory_hits} "
                    f"persistent_hits={persistent_hits} indexed_hits={indexed_hits} "
                    f"content_hits={content_hits} fits={fit_count} "
                    f"last_action={action} elapsed_s={time.monotonic() - progress_started:.1f}",
                    flush=True,
                )
        amp_ref = self._amp_ref_like_for_component("lens_light", ref_like)
        peak_batch = torch.as_tensor(
            peak_values,
            dtype=amp_ref.dtype,
            device=amp_ref.device,
        ).view(int(batch_size), 1, 1, 1)
        measurement_peak_batch = torch.as_tensor(
            measurement_peak_values,
            dtype=amp_ref.dtype,
            device=amp_ref.device,
        ).view(int(batch_size), 1, 1, 1)
        self._lens_light_mge_cache = {
            "peak_tensor": peak_batch.detach(),
            "measurement_peak_tensor": measurement_peak_batch.detach(),
            "summaries": summaries,
            "diagnostics": diagnostics,
            "cache_keys": cache_keys,
        }
        method_counts = {}
        for summary in summaries:
            method = str(summary["amplitude_init_method"])
            method_counts[method] = int(method_counts.get(method, 0)) + 1
        reference_clipped = sum(
            1 for summary in summaries if bool(summary.get("amplitude_reference_scale_clipped", False))
        )
        peak_qc_failed = sum(
            1 for summary in summaries if summary.get("peak_qc_passed") is False
        )
        print(
            "[lens-light MGE] "
            f"batch={int(batch_size)} unique={len(set(cache_keys))} "
            f"cache_hits={batch_hits} cache_misses={batch_misses} "
            f"memory_hits={memory_hits} persistent_hits={persistent_hits} "
            f"indexed_hits={indexed_hits} content_hits={content_hits} "
            f"indexed_key_mismatches={indexed_key_mismatches} fits={fit_count} "
            f"methods={method_counts} peak_qc_failed={peak_qc_failed} "
            f"reference_clipped={reference_clipped} "
            f"persistent_entries={len(fit_cache)}",
            flush=True,
        )
        return peak_batch

    def precompute_lens_light_mge_caches(self, measurement):
        """Populate regularizer and amplitude MGE caches for one prepared batch.

        This intentionally calls the same maintained fitting code used lazily
        during inference.  No diffusion model or sampler is required.
        """
        ref = torch.as_tensor(measurement, device=self.device)
        if ref.ndim != 4:
            raise ValueError(
                f"MGE precompute expects [B,C,H,W] measurement, got {tuple(ref.shape)}"
            )
        regularizer_profile = self.prepare_lens_light_regularizer_mge_profile(ref)

        amplitude_summaries = []
        lens_cfg = getattr(self, "lens_light_amplitude", None)
        init_mode = str(getattr(getattr(lens_cfg, "init", None), "mode", "")).strip().lower()
        if init_mode == "mge":
            self._lens_light_mge_initial_value(
                int(ref.shape[0]), ref[:, :1], ref
            )
            amplitude_summaries = list(
                (getattr(self, "_lens_light_mge_cache", None) or {}).get("summaries", [])
            )

        return {
            "regularizer_prepared": regularizer_profile is not None,
            "regularizer_cache": dict(
                getattr(self, "_lens_light_regularizer_mge_cache_summary", None) or {}
            ),
            "amplitude_summaries": amplitude_summaries,
        }

    def _source_arc_intensity_bounds(self, y_obs, *, comps=None, arc_mask_override=None):
        spec = self.source_amplitude
        bounds = spec.bounds
        if bounds is None or str(bounds.mode).lower() != "arc_intensity_relative":
            raise RuntimeError("source arc-intensity bounds requested without matching configuration")
        if spec.parameterization != "shared_scalar":
            raise RuntimeError("arc_intensity_relative currently requires source parameterization='shared_scalar'")
        if int(y_obs.shape[1]) != 1:
            raise RuntimeError("arc_intensity_relative currently requires a single-band measurement")

        cache = getattr(self, "_source_amplitude_reference_cache", None)
        if arc_mask_override is None and cache is not None and int(cache.get("batch_size", -1)) == int(y_obs.shape[0]):
            lo = cache["lower"].to(dtype=y_obs.dtype, device=y_obs.device)
            hi = cache["upper"].to(dtype=y_obs.dtype, device=y_obs.device)
            return lo, hi

        if arc_mask_override is None:
            mask_cfg_outer = self._amp_fit_mask_cfg("source")
            if self._normalize_mask_mode(mask_cfg_outer.get("mode")) != "arc":
                raise RuntimeError(
                    "arc_intensity_relative source bounds require amplitudes.source.fit_mask.mode='arc'"
                )
            arc_cfg = self._amp_fit_arc_mask_cfg("source")
            arc_type = str(arc_cfg.get("arc_mask_type", "") or "").strip().lower()
            if arc_type == "current_lensed_source_pixels":
                raise RuntimeError(
                    "arc_intensity_relative source bounds require a fixed/materialized arc mask; "
                    "current_lensed_source_pixels is state-dependent"
                )
            arc_mask = self._arc_mask_from_config(arc_cfg, y_obs, comps=comps, invert=False)
        else:
            arc_mask = torch.as_tensor(arc_mask_override, device=y_obs.device)
            while arc_mask.ndim < 4:
                arc_mask = arc_mask.unsqueeze(0)
            if tuple(arc_mask.shape[-2:]) != tuple(y_obs.shape[-2:]):
                raise ValueError(
                    "arc_mask_override spatial shape does not match measurement: "
                    f"{tuple(arc_mask.shape[-2:])} != {tuple(y_obs.shape[-2:])}"
                )
            if int(arc_mask.shape[0]) == 1 and int(y_obs.shape[0]) > 1:
                arc_mask = arc_mask.expand(int(y_obs.shape[0]), *arc_mask.shape[1:])
            if int(arc_mask.shape[0]) != int(y_obs.shape[0]):
                raise ValueError("arc_mask_override batch size does not match measurement")
            if int(arc_mask.shape[1]) == 1 and int(y_obs.shape[1]) > 1:
                arc_mask = arc_mask.expand(int(y_obs.shape[0]), int(y_obs.shape[1]), *arc_mask.shape[-2:])
            if int(arc_mask.shape[1]) != int(y_obs.shape[1]):
                raise ValueError("arc_mask_override channel count does not match measurement")
            arc_mask = (arc_mask > 0).to(dtype=y_obs.dtype)

        detector_valid = getattr(self, "detector_valid_pixel_mask", None)
        if detector_valid is not None:
            valid_mask = self._slice_amplitude_image_like(
                detector_valid, y_obs, name="detector_valid_pixel_mask", dtype=torch.bool
            )
        else:
            valid_mask = self._hard_valid_mask_like(y_obs).to(dtype=torch.bool)

        batch_size = int(y_obs.shape[0])
        results = []
        for sample_index in range(batch_size):
            result = resolve_arc_intensity_source_amplitude_reference(
                measurement_2d=y_obs[sample_index, 0].detach().cpu(),
                arc_mask_2d=arc_mask[sample_index, 0].detach().cpu(),
                valid_mask_2d=valid_mask[sample_index, 0].detach().cpu(),
                intensity_percentile=float(bounds.intensity_percentile),
                assumed_source_fraction=float(bounds.assumed_source_fraction),
                lower_factor=float(bounds.lower_factor),
                upper_factor=float(bounds.upper_factor),
                support_min=float(bounds.support_min),
                support_max=float(bounds.support_max),
            )
            results.append(result)

        lo = torch.as_tensor(
            [r.lower for r in results], dtype=y_obs.dtype, device=y_obs.device
        ).view(batch_size, 1, 1, 1)
        hi = torch.as_tensor(
            [r.upper for r in results], dtype=y_obs.dtype, device=y_obs.device
        ).view(batch_size, 1, 1, 1)
        payload = {
            "batch_size": batch_size,
            "lower": lo.detach(),
            "upper": hi.detach(),
            "results": [
                {
                    "reference": r.reference,
                    "lower": r.lower,
                    "upper": r.upper,
                    "arc_intensity": r.arc_intensity,
                    "intensity_percentile": r.intensity_percentile,
                    "assumed_source_fraction": r.assumed_source_fraction,
                    "selected_pixel_count": r.selected_pixel_count,
                    "support_min": r.support_min,
                    "support_max": r.support_max,
                }
                for r in results
            ],
        }
        self._source_amplitude_reference_last_payload = payload
        if arc_mask_override is None:
            self._source_amplitude_reference_cache = payload
        return lo, hi

    def resolve_source_amplitude_bounds_from_measurement(self, measurement, *, arc_mask=None):
        """Public validation hook for maintained measurement+arc-mask source bounds."""
        ref = torch.as_tensor(measurement, device=self.device)
        if ref.ndim != 4:
            raise ValueError("measurement must have shape [B,C,H,W]")
        self.set_amp_observation(ref, reset_cached=True)
        lo, hi = self._source_arc_intensity_bounds(ref, arc_mask_override=arc_mask)
        return {
            "lower": lo.detach().clone(),
            "upper": hi.detach().clone(),
            "summaries": list((getattr(self, "_source_amplitude_reference_last_payload", None) or {}).get("results", [])),
        }

    def _amp_initial_value(self, name, batch_size, ref_like, y_obs=None, *, comps=None):
        spec = self._amp_component_config(name)
        amp_ref = self._amp_ref_like_for_component(name, ref_like)
        if spec.is_absorbed:
            return torch.ones((batch_size, amp_ref.shape[1], 1, 1), dtype=amp_ref.dtype, device=amp_ref.device)

        init = self._amp_init_config_for_component(name)
        if init.mode == "constant":
            return self._broadcast_batch_scalar(init.value, batch_size, amp_ref, default=1.0)

        if init.mode == "lower_bound":
            bounds = spec.bounds
            if bounds is None:
                raise RuntimeError(
                    f"task.operator.amplitudes.{spec.name}.init.mode='lower_bound' requires bounds"
                )
            bounds_mode = str(bounds.mode).lower()
            if bounds_mode == "absolute":
                if spec.parameterization == "per_source_plane_scalar":
                    return self._per_source_plane_values_tensor(
                        bounds.minimum,
                        amp_ref,
                        context=f"task.operator.amplitudes.{spec.name}.bounds.min",
                    )
                return self._broadcast_batch_scalar(bounds.minimum, batch_size, amp_ref, default=1.0)
            if bounds_mode == "arc_intensity_relative" and self._amp_component_name(name) == "source":
                ref_obs = y_obs
                if ref_obs is None:
                    ref_obs = getattr(self, "_amp_reference_y_obs", None)
                if ref_obs is None:
                    raise ValueError(
                        "source init.mode='lower_bound' with arc_intensity_relative requires the current measurement"
                    )
                lo, _ = self._source_arc_intensity_bounds(ref_obs, comps=comps)
                return lo.to(dtype=amp_ref.dtype, device=amp_ref.device)
            raise RuntimeError(
                f"task.operator.amplitudes.{spec.name}.init.mode='lower_bound' does not support bounds.mode={bounds_mode!r}"
            )

        if init.mode == "per_band":
            return self._per_band_values_tensor(
                init.values,
                amp_ref,
                context=f"task.operator.amplitudes.{spec.name}.init",
            )

        if init.mode == "per_source_plane":
            return self._per_source_plane_values_tensor(
                init.values,
                amp_ref,
                context=f"task.operator.amplitudes.{spec.name}.init",
            )

        if init.mode == "mge":
            ref_obs = y_obs
            if ref_obs is None:
                ref_obs = getattr(self, "_amp_reference_y_obs", None)
            if ref_obs is None:
                raise ValueError(
                    "task.operator.amplitudes.lens_light.init.mode='mge' requires the current measurement. "
                    "Pass y_obs or call operator.set_amp_observation(y_obs) at the start of the batch."
                )
            if self._amp_component_name(name) == "lens_light" and self.source_planes_enabled:
                ref_obs = self._source_plane_lens_light_amplitude_observation(
                    ref_obs, batch_size, ref_like
                )
            else:
                ref_obs = ref_obs.to(dtype=ref_like.dtype, device=ref_like.device)
            return self._lens_light_mge_initial_value(batch_size, ref_like, ref_obs)

        if init.mode in {"auto", "auto_per_band"}:
            ref_obs = y_obs
            if ref_obs is None:
                ref_obs = getattr(self, "_amp_reference_y_obs", None)
            if ref_obs is None:
                raise ValueError(
                    f"task.operator.amplitudes.{spec.name}.init.mode={init.mode!r} requires the current measurement. "
                    "Pass y_obs to operator.forward/loss or call operator.set_amp_observation(y_obs) "
                    "at the start of the batch."
                )
            if self._amp_component_name(name) == "lens_light" and self.source_planes_enabled:
                ref_obs = self._source_plane_lens_light_amplitude_observation(
                    ref_obs, batch_size, ref_like
                )
            else:
                ref_obs = ref_obs.to(dtype=ref_like.dtype, device=ref_like.device)
            peak_center_mode, peak_center_x, peak_center_y = self._measurement_peak_center_args(ref_obs)
            peak = measurement_peak(
                ref_obs,
                mode=self.measurement_peak_mode,
                center_mode=peak_center_mode,
                center_x=peak_center_x,
                center_y=peak_center_y,
                radius_pixels=self.measurement_peak_radius_pixels,
                radius_arcsec=self.measurement_peak_radius_arcsec,
                image_fov=self.image_fov,
                positive_only=self.measurement_peak_positive_only,
                floor=self.measurement_peak_floor,
                keepdim=True,
            )
            if init.mode == "auto":
                return self._collapse_amp_channels(name, peak, ref_obs, step=self._amp_current_step)
            return self._broadcast_batch_scalar(peak, batch_size, amp_ref, default=1.0)

        raise ValueError(f"Unsupported amplitude init mode {init.mode!r} for component {spec.name!r}")

    def _amp_default(self, name, batch_size, ref_like, y_obs=None, *, comps=None):
        release_amp = getattr(self, "_lens_light_release_amplitude", None)
        if self._amp_component_name(name) == "lens_light" and release_amp is not None:
            amp_ref = self._amp_ref_like_for_component(name, ref_like)
            return self._broadcast_batch_scalar(
                release_amp.detach().to(device=ref_like.device, dtype=ref_like.dtype),
                batch_size,
                amp_ref,
                default=1.0,
            )
        policy = self._amp_stage_policy(name)
        if policy is not None:
            if policy.initial_value == "previous_stage":
                return self._previous_stage_amp_value(name, batch_size, ref_like)
            if policy.initial_value == "config":
                last = self._last_amp_for_component(name)
                if last is not None and policy.fit_policy != "frozen":
                    try:
                        amp_ref = self._amp_ref_like_for_component(name, ref_like)
                        return self._broadcast_batch_scalar(
                            last.detach().to(device=ref_like.device, dtype=ref_like.dtype),
                            batch_size,
                            amp_ref,
                            default=1.0,
                        )
                    except ValueError as exc:
                        raise RuntimeError(
                            f"Cached amplitude tensor for task.operator.amplitudes.{self._amp_component_name(name)} is not "
                            "broadcastable to the current batch."
                        ) from exc
                return self._amp_initial_value(name, batch_size, ref_like, y_obs=y_obs, comps=comps)
            raise ValueError(f"Unsupported amplitude initial_value {policy.initial_value!r}")

        amp_ref = self._amp_ref_like_for_component(name, ref_like)
        last = self._last_amp_for_component(name)
        if last is not None:
            try:
                return self._broadcast_batch_scalar(
                    last.detach().to(device=ref_like.device, dtype=ref_like.dtype),
                    batch_size,
                    amp_ref,
                    default=1.0,
                )
            except ValueError:
                pass
        return self._amp_initial_value(name, batch_size, ref_like, y_obs=y_obs, comps=comps)

    def _amp_fixed_value(self, name, batch_size, ref_like, default_tensor=None):
        amp_ref = self._amp_ref_like_for_component(name, ref_like)
        if default_tensor is not None:
            return self._broadcast_batch_scalar(default_tensor, batch_size, amp_ref, default=1.0)
        return self._amp_default(name, batch_size, ref_like)

    def _amp_component_bounds(self, name, y_obs, *, comps=None, ref_like=None):
        spec = self._amp_component_config(name)
        B = int(y_obs.shape[0])
        amp_ref_input = y_obs if ref_like is None else ref_like
        if spec.is_absorbed:
            fixed = self._amp_initial_value(name, B, amp_ref_input, y_obs=y_obs, comps=comps)
            return fixed, fixed
        bounds = spec.bounds
        if bounds is None:
            raise ValueError(f"task.operator.amplitudes.{name}.bounds is required when mode='fit'")
        if bounds.mode == "absolute":
            amp_ref = self._amp_ref_like_for_component(name, amp_ref_input)
            lo = self._broadcast_batch_scalar(bounds.minimum, B, amp_ref, default=0.0)
            hi = self._broadcast_batch_scalar(bounds.maximum, B, amp_ref, default=1.0e6)
        elif bounds.mode == "init_relative":
            init = self._amp_initial_value(name, B, amp_ref_input, y_obs=y_obs, comps=comps)
            lo = init * float(bounds.lower_factor)
            hi = init * float(bounds.upper_factor)
        elif bounds.mode == "arc_intensity_relative":
            if self._amp_component_name(name) != "source":
                raise ValueError("bounds.mode='arc_intensity_relative' is only supported for source")
            lo, hi = self._source_arc_intensity_bounds(y_obs, comps=comps)
        elif bounds.mode == "mge_relative":
            if self._amp_component_name(name) != "lens_light":
                raise ValueError("bounds.mode='mge_relative' is only supported for lens_light")
            init = self._amp_initial_value(name, B, y_obs, y_obs=y_obs, comps=comps)
            cache = getattr(self, "_lens_light_mge_cache", None)
            if cache is None:
                raise RuntimeError("MGE amplitude bounds require a completed deterministic MGE fit")
            summaries = list(cache.get("summaries", []))
            diagnostics = list(cache.get("diagnostics", []))
            if len(summaries) != B:
                raise RuntimeError(
                    "MGE amplitude cache does not match the current batch: "
                    f"{len(summaries)} summaries for B={B}"
                )
            if diagnostics and len(diagnostics) != B:
                raise RuntimeError(
                    "MGE diagnostic cache does not match the current batch: "
                    f"{len(diagnostics)} diagnostics for B={B}"
                )

            intervals = []
            setups = []
            for sample_index, summary in enumerate(summaries):
                method = str(summary.get("amplitude_init_method", "mge_converged"))
                if method == "measurement_peak_fallback":
                    floor_factor = bounds.measurement_upper_floor_factor
                    if floor_factor is None:
                        raise RuntimeError(
                            "measurement-peak MGE fallback requires bounds.measurement_upper_floor_factor"
                        )
                    measurement_peak_value = float(summary["measurement_peak"])
                    upper = float(floor_factor) * measurement_peak_value
                    if not (
                        np.isfinite(measurement_peak_value)
                        and measurement_peak_value > 0.0
                        and np.isfinite(upper)
                        and upper > measurement_peak_value
                    ):
                        raise RuntimeError(
                            "Invalid measurement-peak fallback interval for lens-light amplitude: "
                            f"lower/init={measurement_peak_value}, upper={upper}"
                        )
                    interval = {
                        "lower": measurement_peak_value,
                        "init": measurement_peak_value,
                        "upper": upper,
                        "measurement_peak": measurement_peak_value,
                        "mge_peak": None,
                        "upper_factor": float(bounds.upper_factor),
                        "measurement_upper_floor_factor": float(floor_factor),
                        "measurement_upper_floor": upper,
                        "upper_source": "measurement_upper_floor",
                    }
                else:
                    interval = resolve_mge_amplitude_interval(
                        measurement_peak=summary["measurement_peak"],
                        mge_peak=summary["mge_peak"],
                        amplitude_reference=summary.get("amplitude_reference"),
                        upper_factor=float(bounds.upper_factor),
                        measurement_upper_floor_factor=bounds.measurement_upper_floor_factor,
                    )
                intervals.append(interval)

                setup = {
                    "mode": "mge_relative",
                    "sample_index": int(sample_index),
                    "cache_key": str(summary["cache_key"]),
                    "cache_hit": bool(summary["cache_hit"]),
                    "persistent_cache_hit": bool(summary.get("persistent_cache_hit", False)),
                    "amplitude_init_method": method,
                    "fallback_reason": summary.get("fallback_reason"),
                    "mge_rejection_reason": summary.get("mge_rejection_reason"),
                    "optimizer_status": summary.get("optimizer_status"),
                    "optimizer_success": summary.get("optimizer_success"),
                    "optimizer_message": summary.get("optimizer_message"),
                    "optimizer_nfev": summary.get("optimizer_nfev"),
                    "optimizer_maxiter": summary.get("optimizer_maxiter"),
                    "optimizer_restart_agreement": summary.get("optimizer_restart_agreement"),
                    **{key: summary.get(key) for key in (
                        "optimizer_restart_acceptance", "optimizer_restart_objective_agreement",
                        "optimizer_restart_amplitude_relative_tolerance",
                        "optimizer_restart_amplitude_peak_relative_difference",
                        "optimizer_restart_psf_correction_relative_difference",
                        "optimizer_restart_amplitude_agreement")},
                    "optimizer_restart_geometry_agreement": summary.get(
                        "optimizer_restart_geometry_agreement"
                    ),
                    "optimizer_restart_relative_chi2_difference": summary.get(
                        "optimizer_restart_relative_chi2_difference"
                    ),
                    "optimizer_restart_center_difference_pixels": summary.get(
                        "optimizer_restart_center_difference_pixels"
                    ),
                    "optimizer_restart_q_difference": summary.get("optimizer_restart_q_difference"),
                    "optimizer_restart_pa_difference_degrees": summary.get(
                        "optimizer_restart_pa_difference_degrees"
                    ),
                    "psf_convolved_model_peak": summary.get("psf_convolved_model_peak"),
                    "peak_noise_sigma": summary.get("peak_noise_sigma"),
                    "peak_deficit_sigma": summary.get("peak_deficit_sigma"),
                    "peak_qc_sigma_threshold": summary.get("peak_qc_sigma_threshold"),
                    "peak_qc_passed": summary.get("peak_qc_passed"),
                    "amplitude_reference_policy": summary.get("amplitude_reference_policy"),
                    "amplitude_reference": summary.get("amplitude_reference"),
                    "amplitude_reference_raw_requested_scale": summary.get(
                        "amplitude_reference_raw_requested_scale"
                    ),
                    "amplitude_reference_required_scale": summary.get(
                        "amplitude_reference_required_scale"
                    ),
                    "amplitude_reference_applied_scale": summary.get(
                        "amplitude_reference_applied_scale"
                    ),
                    "amplitude_reference_max_scale": summary.get(
                        "amplitude_reference_max_scale"
                    ),
                    "amplitude_reference_scale_clipped": summary.get(
                        "amplitude_reference_scale_clipped"
                    ),
                    "init_peak_clamped_to_measurement": bool(
                        summary.get("init_peak_clamped_to_measurement", False)
                    ),
                    "lower": float(interval["lower"]),
                    "init": float(interval["init"]),
                    "upper": float(interval["upper"]),
                    "lower_source": str(interval.get("lower_source", "measurement_peak")),
                    "init_source": (
                        "measurement_peak_fallback"
                        if method == "measurement_peak_fallback"
                        else "mge_amplitude_reference"
                    ),
                    "upper_source": str(interval["upper_source"]),
                    "measurement_peak": float(interval["measurement_peak"]),
                    "mge_peak": (
                        None if interval["mge_peak"] is None else float(interval["mge_peak"])
                    ),
                    "upper_factor": float(interval["upper_factor"]),
                    "measurement_upper_floor_factor": interval["measurement_upper_floor_factor"],
                    "measurement_upper_floor": interval["measurement_upper_floor"],
                }
                if method != "measurement_peak_fallback":
                    setup.update(
                        {
                            "mge_axis_ratio": float(summary["axis_ratio"]),
                            "mge_angle_degrees": float(summary["angle_degrees"]),
                            "mge_chi2_per_pixel": float(summary["chi2_per_pixel"]),
                            "mge_reference_center_yx": tuple(summary["reference_center_yx"]),
                            "mge_center_yx": tuple(summary["center_yx"]),
                            "mge_center_shift_pixels": float(summary["center_shift_pixels"]),
                            "mge_fit_radius_pixels": float(summary["fit_radius_pixels"]),
                            "mge_num_gaussians": int(summary["num_gaussians"]),
                            "mge_sigma_min_pixels": float(summary["sigma_min_pixels"]),
                            "mge_sigma_max_pixels": summary["sigma_max_pixels"],
                            "mge_resolved_sigma_max_pixels": float(summary["resolved_sigma_max_pixels"]),
                        }
                    )
                setups.append(setup)

            lo = torch.as_tensor(
                [interval["lower"] for interval in intervals],
                dtype=init.dtype,
                device=init.device,
            ).view(B, 1, 1, 1).expand_as(init).clone()
            hi = torch.as_tensor(
                [interval["upper"] for interval in intervals],
                dtype=init.dtype,
                device=init.device,
            ).view(B, 1, 1, 1).expand_as(init).clone()
            expected_init = torch.as_tensor(
                [interval["init"] for interval in intervals],
                dtype=init.dtype,
                device=init.device,
            ).view(B, 1, 1, 1).expand_as(init)
            if not torch.allclose(init, expected_init, rtol=1.0e-6, atol=1.0e-7):
                raise RuntimeError(
                    "MGE initializer tensor is inconsistent with the per-sample interval cache"
                )

            cache["intervals"] = intervals
            cache["setups"] = setups
            unique_indices = []
            seen_keys = set()
            for sample_index, setup in enumerate(setups):
                cache_key = setup["cache_key"]
                if cache_key in seen_keys:
                    continue
                seen_keys.add(cache_key)
                unique_indices.append(sample_index)
            multiple_measurements = len(unique_indices) > 1
            for sample_index in unique_indices:
                diagnostic = diagnostics[sample_index] if diagnostics else None
                self._save_lens_light_amplitude_setup_diagnostic(
                    setups[sample_index],
                    diagnostic=diagnostic,
                    sample_index=sample_index,
                    multiple_measurements=multiple_measurements,
                )
                if diagnostics:
                    diagnostics[sample_index] = None
            cache["diagnostics"] = diagnostics
        else:
            raise ValueError(f"Unsupported amplitude bounds mode {bounds.mode!r} for {name!r}")
        lo = lo.to(dtype=y_obs.dtype, device=y_obs.device).view(B, -1, 1, 1)
        hi = hi.to(dtype=y_obs.dtype, device=y_obs.device).view(B, -1, 1, 1)
        if torch.any(lo > hi):
            raise ValueError(f"Amplitude lower bound exceeds upper bound for {name!r}")
        return lo, hi

    def _amp_chi2_from_sums(self, a, b, sKK, sLL, sKL, sKY, sLY, sYY, ridge):
        return (
            sYY
            - 2.0 * a * sKY
            - 2.0 * b * sLY
            + a * a * sKK
            + 2.0 * a * b * sKL
            + b * b * sLL
            + float(ridge) * (a * a + b * b)
        )

    @staticmethod
    def _bound_tensor(x, lo, hi):
        return torch.max(torch.min(x, hi), lo)

    def _set_amp_unclipped_solution(self, a, b):
        self._amp_unclipped_a = None if a is None else a.detach()
        self._amp_unclipped_b = None if b is None else b.detach()

    def _solve_amplitudes(self, source_basis, light_basis, y_obs, *, comps=None, region_balanced=False, **kwargs):
        if light_basis is None:
            raise ValueError("lens-light amplitude fitting requires a lens_light component")
        B, C = y_obs.shape[:2]
        eps = float(self.amplitude_fitting.eps)
        ridge = float(self.amplitude_fitting.ridge)
        fit_target_mode = str(self.lens_light_amplitude.fit_target_mode).lower()

        default_a = self._amp_default("source", B, y_obs, y_obs=y_obs, comps=comps)
        default_b = self._amp_default("lens_light", B, y_obs, y_obs=y_obs, comps=comps)

        fix_a = self._is_amp_fixed_for_call("source", kwargs)
        fix_b = self._is_amp_fixed_for_call("lens_light", kwargs)
        a_fixed = self._amp_fixed_value("source", B, y_obs, default_tensor=default_a)
        b_fixed = self._amp_fixed_value("lens_light", B, y_obs, default_tensor=default_b)

        a_min_4d, b_min_4d, a_max_4d, b_max_4d = self._amp_bounds_4d(y_obs, comps=comps)
        a_min = a_min_4d.view(B, -1, 1)
        b_min = b_min_4d.view(B, -1, 1)
        a_max = a_max_4d.view(B, -1, 1)
        b_max = b_max_4d.view(B, -1, 1)

        joint_param = self._joint_amp_parameterization()

        if region_balanced:
            if fit_target_mode != "observation_minus_source":
                raise ValueError(
                    "region-balanced joint amplitude fitting requires "
                    "lens_light.fit_target_mode='observation_minus_source'"
                )
            weight_source = self._amp_weight_map(y_obs, comps=comps, variable="source")
            weight_light = self._amp_weight_map(y_obs, comps=comps, variable="lens_light")

            if self.amplitude_fitting.region_normalization == "inverse_variance_weight_sum":
                def _normalize_region_weight(weight, parameterization, scale):
                    denom = self._amp_reduce_pixels(weight, parameterization=parameterization)
                    if parameterization == "shared_scalar":
                        denom = denom.view(B, 1, 1, 1)
                    else:
                        denom = denom.view(B, C, 1, 1)
                    return float(scale) * weight / torch.clamp(denom, min=eps)

                weight_source = _normalize_region_weight(
                    weight_source, joint_param, self.amplitude_fitting.source_region_weight
                )
                weight_light = _normalize_region_weight(
                    weight_light, joint_param, self.amplitude_fitting.lens_light_region_weight
                )
            elif self.amplitude_fitting.region_normalization == "none":
                weight_source = float(self.amplitude_fitting.source_region_weight) * weight_source
                weight_light = float(self.amplitude_fitting.lens_light_region_weight) * weight_light
            else:  # pragma: no cover - parser enforces this.
                raise ValueError(
                    f"Unsupported amplitude region normalization {self.amplitude_fitting.region_normalization!r}"
                )

            sums_source = self._weighted_amp_sums(
                source_basis, light_basis, y_obs, weight_source, parameterization=joint_param
            )
            sums_light = self._weighted_amp_sums(
                source_basis, light_basis, y_obs, weight_light, parameterization=joint_param
            )
            sums = {
                key: sums_source[key] + sums_light[key]
                for key in ("sKK", "sLL", "sKL", "sKY", "sLY", "sYY")
            }

            a_def = self._bound_tensor(default_a.view(B, -1, 1), a_min, a_max)
            b_def = self._bound_tensor(default_b.view(B, -1, 1), b_min, b_max)
            a_fix = self._bound_tensor(a_fixed.view(B, -1, 1), a_min, a_max)
            b_fix = self._bound_tensor(b_fixed.view(B, -1, 1), b_min, b_max)
            aa = sums["sKK"] + ridge
            bb = sums["sLL"] + ridge
            ab = sums["sKL"]
            ay = sums["sKY"]
            by = sums["sLY"]
            denom_a = torch.clamp(aa, min=eps)
            denom_b = torch.clamp(bb, min=eps)

            if fix_a and fix_b:
                a_unc, b_unc = a_fix, b_fix
                a, b = a_fix, b_fix
            elif fix_a:
                a_unc = a_fix
                b_unc = (by - a_fix * ab) / denom_b
                a = a_fix
                b = self._bound_tensor(b_unc, b_min, b_max)
            elif fix_b:
                b_unc = b_fix
                a_unc = (ay - b_fix * ab) / denom_a
                b = b_fix
                a = self._bound_tensor(a_unc, a_min, a_max)
            else:
                det = aa * bb - ab * ab
                safe = det.abs() > eps
                det_safe = torch.where(det >= 0, det.clamp_min(eps), det.clamp_max(-eps))
                a_unc = torch.where(safe, (ay * bb - ab * by) / det_safe, a_def)
                b_unc = torch.where(safe, (aa * by - ab * ay) / det_safe, b_def)
                candidates = [(self._bound_tensor(a_unc, a_min, a_max), self._bound_tensor(b_unc, b_min, b_max))]
                candidates.extend([(a_min, b_min), (a_min, b_max), (a_max, b_min), (a_max, b_max)])
                for a_edge in (a_min, a_max):
                    candidates.append((a_edge, self._bound_tensor((by - a_edge * ab) / denom_b, b_min, b_max)))
                for b_edge in (b_min, b_max):
                    candidates.append((self._bound_tensor((ay - b_edge * ab) / denom_a, a_min, a_max), b_edge))
                best_a, best_b = candidates[0]
                best_obj = self._amp_chi2_from_sums(
                    best_a, best_b, sums["sKK"], sums["sLL"], sums["sKL"],
                    sums["sKY"], sums["sLY"], sums["sYY"], ridge
                )
                for cand_a, cand_b in candidates[1:]:
                    obj = self._amp_chi2_from_sums(
                        cand_a, cand_b, sums["sKK"], sums["sLL"], sums["sKL"],
                        sums["sKY"], sums["sLY"], sums["sYY"], ridge
                    )
                    take = obj < best_obj
                    best_a = torch.where(take, cand_a, best_a)
                    best_b = torch.where(take, cand_b, best_b)
                    best_obj = torch.where(take, obj, best_obj)
                a, b = best_a, best_b

            self._set_amp_unclipped_solution(
                a_unc.view(B, -1, 1, 1),
                b_unc.view(B, -1, 1, 1),
            )
            return a.view(B, -1, 1, 1), b.view(B, -1, 1, 1)

        sums_joint = self._weighted_amp_sums(
            source_basis,
            light_basis,
            y_obs,
            self._amp_weight_map(y_obs, comps=comps, variable="joint"),
            parameterization=joint_param,
        )
        sums_a = sums_joint if fix_a else self._weighted_amp_sums(
            source_basis,
            light_basis,
            y_obs,
            self._amp_weight_map(y_obs, comps=comps, variable="source"),
            parameterization=self.source_amplitude.parameterization,
        )
        sums_b = sums_joint if fix_b else self._weighted_amp_sums(
            source_basis,
            light_basis,
            y_obs,
            self._amp_weight_map(y_obs, comps=comps, variable="lens_light"),
            parameterization=self.lens_light_amplitude.parameterization,
        )

        a_def = self._bound_tensor(default_a.view(B, -1, 1), a_min, a_max)
        b_def = self._bound_tensor(default_b.view(B, -1, 1), b_min, b_max)
        a_fix = self._bound_tensor(a_fixed.view(B, -1, 1), a_min, a_max)
        b_fix = self._bound_tensor(b_fixed.view(B, -1, 1), b_min, b_max)
        denom_a = torch.clamp(sums_a["sKK"] + ridge, min=eps)
        denom_b = torch.clamp(sums_b["sLL"] + ridge, min=eps)

        if fit_target_mode == "observation":
            # The lens-light scalar is anchored to the observation itself on
            # its configured fit mask.  The full forward model still contains
            # source + lens light; only this scalar fitting row omits source.
            if fix_a and fix_b:
                a_unc, b_unc = a_fix, b_fix
                a, b = a_fix, b_fix
            elif fix_a:
                a_unc = a_fix
                b_unc = sums_b["sLY"] / denom_b
                a = a_fix
                b = self._bound_tensor(b_unc, b_min, b_max)
            elif fix_b:
                b_unc = b_fix
                a_unc = (sums_a["sKY"] - b_fix * sums_a["sKL"]) / denom_a
                b = b_fix
                a = self._bound_tensor(a_unc, a_min, a_max)
            else:
                b_unc = sums_b["sLY"] / denom_b
                b = self._bound_tensor(b_unc, b_min, b_max)
                a_unc = (sums_a["sKY"] - b * sums_a["sKL"]) / denom_a
                a = self._bound_tensor(a_unc, a_min, a_max)
            self._set_amp_unclipped_solution(
                a_unc.view(B, -1, 1, 1),
                b_unc.view(B, -1, 1, 1),
            )
            return a.view(B, -1, 1, 1), b.view(B, -1, 1, 1)

        if fit_target_mode != "observation_minus_source":  # pragma: no cover - parser enforces this.
            raise ValueError(f"Unsupported lens-light amplitude fit target {fit_target_mode!r}")

        if fix_a and fix_b:
            a_unc, b_unc = a_fix, b_fix
            a, b = a_fix, b_fix
        elif fix_a:
            a_unc = a_fix
            b_unc = (sums_b["sLY"] - a_fix * sums_b["sKL"]) / denom_b
            a = a_fix
            b = self._bound_tensor(b_unc, b_min, b_max)
        elif fix_b:
            b_unc = b_fix
            a_unc = (sums_a["sKY"] - b_fix * sums_a["sKL"]) / denom_a
            b = b_fix
            a = self._bound_tensor(a_unc, a_min, a_max)
        else:
            # Source and lens-light amplitudes may use different fit masks.
            # The source row is computed with the source fit mask and the
            # lens-light row with the lens-light fit mask.
            a_row_aa = sums_a["sKK"] + ridge
            a_row_ab = sums_a["sKL"]
            a_row_y = sums_a["sKY"]
            b_row_ba = sums_b["sKL"]
            b_row_bb = sums_b["sLL"] + ridge
            b_row_y = sums_b["sLY"]

            det = a_row_aa * b_row_bb - a_row_ab * b_row_ba
            safe = det.abs() > eps
            det_safe = torch.where(det >= 0, det.clamp_min(eps), det.clamp_max(-eps))
            a_unc = torch.where(safe, (a_row_y * b_row_bb - a_row_ab * b_row_y) / det_safe, a_def)
            b_unc = torch.where(safe, (a_row_aa * b_row_y - b_row_ba * a_row_y) / det_safe, b_def)

            candidates = [(self._bound_tensor(a_unc, a_min, a_max), self._bound_tensor(b_unc, b_min, b_max))]
            candidates.extend([(a_min, b_min), (a_min, b_max), (a_max, b_min), (a_max, b_max)])
            for a_edge in (a_min, a_max):
                b_edge = self._bound_tensor((b_row_y - a_edge * b_row_ba) / denom_b, b_min, b_max)
                candidates.append((a_edge, b_edge))
            for b_edge in (b_min, b_max):
                a_edge = self._bound_tensor((a_row_y - b_edge * a_row_ab) / denom_a, a_min, a_max)
                candidates.append((a_edge, b_edge))

            obj_sums = {
                key: sums_a[key] + sums_b[key]
                for key in ("sKK", "sLL", "sKL", "sKY", "sLY", "sYY")
            }

            best_a, best_b = candidates[0]
            best_obj = self._amp_chi2_from_sums(
                best_a,
                best_b,
                obj_sums["sKK"],
                obj_sums["sLL"],
                obj_sums["sKL"],
                obj_sums["sKY"],
                obj_sums["sLY"],
                obj_sums["sYY"],
                ridge,
            )
            for cand_a, cand_b in candidates[1:]:
                obj = self._amp_chi2_from_sums(
                    cand_a,
                    cand_b,
                    obj_sums["sKK"],
                    obj_sums["sLL"],
                    obj_sums["sKL"],
                    obj_sums["sKY"],
                    obj_sums["sLY"],
                    obj_sums["sYY"],
                    ridge,
                )
                take = obj < best_obj
                best_a = torch.where(take, cand_a, best_a)
                best_b = torch.where(take, cand_b, best_b)
                best_obj = torch.where(take, obj, best_obj)
            a, b = best_a, best_b

        self._set_amp_unclipped_solution(
            a_unc.view(B, -1, 1, 1),
            b_unc.view(B, -1, 1, 1),
        )
        return a.view(B, -1, 1, 1), b.view(B, -1, 1, 1)

    def _amp_bounds_4d(self, y_obs, *, comps=None):
        a_min, a_max = self._amp_component_bounds("source", y_obs, comps=comps)
        b_min, b_max = self._amp_component_bounds("lens_light", y_obs, comps=comps)
        return a_min, b_min, a_max, b_max

    def _record_amp_diagnostics(
        self,
        *,
        mode,
        a,
        b,
        a_ls,
        b_ls,
        old_a,
        old_b,
        fix_a,
        fix_b,
        a_min,
        b_min,
        a_max,
        b_max,
    ):
        self.last_amp_a = a.detach()
        self.last_amp_b = b.detach()
        self.last_amp_a_ls = None if a_ls is None else a_ls.detach()
        self.last_amp_b_ls = None if b_ls is None else b_ls.detach()
        self.last_amp_a_unclipped = None if self._amp_unclipped_a is None else self._amp_unclipped_a.detach()
        self.last_amp_b_unclipped = None if self._amp_unclipped_b is None else self._amp_unclipped_b.detach()
        self.last_amp_a_lower = a_min.detach()
        self.last_amp_a_upper = a_max.detach()
        self.last_amp_b_lower = b_min.detach()
        self.last_amp_b_upper = b_max.detach()
        self.last_amp_a_delta = (a.detach() - old_a.detach()) if old_a is not None else torch.zeros_like(a).detach()
        self.last_amp_b_delta = (b.detach() - old_b.detach()) if old_b is not None else torch.zeros_like(b).detach()
        self.last_amp_a_frozen = bool(fix_a)
        self.last_amp_b_frozen = bool(fix_b)
        self.last_amp_update_mode = str(mode)

    def _gradient_update_amplitudes(self, source_basis, light_basis, y_obs, *, comps=None, **kwargs):
        if light_basis is None:
            raise ValueError("lens-light amplitude fitting requires a lens_light component")
        B, C = y_obs.shape[:2]
        eps = float(self.amplitude_fitting.eps)
        ridge = float(self.amplitude_fitting.ridge)
        fix_a = self._is_amp_fixed_for_call("source", kwargs)
        fix_b = self._is_amp_fixed_for_call("lens_light", kwargs)

        default_a = self._amp_default("source", B, y_obs, y_obs=y_obs, comps=comps)
        default_b = self._amp_default("lens_light", B, y_obs, y_obs=y_obs, comps=comps)
        a_fixed = self._amp_fixed_value("source", B, y_obs, default_tensor=default_a)
        b_fixed = self._amp_fixed_value("lens_light", B, y_obs, default_tensor=default_b)
        a_min, b_min, a_max, b_max = self._amp_bounds_4d(y_obs, comps=comps)

        a = self._bound_tensor(default_a, a_min, a_max)
        b = self._bound_tensor(default_b, b_min, b_max)
        if fix_a:
            a = self._bound_tensor(a_fixed, a_min, a_max)
        if fix_b:
            b = self._bound_tensor(b_fixed, b_min, b_max)

        if not fix_a:
            w_a = self._amp_weight_map(y_obs, comps=comps, variable="source")
            resid_a = a * source_basis + b * light_basis - y_obs
            grad_a = 2.0 * self._amp_reduce_pixels(w_a * resid_a * source_basis, parameterization=self.source_amplitude.parameterization)
            grad_a = grad_a + 2.0 * ridge * a.flatten(2)
            denom_a = torch.clamp(
                self._amp_reduce_pixels(w_a * source_basis * source_basis, parameterization=self.source_amplitude.parameterization) + ridge,
                min=eps,
            )
            step_a = float(self.source_amplitude.lr)
            a = self._bound_tensor((a.flatten(2) - step_a * grad_a / denom_a).view(B, -1, 1, 1), a_min, a_max)

        if not fix_b:
            w_b = self._amp_weight_map(y_obs, comps=comps, variable="lens_light")
            if self.lens_light_amplitude.fit_target_mode == "observation":
                resid_b = b * light_basis - y_obs
            else:
                resid_b = a * source_basis + b * light_basis - y_obs
            grad_b = 2.0 * self._amp_reduce_pixels(w_b * resid_b * light_basis, parameterization=self.lens_light_amplitude.parameterization)
            grad_b = grad_b + 2.0 * ridge * b.flatten(2)
            denom_b = torch.clamp(
                self._amp_reduce_pixels(w_b * light_basis * light_basis, parameterization=self.lens_light_amplitude.parameterization) + ridge,
                min=eps,
            )
            step_b = float(self.lens_light_amplitude.lr)
            b = self._bound_tensor((b.flatten(2) - step_b * grad_b / denom_b).view(B, -1, 1, 1), b_min, b_max)

        return a.view(B, -1, 1, 1), b.view(B, -1, 1, 1), fix_a, fix_b, default_a.detach(), default_b.detach()

    def _update_amplitudes(self, source_basis, light_basis, y_obs, *, comps=None, **kwargs):
        mode = str(self.amplitude_fitting.update_mode).lower()
        B, C = y_obs.shape[:2]
        a_min, b_min, a_max, b_max = self._amp_bounds_4d(y_obs, comps=comps)
        fix_a = self._is_amp_fixed_for_call("source", kwargs)
        fix_b = self._is_amp_fixed_for_call("lens_light", kwargs)

        a_old = self._bound_tensor(
            self._amp_default("source", B, y_obs, y_obs=y_obs, comps=comps),
            a_min,
            a_max,
        )
        b_old = self._bound_tensor(
            self._amp_default("lens_light", B, y_obs, y_obs=y_obs, comps=comps),
            b_min,
            b_max,
        )

        a_ls, b_ls = self._solve_amplitudes(
            source_basis,
            light_basis,
            y_obs,
            comps=comps,
            region_balanced=(mode == "region_balanced_joint_least_squares"),
            **kwargs,
        )
        a_ls = a_ls.to(dtype=y_obs.dtype, device=y_obs.device).detach()
        b_ls = b_ls.to(dtype=y_obs.dtype, device=y_obs.device).detach()

        if mode in {"least_squares", "region_balanced_joint_least_squares"}:
            a = a_ls
            b = b_ls
        elif mode == "damped_least_squares":
            damping_a = float(self.source_amplitude.damping)
            damping_b = float(self.lens_light_amplitude.damping)
            a = a_ls if fix_a else self._bound_tensor((1.0 - damping_a) * a_old + damping_a * a_ls, a_min, a_max)
            b = b_ls if fix_b else self._bound_tensor((1.0 - damping_b) * b_old + damping_b * b_ls, b_min, b_max)
        elif mode == "gradient":
            a, b, fix_a, fix_b, a_old, b_old = self._gradient_update_amplitudes(
                source_basis,
                light_basis,
                y_obs,
                comps=comps,
                **kwargs,
            )
        else:
            raise ValueError(f"Unsupported amplitude fitting update_mode {mode!r}")

        self._record_amp_diagnostics(
            mode=mode,
            a=a,
            b=b,
            a_ls=a_ls,
            b_ls=b_ls,
            old_a=a_old,
            old_b=b_old,
            fix_a=fix_a,
            fix_b=fix_b,
            a_min=a_min,
            b_min=b_min,
            a_max=a_max,
            b_max=b_max,
        )
        return a.detach(), b.detach()

    @property
    def has_external_source_light_reference(self):
        return self._external_source_light_reference is not None

    @property
    def external_source_light_reference(self):
        return self._external_source_light_reference

    @property
    def source_likelihood_uses_external(self):
        return str(self._source_likelihood_source) == "external"

    def set_external_source_light_reference(self, reference):
        """Attach one coherent external source-plane endpoint for the current batch."""
        if reference is None:
            self.clear_external_source_light_reference()
            return
        required = ("model_normalized_physical", "model_domain_target", "reference_amplitude")
        missing = [name for name in required if getattr(reference, name, None) is None]
        if missing:
            raise TypeError("External source-light reference is missing required fields: %s" % missing)
        model_physical = torch.as_tensor(reference.model_normalized_physical, device=self.device)
        model_target = torch.as_tensor(reference.model_domain_target, device=self.device)
        amplitude = torch.as_tensor(reference.reference_amplitude, device=self.device)
        expected_tail = (int(self.num_bands), int(self.src_pixels), int(self.src_pixels))
        for name, tensor in (("model_normalized_physical", model_physical), ("model_domain_target", model_target)):
            if tensor.ndim != 4 or tuple(int(v) for v in tensor.shape[1:]) != expected_tail:
                raise ValueError(
                    "External source-light %s must be [B,%d,%d,%d], got %s"
                    % (name, expected_tail[0], expected_tail[1], expected_tail[2], tuple(tensor.shape))
                )
        if amplitude.ndim != 4 or tuple(int(v) for v in amplitude.shape[1:]) != (int(self.num_bands), 1, 1):
            raise ValueError(
                "External source-light reference amplitude must be [B,%d,1,1], got %s"
                % (int(self.num_bands), tuple(amplitude.shape))
            )
        batches = {int(model_physical.shape[0]), int(model_target.shape[0]), int(amplitude.shape[0])}
        if len(batches) != 1:
            raise ValueError("External source-light reference batch dimensions are inconsistent: %s" % sorted(batches))
        for name, tensor in (("model_normalized_physical", model_physical), ("model_domain_target", model_target), ("reference_amplitude", amplitude)):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("External source-light %s contains NaN/Inf" % name)
        if bool((amplitude <= 0).any()):
            raise ValueError("External source-light reference amplitude must be strictly positive")
        self._external_source_light_reference = reference

    def clear_external_source_light_reference(self):
        self._external_source_light_reference = None
        self._source_likelihood_source = "latent"

    def set_source_likelihood_source(self, source):
        source = str(source).strip().lower()
        if source not in {"latent", "external"}:
            raise ValueError("source likelihood source must be 'latent' or 'external'")
        if source == "external" and not self.has_external_source_light_reference:
            raise RuntimeError("Cannot use external source-light likelihood before a materialized reference is attached")
        self._source_likelihood_source = source

    def external_source_model_target_for(self, reference_tensor):
        if not self.has_external_source_light_reference:
            raise RuntimeError("No materialized external source-light reference is attached")
        target = self._external_source_light_reference.model_domain_target
        if int(target.shape[0]) != int(reference_tensor.shape[0]):
            raise RuntimeError("External source-light model target batch does not match current semantic state")
        return target.to(device=reference_tensor.device, dtype=reference_tensor.dtype).detach()

    def external_source_model_physical_for(self, reference_tensor):
        if not self.has_external_source_light_reference:
            raise RuntimeError("No materialized external source-light reference is attached")
        source = self._external_source_light_reference.model_normalized_physical
        if int(source.shape[0]) != int(reference_tensor.shape[0]):
            raise RuntimeError("External source-light physical batch does not match current semantic state")
        return source.to(device=reference_tensor.device, dtype=reference_tensor.dtype).detach()

    def external_source_reference_amplitude_for(self, reference_tensor):
        if not self.has_external_source_light_reference:
            raise RuntimeError("No materialized external source-light reference is attached")
        amplitude = self._external_source_light_reference.reference_amplitude
        if int(amplitude.shape[0]) != int(reference_tensor.shape[0]):
            raise RuntimeError("External source-light amplitude batch does not match current semantic state")
        return amplitude.to(device=reference_tensor.device, dtype=reference_tensor.dtype).detach()

    def set_external_source_amplitude_state(self, reference_tensor):
        amplitude = self.external_source_reference_amplitude_for(reference_tensor)
        self.last_amp_a = amplitude.detach()
        self.last_amp_a_ls = None
        self.last_amp_a_unclipped = None
        self.last_amp_a_lower = None
        self.last_amp_a_upper = None
        self.last_amp_a_delta = torch.zeros_like(amplitude).detach()
        self.last_amp_a_frozen = True
        self.last_amp_update_mode = "external_source_light_reference"
        return amplitude

    @property
    def has_lens_light_reference(self):
        return self._lens_light_reference is not None

    @property
    def lens_light_reference(self):
        return self._lens_light_reference

    def set_lens_light_reference(self, reference):
        """Attach a full fit reference for geometry/baseline consumers.

        This does not grant likelihood ownership. External likelihood ownership
        remains controlled independently by set_external_lens_light_reference()
        and the stage freeze policy.
        """
        if reference is None:
            self._lens_light_reference = None
            return
        if getattr(reference, "derived_geometry", None) is None:
            raise ValueError(
                "A full lens-light reference requires derived_geometry for regularizer use"
            )
        self._lens_light_reference = reference

    def clear_lens_light_reference(self):
        self._lens_light_reference = None

    @property
    def has_external_lens_light_reference(self):
        return self._external_lens_light_reference is not None

    @property
    def external_lens_light_reference(self):
        return self._external_lens_light_reference

    @property
    def lens_light_likelihood_uses_external(self):
        return str(self._lens_light_likelihood_source) == "external"

    def set_external_lens_light_reference(self, reference):
        """Attach one coherent external endpoint reference for the current batch."""
        if reference is None:
            self.clear_external_lens_light_reference()
            return
        required = (
            "model_domain_target",
            "measurement_pre_psf_physical",
            "measurement_post_psf_physical",
            "reference_amplitude",
        )
        missing = [name for name in required if getattr(reference, name, None) is None]
        if missing:
            raise TypeError("External lens-light reference is missing required fields: %s" % missing)
        model_target = torch.as_tensor(reference.model_domain_target, device=self.device)
        pre_psf = torch.as_tensor(reference.measurement_pre_psf_physical, device=self.device)
        post_psf = torch.as_tensor(reference.measurement_post_psf_physical, device=self.device)
        amplitude = torch.as_tensor(reference.reference_amplitude, device=self.device)
        expected_measurement_tail = (int(self.num_bands), int(self.pixels), int(self.pixels))
        expected_model_tail = (int(self.num_bands), int(self.lens_light_pixels), int(self.lens_light_pixels))
        if model_target.ndim != 4 or tuple(int(v) for v in model_target.shape[1:]) != expected_model_tail:
            raise ValueError(
                "External lens-light model target must be [B,%d,%d,%d], got %s"
                % (expected_model_tail[0], expected_model_tail[1], expected_model_tail[2], tuple(model_target.shape))
            )
        for name, tensor in (("measurement_pre_psf_physical", pre_psf), ("measurement_post_psf_physical", post_psf)):
            if tensor.ndim != 4 or tuple(int(v) for v in tensor.shape[1:]) != expected_measurement_tail:
                raise ValueError(
                    "External lens-light %s must be [B,%d,%d,%d], got %s"
                    % (name, expected_measurement_tail[0], expected_measurement_tail[1], expected_measurement_tail[2], tuple(tensor.shape))
                )
        if tuple(pre_psf.shape) != tuple(post_psf.shape):
            raise ValueError("External lens-light measurement pre/post-PSF tensors must have identical shapes")
        if amplitude.ndim != 4 or tuple(int(v) for v in amplitude.shape[1:]) != (int(self.num_bands), 1, 1):
            raise ValueError(
                "External lens-light reference amplitude must be [B,%d,1,1], got %s"
                % (int(self.num_bands), tuple(amplitude.shape))
            )
        batches = {int(model_target.shape[0]), int(pre_psf.shape[0]), int(amplitude.shape[0])}
        if len(batches) != 1:
            raise ValueError("External lens-light reference batch dimensions are inconsistent: %s" % sorted(batches))
        for name, tensor in (("model_domain_target", model_target), ("pre_psf", pre_psf), ("post_psf", post_psf), ("reference_amplitude", amplitude)):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("External lens-light %s contains NaN/Inf" % name)
        if bool((amplitude <= 0).any()):
            raise ValueError("External lens-light reference amplitude must be strictly positive")
        self._external_lens_light_reference = reference

    def clear_external_lens_light_reference(self):
        self._external_lens_light_reference = None
        self._lens_light_likelihood_source = "latent"

    def set_lens_light_likelihood_source(self, source):
        source = str(source).strip().lower()
        if source not in {"latent", "external"}:
            raise ValueError("lens-light likelihood source must be 'latent' or 'external'")
        if source == "external" and not self.has_external_lens_light_reference:
            raise RuntimeError("Cannot use external lens-light likelihood source before a materialized reference is attached")
        self._lens_light_likelihood_source = source

    def _external_lens_light_for(self, reference_tensor):
        if not self.has_external_lens_light_reference:
            raise RuntimeError("No materialized external lens-light reference is attached")
        reference = self._external_lens_light_reference
        pre_psf = reference.measurement_pre_psf_physical
        post_psf = reference.measurement_post_psf_physical
        batch_size = int(reference_tensor.shape[0])
        if int(pre_psf.shape[0]) != batch_size:
            raise RuntimeError(
                "External lens-light batch B=%d does not match current operator batch B=%d"
                % (int(pre_psf.shape[0]), batch_size)
            )
        return (
            pre_psf.to(device=reference_tensor.device, dtype=reference_tensor.dtype),
            post_psf.to(device=reference_tensor.device, dtype=reference_tensor.dtype),
        )

    def external_lens_light_model_target_for(self, reference_tensor):
        if not self.has_external_lens_light_reference:
            raise RuntimeError("No materialized external lens-light reference is attached")
        target = self._external_lens_light_reference.model_domain_target
        if int(target.shape[0]) != int(reference_tensor.shape[0]):
            raise RuntimeError("External lens-light model target batch does not match current semantic state")
        return target.to(device=reference_tensor.device, dtype=reference_tensor.dtype).detach()

    def external_lens_light_reference_amplitude_for(self, reference_tensor):
        if not self.has_external_lens_light_reference:
            raise RuntimeError("No materialized external lens-light reference is attached")
        amplitude = self._external_lens_light_reference.reference_amplitude
        if int(amplitude.shape[0]) != int(reference_tensor.shape[0]):
            raise RuntimeError("External lens-light amplitude batch does not match current semantic state")
        return amplitude.to(device=reference_tensor.device, dtype=reference_tensor.dtype).detach()

    def set_external_lens_light_amplitude_state(self, reference_tensor):
        amplitude = self.external_lens_light_reference_amplitude_for(reference_tensor)
        self.last_amp_b = amplitude.detach()
        self.last_amp_b_ls = None
        self.last_amp_b_unclipped = None
        self.last_amp_b_lower = None
        self.last_amp_b_upper = None
        self.last_amp_b_delta = torch.zeros_like(amplitude).detach()
        self.last_amp_b_frozen = True
        self.last_amp_update_mode = "external_lens_light_reference"
        return amplitude

    def handoff_external_lens_light_amplitude_to_latent(self, reference_tensor=None):
        """Carry the physical reference amplitude across external -> latent release.

        The external foreground is already physical and is never multiplied by
        this scalar. At release the scalar becomes the authoritative frozen
        latent amplitude so a DAPS stage with initial_value=config does not jump
        back to the compact-MGE initializer. Morphology ownership is unchanged.
        """
        if reference_tensor is None:
            if not self.has_external_lens_light_reference:
                raise RuntimeError("Cannot hand off external lens-light amplitude without a materialized reference")
            amplitude = self._external_lens_light_reference.reference_amplitude.to(device=self.device).detach()
        else:
            amplitude = self.external_lens_light_reference_amplitude_for(reference_tensor)
        self.last_amp_b = amplitude.detach()
        self.last_amp_b_ls = None
        self.last_amp_b_unclipped = None
        self.last_amp_b_lower = None
        self.last_amp_b_upper = None
        self.last_amp_b_delta = torch.zeros_like(amplitude).detach()
        self.last_amp_b_frozen = True
        self.last_amp_update_mode = "external_lens_light_release_handoff"
        self._lens_light_release_amplitude = amplitude.detach()
        return amplitude

    def _validate_semantic_shapes(self, source, convergence, lens_light=None):
        if source.ndim != 4:
            raise ValueError(f"source must be [B,C,H,W], got {tuple(source.shape)}")
        if convergence.ndim != 4 or convergence.shape[1] != 1:
            raise ValueError(f"convergence must be [B,1,H,W], got {tuple(convergence.shape)}")
        expected_source_channels = self.source_plane_count if self.source_planes_enabled else self.num_bands
        if int(source.shape[1]) != int(expected_source_channels):
            semantic = "source planes" if self.source_planes_enabled else f"task.operator.bands={self.bands}"
            raise ValueError(
                f"source channel count C={source.shape[1]} does not match {semantic} "
                f"(expected {expected_source_channels})"
            )
        if lens_light is not None:
            if lens_light.ndim != 4:
                raise ValueError(f"lens_light must be [B,C,H,W], got {tuple(lens_light.shape)}")
            if lens_light.shape[0] != source.shape[0]:
                raise ValueError(
                    f"lens_light must share the source batch dimension; source={tuple(source.shape)}, "
                    f"lens_light={tuple(lens_light.shape)}"
                )
            expected_light_channels = self.num_bands
            if int(lens_light.shape[1]) != int(expected_light_channels):
                raise ValueError(
                    f"lens_light channel count C={lens_light.shape[1]} must match physical bands "
                    f"C={expected_light_channels}; source-plane channels are not photometric bands"
                )

    def _backprojection_coordinates_from_components(self, comps, channel_count):
        """Return channel-aligned image->source coordinates for regularizers.

        Ordinary multiband inference shares one geometric ray trace and expands it
        across bands. Source-plane inference instead concatenates the physically
        distinct ray traces, one per source plane.
        """
        channel_count = int(channel_count)
        if channel_count < 1:
            raise ValueError("regularizer backprojection channel_count must be positive")
        if bool(getattr(self, "source_planes_enabled", False)):
            raytraces = comps.get("source_plane_raytraces", None)
            if not isinstance(raytraces, (list, tuple)) or len(raytraces) != channel_count:
                raise ValueError(
                    "source-plane regularizers require one ray trace per source channel; "
                    f"got {0 if raytraces is None else len(raytraces)} for C={channel_count}"
                )
            pixel_i = torch.cat([ray.source_pixel_i for ray in raytraces], dim=1)
            pixel_j = torch.cat([ray.source_pixel_j for ray in raytraces], dim=1)
            return pixel_i, pixel_j
        pixel_i = comps.get("source_pixel_i", None)
        pixel_j = comps.get("source_pixel_j", None)
        if pixel_i is None or pixel_j is None:
            raise ValueError("regularizer backprojection requires current source-pixel coordinates")
        if int(pixel_i.shape[1]) == 1 and channel_count > 1:
            pixel_i = pixel_i.expand(-1, channel_count, -1, -1)
            pixel_j = pixel_j.expand(-1, channel_count, -1, -1)
        elif int(pixel_i.shape[1]) != channel_count:
            raise ValueError(
                f"backprojection coordinates have C={int(pixel_i.shape[1])}, expected C={channel_count}"
            )
        return pixel_i, pixel_j

    def _render_source_planes_physical(self, source_p, convergence_p):
        """Render physical source fields to the measurement grid without lens light.

        Returns ``(pre_psf, post_psf, raytraces)`` with one channel per source
        plane in source-plane mode and one channel per physical band otherwise.
        This helper owns source geometry for both likelihood and full-measurement
        diagnostics so plotting cannot drift from the inference ray trace.
        """
        if self.source_planes_enabled:
            pre_psf_parts = []
            conv_parts = []
            raytraces = []
            for plane_index, scale in enumerate(self.source_plane_geometry.deflection_scales):
                raytrace_plane = self.phys.source_raytrace(
                    convergence_p, deflection_scale=float(scale)
                )
                pre_psf_plane = self.phys.sample_source(
                    source_p[:, plane_index : plane_index + 1], raytrace_plane
                )
                conv_plane = self.phys.convolve_with_psf(pre_psf_plane, self.psf)
                pre_psf_parts.append(pre_psf_plane)
                conv_parts.append(conv_plane)
                raytraces.append(raytrace_plane)
            return torch.cat(pre_psf_parts, dim=1), torch.cat(conv_parts, dim=1), raytraces
        raytrace = self.phys.source_raytrace(convergence_p)
        pre_psf = self.phys.sample_source(source_p, raytrace)
        return pre_psf, self.phys.convolve_with_psf(pre_psf, self.psf), [raytrace]

    def render_full_source_measurement(self, source, convergence, source_amplitude, *, gt_input=False):
        """Return the ungated, amplitude-scaled source measurement.

        Unlike the likelihood source image in source-plane mode, this diagnostic
        rendering does not multiply by per-plane likelihood masks.
        """
        self._validate_semantic_shapes(source, convergence, None)
        source_p = self._prepare_source_latent(source, gt_input=gt_input)
        convergence_p = self._prepare_kappa_latent(convergence, gt_input=gt_input)
        _pre, post, _raytraces = self._render_source_planes_physical(source_p, convergence_p)
        amp = torch.as_tensor(source_amplitude, dtype=post.dtype, device=post.device)
        if amp.ndim == 0:
            amp = amp.view(1, 1, 1, 1)
        elif amp.ndim == 1:
            amp = amp.view(-1, 1, 1, 1)
        elif amp.ndim == 2:
            amp = amp.view(amp.shape[0], amp.shape[1], 1, 1)
        elif amp.ndim != 4:
            raise ValueError(f"source_amplitude must be scalar/[B]/[B,C]/[B,C,1,1], got {tuple(amp.shape)}")
        if amp.shape[0] == 1 and post.shape[0] > 1:
            amp = amp.expand(post.shape[0], -1, -1, -1)
        if amp.shape[1] == 1 and post.shape[1] > 1:
            amp = amp.expand(-1, post.shape[1], -1, -1)
        if tuple(amp.shape[:2]) != tuple(post.shape[:2]) or tuple(amp.shape[-2:]) != (1, 1):
            raise ValueError(
                f"source amplitude shape {tuple(amp.shape)} is incompatible with rendered source {tuple(post.shape)}"
            )
        return (post * amp).sum(dim=1, keepdim=True)

    def _forward_components(self, source, convergence, lens_light=None, *, gt_input=False, **kwargs):
        self._validate_semantic_shapes(source, convergence, lens_light)
        self.validate_tensor_geometry(
            source=source,
            convergence=convergence,
            lens_light=lens_light,
            context=str(kwargs.get("geometry_context", "")),
        )
        source_external_active = self.source_likelihood_uses_external
        source_p = (
            self.external_source_model_physical_for(source)
            if source_external_active
            else self._prepare_source_latent(source, gt_input=gt_input)
        )
        convergence_p = self._prepare_kappa_latent(convergence, gt_input=gt_input)
        # During external endpoint ownership, the likelihood foreground comes
        # from the materialized physical reference.  The semantic prior-side
        # lens state remains available to the sampler, but is not rendered into
        # the likelihood until ownership releases back to the latent endpoint.
        external_active = self.lens_light_likelihood_uses_external
        lens_light_model_p = None
        lens_light_image_p = None
        latent_light_conv = None
        if lens_light is not None and not external_active:
            lens_light_model_p = self._prepare_lens_light_latent(lens_light, gt_input=gt_input)

        source_plane_pre_psf = None
        source_plane_conv = None
        source_plane_conv_allowed = None
        source_plane_raytraces = None
        if self.source_planes_enabled and source_external_active:
            raise ValueError("external source likelihood ownership is not supported in source-plane mode")
        rendered_pre_psf, rendered_conv, raytraces = self._render_source_planes_physical(
            source_p, convergence_p
        )
        if self.source_planes_enabled:
            source_plane_pre_psf = rendered_pre_psf
            source_plane_conv = rendered_conv
            masks = self._source_plane_allowed_masks_like(source_plane_conv).to(dtype=source_plane_conv.dtype)
            source_plane_conv_allowed = source_plane_conv * masks
            # Canonical likelihood source uses only each plane's explicit support.
            unlensed_sum = (source_plane_pre_psf * masks).sum(dim=1, keepdim=True)
            source_conv = source_plane_conv_allowed.sum(dim=1, keepdim=True)
            source_plane_raytraces = raytraces
        else:
            unlensed_sum = rendered_pre_psf
            source_conv = rendered_conv
        raytrace = raytraces[0]

        if lens_light_model_p is not None:
            # ``lens_light_phys`` is the physical lens-light field on the
            # lens-light model/latent grid.  The observation likelihood lives on
            # the image grid, so render a separate image-grid field before PSF
            # convolution.
            lens_light_image_p = self.phys.lens_light_to_image_grid(lens_light_model_p)
            latent_light_conv = self.phys.convolve_with_psf(lens_light_image_p, self.psf)

        external_pre_psf = None
        external_light_conv = None
        if external_active:
            external_pre_psf, external_light_conv = self._external_lens_light_for(source_conv)
            light_conv = external_light_conv
        else:
            light_conv = latent_light_conv

        return {
            "source_phys": source_p,
            "kappa_phys": convergence_p,
            # Model-grid physical lens light. This is intentionally not
            # materialized while an external foreground owns the likelihood.
            "lens_light_phys": lens_light_model_p,
            "lens_light_image": lens_light_image_p,
            "latent_light_conv": latent_light_conv,
            "external_lens_light_image": external_pre_psf,
            "external_light_conv": external_light_conv,
            # Canonical likelihood-space lens-light component.
            "light_conv": light_conv,
            "lens_light_likelihood_source": self._lens_light_likelihood_source,
            # Deflected source on the measurement grid before PSF convolution.
            # Keep this distinct from source_phys (source-plane field) and
            # source_conv (post-PSF likelihood component).
            "source_image_pre_psf": unlensed_sum,
            "source_conv": source_conv,
            "source_plane_image_pre_psf": source_plane_pre_psf,
            "source_plane_conv": source_plane_conv,
            "source_plane_conv_allowed": source_plane_conv_allowed,
            "source_plane_allowed_masks": (
                None if not self.source_planes_enabled else self._source_plane_allowed_masks_like(source_plane_conv)
            ),
            "source_plane_forbidden_masks": (
                None if not self.source_planes_enabled else self._source_plane_forbidden_masks_like(source_plane_conv)
            ),
            "source_plane_deflection_scales": tuple(self.source_plane_geometry.deflection_scales),
            "source_plane_raytraces": source_plane_raytraces,
            "source_likelihood_source": self._source_likelihood_source,
            "source_pixel_i": raytrace.source_pixel_i,
            "source_pixel_j": raytrace.source_pixel_j,
            "source_sampling_grid": raytrace.sampling_grid,
        }

    def _source_flux_proxy_from_components(self, y_obs, comps, amp_b):
        """Positive measurement signal after subtracting the likelihood lens light.

        The returned proxy is deliberately detached: source-support
        regularization may use the current foreground estimate as observational
        context, but must not optimize lens light through that context.
        """
        lens_light_forward = comps.get("light_conv", None)
        if not torch.is_tensor(lens_light_forward):
            return torch.relu(y_obs).detach()
        lens_external = str(comps.get("lens_light_likelihood_source", "latent")) == "external"
        if not lens_external:
            if amp_b is None:
                raise RuntimeError(
                    "latent lens-light likelihood produced no amplitude for source-flux proxy"
                )
            lens_light_forward = amp_b.to(
                dtype=lens_light_forward.dtype,
                device=lens_light_forward.device,
            ) * lens_light_forward
            return torch.relu(y_obs - lens_light_forward.detach()).detach()

        # External ownership makes both measurement and foreground fixed within
        # a materialized sampler batch. Cache only this measurement-side proxy;
        # latent lens light remains dynamic and is intentionally recomputed.
        cache_key = (
            int(y_obs.data_ptr()),
            int(lens_light_forward.data_ptr()),
            tuple(int(v) for v in y_obs.shape),
            str(y_obs.dtype),
            str(y_obs.device),
        )
        if getattr(self, "_source_flux_proxy_cache_key", None) == cache_key:
            cached = getattr(self, "_source_flux_proxy_cache", None)
            if torch.is_tensor(cached):
                return cached
        proxy = torch.relu(y_obs - lens_light_forward.detach()).detach()
        self._source_flux_proxy_cache_key = cache_key
        self._source_flux_proxy_cache = proxy
        return proxy

    def _should_update_amp(self, explicit_update_ab, has_light: bool, *, context="likelihood") -> bool:
        if explicit_update_ab is not None:
            return bool(explicit_update_ab)
        if has_light:
            return bool(self.source_amplitude.is_fit or self.lens_light_amplitude.is_fit)
        return bool(self.source_amplitude.is_fit)

    @staticmethod
    def _coerce_optional_int(value):
        if value is None:
            return None
        try:
            return int(value)
        except Exception:
            return None

    def _amp_step_from_kwargs(self, kwargs):
        for key in ("amp_step", "current_step", "step", "iteration"):
            if key in kwargs and kwargs[key] is not None:
                val = self._coerce_optional_int(kwargs[key])
                if val is not None:
                    return val
        return self._coerce_optional_int(getattr(self, "_amp_current_step", None))

    def _amp_step_fraction_from_kwargs(self, kwargs):
        if kwargs is None:
            kwargs = {}
        for key in ("step_fraction", "amp_step_fraction"):
            if key in kwargs and kwargs[key] is not None:
                try:
                    value = float(kwargs[key])
                except Exception as exc:
                    raise ValueError(f"{key} must be numeric") from exc
                return max(0.0, min(1.0, value))
        step = self._amp_step_from_kwargs(kwargs)
        if step is None:
            return None
        total = getattr(self, "_amp_current_total_steps", None)
        if total is None:
            raise RuntimeError(
                "stage_policy fit_policy='scheduled' with release_fraction requires the sampler to set "
                "operator.set_amplitude_stage(stage, total_steps=...) before inference."
            )
        denom = max(int(total) - 1, 1)
        return max(0.0, min(1.0, float(step) / float(denom)))

    def _is_amp_fixed_for_call(self, which: str, kwargs) -> bool:
        runtime_frozen = getattr(self, "_runtime_frozen_amplitudes", frozenset())
        if which in runtime_frozen:
            return True
        spec = self._amp_component_config(which)
        if spec.is_absorbed:
            return True
        policy = self._amp_stage_policy(which)
        if policy is not None:
            if policy.fit_policy == "frozen":
                return True
            if policy.fit_policy == "fit":
                return False
            if policy.fit_policy == "scheduled":
                fraction = self._amp_step_fraction_from_kwargs(kwargs)
                if fraction is None:
                    return True
                return float(fraction) < float(policy.release_fraction)
            raise ValueError(f"Unsupported amplitude fit_policy {policy.fit_policy!r}")
        if not bool(spec.fixed):
            return False
        threshold = self._coerce_optional_int(spec.unfreeze_after)
        if threshold is None:
            return True
        step = self._amp_step_from_kwargs(kwargs)
        if step is None:
            return True
        return int(step) < int(threshold)

    def _update_source_amplitude_with_fixed_foreground(
        self, source_basis, fixed_foreground, y_obs, *, comps=None, **kwargs
    ):
        """Update only the source scalar against a fixed physical foreground.

        The external foreground is already amplitude-scaled, so lens-light
        amplitude state must neither multiply it nor be refit.  This helper
        preserves the configured source amplitude mask/bounds/update semantics
        while fitting ``source`` to ``observation - fixed_foreground``.
        """
        B = int(y_obs.shape[0])
        eps = float(self.amplitude_fitting.eps)
        ridge = float(self.amplitude_fitting.ridge)
        target = y_obs - fixed_foreground
        default_a = self._amp_default("source", B, y_obs, y_obs=y_obs, comps=comps)
        a_min, a_max = self._amp_component_bounds("source", y_obs, comps=comps)
        a_old = self._bound_tensor(default_a, a_min, a_max)
        fix_a = self._is_amp_fixed_for_call("source", kwargs)
        if fix_a:
            a = self._bound_tensor(
                self._amp_fixed_value("source", B, y_obs, default_tensor=default_a),
                a_min,
                a_max,
            )
            a_ls = a
            a_unc = a
        else:
            mode = str(self.amplitude_fitting.update_mode).lower()
            parameterization = self.source_amplitude.parameterization
            if mode == "region_balanced_joint_least_squares":
                if str(self.lens_light_amplitude.fit_target_mode).lower() != "observation_minus_source":
                    raise ValueError(
                        "region-balanced amplitude fitting with fixed external lens light requires "
                        "lens_light.fit_target_mode='observation_minus_source'"
                    )
                weight_source = self._amp_weight_map(
                    y_obs, comps=comps, variable="source"
                )
                weight_light = self._amp_weight_map(
                    y_obs, comps=comps, variable="lens_light"
                )
                if self.amplitude_fitting.region_normalization == "inverse_variance_weight_sum":
                    def _normalize_region_weight(weight, scale):
                        denom = self._amp_reduce_pixels(
                            weight, parameterization=parameterization
                        )
                        if parameterization == "shared_scalar":
                            denom = denom.view(B, 1, 1, 1)
                        else:
                            denom = denom.view(B, source_basis.shape[1], 1, 1)
                        return float(scale) * weight / torch.clamp(denom, min=eps)

                    weight = _normalize_region_weight(
                        weight_source, self.amplitude_fitting.source_region_weight
                    ) + _normalize_region_weight(
                        weight_light, self.amplitude_fitting.lens_light_region_weight
                    )
                elif self.amplitude_fitting.region_normalization == "none":
                    weight = (
                        float(self.amplitude_fitting.source_region_weight) * weight_source
                        + float(self.amplitude_fitting.lens_light_region_weight) * weight_light
                    )
                else:  # pragma: no cover - parser enforces this.
                    raise ValueError(
                        "Unsupported amplitude region normalization %r"
                        % self.amplitude_fitting.region_normalization
                    )
            else:
                weight = self._amp_weight_map(y_obs, comps=comps, variable="source")

            numerator = self._amp_reduce_pixels(
                weight * source_basis * target, parameterization=parameterization
            )
            denominator = self._amp_reduce_pixels(
                weight * source_basis * source_basis, parameterization=parameterization
            )
            denominator = torch.clamp(denominator + ridge, min=eps)
            a_unc = (numerator / denominator).view(B, -1, 1, 1)
            a_ls = self._bound_tensor(a_unc, a_min, a_max)
            if mode in {"least_squares", "region_balanced_joint_least_squares"}:
                a = a_ls
            elif mode == "damped_least_squares":
                damping = float(self.source_amplitude.damping)
                a = self._bound_tensor(
                    (1.0 - damping) * a_old + damping * a_ls, a_min, a_max
                )
            elif mode == "gradient":
                resid = a_old * source_basis - target
                grad = 2.0 * self._amp_reduce_pixels(
                    weight * resid * source_basis, parameterization=parameterization
                )
                grad = grad + 2.0 * ridge * a_old.flatten(2)
                step = float(self.source_amplitude.lr)
                a = self._bound_tensor(
                    (a_old.flatten(2) - step * grad / denominator).view(B, -1, 1, 1),
                    a_min,
                    a_max,
                )
            else:
                raise ValueError(
                    "Unsupported amplitude fitting update_mode %r for fixed external lens light"
                    % mode
                )

        previous = getattr(self, "last_amp_a", None)
        self.last_amp_a = a.detach()
        self.last_amp_a_ls = a_ls.detach()
        self.last_amp_a_unclipped = a_unc.detach()
        self.last_amp_a_lower = a_min.detach()
        self.last_amp_a_upper = a_max.detach()
        self.last_amp_a_delta = (
            a.detach() - previous.detach()
            if torch.is_tensor(previous) and tuple(previous.shape) == tuple(a.shape)
            else torch.zeros_like(a).detach()
        )
        self.last_amp_a_frozen = bool(fix_a)
        self.last_amp_update_mode = "external_fixed_foreground_source_only"
        return a.detach()

    def _update_lens_light_amplitude_with_fixed_source(
        self, light_basis, fixed_source, y_obs, *, comps=None, **kwargs
    ):
        """Update only latent lens-light amplitude against a fixed external source."""
        B = int(y_obs.shape[0])
        eps = float(self.amplitude_fitting.eps)
        ridge = float(self.amplitude_fitting.ridge)
        target = y_obs - fixed_source
        default_b = self._amp_default("lens_light", B, y_obs, y_obs=y_obs, comps=comps)
        b_min, b_max = self._amp_component_bounds("lens_light", y_obs, comps=comps)
        b_old = self._bound_tensor(default_b, b_min, b_max)
        fix_b = self._is_amp_fixed_for_call("lens_light", kwargs)
        if fix_b:
            b = self._bound_tensor(
                self._amp_fixed_value("lens_light", B, y_obs, default_tensor=default_b),
                b_min, b_max,
            )
            b_ls = b
            b_unc = b
        else:
            weight = self._amp_weight_map(y_obs, comps=comps, variable="lens_light")
            parameterization = self.lens_light_amplitude.parameterization
            numerator = self._amp_reduce_pixels(weight * light_basis * target, parameterization=parameterization)
            denominator = self._amp_reduce_pixels(weight * light_basis * light_basis, parameterization=parameterization)
            denominator = torch.clamp(denominator + ridge, min=eps)
            b_unc = (numerator / denominator).view(B, -1, 1, 1)
            b_ls = self._bound_tensor(b_unc, b_min, b_max)
            mode = str(self.amplitude_fitting.update_mode).lower()
            if mode in {"least_squares", "region_balanced_joint_least_squares"}:
                b = b_ls
            elif mode == "damped_least_squares":
                damping = float(self.lens_light_amplitude.damping)
                b = self._bound_tensor((1.0 - damping) * b_old + damping * b_ls, b_min, b_max)
            elif mode == "gradient":
                resid = b_old * light_basis - target
                grad = 2.0 * self._amp_reduce_pixels(weight * resid * light_basis, parameterization=parameterization)
                grad = grad + 2.0 * ridge * b_old.flatten(2)
                step = float(self.lens_light_amplitude.lr)
                b = self._bound_tensor(
                    (b_old.flatten(2) - step * grad / denominator).view(B, -1, 1, 1),
                    b_min, b_max,
                )
            else:
                raise ValueError(
                    "Unsupported amplitude fitting update_mode %r for fixed external source light" % mode
                )
        previous = getattr(self, "last_amp_b", None)
        self.last_amp_b = b.detach()
        self.last_amp_b_ls = b_ls.detach()
        self.last_amp_b_unclipped = b_unc.detach()
        self.last_amp_b_lower = b_min.detach()
        self.last_amp_b_upper = b_max.detach()
        self.last_amp_b_delta = (
            b.detach() - previous.detach()
            if torch.is_tensor(previous) and tuple(previous.shape) == tuple(b.shape)
            else torch.zeros_like(b).detach()
        )
        self.last_amp_b_frozen = bool(fix_b)
        self.last_amp_update_mode = "external_fixed_source_lens_light_only"
        return b.detach()

    def _source_plane_measurement_from_components(self, comps, amplitude):
        basis = comps.get("source_plane_conv_allowed", None)
        if not torch.is_tensor(basis):
            raise RuntimeError("source-plane mode requires source_plane_conv_allowed components")
        amp = self._broadcast_batch_scalar(
            amplitude, int(basis.shape[0]), basis, default=1.0
        ).to(dtype=basis.dtype, device=basis.device)
        return (amp * basis).sum(dim=1, keepdim=True)

    def _update_source_plane_amplitudes_with_fixed_foreground(
        self, plane_basis, fixed_foreground, y_obs, *, comps=None, **kwargs
    ):
        """Fit independent source-plane amplitudes against one physical-band image.

        The likelihood basis is gated by each plane's allowed image support, but
        the amplitude fit region is independently owned by
        task.operator.amplitudes.source.fit_mask. For multi-plane runs this fit
        mask may have one channel per source plane (for example the inner and
        outer Einstein rings), so overlapping clean foreground support does not
        couple the nuisance-amplitude estimates.
        """
        if self.source_amplitude.parameterization != "per_source_plane_scalar":
            raise ValueError("source-plane amplitude fitting requires per_source_plane_scalar")
        mode = str(self.amplitude_fitting.update_mode).lower()
        if mode not in {"least_squares", "damped_least_squares", "gradient"}:
            raise ValueError(
                "source-plane amplitude fitting supports least_squares, damped_least_squares, or gradient; "
                f"got {mode!r}"
            )
        B = int(y_obs.shape[0])
        eps = float(self.amplitude_fitting.eps)
        ridge = float(self.amplitude_fitting.ridge)
        target = y_obs - fixed_foreground
        default_a = self._amp_default("source", B, plane_basis, y_obs=y_obs, comps=comps)
        a_min, a_max = self._amp_component_bounds(
            "source", y_obs, comps=comps, ref_like=plane_basis
        )
        a_old = self._bound_tensor(default_a, a_min, a_max)
        fix_a = self._is_amp_fixed_for_call("source", kwargs)
        if fix_a:
            a = self._bound_tensor(
                self._amp_fixed_value("source", B, plane_basis, default_tensor=default_a),
                a_min, a_max,
            )
            a_ls = a
            a_unc = a
        else:
            weight = self._amp_weight_map(y_obs, comps=comps, variable="source")
            if int(weight.shape[1]) == 1:
                weight = weight.expand(B, self.source_plane_count, *weight.shape[-2:])
            elif int(weight.shape[1]) != self.source_plane_count:
                raise ValueError(
                    "source-plane amplitude fit mask must have one channel or one channel per plane; "
                    f"got C={int(weight.shape[1])}, expected P={self.source_plane_count}"
                )
            target_p = target.expand(B, self.source_plane_count, *target.shape[-2:])
            numerator = self._amp_reduce_pixels(
                weight * plane_basis * target_p, parameterization="per_source_plane_scalar"
            )
            denominator = self._amp_reduce_pixels(
                weight * plane_basis * plane_basis, parameterization="per_source_plane_scalar"
            )
            denominator = torch.clamp(denominator + ridge, min=eps)
            a_unc = (numerator / denominator).view(B, self.source_plane_count, 1, 1)
            a_ls = self._bound_tensor(a_unc, a_min, a_max)
            if mode == "least_squares":
                a = a_ls
            elif mode == "damped_least_squares":
                damping = float(self.source_amplitude.damping)
                a = self._bound_tensor((1.0 - damping) * a_old + damping * a_ls, a_min, a_max)
            else:
                resid = a_old * plane_basis - target_p
                grad = 2.0 * self._amp_reduce_pixels(
                    weight * resid * plane_basis, parameterization="per_source_plane_scalar"
                )
                grad = grad + 2.0 * ridge * a_old.flatten(2)
                step = float(self.source_amplitude.lr)
                a = self._bound_tensor(
                    (a_old.flatten(2) - step * grad / denominator).view(B, self.source_plane_count, 1, 1),
                    a_min, a_max,
                )

        previous = getattr(self, "last_amp_a", None)
        self.last_amp_a = a.detach()
        self.last_amp_a_ls = a_ls.detach()
        self.last_amp_a_unclipped = a_unc.detach()
        self.last_amp_a_lower = a_min.detach()
        self.last_amp_a_upper = a_max.detach()
        self.last_amp_a_delta = (
            a.detach() - previous.detach()
            if torch.is_tensor(previous) and tuple(previous.shape) == tuple(a.shape)
            else torch.zeros_like(a).detach()
        )
        self.last_amp_a_frozen = bool(fix_a)
        self.last_amp_update_mode = "source_plane_fixed_foreground"
        return a.detach()

    def _source_plane_lens_light_amplitude_observation(self, y_obs, batch_size, ref_like):
        """Return the detector/display observation for lens-light amplitude setup.

        Source-plane experiments may exclude an unmodelled ring from the one
        global likelihood while retaining a broader detector-valid observation
        for foreground initialization and diagnostics.  Lens-light MGE/auto
        amplitude initialization follows that detector/display context rather
        than an experiment-specific likelihood exclusion.  Ordinary callers
        fall back to the supplied likelihood measurement.
        """
        ref_obs = getattr(self, "display_observation", None)
        if not torch.is_tensor(ref_obs):
            ref_obs = y_obs
        if ref_obs is None:
            return None
        ref_obs = ref_obs.to(dtype=ref_like.dtype, device=ref_like.device)
        if ref_obs.ndim == 3:
            ref_obs = ref_obs.unsqueeze(0)
        if ref_obs.ndim != 4:
            raise ValueError(
                "source-plane lens-light amplitude observation must be [C,H,W] or [B,C,H,W]; "
                f"got {tuple(ref_obs.shape)}"
            )
        if int(ref_obs.shape[1]) != 1:
            raise ValueError(
                "source-plane lens-light amplitude observation must have one physical band; "
                f"got shape {tuple(ref_obs.shape)}"
            )
        if int(ref_obs.shape[0]) == 1 and int(batch_size) > 1:
            ref_obs = ref_obs.expand(int(batch_size), -1, -1, -1)
        elif int(ref_obs.shape[0]) != int(batch_size):
            raise ValueError(
                "source-plane lens-light amplitude observation batch mismatch: "
                f"expected B={int(batch_size)}, got {tuple(ref_obs.shape)}"
            )
        if tuple(ref_obs.shape[-2:]) != tuple(ref_like.shape[-2:]):
            raise ValueError(
                "source-plane lens-light amplitude observation spatial shape must match the measurement grid; "
                f"got {tuple(ref_obs.shape[-2:])} vs {tuple(ref_like.shape[-2:])}"
            )
        return ref_obs

    def _compose_source_plane_measurement(self, comps, *, y_obs=None, update_amp=False, **kwargs):
        if str(comps.get("source_likelihood_source", "latent")) == "external":
            raise ValueError("source-plane mode does not support external source likelihood ownership")
        plane_basis = comps.get("source_plane_conv_allowed", None)
        if not torch.is_tensor(plane_basis):
            raise RuntimeError("source-plane forward components are missing plane bases")
        B = int(plane_basis.shape[0])
        light_conv = comps.get("light_conv", None)
        lens_external = str(comps.get("lens_light_likelihood_source", "latent")) == "external"
        if light_conv is None:
            fixed_foreground = torch.zeros(
                (B, 1, plane_basis.shape[-2], plane_basis.shape[-1]),
                dtype=plane_basis.dtype, device=plane_basis.device,
            )
            b = torch.zeros((B, 1, 1, 1), dtype=plane_basis.dtype, device=plane_basis.device)
            self.last_amp_b = b.detach()
        elif lens_external:
            fixed_foreground = light_conv
            b = torch.ones((B, 1, 1, 1), dtype=plane_basis.dtype, device=plane_basis.device)
            self.set_external_lens_light_amplitude_state(light_conv)
        else:
            # Source-plane inference still has one physical observation-band
            # foreground.  The maintained cutout baseline keeps the *latent*
            # lens-light morphology in the likelihood while freezing only its
            # scalar amplitude.  This is distinct from external likelihood
            # ownership: gradients must continue through ``light_conv``.
            #
            # A jointly fitted lens-light scalar would require a different
            # (P source amplitudes + one foreground amplitude) normal-equation
            # solver.  Do not silently approximate that case; the existing
            # amplitude stage policy already states whether the scalar is fixed.
            if not self._is_amp_fixed_for_call("lens_light", kwargs):
                raise ValueError(
                    "source-plane mode with latent lens light currently requires the lens-light "
                    "scalar amplitude to be frozen; configure "
                    "task.operator.amplitudes.lens_light.stage_policy.*.fit_policy='frozen' "
                    "or implement an explicit multi-source-plane joint amplitude solver"
                )
            lens_amp_observation = self._source_plane_lens_light_amplitude_observation(
                y_obs, B, light_conv
            )
            default_b = self._amp_default(
                "lens_light", B, light_conv, y_obs=lens_amp_observation, comps=comps
            )
            b = self._amp_fixed_value(
                "lens_light", B, light_conv, default_tensor=default_b
            ).to(dtype=plane_basis.dtype, device=plane_basis.device).detach()
            self.last_amp_b = b.detach()
            fixed_foreground = b * light_conv

        if bool(kwargs.get("mock_gt_already_scaled", False)) or self.source_amplitude.is_absorbed:
            a = torch.ones((B, self.source_plane_count, 1, 1), dtype=plane_basis.dtype, device=plane_basis.device)
            self.last_amp_a = a.detach()
        elif update_amp and y_obs is not None:
            with torch.no_grad():
                a = self._update_source_plane_amplitudes_with_fixed_foreground(
                    plane_basis.detach(), fixed_foreground.detach(), y_obs.detach(), comps=comps, **kwargs
                )
            a = a.to(dtype=plane_basis.dtype, device=plane_basis.device).detach()
        else:
            default_a = self._amp_default("source", B, plane_basis, y_obs=y_obs, comps=comps)
            if self._is_amp_fixed_for_call("source", kwargs):
                a = self._amp_fixed_value("source", B, plane_basis, default_tensor=default_a)
            else:
                a = default_a
            a = a.detach()
            self.last_amp_a = a.detach()

        source_measurement = self._source_plane_measurement_from_components(comps, a)
        y_hat = source_measurement + fixed_foreground
        if bool(kwargs.get("log_amp_stats", False)):
            self._log_amp_stats("source_plane_amp", a)
            if lens_external:
                self._log_amp_stats("external_lens_light_effective_amp", b)
            else:
                self._log_amp_stats("lens_light_amp", b)
        return y_hat, a, b

    def _compose_measurement(self, comps, *, y_obs=None, update_amp=False, **kwargs):
        # A single configured source plane is still a normal one-source inference
        # problem.  It may use source-plane geometry (notably the outer-only J0946
        # scale relative to the inner-source kappa normalization), but its amplitude
        # and foreground composition should remain on the maintained single-image
        # path.  The dedicated composer is needed only when multiple independent
        # source amplitudes share one physical foreground and one kappa field.
        if self.source_planes_enabled and self.source_plane_count > 1:
            return self._compose_source_plane_measurement(
                comps, y_obs=y_obs, update_amp=update_amp, **kwargs
            )
        source_conv = comps["source_conv"]
        light_conv = comps.get("light_conv", None)
        source_external = str(comps.get("source_likelihood_source", "latent")) == "external"
        lens_external = str(comps.get("lens_light_likelihood_source", "latent")) == "external"

        mock_gt_already_scaled = bool(kwargs.get("mock_gt_already_scaled", False))
        B, C = source_conv.shape[:2]

        if source_external:
            a = self.set_external_source_amplitude_state(source_conv).to(
                dtype=source_conv.dtype, device=source_conv.device
            )
            fixed_source = a * source_conv
            if lens_external:
                if light_conv is None:
                    raise RuntimeError(
                        "External lens-light likelihood source is active but no fixed foreground was materialized"
                    )
                b = torch.ones((B, C, 1, 1), dtype=source_conv.dtype, device=source_conv.device)
                self.set_external_lens_light_amplitude_state(source_conv)
                y_hat = fixed_source + light_conv
            elif light_conv is None:
                b = torch.zeros((B, C, 1, 1), dtype=source_conv.dtype, device=source_conv.device)
                self.last_amp_b = b.detach()
                y_hat = fixed_source
            else:
                if update_amp and y_obs is not None:
                    with torch.no_grad():
                        b = self._update_lens_light_amplitude_with_fixed_source(
                            light_conv.detach(), fixed_source.detach(), y_obs.detach(), comps=comps, **kwargs
                        )
                    b = b.to(dtype=source_conv.dtype, device=source_conv.device).detach()
                else:
                    default_b = self._amp_default("lens_light", B, source_conv, y_obs=y_obs, comps=comps)
                    if self._is_amp_fixed_for_call("lens_light", kwargs):
                        b = self._amp_fixed_value("lens_light", B, source_conv, default_tensor=default_b)
                    else:
                        b = default_b
                    b = b.detach()
                    self.last_amp_b = b.detach()
                y_hat = fixed_source + b * light_conv
        elif lens_external:
            if light_conv is None:
                raise RuntimeError(
                    "External lens-light likelihood source is active but no fixed foreground was materialized"
                )
            b = torch.ones((B, C, 1, 1), dtype=source_conv.dtype, device=source_conv.device)
            self.set_external_lens_light_amplitude_state(source_conv)
            if mock_gt_already_scaled or self.source_amplitude.is_absorbed:
                a = torch.ones_like(b)
                self.last_amp_a = a.detach()
            elif update_amp and y_obs is not None:
                with torch.no_grad():
                    a = self._update_source_amplitude_with_fixed_foreground(
                        source_conv.detach(), light_conv.detach(), y_obs.detach(), comps=comps, **kwargs
                    )
                a = a.to(dtype=source_conv.dtype, device=source_conv.device).detach()
            else:
                default_a = self._amp_default("source", B, source_conv, y_obs=y_obs, comps=comps)
                if self._is_amp_fixed_for_call("source", kwargs):
                    a = self._amp_fixed_value("source", B, source_conv, default_tensor=default_a)
                else:
                    a = default_a
                a = a.detach()
                self.last_amp_a = a.detach()
            y_hat = a * source_conv + light_conv
        elif light_conv is None:
            b = torch.zeros((B, C, 1, 1), dtype=source_conv.dtype, device=source_conv.device)
            if mock_gt_already_scaled or self.source_amplitude.is_absorbed:
                a = torch.ones_like(b)
            elif update_amp and y_obs is not None:
                raise ValueError("source amplitude fitting without lens_light is not supported by the joint amplitude solver")
            else:
                a = self._amp_default("source", B, source_conv, y_obs=y_obs, comps=comps).detach()
            y_hat = a * source_conv
            self.last_amp_a = a.detach()
            self.last_amp_b = b.detach()
        elif mock_gt_already_scaled:
            a = torch.ones((B, C, 1, 1), dtype=source_conv.dtype, device=source_conv.device)
            b = torch.ones_like(a)
            y_hat = source_conv + light_conv
            self.last_amp_a = a.detach()
            self.last_amp_b = b.detach()
        else:
            if update_amp and (y_obs is not None):
                with torch.no_grad():
                    a, b = self._update_amplitudes(
                        source_conv.detach(), light_conv.detach(), y_obs.detach(), comps=comps, **kwargs
                    )
                a = a.to(dtype=source_conv.dtype, device=source_conv.device).detach()
                b = b.to(dtype=source_conv.dtype, device=source_conv.device).detach()
            else:
                default_a = self._amp_default("source", B, source_conv, y_obs=y_obs, comps=comps)
                default_b = self._amp_default("lens_light", B, source_conv, y_obs=y_obs, comps=comps)
                if self._is_amp_fixed_for_call("source", kwargs):
                    a = self._amp_fixed_value("source", B, source_conv, default_tensor=default_a)
                else:
                    a = default_a
                if self._is_amp_fixed_for_call("lens_light", kwargs):
                    b = self._amp_fixed_value("lens_light", B, source_conv, default_tensor=default_b)
                else:
                    b = default_b
                a = a.detach()
                b = b.detach()
                self.last_amp_a = a.detach()
                self.last_amp_b = b.detach()
            y_hat = a * source_conv + b * light_conv

        if bool(kwargs.get("log_amp_stats", False)):
            if source_external:
                self._log_amp_stats("external_source_light_effective_amp", a)
            else:
                self._log_amp_stats("source_amp", a)
            if lens_external:
                self._log_amp_stats("external_lens_light_effective_amp", b)
            else:
                self._log_amp_stats("lens_light_amp", b)
        return y_hat, a, b

    def forward(self, source, convergence, lens_light=None, gt_input=False, **kwargs):
        # y_obs is used only by amplitude fitting.  Remove it from kwargs before
        # forwarding to _compose_measurement to avoid passing it once explicitly
        # and once through **kwargs.
        y_obs = kwargs.pop("y_obs", None)
        comps = self._forward_components(source, convergence, lens_light=lens_light, gt_input=gt_input, **kwargs)
        y_hat, _, _ = self._compose_measurement(
            comps,
            y_obs=y_obs,
            update_amp=self._should_update_amp(kwargs.get("update_ab", None), comps.get("light_conv", None) is not None, context="forward"),
            **kwargs,
        )
        return y_hat

    def forward_with_lens_light(self, source, convergence, lens_light, **kwargs):
        gt_input = bool(kwargs.pop("gt_input", False))
        return self.forward(
            source,
            convergence,
            lens_light=lens_light,
            gt_input=gt_input,
            **kwargs,
        )

    def forward_source_only_with_amplitude(self, source, convergence, *, amplitude, gt_input=False, **kwargs):
        """Render only the lensed-source measurement with an explicit amplitude.

        This diagnostic path intentionally bypasses ``_compose_measurement`` so
        it cannot overwrite the cached source/lens-light amplitude state.  It is
        used by trajectory recording after a full forward has established the
        exact pre- or post-update amplitude for the same latent state.
        """
        if amplitude is None:
            raise ValueError("forward_source_only_with_amplitude requires an explicit source amplitude")
        kwargs = dict(kwargs)
        kwargs.pop("y_obs", None)
        kwargs.pop("update_ab", None)
        comps = self._forward_components(
            source,
            convergence,
            lens_light=None,
            gt_input=bool(gt_input),
            **kwargs,
        )
        source_conv = comps["source_conv"]
        if self.source_planes_enabled:
            return self._source_plane_measurement_from_components(comps, amplitude)
        amp = self._broadcast_batch_scalar(
            amplitude,
            int(source_conv.shape[0]),
            source_conv,
            default=1.0,
        ).to(dtype=source_conv.dtype, device=source_conv.device)
        return amp * source_conv

    def forward_measurement_components_with_amplitudes(
        self,
        source,
        convergence,
        lens_light=None,
        *,
        source_amplitude,
        lens_light_amplitude=None,
        gt_input=False,
        **kwargs,
    ):
        """Render explicit-amplitude measurement components without state mutation.

        This is the canonical diagnostic/evaluation forward.  It evaluates the
        same physical source ray tracing, lens-light rendering, resampling, and
        PSF convolution as :meth:`forward`, but it never reads or writes the
        cached amplitude state and never performs amplitude fitting.
        """
        if source_amplitude is None:
            raise ValueError(
                "forward_measurement_components_with_amplitudes requires source_amplitude"
            )
        kwargs = dict(kwargs)
        kwargs.pop("y_obs", None)
        kwargs.pop("update_ab", None)
        kwargs.pop("mock_gt_already_scaled", None)
        comps = self._forward_components(
            source,
            convergence,
            lens_light=lens_light,
            gt_input=bool(gt_input),
            **kwargs,
        )
        source_conv = comps["source_conv"]
        source_pre_psf_basis = comps["source_image_pre_psf"]
        source_external = str(comps.get("source_likelihood_source", "latent")) == "external"
        source_planes_pre_psf = None
        if self.source_planes_enabled:
            if source_external:
                raise ValueError("source-plane mode does not support external source likelihood ownership")
            source_measurement = self._source_plane_measurement_from_components(
                comps, source_amplitude
            )
            plane_pre_psf = comps["source_plane_image_pre_psf"]
            plane_masks = comps["source_plane_allowed_masks"].to(
                dtype=plane_pre_psf.dtype, device=plane_pre_psf.device
            )
            amp_planes_pre_psf = self._broadcast_batch_scalar(
                source_amplitude,
                int(plane_pre_psf.shape[0]),
                plane_pre_psf,
                default=1.0,
            ).to(dtype=plane_pre_psf.dtype, device=plane_pre_psf.device)
            source_planes_pre_psf = amp_planes_pre_psf * plane_pre_psf * plane_masks
            source_pre_psf = source_planes_pre_psf.sum(dim=1, keepdim=True)
        else:
            if source_external:
                amp_source = self.external_source_reference_amplitude_for(source_conv).to(
                    dtype=source_conv.dtype, device=source_conv.device
                )
            else:
                amp_source = self._broadcast_batch_scalar(
                    source_amplitude,
                    int(source_conv.shape[0]),
                    source_conv,
                    default=1.0,
                ).to(dtype=source_conv.dtype, device=source_conv.device)
            source_measurement = amp_source * source_conv
            source_pre_psf = amp_source * source_pre_psf_basis

        light_conv = comps.get("light_conv", None)
        external_active = str(comps.get("lens_light_likelihood_source", "latent")) == "external"
        # This API has historically used ``lens_light=None`` to request an
        # explicit source-only forward. Preserve that contract even while the
        # operator's full likelihood is externally anchored.
        if lens_light is None:
            lens_light_measurement = torch.zeros_like(source_measurement)
        elif light_conv is None:
            lens_light_measurement = torch.zeros_like(source_measurement)
        elif external_active:
            # The external reference is already a physical amplitude-scaled
            # likelihood contribution.  Ignore latent lens-light amplitude.
            lens_light_measurement = light_conv
        else:
            if lens_light_amplitude is None:
                raise ValueError(
                    "lens_light_amplitude is required when latent lens_light is supplied"
                )
            amp_lens_light = self._broadcast_batch_scalar(
                lens_light_amplitude,
                int(light_conv.shape[0]),
                light_conv,
                default=1.0,
            ).to(dtype=light_conv.dtype, device=light_conv.device)
            lens_light_measurement = amp_lens_light * light_conv

        out = {
            "source": source_measurement,
            "source_pre_psf": source_pre_psf,
            "lens_light": lens_light_measurement,
            "total": source_measurement + lens_light_measurement,
        }
        if self.source_planes_enabled:
            plane_basis = comps["source_plane_conv_allowed"]
            plane_basis_full = comps["source_plane_conv"]
            amp_planes = self._broadcast_batch_scalar(
                source_amplitude, int(plane_basis.shape[0]), plane_basis, default=1.0
            ).to(dtype=plane_basis.dtype, device=plane_basis.device)
            source_planes_likelihood = amp_planes * plane_basis
            source_planes_full = amp_planes * plane_basis_full
            source_full = source_planes_full.sum(dim=1, keepdim=True)
            out.update(
                {
                    "source_planes": source_planes_likelihood,
                    "source_planes_pre_psf": source_planes_pre_psf,
                    "source_planes_full": source_planes_full,
                    "source_full": source_full,
                    "total_full": source_full + lens_light_measurement,
                    "source_plane_fields_physical": comps["source_phys"],
                    "source_plane_allowed_masks": comps["source_plane_allowed_masks"],
                    "source_plane_forbidden_masks": comps["source_plane_forbidden_masks"],
                    "source_plane_deflection_scales": comps["source_plane_deflection_scales"],
                    "kappa_physical": comps["kappa_phys"],
                }
            )
        return out

    def __call__(self, source, convergence, lens_light=None, gt_input=False, **kwargs):
        return self.forward(source, convergence, lens_light=lens_light, gt_input=gt_input, **kwargs)

    def loss(self, source, convergence, y, lens_light=None, verbose=False, reg_scales=None, loss_mode="original", **kwargs):
        total_loss_vec = self._total_loss_vec_from_latents(
            source_lat=source,
            kappa_lat=convergence,
            lens_light_lat=lens_light,
            y=y,
            verbose=verbose,
            reg_scales=reg_scales,
            loss_mode=loss_mode,
            **kwargs,
        )
        return total_loss_vec

    def _measurement_data_energy_from_prediction(
        self,
        *,
        prediction,
        observation,
        gradient_variable,
        comps,
        loss_mode="original",
        eps=1.0e-12,
    ):
        """Authoritative measurement data-energy evaluation for inference and diagnostics."""
        gradient_variable = str(gradient_variable or "").lower()
        if gradient_variable == "kappa":
            gradient_variable = "convergence"
        if gradient_variable == "light":
            gradient_variable = "lens_light"
        mask = self._resolve_gradient_mask_for_variable(gradient_variable, prediction, comps=comps)
        band_weight = self._likelihood_band_weight_map(gradient_variable, prediction).to(
            dtype=prediction.dtype, device=prediction.device
        )
        hard_valid = self._hard_valid_mask_like(prediction).to(
            dtype=prediction.dtype, device=prediction.device
        )
        pixel_weight = hard_valid * band_weight
        if mask is not None:
            pixel_weight = pixel_weight * mask.to(dtype=prediction.dtype, device=prediction.device)
        return evaluate_data_energy(
            noise_type=str(getattr(self, "noise_type", "gaussian")).lower(),
            prediction=prediction,
            observation=observation,
            pixel_weight=pixel_weight,
            loss_mode=loss_mode,
            eps=eps,
            noise_err=getattr(self, "noise_err", None),
            noise_err_is_variance=bool(getattr(self, "noise_err_is_variance", False)),
            poisson_rate=getattr(self, "poisson_rate", 1.0),
            poisson_obs_in_count_space=bool(getattr(self, "poisson_obs_in_count_space", False)),
            poisson_background_counts=getattr(self, "poisson_background_counts", 0.0),
            poisson_var_floor=getattr(self, "poisson_var_floor", 0.0),
            poisson_extra_var=getattr(self, "poisson_extra_var", 0.0),
            poisson_surrogate_fix=bool(getattr(self, "poisson_surrogate_fix", False)),
            model_variance_exposure_time=getattr(self, "model_variance_exposure_time", None),
            model_variance_noise_correlation_factor=getattr(
                self, "model_variance_noise_correlation_factor", None
            ),
            model_variance_fixed_variance=getattr(self, "model_variance_fixed_variance", None),
            model_variance_variance_floor=float(
                getattr(self, "model_variance_variance_floor", eps)
            ),
        )

    def _total_loss_vec_from_latents(
        self,
        source_lat,
        kappa_lat,
        y,
        *,
        lens_light_lat=None,
        verbose: bool = False,
        reg_scales=None,
        loss_mode: str = "original",
        eps: float = 1e-12,
        **kwargs,
    ):
        self.validate_tensor_geometry(
            image=y,
            context=str(kwargs.get("geometry_context", "")),
        )
        comps = self._forward_components(
            source_lat,
            kappa_lat,
            lens_light=lens_light_lat,
            gt_input=False,
            **kwargs,
        )

        # Optional detached convergence references for kappa-weighted regularizers.
        # ``kappa_prior_latent`` is supplied by samplers from the prior-side
        # denoised state (DAPS/DPS x0hat; PnP-DM current prior-side x).
        # ``kappa_likelihood_ref`` is always the current likelihood-side physical
        # convergence used in the data-consistency step.
        kappa_prior_ref = None
        if kwargs.get("kappa_prior_latent", None) is not None:
            kappa_prior_lat = kwargs["kappa_prior_latent"].detach().to(
                dtype=kappa_lat.dtype,
                device=kappa_lat.device,
            )
            kappa_prior_ref = self._prepare_kappa_latent(kappa_prior_lat, gt_input=False).detach()
        elif kwargs.get("kappa_prior_ref", None) is not None:
            kappa_prior_ref = kwargs["kappa_prior_ref"].detach().to(
                dtype=comps["kappa_phys"].dtype,
                device=comps["kappa_phys"].device,
            )

        kappa_likelihood_ref = comps.get("kappa_phys", kappa_lat).detach()

        source_prior_ref = None
        if kwargs.get("source_prior_latent", None) is not None:
            source_prior_lat = kwargs["source_prior_latent"].detach().to(
                dtype=source_lat.dtype,
                device=source_lat.device,
            )
            source_prior_ref = self._prepare_source_latent(source_prior_lat, gt_input=False).detach()
        elif kwargs.get("source_prior_ref", None) is not None:
            source_prior_ref = kwargs["source_prior_ref"].detach().to(
                dtype=comps["source_phys"].dtype,
                device=comps["source_phys"].device,
            )

        lens_light_prior_ref = None
        if lens_light_lat is not None and kwargs.get("lens_light_prior_latent", None) is not None:
            lens_light_prior_lat = kwargs["lens_light_prior_latent"].detach().to(
                dtype=lens_light_lat.dtype,
                device=lens_light_lat.device,
            )
            lens_light_prior_ref = self._prepare_lens_light_latent(lens_light_prior_lat, gt_input=False).detach()
        elif kwargs.get("lens_light_prior_ref", None) is not None:
            lens_light_prior_ref = kwargs["lens_light_prior_ref"].detach().to(
                dtype=(comps["lens_light_phys"].dtype if comps.get("lens_light_phys", None) is not None else source_lat.dtype),
                device=(comps["lens_light_phys"].device if comps.get("lens_light_phys", None) is not None else source_lat.device),
            )

        y_obs = y.to(dtype=source_lat.dtype, device=source_lat.device)
        y_hat, amp_a, amp_b = self._compose_measurement(
            comps,
            y_obs=y_obs,
            update_amp=self._should_update_amp(kwargs.get("update_ab", None), lens_light_lat is not None, context="likelihood"),
            **kwargs,
        )
        y_hat = y_hat.to(dtype=source_lat.dtype)

        # Image-plane source-support regularizers must be anchored in the
        # measurement rather than in the currently reconstructed source.  The
        # foreground term is exactly the lens-light contribution used by the
        # likelihood: external light is already a physical post-PSF component,
        # while latent light still needs its fitted/fixed amplitude.
        needs_source_flux_proxy = any(
            str(reg.get("name", "")) == "source_arc_support_from_backprojection"
            and getattr(reg.get("func", None), "source_support_mode", None) == "flux_mean"
            for reg in self.regularizers.get("image_plane", [])
        )
        source_flux_proxy = (
            self._source_flux_proxy_from_components(y_obs, comps, amp_b)
            if needs_source_flux_proxy
            else None
        )

        gradient_variable = str(kwargs.get("gradient_variable", kwargs.get("wrt_name", ""))).lower()
        if gradient_variable == "kappa":
            gradient_variable = "convergence"
        if gradient_variable == "light":
            gradient_variable = "lens_light"
        mask = self._resolve_gradient_mask_for_variable(gradient_variable, y_hat, comps=comps)
        noise_type = str(getattr(self, "noise_type", "gaussian")).lower()

        band_weight = self._likelihood_band_weight_map(gradient_variable, y_hat).to(
            dtype=y_hat.dtype,
            device=y_hat.device,
        )
        hard_valid = self._hard_valid_mask_like(y_hat).to(dtype=y_hat.dtype, device=y_hat.device)
        pixel_weight = hard_valid * band_weight
        if mask is not None:
            pixel_weight = pixel_weight * mask.to(dtype=y_hat.dtype, device=y_hat.device)

        likelihood_result = evaluate_data_energy(
            noise_type=noise_type,
            prediction=y_hat,
            observation=y_obs,
            pixel_weight=pixel_weight,
            loss_mode=loss_mode,
            eps=eps,
            noise_err=getattr(self, "noise_err", None),
            noise_err_is_variance=bool(getattr(self, "noise_err_is_variance", False)),
            poisson_rate=getattr(self, "poisson_rate", 1.0),
            poisson_obs_in_count_space=bool(getattr(self, "poisson_obs_in_count_space", False)),
            poisson_background_counts=getattr(self, "poisson_background_counts", 0.0),
            poisson_var_floor=getattr(self, "poisson_var_floor", 0.0),
            poisson_extra_var=getattr(self, "poisson_extra_var", 0.0),
            poisson_surrogate_fix=bool(getattr(self, "poisson_surrogate_fix", False)),
            model_variance_exposure_time=getattr(self, "model_variance_exposure_time", None),
            model_variance_noise_correlation_factor=getattr(
                self, "model_variance_noise_correlation_factor", None
            ),
            model_variance_fixed_variance=getattr(self, "model_variance_fixed_variance", None),
            model_variance_variance_floor=float(
                getattr(self, "model_variance_variance_floor", eps)
            ),
        )
        data_loss_vec = likelihood_result.data_energy_vec

        regularizers_enabled = True
        regularizer_ratio = 1.0
        regularizer_stage = None
        regularizer_inner_state_token = None
        if reg_scales is not None:
            regularizer_ratio = float(reg_scales.get("regularizer_ratio", reg_scales.get("ratio", 1.0)))
            regularizer_stage = reg_scales.get("regularizer_stage", None)
            regularizer_inner_state_token = reg_scales.get("regularizer_inner_state_token", None)
            scale_keys = ("source", "convergence", "lens_light", "light", "coupling", "image_plane")
            regularizers_enabled = any(float(reg_scales.get(k, 0.0) or 0.0) != 0.0 for k in scale_keys)

        zero_vec = torch.zeros_like(data_loss_vec)
        collect_reg_details = bool(kwargs.get("return_components", False))
        reg_details = []

        # Single-field regularizers operate on semantic physical-domain fields.
        # This keeps their domain consistent with coupling regularizers and
        # avoids re-applying latent inverse transforms inside regularizers.
        # Gradients still flow to latents through the differentiable
        # latent->physical transforms stored in ``comps``.
        source_reg_field = comps.get("source_phys", source_lat)
        kappa_reg_field = comps.get("kappa_phys", kappa_lat)
        lens_light_reg_field = comps.get("lens_light_phys", lens_light_lat)

        # When a sampler requests a data-only gradient, reg_scales are set to
        # zero. Do not evaluate the corresponding regularizer loss and then
        # multiply by zero: that can still contaminate the graph via 0 * NaN.
        if regularizers_enabled and self.regularizers.get("source", []):
            reg_loss_source, detail_source = self._reg_loss_and_decay_map(
                "source",
                source_reg_field,
                verbose=verbose,
                reduce="none",
                regularizer_ratio=regularizer_ratio,
                regularizer_stage=regularizer_stage,
                regularizer_inner_state_token=regularizer_inner_state_token,
                mask_ref=y_hat,
                mask_comps=comps,
                observation_image=y_obs,
                current_variable=gradient_variable,
                prior_consistency_ref=source_prior_ref,
                return_details=collect_reg_details,
            )
            if detail_source:
                reg_details.extend(detail_source)
        else:
            reg_loss_source = zero_vec

        if regularizers_enabled and self.regularizers.get("kappa", []):
            reg_loss_conv, detail_kappa = self._reg_loss_and_decay_map(
                "kappa",
                kappa_reg_field,
                verbose=verbose,
                reduce="none",
                regularizer_ratio=regularizer_ratio,
                regularizer_stage=regularizer_stage,
                regularizer_inner_state_token=regularizer_inner_state_token,
                mask_ref=y_hat,
                mask_comps=comps,
                observation_image=y_obs,
                current_variable=gradient_variable,
                kappa_prior_ref=kappa_prior_ref,
                kappa_likelihood_ref=kappa_likelihood_ref,
                prior_consistency_ref=kappa_prior_ref,
                return_details=collect_reg_details,
            )
            if detail_kappa:
                reg_details.extend(detail_kappa)
        else:
            reg_loss_conv = zero_vec

        if lens_light_reg_field is not None and regularizers_enabled and self.regularizers.get("lens_light", []):
            reg_loss_light, detail_light = self._reg_loss_and_decay_map(
                "lens_light",
                lens_light_reg_field,
                verbose=verbose,
                reduce="none",
                kappa_phys=kappa_reg_field.detach(),
                regularizer_ratio=regularizer_ratio,
                regularizer_stage=regularizer_stage,
                regularizer_inner_state_token=regularizer_inner_state_token,
                mask_ref=y_hat,
                mask_comps=comps,
                observation_image=y_obs,
                amp_a=amp_a,
                lens_light_amp_b=amp_b,
                current_variable=gradient_variable,
                prior_consistency_ref=lens_light_prior_ref,
                return_details=collect_reg_details,
            )
            if detail_light:
                reg_details.extend(detail_light)
        else:
            reg_loss_light = zero_vec

        if regularizers_enabled and self.regularizers.get("image_plane", []):
            reg_loss_image_plane, detail_image_plane = self._reg_loss_and_decay_map(
                "image_plane",
                comps["source_conv"],
                verbose=verbose,
                reduce="none",
                regularizer_ratio=regularizer_ratio,
                regularizer_stage=regularizer_stage,
                regularizer_inner_state_token=regularizer_inner_state_token,
                mask_ref=y_hat,
                mask_comps=comps,
                observation_image=y_obs,
                amp_a=amp_a,
                amp_b=amp_b,
                kappa_phys=kappa_reg_field,
                source_flux_proxy=source_flux_proxy,
                current_variable=gradient_variable,
                return_details=collect_reg_details,
            )
            if detail_image_plane:
                reg_details.extend(detail_image_plane)
        else:
            reg_loss_image_plane = zero_vec

        coupling_parts = {}
        coupling_loss_vec = zero_vec

        regularizer_loss_vec = (
            reg_loss_source
            + reg_loss_conv
            + reg_loss_light
            + reg_loss_image_plane
            + coupling_loss_vec
        )
        total_vec = data_loss_vec + regularizer_loss_vec

        if kwargs.get("return_components", False):
            out = {
                "loss_vec": total_vec,
                "loss_data_vec": data_loss_vec,
                "loss_regularizer_vec": regularizer_loss_vec,
                "reg_loss_source_vec": reg_loss_source,
                "reg_loss_kappa_vec": reg_loss_conv,
                "reg_loss_lens_light_vec": reg_loss_light,
                "reg_loss_coupling_vec": coupling_loss_vec,
                "reg_loss_source_scaled_vec": reg_loss_source,
                "reg_loss_kappa_scaled_vec": reg_loss_conv,
                "reg_loss_lens_light_scaled_vec": reg_loss_light,
                "reg_loss_image_plane_vec": reg_loss_image_plane,
                "reg_loss_image_plane_scaled_vec": reg_loss_image_plane,
                "reg_loss_coupling_scaled_vec": coupling_loss_vec,
                "coupling_loss_vec": coupling_loss_vec,
                "y_hat": y_hat,
                "amp_a": amp_a,
                "amp_b": amp_b,
                "source_conv": comps["source_conv"],
                "source_image_pre_psf": comps.get("source_image_pre_psf", None),
                "kappa_phys": comps.get("kappa_phys", None),
                "lens_light_phys": comps.get("lens_light_phys", None),
                "lens_light_image": comps.get("lens_light_image", None),
                "light_conv": comps.get("light_conv", None),
            }
            if likelihood_result.fixed_chi2_vec is not None:
                out["measurement_chi2_fixed_varmap_vec"] = likelihood_result.fixed_chi2_vec
            if noise_type == "poisson_gaussian_model_var":
                out["measurement_chi2_model_var_vec"] = likelihood_result.model_chi2_vec
                out["measurement_log_variance_ratio_vec"] = likelihood_result.log_variance_ratio_vec
                out["measurement_data_energy_2nll_vec"] = likelihood_result.data_energy_vec
                effective_variance = likelihood_result.effective_variance
                if torch.is_tensor(effective_variance):
                    valid_float = hard_valid.to(
                        dtype=effective_variance.dtype,
                        device=effective_variance.device,
                    )
                    valid_count = valid_float.flatten(1).sum(-1).clamp_min(1.0)
                    out["measurement_effective_variance_mean_vec"] = (
                        effective_variance * valid_float
                    ).flatten(1).sum(-1) / valid_count
                    reference_variance = likelihood_result.reference_variance
                    if torch.is_tensor(reference_variance):
                        sigma_ratio = torch.sqrt(effective_variance / reference_variance)
                        out["measurement_sigma_ratio_mean_vec"] = (
                            sigma_ratio * valid_float
                        ).flatten(1).sum(-1) / valid_count
                    out["measurement_valid_count_vec"] = valid_count
            for detail in reg_details:
                dkey = str(detail.get("key", "regularizer"))
                dloss = detail.get("loss", None)
                if torch.is_tensor(dloss):
                    out[f"reg_loss_detail_{dkey}_vec"] = dloss
                    out[f"reg_loss_detail_{dkey}_scaled_vec"] = dloss
                dsched = detail.get("schedule_factor", None)
                if torch.is_tensor(dsched):
                    out[f"reg_loss_detail_{dkey}_schedule_vec"] = dsched
                for diag_name, diag_value in (detail.get("diagnostics", {}) or {}).items():
                    if torch.is_tensor(diag_value):
                        out[f"reg_diag_detail_{dkey}_{diag_name}_vec"] = diag_value
            for part_name, part_val in coupling_parts.items():
                out[f"reg_loss_{part_name}_vec"] = part_val
                out[f"reg_loss_{part_name}_scaled_vec"] = part_val
            return out

        return total_vec

    def _sanitize_per_sample_zero_(self, g):
        if g is None:
            return None
        B = g.shape[0]
        flat = g.view(B, -1)
        bad = ~torch.isfinite(flat).all(dim=1)
        if bad.any():
            g = g.clone()
            g[bad] = 0.0
        return g

    @staticmethod
    def _finite_gradient_samples(*gradients):
        """Return the batch entries whose supplied gradients are all finite."""
        if not gradients:
            raise ValueError("at least one gradient tensor is required")
        first = gradients[0]
        if not torch.is_tensor(first) or first.ndim == 0:
            raise ValueError("gradient decomposition tensors must include a batch dimension")
        batch_size = int(first.shape[0])
        finite = torch.ones(batch_size, dtype=torch.bool, device=first.device)
        for gradient in gradients:
            if not torch.is_tensor(gradient):
                raise TypeError("gradient decomposition entries must be tensors")
            if int(gradient.shape[0]) != batch_size:
                raise ValueError("gradient decomposition tensors must have matching batch sizes")
            finite = finite & torch.isfinite(gradient).reshape(batch_size, -1).all(dim=1)
        return finite

    @staticmethod
    def _compose_effective_gradient_decomposition(
        data_gradient,
        regularizer_gradient_raw,
        regularizer_gradient_delta,
    ):
        """Compose one authoritative effective data/regularizer gradient split.

        Gradient-policy transforms intentionally modify only a regularizer
        update direction after the ordinary loss VJPs have been computed.
        Construct the effective regularizer branch first, then define the total
        gradient from ``data + effective_regularizer``.  Do not independently
        mutate both the total and regularizer gradients: with large cancelling
        float32 terms, algebraically equivalent operation order can otherwise
        violate the sampler's strict decomposition invariant.
        """
        if not all(
            torch.is_tensor(value)
            for value in (data_gradient, regularizer_gradient_raw, regularizer_gradient_delta)
        ):
            raise TypeError(
                "effective gradient decomposition requires tensor data, regularizer, and delta gradients"
            )
        if not (
            data_gradient.shape
            == regularizer_gradient_raw.shape
            == regularizer_gradient_delta.shape
        ):
            raise ValueError(
                "effective gradient decomposition requires matching data, regularizer, and delta shapes"
            )
        regularizer_gradient_effective = regularizer_gradient_raw + regularizer_gradient_delta
        total_gradient_effective = data_gradient + regularizer_gradient_effective
        return total_gradient_effective, regularizer_gradient_effective

    @classmethod
    def _validate_gradient_decomposition(cls, data_gradient, regularizer_gradient, total_gradient):
        """Validate reconstruction on finite samples without hiding bad samples.

        DAPS and PnP-DM already handle NaN/Inf scores per batch entry by freezing
        only the affected chain.  A batch-global ``torch.allclose`` rejects NaN
        entries before that sampler policy can run.  Keep the reconstruction
        assertion strict for every fully finite sample, while returning the
        non-finite entries unchanged for the sampler to classify.
        """
        finite_samples = cls._finite_gradient_samples(
            data_gradient,
            regularizer_gradient,
            total_gradient,
        )
        if bool(finite_samples.any()):
            reconstructed = data_gradient[finite_samples] + regularizer_gradient[finite_samples]
            if not torch.allclose(
                reconstructed,
                total_gradient[finite_samples],
                rtol=1.0e-5,
                atol=1.0e-7,
            ):
                raise RuntimeError("Data and regularizer gradients do not reconstruct the total gradient")
        return finite_samples

    def gradient(
        self,
        *op_inputs,
        y,
        wrt: int = 0,
        return_loss: bool = False,
        return_components: bool = False,
        verbose: bool = False,
        reg_scales=None,
        **kwargs,
    ):
        if int(wrt) == 0 and self.source_likelihood_uses_external:
            raise RuntimeError(
                "Source likelihood gradient was requested while the fixed external source endpoint is active. "
                "The sampler must omit source from likelihood MCMC variables until release."
            )
        if int(wrt) == 2 and self.lens_light_likelihood_uses_external:
            raise RuntimeError(
                "Lens-light likelihood gradient was requested while the fixed external foreground is active. "
                "The sampler must omit lens_light from likelihood MCMC variables until release."
            )

        # DAPS/PnP sampler methods are usually decorated with ``@torch.no_grad()``
        # because the diffusion-prior step should not build a graph. The data
        # consistency/MCMC step is the exception: it must differentiate the
        # measurement loss with respect to the requested latent. Keep the
        # gradient-enabled region local to this method so callers do not need to
        # remember to wrap every operator.gradient(...) call in torch.enable_grad().
        with torch.enable_grad():
            inputs = list(op_inputs)
            if wrt < 0 or wrt >= len(inputs):
                raise IndexError(f"wrt index {wrt} out of range for {len(inputs)} operator inputs")
            inputs[wrt] = inputs[wrt].clone().detach().requires_grad_(True)

            source_lat = inputs[0]
            kappa_lat = inputs[1]
            lens_light_lat = inputs[2] if len(inputs) >= 3 else None

            def _var_for_wrt():
                if wrt == 0:
                    return "source"
                if wrt == 1:
                    return "convergence"
                if wrt == 2:
                    return "lens_light"
                return ""

            # Keep one canonical semantic-shape contract.  In ordinary
            # multiband mode source/lens-light channels both match bands; in
            # source-plane mode source has P channels while lens light remains
            # the physical-band count.  Duplicating the historical equality
            # check here would reject the valid Jackpot state.
            self._validate_semantic_shapes(source_lat, kappa_lat, lens_light_lat)

            call_kwargs = dict(kwargs)
            want_gradient_decomposition = bool(
                call_kwargs.pop("return_gradient_decomposition", False)
            )
            want_reg_grad_details = bool(call_kwargs.pop("return_reg_grad_details", False))
            transformed_central_regs = (
                self._active_transformed_central_kappa_regularizers(reg_scales)
                if int(wrt) == 1
                else []
            )
            internal_return_components = bool(return_components or transformed_central_regs)
            if "gradient_variable" not in call_kwargs:
                call_kwargs["gradient_variable"] = _var_for_wrt()
            if internal_return_components:
                call_kwargs["return_components"] = True
                with runtime_section(self, "operator/loss_forward", detail=True):
                    loss_components = self._total_loss_vec_from_latents(
                        source_lat=source_lat,
                        kappa_lat=kappa_lat,
                        lens_light_lat=lens_light_lat,
                        y=y,
                        verbose=verbose,
                        reg_scales=reg_scales,
                        loss_mode="original",
                        **call_kwargs,
                    )
                total_loss_vec = loss_components["loss_vec"]
            else:
                loss_components = None
                with runtime_section(self, "operator/loss_forward", detail=True):
                    total_loss_vec = self._total_loss_vec_from_latents(
                        source_lat=source_lat,
                        kappa_lat=kappa_lat,
                        lens_light_lat=lens_light_lat,
                        y=y,
                        verbose=verbose,
                        reg_scales=reg_scales,
                        loss_mode="original",
                        **call_kwargs,
                    )

            total_loss = total_loss_vec.sum()
            detail_grad_tensors = {}
            central_policy_details = {}
            data_grad_tensor = None
            regularizer_grad_tensor = None
            need_split_gradients = want_gradient_decomposition or want_reg_grad_details
            if return_components and need_split_gradients and isinstance(loss_components, dict):
                data_loss_vec = loss_components.get("loss_data_vec", None)
                if not torch.is_tensor(data_loss_vec):
                    raise RuntimeError("Gradient decomposition requires loss_data_vec in operator components")
                regularizer_loss_vec = loss_components.get("loss_regularizer_vec", None)
                if not torch.is_tensor(regularizer_loss_vec):
                    raise RuntimeError(
                        "Gradient decomposition requires loss_regularizer_vec in operator components"
                    )

                data_loss = data_loss_vec.sum()
                if not data_loss.requires_grad:
                    raise RuntimeError(
                        "The data loss is detached from the requested variable during gradient decomposition"
                    )
                with runtime_section(self, "operator/data_vjp", detail=True):
                    data_grad_tensor = torch.autograd.grad(
                        data_loss,
                        inputs[wrt],
                        retain_graph=True,
                        allow_unused=True,
                    )[0]
                if data_grad_tensor is None:
                    raise RuntimeError(
                        "The data loss does not depend on the requested variable during gradient decomposition"
                    )

                regularizer_loss = regularizer_loss_vec.sum()
                if regularizer_loss.requires_grad:
                    with runtime_section(self, "operator/regularizer_shared_vjp", detail=True):
                        regularizer_grad_tensor = torch.autograd.grad(
                            regularizer_loss,
                            inputs[wrt],
                            retain_graph=True,
                            allow_unused=True,
                        )[0]
                if regularizer_grad_tensor is None:
                    regularizer_grad_tensor = torch.zeros_like(data_grad_tensor)

                g = (data_grad_tensor + regularizer_grad_tensor).clone()

                if want_reg_grad_details:
                    for key in sorted(loss_components.keys()):
                        if not (key.startswith("reg_loss_detail_") and key.endswith("_scaled_vec")):
                            continue
                        dkey = key[len("reg_loss_detail_"):-len("_scaled_vec")]
                        dloss_vec = loss_components.get(key)
                        if not torch.is_tensor(dloss_vec) or not dloss_vec.requires_grad:
                            continue
                        with runtime_section(
                            # These VJPs already exist only at sparse reg/data
                            # diagnostic checkpoints. Time every such probe;
                            # applying detail_sample_every again would leave an
                            # unnecessarily noisy estimate without saving any
                            # gradient computation.
                            self, f"operator/sparse_individual_vjp/{dkey}", detail=False
                        ):
                            dg = torch.autograd.grad(
                                dloss_vec.sum(),
                                inputs[wrt],
                                retain_graph=True,
                                allow_unused=True,
                            )[0]
                        if dg is not None and torch.is_tensor(dg):
                            detail_grad_tensors[dkey] = dg.detach()
            else:
                if not total_loss.requires_grad:
                    raise RuntimeError(
                        "StrongLensingOperator_Multi.gradient constructed a loss that is detached "
                        "from the requested variable. Check that the requested wrt input affects "
                        "the forward model and that the call was not executed under a custom "
                        "no-grad/inference-mode context."
                    )
                with runtime_section(self, "operator/total_vjp", detail=True):
                    g = torch.autograd.grad(
                        total_loss,
                        inputs[wrt],
                        retain_graph=bool(transformed_central_regs),
                    )[0]

            if transformed_central_regs:
                kappa_phys_graph = loss_components.get("kappa_phys", None)
                if not torch.is_tensor(kappa_phys_graph):
                    raise RuntimeError(
                        "central kappa-gradient transformation requires kappa_phys in loss components"
                    )
                observation_center = getattr(self, "_resolved_observation_center_yx", None)
                observation_center_shape = getattr(self, "_resolved_observation_center_shape_hw", None)
                if observation_center is None or observation_center_shape is None:
                    raise RuntimeError(
                        "central kappa-gradient transformation requires the dataset-resolved observation center"
                    )
                central_latent_delta_total = torch.zeros_like(g)
                for reg in transformed_central_regs:
                    dkey = str(reg.get("diag_key"))
                    detail_key = f"reg_loss_detail_{dkey}_scaled_vec"
                    dloss_vec = loss_components.get(detail_key, None)
                    if not torch.is_tensor(dloss_vec) or not dloss_vec.requires_grad:
                        raise RuntimeError(
                            f"central kappa-gradient transformation could not find graph-connected {detail_key}"
                        )
                    with runtime_section(self, f"operator/central_policy_raw_vjp/{dkey}", detail=True):
                        raw_phys_grad = torch.autograd.grad(
                            dloss_vec.sum(),
                            kappa_phys_graph,
                            retain_graph=True,
                            allow_unused=True,
                        )[0]
                    if raw_phys_grad is None:
                        raise RuntimeError(
                            "central kappa-gradient transformation could not recover the raw physical central gradient"
                        )
                    func = reg.get("func")
                    effective_phys_grad, policy_meta = func.transform_kappa_gradient(
                        raw_phys_grad,
                        kappa_phys_graph.detach(),
                        observation_center_yx=observation_center,
                        observation_center_shape_hw=observation_center_shape,
                    )
                    delta_phys_grad = effective_phys_grad - raw_phys_grad
                    with runtime_section(self, f"operator/central_policy_mapping_vjp/{dkey}", detail=True):
                        delta_latent_grad = torch.autograd.grad(
                            kappa_phys_graph,
                            inputs[wrt],
                            grad_outputs=delta_phys_grad,
                            retain_graph=True,
                            allow_unused=True,
                        )[0]
                    if delta_latent_grad is None:
                        raise RuntimeError(
                            "central kappa-gradient transformation could not map the physical policy correction "
                            "back to the convergence latent"
                        )
                    central_latent_delta_total = central_latent_delta_total + delta_latent_grad
                    if want_reg_grad_details:
                        raw_detail_grad = detail_grad_tensors.get(dkey, None)
                        if raw_detail_grad is None:
                            raise RuntimeError(
                                f"central kappa-gradient transformation is missing raw detail gradient {dkey!r}"
                            )
                        detail_grad_tensors[dkey] = raw_detail_grad + delta_latent_grad.detach()
                    central_policy_details[dkey] = {
                        "policy": str(policy_meta.get("policy", getattr(func, "kappa_gradient_policy", "raw"))),
                        "raw_physical_gradient": raw_phys_grad.detach(),
                        "effective_physical_gradient": effective_phys_grad.detach(),
                        "delta_physical_gradient": delta_phys_grad.detach(),
                        "delta_latent_gradient": delta_latent_grad.detach(),
                        "center_yx": policy_meta.get("center_yx", None),
                        "basis": policy_meta.get("basis", None),
                        "projection_coefficient": policy_meta.get("projection_coefficient", None),
                    }

                if regularizer_grad_tensor is not None:
                    if data_grad_tensor is None:
                        raise RuntimeError(
                            "effective central gradient decomposition requires the data gradient"
                        )
                    g, regularizer_grad_tensor = self._compose_effective_gradient_decomposition(
                        data_grad_tensor,
                        regularizer_grad_tensor,
                        central_latent_delta_total,
                    )
                else:
                    # Fast unsplit path: the total-loss VJP already contains the
                    # raw central contribution, so add only the policy correction.
                    g = g + central_latent_delta_total

        if return_loss:
            if return_components:
                def _detach_comp(v):
                    if torch.is_tensor(v):
                        return v.detach()
                    return v
                detached = {k: _detach_comp(v) for k, v in (loss_components or {}).items()}
                if detail_grad_tensors:
                    detached["_reg_grad_detail_tensors"] = detail_grad_tensors
                if central_policy_details:
                    detached["_central_kappa_gradient_policy"] = central_policy_details
                if want_gradient_decomposition or want_reg_grad_details:
                    if data_grad_tensor is None or regularizer_grad_tensor is None:
                        raise RuntimeError("Requested gradient decomposition was not produced")
                    finite_samples = self._validate_gradient_decomposition(
                        data_grad_tensor,
                        regularizer_grad_tensor,
                        g,
                    )
                    detached["_data_grad_tensor"] = data_grad_tensor.detach()
                    detached["_regularizer_grad_tensor"] = regularizer_grad_tensor.detach()
                    detached["_gradient_decomposition_finite_samples"] = finite_samples.detach()
                if "loss_vec" not in detached:
                    detached["loss_vec"] = total_loss_vec.detach()
                return g, detached
            return g, total_loss.detach()
        return g

    def dps_gradient(
        self,
        *,
        model,
        diff_source,
        diff_conv,
        xt_source,
        xt_kappa,
        t,
        y,
        diff_light=None,
        xt_lens_light=None,
        mode: str = "joint",
        verbose: bool = False,
        return_loss: bool = False,
        reg_scales=None,
        loss_mode: str = "dps",
        batch_reduce: str = "sum",
        **kwargs,
    ):
        device = xt_source.device
        use_light = (xt_lens_light is not None) and (diff_light is not None)
        update_light = use_light and bool(kwargs.get("update_lens_light", mode == "joint"))

        x0hat_src = xt_source.detach()
        x0hat_kap = xt_kappa.detach()
        x0hat_light = xt_lens_light.detach() if use_light else None
        mean_src = xt_source.detach()
        logvar_src = torch.zeros_like(xt_source)
        mean_kap = xt_kappa.detach()
        logvar_kap = torch.zeros_like(xt_kappa)
        mean_light = xt_lens_light.detach() if use_light else None
        logvar_light = torch.zeros_like(xt_lens_light) if use_light else None

        grad_src_prev = None
        grad_kap_prev = None
        grad_light_prev = None
        total_loss = torch.tensor(0.0, device=device)
        amp_a = None
        amp_b = None

        with torch.enable_grad():
            z_src = xt_source.detach()
            if mode in ("joint", "source_only"):
                z_src = z_src.clone().requires_grad_(True)

            z_kap = xt_kappa.detach()
            if mode in ("joint", "lens_only"):
                z_kap = z_kap.clone().requires_grad_(True)

            z_light = xt_lens_light.detach() if use_light else None
            if update_light:
                z_light = z_light.clone().requires_grad_(True)

            if mode in ("joint", "source_only"):
                out_src = diff_source.p_mean_variance(
                    model["source"] if isinstance(model, dict) else model,
                    z_src,
                    t,
                )
                x0hat_src = out_src["pred_xstart"]
                mean_src = out_src["mean"]
                logvar_src = out_src["log_variance"]

            if mode in ("joint", "lens_only"):
                out_kap = diff_conv.p_mean_variance(
                    model["convergence"] if isinstance(model, dict) else model,
                    z_kap,
                    t,
                )
                x0hat_kap = out_kap["pred_xstart"]
                mean_kap = out_kap["mean"]
                logvar_kap = out_kap["log_variance"]

            if update_light:
                out_light = diff_light.p_mean_variance(
                    model["lens_light"] if isinstance(model, dict) else model,
                    z_light,
                    t,
                )
                x0hat_light = out_light["pred_xstart"]
                mean_light = out_light["mean"]
                logvar_light = out_light["log_variance"]

            grad_inputs = []
            grad_tags = []
            if mode in ("joint", "source_only"):
                grad_inputs.append(z_src)
                grad_tags.append("source")
            if mode in ("joint", "lens_only"):
                grad_inputs.append(z_kap)
                grad_tags.append("convergence")
            if update_light:
                grad_inputs.append(z_light)
                grad_tags.append("lens_light")

            def _reduce_loss(loss_vec):
                if batch_reduce == "mean":
                    return loss_vec.mean()
                if batch_reduce == "sum":
                    return loss_vec.sum()
                raise ValueError(f"Unknown batch_reduce={batch_reduce!r}. Use 'mean' or 'sum'.")

            if bool(getattr(self, "use_variable_gradient_masks", False)) and len(grad_inputs) > 0:
                grad_map = {}
                total_losses = []
                first = True
                for tag, gin in zip(grad_tags, grad_inputs):
                    call_kwargs = dict(kwargs)
                    call_kwargs["gradient_variable"] = tag
                    if not first:
                        call_kwargs["update_ab"] = False
                    loss_out = self._total_loss_vec_from_latents(
                        source_lat=x0hat_src,
                        kappa_lat=x0hat_kap,
                        lens_light_lat=x0hat_light,
                        y=y,
                        verbose=verbose,
                        reg_scales=reg_scales,
                        loss_mode=loss_mode,
                        return_components=True,
                        **call_kwargs,
                    )
                    if first:
                        amp_a = loss_out.get("amp_a", None)
                        amp_b = loss_out.get("amp_b", None)
                    cur_total = _reduce_loss(loss_out["loss_vec"])
                    total_losses.append(cur_total.detach())
                    g_cur = torch.autograd.grad(
                        cur_total, gin, retain_graph=(tag != grad_tags[-1]), create_graph=False, allow_unused=True
                    )[0]
                    grad_map[tag] = g_cur
                    first = False
                total_loss = torch.stack([x.to(device=device) for x in total_losses]).sum()
            else:
                loss_out = self._total_loss_vec_from_latents(
                    source_lat=x0hat_src,
                    kappa_lat=x0hat_kap,
                    lens_light_lat=x0hat_light,
                    y=y,
                    verbose=verbose,
                    reg_scales=reg_scales,
                    loss_mode=loss_mode,
                    return_components=True,
                    **kwargs,
                )
                loss_vec = loss_out["loss_vec"]
                amp_a = loss_out.get("amp_a", None)
                amp_b = loss_out.get("amp_b", None)
                total_loss = _reduce_loss(loss_vec)

                grad_outputs = ()
                if len(grad_inputs) > 0:
                    grad_outputs = torch.autograd.grad(
                        total_loss,
                        grad_inputs,
                        retain_graph=False,
                        create_graph=False,
                    )
                grad_map = dict(zip(grad_tags, grad_outputs))

            grad_src_prev = grad_map.get("source", None)
            grad_kap_prev = grad_map.get("convergence", None)
            grad_light_prev = grad_map.get("lens_light", None)

        grad_src_prev = self._sanitize_per_sample_zero_(grad_src_prev)
        grad_kap_prev = self._sanitize_per_sample_zero_(grad_kap_prev)
        grad_light_prev = self._sanitize_per_sample_zero_(grad_light_prev)

        out = {
            "grad_source": grad_src_prev.detach() if grad_src_prev is not None else None,
            "grad_convergence": grad_kap_prev.detach() if grad_kap_prev is not None else None,
            "grad_lens_light": grad_light_prev.detach() if grad_light_prev is not None else None,
            "x0hat_source": x0hat_src.detach(),
            "x0hat_convergence": x0hat_kap.detach(),
            "x0hat_lens_light": x0hat_light.detach() if x0hat_light is not None else None,
            "loss": total_loss.detach() if return_loss else None,
            "mean_source": mean_src.detach(),
            "logvar_source": logvar_src.detach(),
            "mean_convergence": mean_kap.detach(),
            "logvar_convergence": logvar_kap.detach(),
            "mean_lens_light": mean_light.detach() if mean_light is not None else None,
            "logvar_lens_light": logvar_light.detach() if logvar_light is not None else None,
            "amp_a": amp_a.detach() if amp_a is not None else None,
            "amp_b": amp_b.detach() if amp_b is not None else None,
        }
        return out

@register_operator(name='strong_lensing_source')
class StrongLensingOperator_Source(StrongLensingOperator_Multi):
    def forward(self, source, convergence, gt_input=False, **kwargs):
        source = self._prepare_source_latent(source, gt_input=gt_input)
        convergence = self._prepare_kappa_latent(convergence, gt_input=gt_input)
        lensed_image = self.phys.forward(source, convergence, psf=self.psf)
        return lensed_image

@register_operator(name='strong_lensing_conv')
class StrongLensingOperator_Conv(StrongLensingOperator_Multi):
    def forward(self, source, convergence, gt_input=False, **kwargs):
        source = self._prepare_source_latent(source, gt_input=gt_input)
        convergence = self._prepare_kappa_latent(convergence, gt_input=gt_input)
        lensed_image = self.phys.forward(source, convergence, psf=self.psf)
        return lensed_image

# =============
# Helper functions
# =============
def normalize_torch(img):
    """ Normalize img in arbitrary range to [0, 1] """
    img = img - torch.min(img)
    img = img / torch.max(img)
    return img

def rerange_torch(img):
    """ Rerange img from [-1, 1] to [0, 1] """
    img = (img + 1) / 2
    return img

def rerange_torch_any(img, a=None):
    """ Rerange img from [-a, a] to [0, 1] """
    if a is None:
        a = torch.abs(torch.min(img))
    img = (img + a) / (2*a)
    return img

def shift_torch_any(img, a=None):
    """ Rerange img from [-a, a] to [0, 2a] """
    if a is None:
        a = torch.min(img)
    img = (img - a)
    return img

def soft_clip_torch(img):
    return torch.tanh(img)

def clip_torch(img):
    img = torch.clip(img, min=0, max=1)
    return img

def clip_lower_torch(img):
    img = torch.clip(img, min=0)
    return img
