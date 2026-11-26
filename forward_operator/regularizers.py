import math
import torch
import torch.nn as nn
import torch.fft as fft
import torch.nn.functional as F
import numpy as np
from .center_utils import resolve_center_yx, resolve_local_peak_yx, normalize_center_mode
from utils.diagnostic_artifacts import DiagnosticArtifactRegistry, fingerprint_payload
from utils.plot_orientation import imshow_tensor


def _coerce_regularizer_mask(mask, x, *, name="regularizer_mask"):
    """Return a mask broadcastable to ``x`` as [B,C,H,W], or ``None``.

    Regularizers operate in the same physical tensor domain as their input
    ``x``.  Any mask supplied by the operator must therefore already have the
    same spatial shape as ``x``; the operator is responsible for constructing or
    explicitly resampling generated image-plane masks before calling the
    regularizer.  Keeping this helper strict prevents silent domain mistakes.
    """
    if mask is None:
        return None
    if x.ndim != 4:
        raise ValueError(f"{name} can only be applied to [B,C,H,W] tensors, got {tuple(x.shape)}")

    m = mask.to(dtype=x.dtype, device=x.device) if torch.is_tensor(mask) else torch.as_tensor(mask, dtype=x.dtype, device=x.device)
    if m.ndim == 2:
        m = m.view(1, 1, *m.shape)
    elif m.ndim == 3:
        if m.shape[0] == x.shape[0]:
            m = m[:, None]
        else:
            m = m[None]
    elif m.ndim == 4:
        pass
    else:
        raise ValueError(f"{name} must be 2D/3D/4D, got shape {tuple(m.shape)}")

    if m.shape[-2:] != x.shape[-2:]:
        raise ValueError(
            f"{name} spatial shape {tuple(m.shape[-2:])} does not match regularizer input "
            f"shape {tuple(x.shape[-2:])}. Resample masks explicitly before regularization."
        )
    if m.shape[0] == 1 and x.shape[0] > 1:
        m = m.expand(x.shape[0], -1, -1, -1)
    elif m.shape[0] != x.shape[0]:
        raise ValueError(f"{name} batch dimension must be 1 or B={x.shape[0]}, got {tuple(m.shape)}")
    if m.shape[1] == 1 and x.shape[1] > 1:
        m = m.expand(-1, x.shape[1], -1, -1)
    elif m.shape[1] != x.shape[1]:
        raise ValueError(f"{name} channel dimension must be 1 or C={x.shape[1]}, got {tuple(m.shape)}")
    return m


def _normalize_regularizer_mask(mask, eps=1e-8):
    """Normalize a non-negative mask to unit mean per sample/channel."""
    denom = mask.detach().flatten(2).mean(dim=2).view(mask.shape[0], mask.shape[1], 1, 1)
    return mask / denom.clamp_min(eps)


_NULL_CONFIG_STRINGS = {"", "none", "null"}
_MAX_ARC_PIXELS_UNSET = object()


def _is_configured(value):
    """Return True when a Hydra/user value is semantically present."""
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in _NULL_CONFIG_STRINGS:
        return False
    return True


def _float_or_none(value):
    if not _is_configured(value):
        return None
    return float(value)


def _bool_config(value):
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "y", "on"}:
            return True
        if low in {"false", "0", "no", "n", "off"}:
            return False
    return bool(value)


def _pixel_scale_from_fov_pixels(fov, pixels, *, name):
    pixels = int(pixels)
    if pixels <= 1:
        raise ValueError(f"{name} requires at least two pixels to convert arcsec to pixels")
    scale = float(fov) / float(pixels - 1)
    if scale <= 0.0:
        raise ValueError(f"{name} requires a positive pixel scale, got {scale}")
    return scale


def _source_pixel_scale_from_physical_model(physical_model, *, name):
    if physical_model is None:
        raise ValueError(f"{name} requires physical_model to convert arcsec to source pixels")
    return _pixel_scale_from_fov_pixels(
        getattr(physical_model, "src_fov"),
        getattr(physical_model, "src_pixels"),
        name=name,
    )


_GT_SOURCE_AREA_POLICIES = {"absolute", "rel_peak", "flux_fraction"}


def _field_area_arcsec2_from_hw(H, W, pixel_scale):
    H = int(H)
    W = int(W)
    if H <= 0 or W <= 0:
        raise ValueError("GT source reference must have non-empty spatial axes")
    if H <= 1 or W <= 1:
        return float(max(H, 1) * max(W, 1)) * float(pixel_scale) ** 2
    return float((H - 1) * (W - 1)) * float(pixel_scale) ** 2


def _coerce_gt_source_reference(gt_source_reference, reference_tensor, *, context):
    if gt_source_reference is None:
        raise ValueError(
            f"{context} requires a cached GT source reference. "
            "Call operator.set_gt_source_reference(..., pixel_scale=mock_source_pixel_scale) before sampling."
        )
    gt = gt_source_reference.detach().to(dtype=reference_tensor.dtype, device=reference_tensor.device)
    if gt.ndim == 3:
        gt = gt[:, None]
    if gt.ndim != 4:
        raise ValueError(f"GT source reference must have shape [B,C,H,W] or [B,H,W], got {tuple(gt.shape)}")
    B, C = reference_tensor.shape[:2]
    if gt.shape[0] == 1 and B > 1:
        gt = gt.expand(B, -1, -1, -1)
    elif gt.shape[0] != B:
        raise ValueError(f"GT source reference batch {gt.shape[0]} is incompatible with regularizer batch {B}")
    if gt.shape[1] == 1 and C > 1:
        gt = gt.expand(-1, C, -1, -1)
    elif gt.shape[1] != C:
        raise ValueError(f"GT source reference channels {gt.shape[1]} are incompatible with regularizer channels {C}")
    return gt


def _gt_source_area_arcsec2_from_reference(
    gt_source_reference,
    reference_tensor,
    gt_source_pixel_scale,
    *,
    area_policy,
    threshold,
    context,
):
    if gt_source_pixel_scale is None:
        raise ValueError(f"{context} requires gt_source_pixel_scale")
    policy = str(area_policy or "rel_peak").strip().lower()
    if policy not in _GT_SOURCE_AREA_POLICIES:
        raise ValueError(
            f"{context} area_policy must be one of {sorted(_GT_SOURCE_AREA_POLICIES)}, got {policy!r}"
        )
    threshold = float(threshold)
    if threshold < 0.0:
        raise ValueError(f"{context} threshold must be non-negative")
    if policy == "flux_fraction" and not (0.0 < threshold <= 1.0):
        raise ValueError(f"{context} flux_fraction threshold must be in (0, 1], got {threshold}")

    gt = _coerce_gt_source_reference(gt_source_reference, reference_tensor, context=context)
    H, W = int(gt.shape[-2]), int(gt.shape[-1])
    field_area = _field_area_arcsec2_from_hw(H, W, gt_source_pixel_scale)
    flat = gt.flatten(2)

    if policy == "absolute":
        support_fraction = (flat > threshold).to(dtype=reference_tensor.dtype).mean(dim=-1)
    elif policy == "rel_peak":
        peak = flat.amax(dim=-1).clamp_min(torch.finfo(flat.dtype).eps)
        support_fraction = (flat > (threshold * peak).unsqueeze(-1)).to(dtype=reference_tensor.dtype).mean(dim=-1)
    elif policy == "flux_fraction":
        positive = flat.clamp_min(0.0)
        total = positive.sum(dim=-1)
        sorted_positive = positive.sort(dim=-1, descending=True).values
        cumulative = sorted_positive.cumsum(dim=-1)
        limit = threshold * total
        below_limit = cumulative < limit.unsqueeze(-1)
        count = below_limit.sum(dim=-1)
        has_flux = total > 0.0
        count = torch.where(has_flux, (count + 1).clamp(max=flat.shape[-1]), torch.zeros_like(count))
        support_fraction = count.to(dtype=reference_tensor.dtype) / float(flat.shape[-1])
    else:
        raise RuntimeError(f"Unsupported GT source area policy {policy!r}")

    return support_fraction * field_area


_ALLOWED_REGULARIZER_WARMUP_MODES = {"zero", "linear"}


def regularizer_schedule_factor(
    cfg,
    ratio: float,
    *,
    default_warmup_mode: str = "zero",
):
    """Return the per-regularizer schedule multiplier.

    Schedule schema::

        schedule:
          start: 1.0
          final: 0.0
          scheme: cosine
          warmup_fraction: 0.3
          hold_fraction: 0.7
          transition_fraction: 0.1   # optional
          warmup_mode: zero | linear

    ``warmup_fraction`` and ``hold_fraction`` are durations over the normalized
    trajectory.  During warmup, ``warmup_mode=zero`` keeps the multiplier at 0;
    ``warmup_mode=linear`` ramps from 0 to ``start``.  The schedule then holds
    at ``start`` for ``hold_fraction`` and transitions from ``start`` to
    ``final`` using ``scheme``.  By default the transition occupies the
    remaining trajectory, preserving the historical behavior.  When
    ``transition_fraction`` is supplied, the transition occupies exactly that
    fraction and the schedule then remains at ``final``.  ``scheme=step``
    switches directly from ``start`` to ``final`` after the hold window.
    """
    if cfg is None:
        return 1.0
    if not isinstance(cfg, dict):
        from collections.abc import Mapping
        if not isinstance(cfg, Mapping):
            raise TypeError(f"regularizer schedule must be a mapping, got {type(cfg)}: {cfg!r}")
    allowed = {
        "start", "final", "scheme", "warmup_fraction", "hold_fraction",
        "transition_fraction", "warmup_mode", "power", "k",
    }
    unknown = set(cfg.keys()) - allowed
    if unknown:
        raise ValueError(f"unknown regularizer schedule keys: {sorted(unknown)}")

    start = float(cfg.get("start", 1.0))
    final = float(cfg.get("final", 1.0))
    scheme = str(cfg.get("scheme", "constant") or "constant").strip().lower()
    warmup = float(cfg.get("warmup_fraction", 0.0) or 0.0)
    hold = float(cfg.get("hold_fraction", 0.0) or 0.0)
    transition_cfg = cfg.get("transition_fraction", None)
    transition = None if transition_cfg is None else float(transition_cfg)
    warmup_mode = str(cfg.get("warmup_mode", default_warmup_mode) or default_warmup_mode).strip().lower()

    if warmup_mode not in _ALLOWED_REGULARIZER_WARMUP_MODES:
        raise ValueError(
            "regularizer schedule.warmup_mode must be one of "
            f"{sorted(_ALLOWED_REGULARIZER_WARMUP_MODES)}, got {warmup_mode!r}"
        )
    if not (0.0 <= warmup <= 1.0):
        raise ValueError(f"regularizer schedule.warmup_fraction must be in [0, 1], got {warmup}")
    if not (0.0 <= hold <= 1.0):
        raise ValueError(f"regularizer schedule.hold_fraction must be in [0, 1], got {hold}")
    if transition is not None and not (0.0 <= transition <= 1.0):
        raise ValueError(
            "regularizer schedule.transition_fraction must be in [0, 1], "
            f"got {transition}"
        )
    if warmup + hold > 1.0 + 1.0e-12:
        raise ValueError(
            "regularizer schedule warmup_fraction + hold_fraction must be <= 1, "
            f"got {warmup} + {hold}"
        )
    if transition is not None and warmup + hold + transition > 1.0 + 1.0e-12:
        raise ValueError(
            "regularizer schedule warmup_fraction + hold_fraction + transition_fraction "
            f"must be <= 1, got {warmup} + {hold} + {transition}"
        )

    r = float(np.clip(float(ratio), 0.0, 1.0))
    if warmup > 0.0 and r < warmup:
        if warmup_mode == "zero":
            return 0.0
        return float(start * (r / max(warmup, 1.0e-12)))

    if r <= warmup + hold:
        return start

    if transition is not None and r >= warmup + hold + transition:
        return final

    denom = max(
        transition if transition is not None else (1.0 - warmup - hold),
        1.0e-12,
    )
    u = float(np.clip((r - warmup - hold) / denom, 0.0, 1.0))
    if scheme in {"constant", "none"}:
        frac = 0.0
    elif scheme == "step":
        frac = 1.0
    elif scheme == "linear":
        frac = u
    elif scheme == "cosine":
        frac = 0.5 * (1.0 - np.cos(np.pi * u))
    elif scheme == "power":
        power = float(cfg.get("power", 2.0) or 2.0)
        frac = u ** power
    elif scheme == "exp":
        k = float(cfg.get("k", 4.0) or 4.0)
        frac = 1.0 - np.exp(-k * u)
    elif scheme == "log":
        frac = np.log(1.0 + u * (np.e - 1.0)) / np.log(np.e)
    elif scheme == "log_flip":
        u_flip = 1.0 - u
        frac = np.log(1.0 + u_flip * (np.e - 1.0)) / np.log(np.e)
    else:
        raise ValueError(
            "regularizer schedule.scheme must be constant/step/linear/cosine/power/exp/log/log_flip, "
            f"got {scheme!r}"
        )
    return float(start + (final - start) * float(frac))


def _resolve_pixels_or_arcsec(
    *,
    name,
    pixels_value,
    arcsec_value,
    pixel_scale,
    default_pixels=None,
    integer=False,
    rounding="ceil",
):
    """Resolve a mutually exclusive pixel/arcsec length-scale pair.

    The returned value is in pixels in the regularizer's computation domain.
    Pixel and arcsec fields are both first-class unit-explicit interfaces; they
    are not aliases.  Supplying both is ambiguous and therefore rejected.
    """
    has_pixels = _is_configured(pixels_value)
    has_arcsec = _is_configured(arcsec_value)
    if has_pixels and has_arcsec:
        raise ValueError(f"{name}_pixels and {name}_arcsec are mutually exclusive")
    if has_pixels:
        value = float(pixels_value)
    elif has_arcsec:
        scale = float(pixel_scale)
        if scale <= 0.0:
            raise ValueError(f"{name}_arcsec requires a positive pixel scale, got {scale}")
        value = float(arcsec_value) / scale
    elif default_pixels is not None:
        value = float(default_pixels)
    else:
        return None
    if integer:
        if value < 0.0:
            return int(math.floor(value))
        if rounding == "round":
            return int(round(value))
        return int(math.ceil(value))
    return value

class QuasarPairwiseOverlapRegularizer(nn.Module):
    """
    Back-projection pairwise regularizer with optional Mahalanobis ('fractional overlap')
    metric derived from a chosen *image-plane* tolerance PSF width.

    Matches your previous semantics:
      - supports norm ∈ {'l1','l2','huber'} on a dead-zoned distance (relu(distance - slack_pix))
      - supports reduce ∈ {'none','mean','sum'}
      - supports optional per-peak weights, pair weight = w_m * w_n
      - NaN-padded theta_ij handled safely

    New:
      - metric='euclidean' reproduces your previous behavior (distance in source pixels)
      - metric='mahalanobis' uses d_M = sqrt(Δβ^T (Σβ_m+Σβ_n)^{-1} Δβ)
        where Σβ = A Σθ A^T, A = I - Hessian(ψ).  Σθ = (overlap_sigma_img_pix)^2 I.
      - include_logdet=True adds + 0.5 log det(Σβ_m+Σβ_n) per pair to discourage
        extreme magnification (true fractional-overlap normalization).

    Args:
      physical_model: must provide potential_from_convergence(kappa, ...) and backproject_peaks_to_source_pixels(...)
      weight: overall multiplier
      norm: 'l1'|'l2'|'huber'  (applied to the dead-zoned distance)
      slack_pix: dead-zone radius (in SOURCE pixels for euclidean, in Mahalanobis units for mahalanobis)
      huber_delta: Huber transition
      metric: 'euclidean' or 'mahalanobis'
      overlap_sigma_img_pix: tolerance kernel *in image pixels* (default imaging PSF)
      include_logdet: add 0.5*logdet(Σβ_m+Σβ_n) per pair when metric='mahalanobis'
      jitter: small positive for Σ regularization
    """
    def __init__(
        self,
        physical_model,
        weight: float = 1.0,
        norm: str = "l1",              # 'l1' | 'l2' | 'huber'
        slack_pix: float = 1.0,        # dead-zone
        huber_delta: float = 0.75,
        metric: str = "mahalanobis",   # 'euclidean' | 'mahalanobis'
        overlap_sigma_img_pix: float = 1.0,
        include_logdet: bool = True,
        jitter: float = 1e-6,
        **kwargs
    ):
        super().__init__()
        assert norm in ("l1", "l2", "huber")
        assert metric in ("euclidean", "mahalanobis")
        self.model = physical_model
        self.weight = float(weight)
        self.norm = norm
        self.slack_pix = float(slack_pix)
        self.huber_delta = float(huber_delta)
        self.metric = metric
        self.sigma_img = float(overlap_sigma_img_pix) 
        self.include_logdet = bool(include_logdet)
        self.jitter = float(jitter)

    # ---- A(θ) helpers (torch.gradient only) ----
    def _A_field_from_kappa(self, kappa):
        """
        Build the 2x2 Jacobian matrix field A = I - Hessian(ψ) on the image grid.
        Return as [B,4,H,W] in order [A11, A12, A21, A22] for efficient sampling.
        """
        psi = self.model.potential_from_convergence(kappa, bc="isolated-fft")  # [B,1,H,W]
        dx = self.model.dx_kap

        # First derivatives
        dpsi_dx = torch.gradient(psi, spacing=dx, dim=3)[0]  # ∂ψ/∂x
        dpsi_dy = torch.gradient(psi, spacing=dx, dim=2)[0]  # ∂ψ/∂y

        # Second derivatives
        d2psi_dx2 = torch.gradient(dpsi_dx, spacing=dx, dim=3)[0]     # ∂²ψ/∂x²
        d2psi_dy2 = torch.gradient(dpsi_dy, spacing=dx, dim=2)[0]     # ∂²ψ/∂y²
        d2psi_dxdy = torch.gradient(dpsi_dx, spacing=dx, dim=2)[0]    # ∂²ψ/∂x∂y
        d2psi_dydx = torch.gradient(dpsi_dy, spacing=dx, dim=3)[0]    # ∂²ψ/∂y∂x

        A11 = 1.0 - d2psi_dx2
        A22 = 1.0 - d2psi_dy2
        A12 = - d2psi_dxdy
        A21 = - d2psi_dydx

        return torch.cat([A11, A12, A21, A22], dim=1)  # [B,4,H,W]

    def _sample_A(self, A_field, theta_ij):
        """
        Sample A at peak coords.
        A_field: [B,4,H,W] -> returns [B,M,2,2]
        theta_ij: [B,M,2] in IMAGE pixel coordinates (i, j)
        """
        B, M, _ = theta_ij.shape
        H = W = self.model.pixels

        gx = (2.0 * theta_ij[..., 0] / (W - 1)) - 1.0
        gy = (2.0 * theta_ij[..., 1] / (H - 1)) - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(B, M, 1, 2)          # [B,M,1,2]

        A_s = F.grid_sample(A_field, grid, mode="bilinear", align_corners=True)  # [B,4,M,1]
        A_s = A_s.squeeze(-1).permute(0, 2, 1).contiguous().view(B, M, 2, 2)    # [B,M,2,2]
        return A_s

    def __call__(self, kappa, theta_ij, peak_weights=None, reduce: str = "sum"):
        """
        Args:
        kappa        : [B,1,Hk,Wk]
        theta_ij     : [B,M,2] (NaN-padded OK; image pixels)
        peak_weights : [B,M] or None
        reduce       : 'none' | 'mean' | 'sum'
        Returns:
        loss: scalar if reduce!='none', else [B]
        """
        assert reduce in ("none", "mean", "sum")
        device, dtype = kappa.device, kappa.dtype
        B, M, _ = theta_ij.shape

        # Optional weights (keep original semantics: clamp ≥ 0)
        if peak_weights is not None:
            w_in = peak_weights.to(device=device, dtype=dtype).clamp(min=0)
        else:
            w_in = None

        use_maha = (self.metric == "mahalanobis")
        if use_maha:
            # Build A-field once; per-batch we’ll sample only at valid θ
            A_field = self._A_field_from_kappa(kappa)  # [B,4,H,W]
            Sigma_theta = (self.sigma_img ** 2) * torch.eye(2, device=device, dtype=dtype)  # [2,2]
            I2 = torch.eye(2, device=device, dtype=dtype).unsqueeze(0)  # [1,2,2]

        per_batch_vals = []

        for b in range(B):
            th_b = theta_ij[b]                                   # [M,2]
            mask_theta = torch.isfinite(th_b).all(dim=-1)        # [M]
            if mask_theta.sum() < 2:
                per_batch_vals.append(torch.zeros((), device=device, dtype=dtype))
                continue

            th_sel = th_b[mask_theta].unsqueeze(0)               # [1,m_in,2]
            k_sel  = kappa[b:b+1]                                # [1,1,H,W]

            # Back-project → source pixels β, then filter finite β
            beta_b = self.model.backproject_peaks_to_source_pixels(th_sel, k_sel).squeeze(0)  # [m_in,2]
            mask_beta = torch.isfinite(beta_b).all(dim=-1)       # [m_in]
            if mask_beta.sum() < 2:
                per_batch_vals.append(torch.zeros((), device=device, dtype=dtype))
                continue

            bet = beta_b[mask_beta]                              # [m,2]
            m = bet.shape[0]

            # Pair weights
            if w_in is not None:
                w_b = w_in[b, mask_theta][mask_beta]             # [m]
            else:
                w_b = torch.ones(m, device=device, dtype=dtype)

            # All unique pairs (m<n)
            idx_pairs = torch.combinations(torch.arange(m, device=device), r=2)  # [P,2]
            if idx_pairs.numel() == 0:
                per_batch_vals.append(torch.zeros((), device=device, dtype=dtype))
                continue

            # Δβ for each pair
            d = bet[idx_pairs[:, 0]] - bet[idx_pairs[:, 1]]      # [P,2]
            w_pair = w_b[idx_pairs[:, 0]] * w_b[idx_pairs[:, 1]] # [P]

            if not use_maha:
                # ---------- Euclidean (source-plane) ----------
                dist = torch.linalg.norm(d, dim=-1)                      # [P]
                resid = torch.relu(dist - self.slack_pix)                # dead-zone

                if self.norm == "l1":
                    p = resid
                elif self.norm == "l2":
                    p = resid * resid
                else:  # huber
                    delta = self.huber_delta
                    p = torch.where(resid <= delta,
                                    0.5 * resid * resid,
                                    delta * (resid - 0.5 * delta))

                finite = torch.isfinite(p) & torch.isfinite(w_pair)
                val = (p[finite] * w_pair[finite]).sum() if finite.any() \
                    else torch.zeros((), device=device, dtype=dtype)

            else:
                # ---------- Mahalanobis (“fractional overlap”) ----------
                # Sample A only at peaks that passed both θ+β filters
                th_valid = th_b[mask_theta][mask_beta].unsqueeze(0)              # [1,m,2]
                A_b = self._sample_A(A_field[b:b+1], th_valid).squeeze(0)        # [m,2,2]

                # Σβ(m) = A(m) Σθ A(m)^T
                Sigma_beta = A_b @ Sigma_theta @ A_b.transpose(-1, -2)           # [m,2,2]
                # Pair covariance: Σ_pair = Σβ(m1) + Σβ(m2)
                Sb = Sigma_beta[idx_pairs[:, 0]] + Sigma_beta[idx_pairs[:, 1]]    # [P,2,2]
                Sb = Sb + self.jitter * I2                                        # stabilize

                # Robust inverse (differentiable)
                Sb_inv = torch.linalg.pinv(Sb)                                    # [P,2,2]

                # d_maha^2 = Δβ^T Σ_pair^{-1} Δβ
                d_maha2 = torch.einsum("pi,pij,pj->p", d, Sb_inv, d).clamp_min(0) # [P]
                d_maha  = torch.sqrt(d_maha2)                                     # [P]

                resid = torch.relu(d_maha - self.slack_pix)

                if self.norm == "l1":
                    p = resid
                elif self.norm == "l2":
                    p = resid * resid
                else:  # huber
                    delta = self.huber_delta
                    p = torch.where(resid <= delta,
                                    0.5 * resid * resid,
                                    delta * (resid - 0.5 * delta))

                if self.include_logdet:
                    sign, logabsdet = torch.slogdet(Sb)                           # each [P]
                    norm_term = torch.where(sign > 0, 0.5 * logabsdet,
                                            torch.tensor(float("inf"), device=device, dtype=dtype))
                    p = p + norm_term

                finite = torch.isfinite(p) & torch.isfinite(w_pair)
                val = (p[finite] * w_pair[finite]).sum() if finite.any() \
                    else torch.zeros((), device=device, dtype=dtype)

            per_batch_vals.append(val)

        per_batch = torch.stack(per_batch_vals)  # [B]
        if reduce == "none":
            out = per_batch
        elif reduce == "mean":
            out = per_batch.mean()
        else:
            out = per_batch.sum()

        return self.weight * out

# --- PyTorch-Native Conjugate Gradient Solver ---
def torch_cg_solver(A_func, b, maxiter=20):
    """Solves A*x = b using Conjugate Gradient, compatible with torch.autograd."""
    x = torch.zeros_like(b)
    r = b - A_func(x)
    p = r.clone()
    rs_old = torch.dot(r, r)

    for i in range(maxiter):
        Ap = A_func(p)
        alpha = rs_old / (torch.dot(p, Ap) + 1e-8)  # add epsilon for stability
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.dot(r, r)
        if torch.sqrt(rs_new) < 1e-8:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x


# --- Kernel Regularizer Class ---
class CovarianceKernelRegularizer:
    def __init__(self, image_shape, pixel_scale, l, weight,
                 kernel_type='gaussian', device='cpu', maxiter=20, **kwargs):
        self.image_shape = image_shape
        self.pixel_scale = pixel_scale
        self.l = l
        self.weight = weight
        self.kernel_type = kernel_type
        self.device = device
        self.maxiter = maxiter

        # Store the implied physical size so that if the operator later
        # discovers a different tensor shape (common in observation mode), the
        # FFT kernel can be rebuilt with a consistent pixel scale.
        H, W = self.image_shape
        self._physical_size_hw = (float(H) * float(self.pixel_scale), float(W) * float(self.pixel_scale))
        self.pad_shape = (2 * H, 2 * W)

        self._kernel_fft = self._precompute_kernel_fft()

        print(f"[CovarianceKernelRegularizer] {self.kernel_type} kernel, "
              f"l={self.l:.3f}, λ={self.weight:.2e}")

    def _precompute_kernel_fft(self):
        H, W = self.image_shape
        pad_H, pad_W = self.pad_shape
        coords_y, coords_x = torch.meshgrid(
            torch.arange(pad_H, device=self.device),
            torch.arange(pad_W, device=self.device),
            indexing='ij'
        )

        center_y, center_x = pad_H // 2, pad_W // 2
        dist = torch.sqrt((coords_y - center_y)**2 +
                          (coords_x - center_x)**2) * self.pixel_scale

        if self.kernel_type == 'gaussian':
            kernel = torch.exp(-dist**2 / (2 * self.l**2))
        elif self.kernel_type == 'exp':
            kernel = torch.exp(-dist / self.l)
        else:
            raise ValueError(f"Unknown kernel_type {self.kernel_type}")

        kernel_shifted = torch.fft.ifftshift(kernel)
        return fft.rfft2(kernel_shifted, s=self.pad_shape)

    def _ensure_shape_device(self, x):
        H, W = int(x.shape[-2]), int(x.shape[-1])
        device = x.device
        if tuple(self.image_shape) == (H, W) and self._kernel_fft.device == device:
            return
        phys_h, phys_w = self._physical_size_hw
        # Preserve the physical extent implied by the constructor and update the
        # pixel scale for the actual tensor shape.  For square source/kappa/light
        # grids this is equivalent to fov / pixels.
        scale_h = phys_h / max(float(H), 1.0)
        scale_w = phys_w / max(float(W), 1.0)
        self.pixel_scale = 0.5 * (scale_h + scale_w)
        self.image_shape = (H, W)
        self.pad_shape = (2 * H, 2 * W)
        self.device = device
        self._kernel_fft = self._precompute_kernel_fft()

    def _mat_vec_product_fft(self, v_flat):
        v_image = v_flat.reshape(1, 1, *self.image_shape)
        v_fft = fft.rfft2(v_image, s=self.pad_shape)  # use pad_shape, not kernel_fft.shape
        result_fft = v_fft * self._kernel_fft
        result_padded = fft.irfft2(result_fft, s=self.pad_shape)
        H, W = self.image_shape
        result_image = result_padded[:, :, :H, :W]
        return result_image.flatten()

    def __call__(self, x, reduce="mean", **kwargs):
        # x: [B,1,H,W] or [1,1,H,W]
        if x.dim() == 4:
            B = x.shape[0]
        elif x.dim() == 2:  # [H,W] fallback
            x = x.unsqueeze(0).unsqueeze(0)
            B = 1
        else:
            raise ValueError("x must be [B,1,H,W] or [H,W].")

        if x.shape[1] != 1:
            raise ValueError(f"CovarianceKernelRegularizer expects one channel, got C={x.shape[1]}")
        self._ensure_shape_device(x)

        per_sample = []
        for b in range(B):
            s_flat = x[b].flatten()  # [H*W]
            linear_op = lambda v: self._mat_vec_product_fft(v)
            x_inv_flat = torch_cg_solver(linear_op, s_flat, maxiter=self.maxiter)
            per_sample.append(0.5 * self.weight * torch.dot(s_flat, x_inv_flat))
        per_sample = torch.stack(per_sample)  # [B]

        if reduce == "sum":
            return per_sample.sum()
        elif reduce == "mean":
            return per_sample.mean()
        else:
            return per_sample  # [B]

class SpatialRegularizer:
    """
    Spatial regularizer with four source-control modes.

    spatial_mode='plain'
        Original behavior. Apply the spatial penalty everywhere.

    spatial_mode='low_flux'
        Apply a detached soft low-flux mask. The threshold is computed per
        sample/channel either from a percentile of |x| or from an angular-area
        target on the current field grid.

    spatial_mode='reweighted'
        Apply detached inverse-brightness weights, so faint diffuse pixels are
        penalized more than bright compact source pixels.

    spatial_mode='adaptive_low_flux'
        Combine low_flux and reweighted. This is the most targeted mode for
        suppressing broad/fuzzy low-level source light without strongly
        penalizing the bright source core.
    """

    _MODE_ALIASES = {
        "none": "plain",
        "fixed": "plain",
        "default": "plain",
        "lowflux": "low_flux",
        "soft_low_flux": "low_flux",
        "inverse": "reweighted",
        "inverse_brightness": "reweighted",
        "adaptive": "adaptive_low_flux",
        "low_flux_reweighted": "adaptive_low_flux",
        "reweighted_low_flux": "adaptive_low_flux",
    }

    def __init__(
        self,
        image_shape,
        pixel_scale,
        weight,
        penalty_type="pixel",
        norm="l2",
        device="cpu",
        spatial_mode="plain",
        low_flux_percentile=80.0,
        low_flux_softness=0.05,
        low_flux_threshold_mode="percentile",
        low_flux_selected_area_arcsec2=None,
        low_flux_protected_area_arcsec2=None,
        low_flux_auto_source_area_policy="rel_peak",
        low_flux_auto_source_threshold=0.01,
        reweight_power=1.0,
        reweight_eps=0.02,
        reweight_clip_max=20.0,
        spatial_weight_normalize=True,
        pixel_scale_mode="none",
        reference_fov=None,
        pixel_scale_power=1.0,
        **kwargs,
    ):
        if penalty_type not in ["pixel", "gradient", "laplacian", "neighbor"]:
            raise ValueError(
                "penalty_type must be one of ['pixel','gradient','laplacian','neighbor'], "
                f"got {penalty_type}"
            )
        if norm not in ["l1", "l2"]:
            raise ValueError(f"norm must be 'l1' or 'l2', got {norm}")

        mode = str(spatial_mode or "plain").lower()
        mode = self._MODE_ALIASES.get(mode, mode)
        if mode not in {"plain", "low_flux", "reweighted", "adaptive_low_flux"}:
            raise ValueError(
                "spatial_mode must be one of 'plain', 'low_flux', 'reweighted', "
                f"'adaptive_low_flux', got {spatial_mode!r}"
            )

        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.weight = float(weight)
        self.penalty_type = str(penalty_type)
        self.norm = str(norm)
        self.device = device

        self.spatial_mode = mode
        self.low_flux_percentile = float(low_flux_percentile)
        self.low_flux_softness = float(low_flux_softness)
        self.low_flux_threshold_mode = str(low_flux_threshold_mode or "percentile").strip().lower()
        self.low_flux_selected_area_arcsec2 = _float_or_none(low_flux_selected_area_arcsec2)
        self.low_flux_protected_area_arcsec2 = _float_or_none(low_flux_protected_area_arcsec2)
        self.low_flux_auto_source_area_policy = str(low_flux_auto_source_area_policy or "rel_peak").strip().lower()
        self.low_flux_auto_source_threshold = float(low_flux_auto_source_threshold)
        self.reweight_power = float(reweight_power)
        self.reweight_eps = float(reweight_eps)
        self.reweight_clip_max = float(reweight_clip_max)
        self.spatial_weight_normalize = bool(spatial_weight_normalize)
        self._fixed_kernel_cache = {}

        pixel_scale_mode = str(pixel_scale_mode or "none").lower()
        if pixel_scale_mode not in {"none", "relative"}:
            raise ValueError("pixel_scale_mode must be 'none' or 'relative'")
        self.pixel_scale_mode = pixel_scale_mode
        self.reference_fov = None if reference_fov is None else float(reference_fov)
        self.pixel_scale_power = float(pixel_scale_power)
        if self.pixel_scale_mode == "relative":
            if self.reference_fov is None or self.reference_fov <= 0.0:
                raise ValueError("pixel_scale_mode='relative' requires positive reference_fov")

        if self.low_flux_threshold_mode not in {"percentile", "selected_area", "protected_area", "protected_area_auto"}:
            raise ValueError(
                "low_flux_threshold_mode must be percentile, selected_area, protected_area, or protected_area_auto"
            )
        if not (0.0 < self.low_flux_percentile < 100.0):
            raise ValueError("low_flux_percentile must be in (0, 100)")
        if self.low_flux_softness <= 0.0:
            raise ValueError("low_flux_softness must be positive")
        if self.low_flux_selected_area_arcsec2 is not None and self.low_flux_selected_area_arcsec2 < 0.0:
            raise ValueError("low_flux_selected_area_arcsec2 must be non-negative")
        if self.low_flux_protected_area_arcsec2 is not None and self.low_flux_protected_area_arcsec2 < 0.0:
            raise ValueError("low_flux_protected_area_arcsec2 must be non-negative")
        if self.low_flux_threshold_mode == "selected_area" and self.low_flux_selected_area_arcsec2 is None:
            raise ValueError("low_flux_threshold_mode='selected_area' requires low_flux_selected_area_arcsec2")
        if self.low_flux_threshold_mode == "protected_area" and self.low_flux_protected_area_arcsec2 is None:
            raise ValueError("low_flux_threshold_mode='protected_area' requires low_flux_protected_area_arcsec2")
        if self.low_flux_auto_source_area_policy not in _GT_SOURCE_AREA_POLICIES:
            raise ValueError(
                "low_flux_auto_source_area_policy must be one of "
                f"{sorted(_GT_SOURCE_AREA_POLICIES)}, got {self.low_flux_auto_source_area_policy!r}"
            )
        if self.low_flux_auto_source_threshold < 0.0:
            raise ValueError("low_flux_auto_source_threshold must be non-negative")
        if self.low_flux_auto_source_area_policy == "flux_fraction" and not (0.0 < self.low_flux_auto_source_threshold <= 1.0):
            raise ValueError("low_flux_auto_source_threshold must be in (0, 1] when low_flux_auto_source_area_policy='flux_fraction'")
        if self.reweight_power < 0.0:
            raise ValueError("reweight_power must be non-negative")
        if self.reweight_eps <= 0.0:
            raise ValueError("reweight_eps must be positive")
        if self.reweight_clip_max <= 0.0:
            raise ValueError("reweight_clip_max must be positive")

        self.print_info()

    def print_info(self):
        print(
            "[SpatialRegularizer] "
            f"penalty_type={self.penalty_type}, norm={self.norm}, "
            f"mode={self.spatial_mode}, weight={self.weight:g}, "
            f"scale_mode={self.pixel_scale_mode}, "
            f"scale_factor={self.effective_weight_scale:g}, "
            f"low_flux_mode={self.low_flux_threshold_mode}, "
            f"low_flux_p={self.low_flux_percentile:g}, "
            f"low_flux_selected_area={self.low_flux_selected_area_arcsec2}, "
            f"low_flux_protected_area={self.low_flux_protected_area_arcsec2}, "
            f"low_flux_auto_source_area_policy={self.low_flux_auto_source_area_policy}, "
            f"low_flux_auto_source_threshold={self.low_flux_auto_source_threshold:g}, "
            f"reweight_power={self.reweight_power:g}",
            flush=True,
        )

    @property
    def effective_weight_scale(self):
        if self.pixel_scale_mode == "none" or self.pixel_scale_power == 0.0:
            return 1.0
        if self.reference_fov is None or self.reference_fov <= 0.0:
            raise ValueError("pixel_scale_mode='relative' requires positive reference_fov")
        H = max(int(self.image_shape[0]), 2)
        reference_pixel_scale = float(self.reference_fov) / float(H - 1)
        return float((float(self.pixel_scale) / reference_pixel_scale) ** self.pixel_scale_power)

    @property
    def effective_weight(self):
        return float(self.weight) * self.effective_weight_scale


    @staticmethod
    def _per_channel_percentile(x_abs, percentile):
        """Detached per-sample/per-channel percentile. Returns [B,C,1,1]."""
        B, C = x_abs.shape[:2]
        flat = x_abs.flatten(2)  # [B,C,N]
        n = flat.shape[-1]
        k = int(round((percentile / 100.0) * (n - 1))) + 1
        k = max(1, min(k, n))
        q = flat.kthvalue(k, dim=-1).values
        return q.view(B, C, 1, 1)

    @staticmethod
    def _per_channel_fraction_quantile(x_abs, selected_fraction):
        """Detached per-sample/per-channel quantile for scalar or [B,C,1,1] fractions."""
        if not torch.is_tensor(selected_fraction):
            return SpatialRegularizer._per_channel_percentile(x_abs, 100.0 * float(selected_fraction))
        B, C = x_abs.shape[:2]
        flat = x_abs.flatten(2)
        n = flat.shape[-1]
        frac = selected_fraction.to(dtype=x_abs.dtype, device=x_abs.device).view(B, C).clamp(0.0, 1.0)
        # Match _per_channel_percentile for scalar fractions: round(frac*(n-1)) zero-based.
        idx = torch.round(frac * float(n - 1)).long().clamp(0, n - 1)
        sorted_flat = flat.sort(dim=-1).values
        q = sorted_flat.gather(dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)
        return q.view(B, C, 1, 1)

    def _normalize_weights(self, w):
        if not self.spatial_weight_normalize:
            return w
        # Normalize per sample/channel so changing mode mostly redistributes
        # the regularizer spatially rather than changing global strength.
        denom = w.detach().flatten(2).mean(dim=-1).view(w.shape[0], w.shape[1], 1, 1)
        return w / denom.clamp_min(1e-8)

    def _field_area_arcsec2(self, x):
        if x.ndim != 4:
            raise ValueError(f"SpatialRegularizer expects [B,C,H,W], got {tuple(x.shape)}")
        H, W = int(x.shape[-2]), int(x.shape[-1])
        if H <= 1 or W <= 1:
            return float(max(H, 1) * max(W, 1)) * float(self.pixel_scale) ** 2
        # The operator grids are defined with linspace(-fov/2, fov/2, pixels),
        # so adjacent centers are separated by fov / (pixels - 1).  Angular-area
        # thresholding should use the field footprint, not the count of pixel
        # centers times dx^2; otherwise source_fov=3" gives 128^2*(3/127)^2
        # instead of the intended 3^2 arcsec^2.
        return float((H - 1) * (W - 1)) * float(self.pixel_scale) ** 2

    def _auto_protected_area_arcsec2(self, x, gt_source_reference=None, gt_source_pixel_scale=None):
        area = _gt_source_area_arcsec2_from_reference(
            gt_source_reference,
            x,
            gt_source_pixel_scale,
            area_policy=self.low_flux_auto_source_area_policy,
            threshold=self.low_flux_auto_source_threshold,
            context="low_flux_threshold_mode='protected_area_auto'",
        )
        return area.view(x.shape[0], x.shape[1], 1, 1)

    def _low_flux_selected_fraction(self, x, **kwargs):
        if self.low_flux_threshold_mode == "percentile":
            return float(self.low_flux_percentile) / 100.0

        field_area = self._field_area_arcsec2(x)
        if field_area <= 0.0:
            raise ValueError("low_flux angular-area mode requires a positive field area")
        if self.low_flux_threshold_mode == "selected_area":
            selected_area = float(self.low_flux_selected_area_arcsec2)
        elif self.low_flux_threshold_mode == "protected_area":
            selected_area = field_area - float(self.low_flux_protected_area_arcsec2)
        elif self.low_flux_threshold_mode == "protected_area_auto":
            protected_area = self._auto_protected_area_arcsec2(
                x,
                gt_source_reference=kwargs.get("gt_source_reference", None),
                gt_source_pixel_scale=kwargs.get("gt_source_pixel_scale", None),
            )
            return (1.0 - protected_area / float(field_area)).clamp(0.0, 1.0)
        else:
            raise RuntimeError(f"Unsupported low_flux_threshold_mode={self.low_flux_threshold_mode!r}")
        return float(np.clip(selected_area / field_area, 0.0, 1.0))

    def _low_flux_weights(self, x, **kwargs):
        x_abs = x.detach().abs()
        selected_fraction = self._low_flux_selected_fraction(x, **kwargs)
        if torch.is_tensor(selected_fraction):
            frac = selected_fraction.to(dtype=x_abs.dtype, device=x_abs.device).clamp(0.0, 1.0)
            q = self._per_channel_fraction_quantile(x_abs, frac)
            width = (self.low_flux_softness * q).clamp_min(self.reweight_eps)
            w = torch.sigmoid((q - x_abs) / width)
            w = torch.where(frac <= 0.0, torch.zeros_like(w), w)
            w = torch.where(frac >= 1.0, torch.ones_like(w), w)
            return self._normalize_weights(w)
        if selected_fraction <= 0.0:
            return torch.zeros_like(x_abs)
        if selected_fraction >= 1.0:
            return self._normalize_weights(torch.ones_like(x_abs))
        q = self._per_channel_percentile(x_abs, 100.0 * selected_fraction)
        # Softness is relative to the per-sample threshold, with a floor.
        width = (self.low_flux_softness * q).clamp_min(self.reweight_eps)
        w = torch.sigmoid((q - x_abs) / width)
        return self._normalize_weights(w)

    def _reweighted_weights(self, x):
        x_abs = x.detach().abs()
        # Normalize brightness before inverse weighting so reweight_eps has a
        # stable interpretation across systems.
        scale = self._per_channel_percentile(x_abs, 95.0).clamp_min(self.reweight_eps)
        x_rel = x_abs / scale
        w = torch.pow(x_rel + self.reweight_eps, -self.reweight_power)
        w = w.clamp(max=self.reweight_clip_max)
        return self._normalize_weights(w)

    def _spatial_weights(self, x, **kwargs):
        if self.spatial_mode == "plain":
            return None
        if self.spatial_mode == "low_flux":
            return self._low_flux_weights(x, **kwargs)
        if self.spatial_mode == "reweighted":
            return self._reweighted_weights(x)
        if self.spatial_mode == "adaptive_low_flux":
            # Dynamic low-flux support + inverse-brightness reweighting.
            # This targets faint diffuse source-plane light most strongly.
            w = self._low_flux_weights(x, **kwargs) * self._reweighted_weights(x)
            return self._normalize_weights(w)
        raise RuntimeError(f"Unsupported spatial_mode={self.spatial_mode!r}")

    def _fixed_kernel(self, name, x):
        key = (str(name), str(x.device), str(x.dtype))
        cached = self._fixed_kernel_cache.get(key)
        if cached is not None:
            return cached
        if name == "gradient_x":
            values = [[0, 0, 0], [-1, 0, 1], [0, 0, 0]]
        elif name == "gradient_y":
            values = [[0, -1, 0], [0, 0, 0], [0, 1, 0]]
        elif name == "laplacian":
            values = [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
        else:
            raise ValueError(f"unknown fixed spatial kernel {name!r}")
        kernel = torch.tensor(values, dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
        self._fixed_kernel_cache[key] = kernel
        return kernel

    @staticmethod
    def _depthwise_conv2d(x, kernel, padding=1):
        """Apply the same 2D kernel independently to every channel."""
        C = x.shape[1]
        k = kernel.repeat(C, 1, 1, 1)
        return F.conv2d(x, k, padding=padding, groups=C)

    def _penalty_components(self, x, **kwargs):
        """Return the exact per-pixel tensors consumed by the scalar loss.

        This is the single owner of spatial-penalty construction.  Final
        diagnostics consume these tensors instead of reimplementing the science
        in plotting code.
        """
        if x.ndim != 4:
            raise ValueError(f"SpatialRegularizer expects [B,C,H,W], got {tuple(x.shape)}")

        spatial_weights = self._spatial_weights(x, **kwargs)
        regularizer_mask = _coerce_regularizer_mask(
            kwargs.get("regularizer_mask", None),
            x,
            name="regularizer_mask",
        )
        if regularizer_mask is not None and bool(kwargs.get("mask_normalize", False)):
            regularizer_mask = _normalize_regularizer_mask(regularizer_mask)

        if self.penalty_type == "pixel":
            raw_penalty = torch.abs(x) if self.norm == "l1" else x ** 2

        elif self.penalty_type == "gradient":
            grad_x = self._depthwise_conv2d(x, self._fixed_kernel("gradient_x", x), padding=1)
            grad_y = self._depthwise_conv2d(x, self._fixed_kernel("gradient_y", x), padding=1)
            if self.norm == "l1":
                raw_penalty = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
            else:
                raw_penalty = grad_x ** 2 + grad_y ** 2

        elif self.penalty_type == "laplacian":
            lap = self._depthwise_conv2d(x, self._fixed_kernel("laplacian", x), padding=1)
            raw_penalty = torch.abs(lap) if self.norm == "l1" else lap ** 2

        elif self.penalty_type == "neighbor":
            diff_h = torch.zeros_like(x)
            diff_h[..., :, 1:] = x[..., :, 1:] - x[..., :, :-1]

            diff_v = torch.zeros_like(x)
            diff_v[..., 1:, :] = x[..., 1:, :] - x[..., :-1, :]

            if self.norm == "l1":
                raw_penalty = torch.abs(diff_h) + torch.abs(diff_v)
            else:
                raw_penalty = diff_h ** 2 + diff_v ** 2

        else:
            raise RuntimeError(f"Unsupported penalty_type '{self.penalty_type}'")

        penalty = raw_penalty
        if spatial_weights is not None:
            penalty = penalty * spatial_weights
        if regularizer_mask is not None:
            penalty = penalty * regularizer_mask

        return {
            "raw_penalty": raw_penalty,
            "spatial_weights": spatial_weights,
            "regularizer_mask": regularizer_mask,
            "penalty_after_support": penalty,
        }

    @staticmethod
    def _loss_concentration_fraction(weighted_penalty, target_fraction):
        """Fraction of pixels needed to accumulate a target loss fraction."""
        flat = weighted_penalty.detach().clamp_min(0.0).flatten(2)
        sorted_flat = flat.sort(dim=-1, descending=True).values
        totals = sorted_flat.sum(dim=-1)
        cumulative = sorted_flat.cumsum(dim=-1)
        threshold = totals.unsqueeze(-1) * float(target_fraction)
        reached = cumulative >= threshold
        first_index = reached.to(dtype=torch.int64).argmax(dim=-1) + 1
        fraction = first_index.to(dtype=weighted_penalty.dtype) / float(flat.shape[-1])
        return torch.where(totals > 0.0, fraction, torch.zeros_like(fraction))

    def final_diagnostic_payload(self, x, *, final_multiplier=1.0, **kwargs):
        """Return authoritative final spatial-regularizer diagnostic tensors.

        ``final_multiplier`` is the operator-owned final schedule/stage factor.
        The base spatial penalty and masks come from the exact same helper used
        by ``__call__``.
        """
        components = self._penalty_components(x, **kwargs)
        raw_penalty = components["raw_penalty"]
        spatial_weights = components["spatial_weights"]
        regularizer_mask = components["regularizer_mask"]
        spatial_weight_map = (
            torch.ones_like(raw_penalty)
            if spatial_weights is None
            else spatial_weights.expand_as(raw_penalty)
        )
        regularizer_mask_map = (
            torch.ones_like(raw_penalty)
            if regularizer_mask is None
            else regularizer_mask.expand_as(raw_penalty)
        )
        effective_support = spatial_weight_map * regularizer_mask_map
        final_multiplier = float(final_multiplier)
        effective_weight = float(self.effective_weight) * final_multiplier
        weighted_penalty = components["penalty_after_support"] * effective_weight
        raw_sum = raw_penalty.detach().flatten(2).sum(dim=-1)
        weighted_sum = weighted_penalty.detach().flatten(2).sum(dim=-1)
        support_fraction = (effective_support.detach() > 0.0).to(dtype=x.dtype).flatten(2).mean(dim=-1)
        return {
            "field": x.detach(),
            "raw_penalty": raw_penalty.detach(),
            "spatial_weights": spatial_weight_map.detach(),
            "regularizer_mask": regularizer_mask_map.detach(),
            "effective_support": effective_support.detach(),
            "weighted_penalty": weighted_penalty.detach(),
            "raw_penalty_sum": raw_sum,
            "weighted_penalty_sum": weighted_sum,
            "support_fraction": support_fraction,
            "loss_fraction_50": self._loss_concentration_fraction(weighted_penalty, 0.50),
            "loss_fraction_90": self._loss_concentration_fraction(weighted_penalty, 0.90),
            "base_weight": float(self.weight),
            "pixel_scale_weight_factor": float(self.effective_weight_scale),
            "final_multiplier": final_multiplier,
            "effective_weight": effective_weight,
            "penalty_type": self.penalty_type,
            "norm": self.norm,
            "spatial_mode": self.spatial_mode,
        }

    def __call__(self, x, reduce="mean", **kwargs):
        """
        Args:
            x: [B,C,H,W]
        Returns:
            - reduce="mean" -> scalar
            - reduce="sum"  -> scalar
            - otherwise     -> [B]
        """
        components = self._penalty_components(x, **kwargs)
        per_batch = components["penalty_after_support"].flatten(1).sum(dim=1) * self.effective_weight

        if reduce == "sum":
            return per_batch.sum()
        elif reduce == "mean":
            return per_batch.mean()
        else:
            return per_batch



class PriorConsistencyRegularizer:
    """Penalize drift from a detached prior-side denoised reference.

    This regularizer is intended for PnP/DAPS-style likelihood steps where the
    data-consistency variable can drift away from the denoised/prior-projected
    estimate. It operates on the same physical-domain tensor as its target
    field. The operator/sampler must always supply ``prior_consistency_ref``
    in that same domain; missing references are treated as configuration errors.
    """

    VALID_MODES = {"pixel", "gradient", "laplacian", "highpass"}
    VALID_NORMS = {"l1", "l2", "huber"}

    def __init__(
        self,
        image_shape=None,
        pixel_scale=None,
        weight=1.0,
        mode="pixel",
        norm="huber",
        huber_delta=0.05,
        detach_reference=True,
        highpass_sigma_pixels=2.0,
        highpass_kernel_size=None,
        device="cpu",
        **kwargs,
    ):
        self.image_shape = None if image_shape is None else tuple(image_shape)
        self.pixel_scale = None if pixel_scale is None else float(pixel_scale)
        self.weight = float(weight)
        if kwargs:
            unknown = ", ".join(sorted(kwargs.keys()))
            raise ValueError(f"Unknown prior_consistency arguments: {unknown}")
        mode = str(mode or "pixel").lower()
        if mode not in self.VALID_MODES:
            raise ValueError("prior_consistency mode must be one of: pixel, gradient, laplacian, highpass")
        norm = str(norm or "huber").lower()
        if norm not in self.VALID_NORMS:
            raise ValueError("prior_consistency norm must be one of: l1, l2, huber")
        self.mode = mode
        self.norm = norm
        self.huber_delta = float(huber_delta)
        if self.huber_delta <= 0.0:
            raise ValueError("huber_delta must be positive")
        self.detach_reference = bool(detach_reference)
        self.highpass_sigma_pixels = float(highpass_sigma_pixels)
        if self.highpass_sigma_pixels <= 0.0:
            raise ValueError("highpass_sigma_pixels must be positive")
        if highpass_kernel_size is None:
            k = int(max(3, 2 * math.ceil(3.0 * self.highpass_sigma_pixels) + 1))
        else:
            k = int(highpass_kernel_size)
        if k < 3:
            raise ValueError("highpass_kernel_size must be at least 3")
        if k % 2 == 0:
            k += 1
        self.highpass_kernel_size = k
        self.device = device
        print(
            "[PriorConsistencyRegularizer] "
            f"mode={self.mode}, norm={self.norm}, weight={self.weight:g}, "
            f"detach_reference={self.detach_reference}, highpass_sigma_pixels={self.highpass_sigma_pixels:g}",
            flush=True,
        )

    @staticmethod
    def _depthwise_conv2d(x, kernel, padding=1):
        C = x.shape[1]
        k = kernel.to(dtype=x.dtype, device=x.device).repeat(C, 1, 1, 1)
        return F.conv2d(x, k, padding=padding, groups=C)

    def _gaussian_kernel(self, x):
        k = self.highpass_kernel_size
        sigma = self.highpass_sigma_pixels
        coords = torch.arange(k, dtype=x.dtype, device=x.device) - (k - 1) / 2.0
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        kernel = kernel / kernel.sum().clamp_min(1e-12)
        return kernel.view(1, 1, k, k)

    def _transform(self, z):
        if self.mode == "pixel":
            return z
        if self.mode == "gradient":
            kernel_dx = torch.tensor(
                [[[[0, 0, 0], [-1, 0, 1], [0, 0, 0]]]],
                dtype=z.dtype,
                device=z.device,
            )
            kernel_dy = torch.tensor(
                [[[[0, -1, 0], [0, 0, 0], [0, 1, 0]]]],
                dtype=z.dtype,
                device=z.device,
            )
            return torch.cat(
                [
                    self._depthwise_conv2d(z, kernel_dx, padding=1),
                    self._depthwise_conv2d(z, kernel_dy, padding=1),
                ],
                dim=1,
            )
        if self.mode == "laplacian":
            lap_k = torch.tensor(
                [[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]],
                dtype=z.dtype,
                device=z.device,
            )
            return self._depthwise_conv2d(z, lap_k, padding=1)
        if self.mode == "highpass":
            kernel = self._gaussian_kernel(z)
            C = z.shape[1]
            blur = F.conv2d(
                F.pad(z, (self.highpass_kernel_size // 2,) * 4, mode="reflect"),
                kernel.repeat(C, 1, 1, 1),
                groups=C,
            )
            return z - blur
        raise RuntimeError(f"Unsupported prior_consistency mode={self.mode!r}")

    def _penalty(self, diff):
        if self.norm == "l1":
            return diff.abs()
        if self.norm == "l2":
            return diff.pow(2)
        abs_diff = diff.abs()
        delta = torch.as_tensor(self.huber_delta, dtype=diff.dtype, device=diff.device)
        return torch.where(abs_diff <= delta, 0.5 * diff.pow(2) / delta, abs_diff - 0.5 * delta)

    def __call__(self, x, reduce="mean", prior_consistency_ref=None, **kwargs):
        if x.ndim != 4:
            raise ValueError(f"PriorConsistencyRegularizer expects [B,C,H,W], got {tuple(x.shape)}")
        if prior_consistency_ref is None:
            raise ValueError("prior_consistency requires prior_consistency_ref from the sampler/operator")
        ref = prior_consistency_ref.to(dtype=x.dtype, device=x.device)
        if ref.shape != x.shape:
            raise ValueError(
                f"prior_consistency_ref shape {tuple(ref.shape)} must match input shape {tuple(x.shape)}"
            )
        if self.detach_reference:
            ref = ref.detach()
        diff = self._transform(x) - self._transform(ref)
        per_batch = self._penalty(diff).flatten(1).sum(dim=1) * self.weight
        if reduce == "sum":
            return per_batch.sum()
        if reduce == "mean":
            return per_batch.mean()
        return per_batch

class _SpatialPresetRegularizer(SpatialRegularizer):
    preset_penalty_type = "pixel"
    preset_norm = "l2"

    def __init__(self, image_shape, pixel_scale, weight, device="cpu", **kwargs):
        # Explicit kwargs can override the preset when needed, while the
        # regularizer name provides the default penalty and norm.
        penalty_type = kwargs.pop("penalty_type", self.preset_penalty_type)
        norm = kwargs.pop("norm", self.preset_norm)
        super().__init__(
            image_shape=image_shape,
            pixel_scale=pixel_scale,
            weight=weight,
            penalty_type=penalty_type,
            norm=norm,
            device=device,
            **kwargs,
        )


class GradientL2Regularizer(_SpatialPresetRegularizer):
    preset_penalty_type = "gradient"
    preset_norm = "l2"


class GradientL1Regularizer(_SpatialPresetRegularizer):
    preset_penalty_type = "gradient"
    preset_norm = "l1"


class LaplacianL2Regularizer(_SpatialPresetRegularizer):
    preset_penalty_type = "laplacian"
    preset_norm = "l2"


class LaplacianL1Regularizer(_SpatialPresetRegularizer):
    preset_penalty_type = "laplacian"
    preset_norm = "l1"


class NeighborL2Regularizer(_SpatialPresetRegularizer):
    preset_penalty_type = "neighbor"
    preset_norm = "l2"


class NeighborL1Regularizer(_SpatialPresetRegularizer):
    preset_penalty_type = "neighbor"
    preset_norm = "l1"



class RadialMonotonicRegularizer:
    """
    Penalize outward increases in the azimuthally averaged radial profile.

    This is intended mainly for foreground lens-light maps.  It expects the
    incoming tensor to already be in the physical domain used by the operator
    (e.g. positive lens light after inverse latent transform).  It allows local
    substructure in the 2D image, but discourages ring/arc-like bumps in the
    radial mean profile.

    Parameters
    ----------
    image_shape : tuple[int, int]
        Spatial shape (H, W).
    pixel_scale : float
        Pixel scale; currently only used for metadata/consistency.
    weight : float
        Overall regularizer weight.
    num_bins : int
        Number of radial bins.
    radius_type : {'circular', 'elliptical'}
        Circular bins around the chosen center, or elliptical bins using fast
        detached second moments of the same light map.
    center : {'image_center', 'light_centroid', 'light_peak', 'kappa_peak'}
        Center used for circular bins and as optional initialization/reference.
        For elliptical bins, 'light_centroid' is usually most natural.  If
        'kappa_peak' is selected, call-time context must provide kappa_phys;
        the peak is detached and only sets the radial geometry.
    normalize_profile : bool
        If true, divide the radial profile by a detached per-sample scale before
        taking slopes.  This keeps the regularizer less sensitive to amplitude.
    norm : {'l1', 'l2'}
        Penalty on positive radial slopes.
    slope_margin : float
        Optional tolerance.  Positive slopes smaller than -slope_margin are free.
        The default 0 penalizes any positive slope.
    detach_geometry : bool
        Detach center/q/PA estimates so gradients flow to light values but not
        by gaming the radial coordinate geometry.
    """

    def __init__(
        self,
        image_shape,
        pixel_scale,
        weight,
        num_bins=32,
        radius_type="circular",
        center="image_center",
        center_x=None,
        center_y=None,
        normalize_profile=True,
        norm="l2",
        slope_margin=0.0,
        detach_geometry=True,
        q_min=0.2,
        q_max=1.0,
        eps=1e-8,
        reduce_bins="sum",
        support="full_image",
        min_bin_coverage=1.0,
        device="cpu",
        **kwargs,
    ):
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.weight = float(weight)
        self.num_bins = int(num_bins)
        self.radius_type = str(radius_type).lower()
        self.center = str(center).lower()
        self.center_x = None if center_x is None else float(center_x)
        self.center_y = None if center_y is None else float(center_y)
        self.normalize_profile = bool(normalize_profile)
        self.norm = str(norm).lower()
        self.slope_margin = float(slope_margin)
        self.detach_geometry = bool(detach_geometry)
        self.q_min = float(q_min)
        self.q_max = float(q_max)
        self.eps = float(eps)
        self.reduce_bins = str(reduce_bins).lower()
        self.support = str(support).lower()
        self.min_bin_coverage = float(min_bin_coverage)
        self.device = device

        if self.radius_type not in {"circular", "elliptical"}:
            raise ValueError(f"radius_type must be 'circular' or 'elliptical', got {radius_type!r}")
        if self.center not in {"image_center", "light_centroid", "light_peak", "kappa_peak", "convergence_peak"}:
            raise ValueError(
                f"center must be image_center/light_centroid/light_peak/kappa_peak, got {center!r}"
            )
        if self.norm not in {"l1", "l2"}:
            raise ValueError(f"norm must be 'l1' or 'l2', got {norm!r}")
        if self.reduce_bins not in {"sum", "mean"}:
            raise ValueError(f"reduce_bins must be 'sum' or 'mean', got {reduce_bins!r}")
        if self.support not in {"full_image", "inscribed", "drop_incomplete"}:
            raise ValueError(
                f"support must be 'full_image', 'inscribed', or 'drop_incomplete', got {support!r}"
            )
        if not (0.0 < self.min_bin_coverage <= 1.0):
            raise ValueError("min_bin_coverage must be in (0, 1]")
        if self.num_bins < 2:
            raise ValueError("num_bins must be >= 2")

        # The operator may update image/source/kappa geometry after the regularizer
        # is constructed (e.g. observation image pixels differ from 128x128
        # latent grids).  Build coordinate grids lazily from the actual tensor
        # shape at call time rather than caching a possibly stale constructor
        # shape.
        self.yy0 = None
        self.xx0 = None
        self._grid_shape_hw = None
        self.print_info()

    def _coordinate_grid(self, x):
        H, W = int(x.shape[-2]), int(x.shape[-1])
        if self.yy0 is None or self.xx0 is None or self._grid_shape_hw != (H, W):
            yy, xx = torch.meshgrid(
                torch.arange(H, dtype=torch.float32),
                torch.arange(W, dtype=torch.float32),
                indexing="ij",
            )
            self.yy0 = yy.view(1, 1, H, W)
            self.xx0 = xx.view(1, 1, H, W)
            self._grid_shape_hw = (H, W)
        return (
            self.yy0.to(device=x.device, dtype=x.dtype),
            self.xx0.to(device=x.device, dtype=x.dtype),
        )

    def print_info(self):
        print(
            f"[RadialMonotonicRegularizer] radius_type={self.radius_type}, "
            f"center={self.center}, bins={self.num_bins}, norm={self.norm}, "
            f"support={self.support}, normalize={self.normalize_profile}",
            flush=True,
        )

    def _profile_field(self, x):
        # Regularizers receive physical-domain fields from the operator.
        # Do not apply latent-space inverse preprocessing here; that would
        # duplicate the operator transform and alter the gradient.
        light = x
        if light.shape[1] != 1:
            light = light.mean(dim=1, keepdim=True)
        return light

    def _geometry_weights(self, light):
        # Detached, non-negative weights for measuring center/q/PA.
        return light.detach().clamp_min(0.0)

    def _center_xy(self, light, xx, yy, *, kappa_phys=None):
        B = light.shape[0]
        dtype, device = light.dtype, light.device
        if self.center_x is not None and self.center_y is not None:
            cx = torch.full((B, 1, 1, 1), self.center_x, dtype=dtype, device=device)
            cy = torch.full((B, 1, 1, 1), self.center_y, dtype=dtype, device=device)
            return cx, cy
        if self.center == "image_center":
            H, W = light.shape[-2:]
            cx = torch.full((B, 1, 1, 1), 0.5 * (W - 1), dtype=dtype, device=device)
            cy = torch.full((B, 1, 1, 1), 0.5 * (H - 1), dtype=dtype, device=device)
            return cx, cy
        if self.center == "light_peak":
            flat = light.detach().reshape(B, -1)
            idx = flat.argmax(dim=1).to(dtype=dtype)
            H, W = light.shape[-2:]
            cy = torch.floor(idx / W).view(B, 1, 1, 1)
            cx = (idx - cy.view(B) * W).view(B, 1, 1, 1)
            return cx.to(device=device), cy.to(device=device)
        if self.center in {"kappa_peak", "convergence_peak"}:
            if kappa_phys is None:
                raise ValueError(
                    "RadialMonotonicRegularizer center='kappa_peak' requires call-time "
                    "kappa_phys context."
                )
            kappa = kappa_phys.detach().to(dtype=dtype, device=device)
            if kappa.ndim != 4:
                raise ValueError(f"kappa_phys must have shape [B,C,H,W], got {tuple(kappa.shape)}")
            if kappa.shape[1] != 1:
                kappa = kappa.mean(dim=1, keepdim=True)
            if kappa.shape[-2:] != light.shape[-2:]:
                raise ValueError(
                    f"kappa_phys spatial shape {tuple(kappa.shape[-2:])} does not match "
                    f"light shape {tuple(light.shape[-2:])}"
                )
            flat = kappa.reshape(B, -1)
            idx = flat.argmax(dim=1).to(dtype=dtype)
            H, W = light.shape[-2:]
            cy = torch.floor(idx / W).view(B, 1, 1, 1)
            cx = (idx - cy.view(B) * W).view(B, 1, 1, 1)
            return cx.to(device=device), cy.to(device=device)

        # light_centroid
        w = self._geometry_weights(light)
        S = w.sum(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
        cx = (w * xx).sum(dim=(-2, -1), keepdim=True) / S
        cy = (w * yy).sum(dim=(-2, -1), keepdim=True) / S
        return cx, cy

    def _elliptical_radius(self, light, xx, yy, *, kappa_phys=None):
        w = self._geometry_weights(light)
        S = w.sum(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
        cx, cy = self._center_xy(light, xx, yy, kappa_phys=kappa_phys)
        dx = xx - cx
        dy = yy - cy
        Mxx = (w * dx * dx).sum(dim=(-2, -1), keepdim=True) / S
        Myy = (w * dy * dy).sum(dim=(-2, -1), keepdim=True) / S
        Mxy = (w * dx * dy).sum(dim=(-2, -1), keepdim=True) / S
        trace = Mxx + Myy
        delta = torch.sqrt((Mxx - Myy) ** 2 + 4.0 * Mxy ** 2 + self.eps)
        lam1 = 0.5 * (trace + delta).clamp_min(self.eps)
        lam2 = 0.5 * (trace - delta).clamp_min(self.eps)
        q = torch.sqrt(lam2 / lam1).clamp(self.q_min, self.q_max)
        theta = 0.5 * torch.atan2(2.0 * Mxy, Mxx - Myy + self.eps)
        if self.detach_geometry:
            cx, cy, q, theta = cx.detach(), cy.detach(), q.detach(), theta.detach()
        dx = xx - cx
        dy = yy - cy
        c = torch.cos(theta)
        s = torch.sin(theta)
        xp = c * dx + s * dy
        yp = -s * dx + c * dy
        return torch.sqrt(xp * xp + (yp * yp) / (q * q + self.eps) + self.eps)

    def _circular_radius(self, light, xx, yy, *, kappa_phys=None):
        cx, cy = self._center_xy(light, xx, yy, kappa_phys=kappa_phys)
        if self.detach_geometry:
            cx, cy = cx.detach(), cy.detach()
        return torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + self.eps)

    def _boundary_mask(self, radius):
        mask = torch.zeros_like(radius, dtype=torch.bool)
        mask[..., 0, :] = True
        mask[..., -1, :] = True
        mask[..., :, 0] = True
        mask[..., :, -1] = True
        return mask

    def _inscribed_rmax(self, radius):
        boundary = self._boundary_mask(radius)
        inf = torch.full_like(radius, float("inf"))
        boundary_radius = torch.where(boundary, radius, inf)
        return boundary_radius.flatten(1).amin(dim=1).view(radius.shape[0], 1, 1, 1).clamp_min(self.eps)

    def __call__(self, x, reduce="mean", **kwargs):
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W] tensor, got shape {tuple(x.shape)}")
        light = self._profile_field(x)
        B, _, H, W = light.shape
        dtype, device = light.dtype, light.device
        regularizer_mask = _coerce_regularizer_mask(
            kwargs.get("regularizer_mask", None),
            light,
            name="regularizer_mask",
        )
        yy, xx = self._coordinate_grid(light)

        kappa_phys = kwargs.get("kappa_phys", None)
        if self.radius_type == "elliptical":
            radius = self._elliptical_radius(light, xx, yy, kappa_phys=kappa_phys)
        else:
            radius = self._circular_radius(light, xx, yy, kappa_phys=kappa_phys)

        # Normalize radius per sample.  ``full_image`` keeps the historical
        # corner-to-corner support.  ``inscribed`` uses only the largest annulus
        # fully contained in the image plane.  ``drop_incomplete`` keeps the
        # historical bins but masks slope pairs whose outer bin leaves the image.
        full_rmax = radius.flatten(1).amax(dim=1).view(B, 1, 1, 1).clamp_min(self.eps)
        inscribed_rmax = self._inscribed_rmax(radius)
        if self.support == "inscribed":
            rmax = inscribed_rmax
        else:
            rmax = full_rmax
        rnorm = radius / rmax
        edges = torch.linspace(0.0, 1.0 + 1e-6, self.num_bins + 1, dtype=dtype, device=device)

        prof_vals = []
        valid_vals = []
        for i in range(self.num_bins):
            m_bool = (rnorm >= edges[i]) & (rnorm < edges[i + 1])
            if self.support == "inscribed":
                m_bool = m_bool & (radius <= rmax)
            m = m_bool.to(dtype=dtype)
            if regularizer_mask is not None:
                # Restrict the radial profile to the selected regularization
                # region, e.g. the same arc annulus used for the lens-light
                # gradient mask.  The profile remains an average over the
                # selected pixels, so mask area does not directly scale the
                # slope magnitude.
                m = m * regularizer_mask
            den_raw = m.sum(dim=(-2, -1))  # [B,1]
            den = den_raw.clamp_min(self.eps)
            num = (light * m).sum(dim=(-2, -1))
            prof_vals.append(num / den)
            if self.support == "drop_incomplete":
                # A bin is complete only if its outer radius lies within the
                # image-contained support.  This deliberately drops outer bins
                # whose circular/elliptical annuli are truncated by the square image.
                outer_r = edges[i + 1] * full_rmax.view(B, 1)
                complete = outer_r <= (self.min_bin_coverage * inscribed_rmax.view(B, 1) + self.eps)
                valid_vals.append(((den_raw > self.eps) & complete).to(dtype=dtype))
            else:
                valid_vals.append((den_raw > self.eps).to(dtype=dtype))
        profile = torch.cat(prof_vals, dim=1)  # [B,K]
        valid = torch.cat(valid_vals, dim=1)   # [B,K]

        if self.normalize_profile:
            scale = profile.detach().abs().mean(dim=1, keepdim=True).clamp_min(self.eps)
            profile = profile / scale

        slope = profile[:, 1:] - profile[:, :-1]
        positive = torch.relu(slope + self.slope_margin)
        if self.norm == "l1":
            penalty = positive
        else:
            penalty = positive * positive
        pair_valid = valid[:, 1:] * valid[:, :-1]
        penalty = penalty * pair_valid
        denom = pair_valid.sum(dim=1).clamp_min(1.0)
        if self.reduce_bins == "mean":
            per_batch = penalty.sum(dim=1) / denom
        else:
            per_batch = penalty.sum(dim=1)
        per_batch = per_batch * self.weight

        if reduce == "sum":
            return per_batch.sum()
        elif reduce == "mean":
            return per_batch.mean()
        else:
            return per_batch



class LensLightConditionalRegularizer(nn.Module):
    """
    Conditional lens-light regularizer used by the strong-lensing operator.

    This module collects the cross-component regularizers that require access to
    measurement-space components and fitted amplitudes.  It returns a per-sample
    vector [B] so the operator can add it directly to the likelihood/MCMC loss.

    Required call-time context:
      comps["lens_light_phys"]  : model-grid physical lens-light map, usually clipped
      comps["lens_light_image"] : image-grid lens-light map before PSF, optional
      comps["light_conv"]       : image-grid PSF-convolved lens-light contribution before amp_b
      comps["source_conv"]     : image-plane lensed source before amp_a, optional
      comps["kappa_phys"]      : physical convergence map, optional for mass-light terms
      mask_fn(ref, comps, return_selected=True)
      center_fn(ref, comps)

    All weights default to zero, so the regularizer is inactive unless enabled.
    """
    def __init__(
        self,
        *,
        masked_l2_weight=0.0,
        source_arc_weight=0.0,
        source_arc_threshold=0.05,
        source_arc_softness=0.02,
        source_arc_detach=True,
        use_effective=True,
        smooth_weight=0.0,
        smooth_type="tv_l1",
        smooth_use_effective=False,
        center_weight=0.0,
        center_detach_kappa=True,
        mass_light_support_weight=0.0,
        mass_light_radial_weight=0.0,
        mass_light_quadrupole_weight=0.0,
        mass_light_detach_kappa=True,
        mass_light_use_effective=False,
        mass_light_radial_bins=16,
        mass_light_support_power=1.0,
        mass_light_peak_percentile=None,
        channel_reduce="mean",
    ):
        super().__init__()
        self.masked_l2_weight = float(masked_l2_weight or 0.0)
        self.source_arc_weight = float(source_arc_weight or 0.0)
        self.source_arc_threshold = float(source_arc_threshold)
        self.source_arc_softness = float(source_arc_softness)
        self.source_arc_detach = bool(source_arc_detach)
        self.use_effective = bool(use_effective)
        self.smooth_weight = float(smooth_weight or 0.0)
        self.smooth_type = str(smooth_type or "tv_l1").lower()
        self.smooth_use_effective = bool(smooth_use_effective)
        self.center_weight = float(center_weight or 0.0)
        self.center_detach_kappa = bool(center_detach_kappa)
        self.mass_light_support_weight = float(mass_light_support_weight or 0.0)
        self.mass_light_radial_weight = float(mass_light_radial_weight or 0.0)
        self.mass_light_quadrupole_weight = float(mass_light_quadrupole_weight or 0.0)
        self.mass_light_detach_kappa = bool(mass_light_detach_kappa)
        self.mass_light_use_effective = bool(mass_light_use_effective)
        self.mass_light_radial_bins = int(mass_light_radial_bins) if mass_light_radial_bins is not None else 16
        self.mass_light_support_power = float(mass_light_support_power)
        self.mass_light_peak_percentile = None if mass_light_peak_percentile is None else float(mass_light_peak_percentile)
        if self.mass_light_peak_percentile is not None:
            if not math.isfinite(self.mass_light_peak_percentile):
                raise ValueError("mass_light_peak_percentile must be finite")
            if not (0.0 <= self.mass_light_peak_percentile <= 100.0):
                raise ValueError("mass_light_peak_percentile must be in [0, 100]")
        red = str(channel_reduce or "mean").lower()
        if red not in {"mean", "sum"}:
            raise ValueError("channel_reduce must be 'mean' or 'sum'.")
        self.channel_reduce = red

    def _reduce_channels(self, x_bc):
        if x_bc.ndim != 2:
            raise ValueError(f"Expected [B,C] channel loss, got {tuple(x_bc.shape)}")
        return x_bc.sum(dim=1) if self.channel_reduce == "sum" else x_bc.mean(dim=1)

    def _mean_per_sample(self, x):
        return self._reduce_channels(x.flatten(2).mean(dim=2))

    @staticmethod
    def _mean_per_channel(x):
        return x.flatten(2).mean(dim=2)

    @staticmethod
    def _as_amp(a, *, B, C=1, dtype, device):
        if a is None:
            return torch.ones((B, C, 1, 1), dtype=dtype, device=device)
        t = a.to(dtype=dtype, device=device) if torch.is_tensor(a) else torch.as_tensor(a, dtype=dtype, device=device)
        if t.ndim == 0 or t.numel() == 1:
            return t.reshape(1, 1, 1, 1).expand(B, C, 1, 1)
        flat = t.reshape(-1)
        if flat.numel() == C:
            return flat.view(1, C, 1, 1).expand(B, C, 1, 1)
        if flat.numel() == B:
            return flat.view(B, 1, 1, 1).expand(B, C, 1, 1)
        if flat.numel() == B * C:
            return flat.view(B, C, 1, 1)
        if t.ndim == 4 and t.shape[0] == B and t.shape[1] in (1, C):
            return t.expand(B, C, 1, 1)
        raise ValueError(f"Amplitude shape {tuple(t.shape)} is not broadcastable to [B={B},C={C},1,1].")

    @staticmethod
    def _positive_norm(x):
        B = x.shape[0]
        return x.flatten(1).sum(dim=1).view(B, 1, 1, 1).clamp_min(1e-8)

    @staticmethod
    def _positive_norm_per_channel(x):
        return x.flatten(2).sum(dim=2).clamp_min(1e-8)

    @staticmethod
    def _per_sample_max(x):
        B = x.shape[0]
        return x.flatten(1).amax(dim=1).view(B, 1, 1, 1).clamp_min(1e-8)

    @staticmethod
    def _per_sample_percentile(x, percentile):
        """Robust per-sample positive reference for [B,1,H,W] kappa."""
        B = x.shape[0]
        p = float(percentile)
        if not math.isfinite(p):
            raise ValueError("mass_light_peak_percentile must be finite")
        p = min(max(p, 0.0), 100.0)
        if p >= 100.0:
            return LensLightConditionalRegularizer._per_sample_max(x)
        q = torch.quantile(x.flatten(1), p / 100.0, dim=1)
        return q.view(B, 1, 1, 1).clamp_min(1e-8)

    @staticmethod
    def _quadrupole_vector(weights, yy, xx):
        B, C = weights.shape[:2]
        weights = torch.clamp(weights, min=0.0)
        denom = weights.flatten(2).sum(dim=2).view(B, C, 1, 1).clamp_min(1e-8)
        cy = (weights * yy).flatten(2).sum(dim=2).view(B, C, 1, 1) / denom
        cx = (weights * xx).flatten(2).sum(dim=2).view(B, C, 1, 1) / denom
        dy = yy - cy
        dx = xx - cx
        mxx = (weights * dx * dx).flatten(2).sum(dim=2) / denom.view(B, C)
        myy = (weights * dy * dy).flatten(2).sum(dim=2) / denom.view(B, C)
        mxy = (weights * dx * dy).flatten(2).sum(dim=2) / denom.view(B, C)
        tr = (mxx + myy).clamp_min(1e-8)
        q1 = (mxx - myy) / tr
        q2 = 2.0 * mxy / tr
        return torch.stack([q1, q2], dim=2)

    def _cfg(self, name, kwargs, default_attr):
        return kwargs.get(name, getattr(self, default_attr))

    def forward(
        self,
        comps,
        *,
        y_hat=None,
        y_obs=None,
        amp_a=None,
        amp_b=None,
        mask_fn=None,
        center_fn=None,
        return_components=False,
        **kwargs,
    ):
        light_phys = comps.get("lens_light_phys", None)
        light_conv = comps.get("light_conv", None)
        if light_phys is None or light_conv is None:
            ref = y_hat if y_hat is not None else comps.get("source_conv", None)
            if ref is None:
                z = torch.as_tensor(0.0)
                return (z, {}) if return_components else z
            z = torch.zeros(ref.shape[0], dtype=ref.dtype, device=ref.device)
            return (z, {}) if return_components else z

        B, C = light_conv.shape[:2]
        dtype = light_conv.dtype
        device = light_conv.device
        total = torch.zeros(B, dtype=dtype, device=device)
        parts = {}

        amp_a_t = self._as_amp(amp_a, B=B, C=C, dtype=dtype, device=device)
        amp_b_t = self._as_amp(amp_b, B=B, C=C, dtype=dtype, device=device)
        source_conv = comps.get("source_conv", None)
        source_eff = amp_a_t * source_conv if source_conv is not None else None
        light_eff = amp_b_t * light_conv

        use_effective = bool(self._cfg("lens_light_coupling_use_effective", kwargs, "use_effective"))
        smooth_use_effective = bool(self._cfg("lens_light_smooth_use_effective", kwargs, "smooth_use_effective"))
        light_for_image = light_eff if use_effective else light_conv
        light_for_smooth = light_eff if smooth_use_effective else light_phys

        # 1) Geometry/mask-conditioned L2 support penalty.
        w_masked = float(self._cfg("lens_light_coupling_masked_l2_weight", kwargs, "masked_l2_weight") or 0.0)
        if w_masked != 0.0 and y_hat is not None and mask_fn is not None:
            _, selected = mask_fn(y_hat, comps=comps, return_selected=True)
            if selected is not None:
                selected = selected.to(dtype=dtype, device=device).detach()
                term = w_masked * self._mean_per_sample(selected * (light_for_image ** 2))
                total = total + term
                parts["coupling_masked_l2"] = term

        # 2) Source-conditioned suppression.
        w_src = float(self._cfg("lens_light_coupling_source_arc_weight", kwargs, "source_arc_weight") or 0.0)
        if w_src != 0.0 and source_eff is not None:
            detach_source = bool(self._cfg("lens_light_coupling_source_arc_detach", kwargs, "source_arc_detach"))
            src_ref = source_eff.detach() if detach_source else source_eff
            thr = float(self._cfg("lens_light_coupling_source_arc_threshold", kwargs, "source_arc_threshold"))
            soft = max(float(self._cfg("lens_light_coupling_source_arc_softness", kwargs, "source_arc_softness")), 1e-6)
            w_arc = torch.sigmoid((src_ref - thr) / soft)
            term = w_src * self._mean_per_sample(w_arc * (light_for_image ** 2))
            total = total + term
            parts["coupling_source_arc_suppression"] = term

        # 3) Smoothness/low-frequency bias.
        w_smooth = float(self._cfg("lens_light_smooth_weight", kwargs, "smooth_weight") or 0.0)
        if w_smooth != 0.0:
            typ = str(self._cfg("lens_light_smooth_type", kwargs, "smooth_type") or "tv_l1").lower()
            x = light_for_smooth
            if typ in {"tv", "tv_l1", "total_variation", "total_variation_l1"}:
                dx = self._mean_per_channel(torch.abs(x[..., :, 1:] - x[..., :, :-1]))
                dy = self._mean_per_channel(torch.abs(x[..., 1:, :] - x[..., :-1, :]))
                term = w_smooth * self._reduce_channels(dx + dy)
                total = total + term
                parts["coupling_lens_light_smooth"] = term
            elif typ in {"tv_l2", "grad_l2", "gradient_l2"}:
                dx = self._mean_per_channel((x[..., :, 1:] - x[..., :, :-1]) ** 2)
                dy = self._mean_per_channel((x[..., 1:, :] - x[..., :-1, :]) ** 2)
                term = w_smooth * self._reduce_channels(dx + dy)
                total = total + term
                parts["coupling_lens_light_smooth"] = term
            elif typ in {"laplacian", "laplacian_l2", "lap_l2"}:
                kern = torch.as_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=dtype, device=device).view(1, 1, 3, 3)
                Cx = x.shape[1]
                lap = F.conv2d(x, kern.expand(Cx, -1, -1, -1), padding=1, groups=Cx)
                term = w_smooth * self._reduce_channels(self._mean_per_channel(lap ** 2))
                total = total + term
                parts["coupling_lens_light_smooth"] = term
            else:
                raise ValueError("lens_light_smooth_type must be one of tv_l1, tv_l2, laplacian_l2")

        # 4) Centroid alignment.
        w_center = float(self._cfg("lens_light_center_weight", kwargs, "center_weight") or 0.0)
        if w_center != 0.0 and y_hat is not None and center_fn is not None:
            _, _, H, W = light_phys.shape
            cy_t, cx_t = center_fn(y_hat, comps=comps)
            # The center reference is intentionally detached; detach_kappa is kept
            # as a config knob for consistency with the mass-light terms.
            cy_t = cy_t.detach().to(dtype=dtype, device=device)
            cx_t = cx_t.detach().to(dtype=dtype, device=device)
            yy, xx = torch.meshgrid(
                torch.arange(H, dtype=dtype, device=device),
                torch.arange(W, dtype=dtype, device=device),
                indexing="ij",
            )
            yy = yy.view(1, 1, H, W)
            xx = xx.view(1, 1, H, W)
            weights = torch.clamp(light_phys, min=0.0)
            denom = weights.flatten(2).sum(dim=2).clamp_min(1e-8)
            cy_l = (weights * yy).flatten(2).sum(dim=2) / denom
            cx_l = (weights * xx).flatten(2).sum(dim=2) / denom
            cy_ref = cy_t.view(B, 1).expand_as(cy_l)
            cx_ref = cx_t.view(B, 1).expand_as(cx_l)
            scale = float(max(H, W)) ** 2
            term = w_center * self._reduce_channels(((cy_l - cy_ref) ** 2 + (cx_l - cx_ref) ** 2) / max(scale, 1.0))
            total = total + term
            parts["coupling_center_alignment"] = term

        # 5) Mass-light alignment beyond centroid.
        w_ml_support = float(self._cfg("lens_light_mass_light_support_weight", kwargs, "mass_light_support_weight") or 0.0)
        w_ml_radial = float(self._cfg("lens_light_mass_light_radial_weight", kwargs, "mass_light_radial_weight") or 0.0)
        w_ml_quad = float(self._cfg("lens_light_mass_light_quadrupole_weight", kwargs, "mass_light_quadrupole_weight") or 0.0)
        if (w_ml_support != 0.0 or w_ml_radial != 0.0 or w_ml_quad != 0.0) and comps.get("kappa_phys", None) is not None:
            kappa_phys = comps["kappa_phys"].to(dtype=dtype, device=device)
            if bool(self._cfg("lens_light_mass_light_detach_kappa", kwargs, "mass_light_detach_kappa")):
                kappa_phys = kappa_phys.detach()

            use_eff = bool(self._cfg("lens_light_mass_light_use_effective", kwargs, "mass_light_use_effective"))
            light_ml = light_eff if use_eff else light_phys
            light_ml = light_ml.to(dtype=dtype, device=device)
            if light_ml.shape[-2:] != kappa_phys.shape[-2:]:
                light_ml = F.interpolate(light_ml, size=kappa_phys.shape[-2:], mode="bilinear", align_corners=False)

            kappa_pos = torch.clamp(kappa_phys, min=0.0)
            light_pos = torch.clamp(light_ml, min=0.0)
            _, _, Hm, Wm = kappa_pos.shape

            if w_ml_support != 0.0:
                # Use a robust per-sample convergence reference for the mass-support mask.
                # None keeps the historical max normalization. A high percentile such as
                # 99.8 reduces sensitivity to a single noisy or over-sharp kappa pixel.
                peak_percentile = kwargs.get(
                    "peak_percentile",
                    kwargs.get(
                        "mass_light_peak_percentile",
                        self._cfg("lens_light_mass_light_peak_percentile", kwargs, "mass_light_peak_percentile"),
                    ),
                )
                if peak_percentile is None:
                    k_ref = self._per_sample_max(kappa_pos)
                else:
                    k_ref = self._per_sample_percentile(kappa_pos, peak_percentile)
                k_norm = (kappa_pos / k_ref).clamp(0.0, 1.0)
                power = max(float(self._cfg("lens_light_mass_light_support_power", kwargs, "mass_light_support_power")), 1e-6)
                outside_mass = torch.pow((1.0 - k_norm).clamp_min(0.0), power)
                term = w_ml_support * self._mean_per_sample(outside_mass * (light_ml ** 2))
                total = total + term
                parts["coupling_mass_support"] = term

            if w_ml_radial != 0.0 or w_ml_quad != 0.0:
                yy_m, xx_m = torch.meshgrid(
                    torch.arange(Hm, dtype=dtype, device=device),
                    torch.arange(Wm, dtype=dtype, device=device),
                    indexing="ij",
                )
                yy_m = yy_m.view(1, 1, Hm, Wm)
                xx_m = xx_m.view(1, 1, Hm, Wm)

            if w_ml_radial != 0.0:
                if center_fn is not None:
                    cy_r, cx_r = center_fn(kappa_pos, comps=comps)
                    cy_r = cy_r.detach().to(dtype=dtype, device=device).view(B, 1, 1, 1)
                    cx_r = cx_r.detach().to(dtype=dtype, device=device).view(B, 1, 1, 1)
                else:
                    cy_r = torch.full((B, 1, 1, 1), (Hm - 1) / 2.0, dtype=dtype, device=device)
                    cx_r = torch.full((B, 1, 1, 1), (Wm - 1) / 2.0, dtype=dtype, device=device)
                rr = torch.sqrt((yy_m - cy_r) ** 2 + (xx_m - cx_r) ** 2)
                rmax = float(max(Hm, Wm)) / 2.0
                nbins = max(2, int(self._cfg("lens_light_mass_light_radial_bins", kwargs, "mass_light_radial_bins")))
                edges = torch.linspace(0.0, rmax, nbins + 1, dtype=dtype, device=device)
                light_sum = self._positive_norm_per_channel(light_pos)
                kappa_sum = self._positive_norm(kappa_pos).view(B, 1)
                prof_l = []
                prof_k = []
                for bi in range(nbins):
                    if bi == nbins - 1:
                        sel = (rr >= edges[bi]) & (rr <= edges[bi + 1])
                    else:
                        sel = (rr >= edges[bi]) & (rr < edges[bi + 1])
                    sel_f = sel.to(dtype=dtype)
                    prof_l.append((light_pos * sel_f).flatten(2).sum(dim=2) / light_sum)
                    prof_k.append((kappa_pos * sel_f).flatten(1).sum(dim=1).view(B, 1) / kappa_sum)
                prof_l = torch.stack(prof_l, dim=2)
                prof_k = torch.stack(prof_k, dim=2).expand_as(prof_l)
                term = w_ml_radial * self._reduce_channels(((prof_l - prof_k) ** 2).mean(dim=2))
                total = total + term
                parts["coupling_mass_radial_profile"] = term

            if w_ml_quad != 0.0:
                q_light = self._quadrupole_vector(light_pos, yy_m, xx_m)
                q_kappa = self._quadrupole_vector(kappa_pos, yy_m, xx_m).expand_as(q_light)
                term = w_ml_quad * self._reduce_channels(((q_light - q_kappa) ** 2).mean(dim=2))
                total = total + term
                parts["coupling_mass_quadrupole"] = term

        if return_components:
            return total, parts
        return total


class MaskedRadialExcessRegularizer(RadialMonotonicRegularizer):
    """Penalize local positive lens-light excess above a radial baseline.

    Unlike ``RadialMonotonicRegularizer``, this does not only look at the
    azimuthally averaged slope.  It builds a detached radial baseline in each
    bin and applies a per-pixel penalty, usually restricted by a generated
    annulus mask.  A localized arc-like feature therefore receives a local
    downward gradient instead of being averaged away in the radial profile.

    Recommended use is on lens_light with ``mask_mode: arc`` and
    ``mask_normalize: true`` in the regularizer config.
    """

    def __init__(
        self,
        image_shape,
        pixel_scale,
        weight,
        num_bins=32,
        radius_type="circular",
        center="image_center",
        center_x=None,
        center_y=None,
        norm="l1",
        margin=0.05,
        margin_mode="relative",
        detach_geometry=True,
        detach_baseline=True,
        q_min=0.2,
        q_max=1.0,
        eps=1e-8,
        support="full_image",
        min_bin_coverage=1.0,
        require_mask=True,
        device="cpu",
        **kwargs,
    ):
        super().__init__(
            image_shape=image_shape,
            pixel_scale=pixel_scale,
            weight=weight,
            num_bins=num_bins,
            radius_type=radius_type,
            center=center,
            center_x=center_x,
            center_y=center_y,
            normalize_profile=False,
            norm=norm,
            slope_margin=0.0,
            detach_geometry=detach_geometry,
            q_min=q_min,
            q_max=q_max,
            eps=eps,
            reduce_bins="sum",
            support=support,
            min_bin_coverage=min_bin_coverage,
            device=device,
        )
        self.margin = float(margin)
        self.margin_mode = str(margin_mode).lower()
        self.detach_baseline = bool(detach_baseline)
        self.require_mask = bool(require_mask)
        if self.margin_mode not in {"relative", "fractional", "absolute", "abs"}:
            raise ValueError("margin_mode must be relative/fractional or absolute/abs")
        print(
            f"[MaskedRadialExcessRegularizer] bins={self.num_bins}, center={self.center}, "
            f"norm={self.norm}, margin={self.margin:g} ({self.margin_mode}), require_mask={self.require_mask}",
            flush=True,
        )

    def __call__(self, x, reduce="mean", **kwargs):
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W] tensor, got shape {tuple(x.shape)}")
        light = self._profile_field(x)
        B, _, H, W = light.shape
        dtype, device = light.dtype, light.device
        regularizer_mask = _coerce_regularizer_mask(
            kwargs.get("regularizer_mask", None),
            light,
            name="regularizer_mask",
        )
        if regularizer_mask is None and self.require_mask:
            raise ValueError(
                "MaskedRadialExcessRegularizer requires a regularizer_mask. "
                "Set mask_mode=arc or mask_mode=outside_arc in this regularizer config."
            )
        if regularizer_mask is None:
            regularizer_mask = torch.ones_like(light)

        yy, xx = self._coordinate_grid(light)
        kappa_phys = kwargs.get("kappa_phys", None)
        if self.radius_type == "elliptical":
            radius = self._elliptical_radius(light, xx, yy, kappa_phys=kappa_phys)
        else:
            radius = self._circular_radius(light, xx, yy, kappa_phys=kappa_phys)

        full_rmax = radius.flatten(1).amax(dim=1).view(B, 1, 1, 1).clamp_min(self.eps)
        inscribed_rmax = self._inscribed_rmax(radius)
        rmax = inscribed_rmax if self.support == "inscribed" else full_rmax
        rnorm = radius / rmax
        edges = torch.linspace(0.0, 1.0 + 1e-6, self.num_bins + 1, dtype=dtype, device=device)

        penalty = torch.zeros_like(light)
        for i in range(self.num_bins):
            m_bool = (rnorm >= edges[i]) & (rnorm < edges[i + 1])
            if self.support == "inscribed":
                m_bool = m_bool & (radius <= rmax)
            elif self.support == "drop_incomplete":
                outer_r = edges[i + 1] * full_rmax
                m_bool = m_bool & (outer_r <= self.min_bin_coverage * inscribed_rmax + self.eps)
            m = m_bool.to(dtype=dtype)
            den = m.sum(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
            baseline = (light * m).sum(dim=(-2, -1), keepdim=True) / den
            if self.detach_baseline:
                baseline = baseline.detach()
            if self.margin_mode in {"relative", "fractional"}:
                threshold = baseline * (1.0 + self.margin)
            else:
                threshold = baseline + self.margin
            excess = torch.relu(light - threshold) * m
            if self.norm == "l1":
                penalty = penalty + excess
            else:
                penalty = penalty + excess * excess

        penalty = penalty * regularizer_mask
        per_batch = penalty.flatten(1).sum(dim=1) * self.weight
        if reduce == "sum":
            return per_batch.sum()
        elif reduce == "mean":
            return per_batch.mean()
        else:
            return per_batch


class SourceCompactnessRegularizer:
    """Fast detached-centroid compactness penalty for source-plane fragmentation.

    The centroid is estimated from the current source light itself, so this does
    not impose a fixed allowed source-plane region.  The hinge radius prevents
    compact/extended cores from being penalized; only detached islands or very
    broad outskirts beyond the soft radius get a force back toward a single
    component.  Use weak weights and ramp with the existing source regularizer
    schedule.
    """

    def __init__(
        self,
        image_shape,
        pixel_scale,
        weight,
        radius_hinge_frac=0.25,
        radius_hinge_pixels=None,
        radius_hinge_arcsec=None,
        norm="l1",
        brightness_power=1.0,
        detach_centroid=True,
        normalize_flux=True,
        eps=1e-8,
        device="cpu",
        **kwargs,
    ):
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.weight = float(weight)
        self.radius_hinge_frac = float(radius_hinge_frac)
        self.radius_hinge_pixels = _float_or_none(radius_hinge_pixels)
        self.radius_hinge_arcsec = _float_or_none(radius_hinge_arcsec)
        if self.radius_hinge_pixels is not None and self.radius_hinge_arcsec is not None:
            raise ValueError("source_compactness.radius_hinge_pixels and radius_hinge_arcsec are mutually exclusive")
        self.norm = str(norm).lower()
        self.brightness_power = float(brightness_power)
        self.detach_centroid = bool(detach_centroid)
        self.normalize_flux = bool(normalize_flux)
        self.eps = float(eps)
        self.device = device
        if self.norm not in {"l1", "l2"}:
            raise ValueError("norm must be 'l1' or 'l2'")
        if self.brightness_power <= 0:
            raise ValueError("brightness_power must be positive")
        # The operator can update source/lens/image geometry after the regularizer
        # is constructed (notably in observation mode, where the image plane may
        # be 129/177 while the source latent stays 128).  Keep the constructor
        # shape only as a default/debug value and build coordinate grids lazily
        # from the actual tensor passed to ``__call__``.  This avoids stale
        # 129x129 grids being multiplied with 128x128 source tensors.
        self.yy0 = None
        self.xx0 = None
        self._grid_shape_hw = None
        print(
            f"[SourceCompactnessRegularizer] hinge_frac={self.radius_hinge_frac:g}, "
            f"hinge_pixels={self.radius_hinge_pixels}, hinge_arcsec={self.radius_hinge_arcsec}, "
            f"norm={self.norm}, weight={self.weight:g}",
            flush=True,
        )

    def _radius_hinge_pixels(self, x):
        default_pixels = self.radius_hinge_frac * float(min(x.shape[-2], x.shape[-1]))
        return _resolve_pixels_or_arcsec(
            name="source_compactness.radius_hinge",
            pixels_value=self.radius_hinge_pixels,
            arcsec_value=self.radius_hinge_arcsec,
            pixel_scale=self.pixel_scale,
            default_pixels=default_pixels,
        )

    def _coordinate_grid(self, x):
        H, W = int(x.shape[-2]), int(x.shape[-1])
        if self.yy0 is None or self.xx0 is None or self._grid_shape_hw != (H, W):
            yy, xx = torch.meshgrid(
                torch.arange(H, dtype=torch.float32),
                torch.arange(W, dtype=torch.float32),
                indexing="ij",
            )
            self.yy0 = yy.view(1, 1, H, W)
            self.xx0 = xx.view(1, 1, H, W)
            self._grid_shape_hw = (H, W)
        return (
            self.yy0.to(device=x.device, dtype=x.dtype),
            self.xx0.to(device=x.device, dtype=x.dtype),
        )

    def __call__(self, x, reduce="mean", **kwargs):
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W] tensor, got shape {tuple(x.shape)}")
        src = torch.clamp(x, min=0.0)
        if src.shape[1] != 1:
            src_profile = src.mean(dim=1, keepdim=True)
        else:
            src_profile = src
        weights = torch.pow(src_profile.detach().clamp_min(0.0) + self.eps, self.brightness_power)
        mass = weights.sum(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
        yy, xx = self._coordinate_grid(x)
        cx = (weights * xx).sum(dim=(-2, -1), keepdim=True) / mass
        cy = (weights * yy).sum(dim=(-2, -1), keepdim=True) / mass
        if self.detach_centroid:
            cx = cx.detach(); cy = cy.detach()
        r = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + self.eps)
        r0 = self._radius_hinge_pixels(x)
        excess_r = torch.relu(r - float(r0))
        if self.norm == "l1":
            spatial = excess_r
        else:
            spatial = excess_r * excess_r
        # Penalize light mass beyond the hinge. Gradients flow to every source
        # pixel value, but not through the centroid estimate by default.
        per_pix = src_profile * spatial
        per_batch = per_pix.flatten(1).sum(dim=1)
        if self.normalize_flux:
            flux = src_profile.detach().flatten(1).sum(dim=1).clamp_min(self.eps)
            per_batch = per_batch / flux
        per_batch = per_batch * self.weight
        if reduce == "sum":
            return per_batch.sum()
        elif reduce == "mean":
            return per_batch.mean()
        else:
            return per_batch


class SourceMainComponentRegularizer:
    """Fast detached main-component support penalty for source-plane islands.

    This regularizer builds an approximate connected support mask from the
    current source itself, then penalizes positive source flux outside the main
    component.  The mask is detached, so the regularizer gradient is local and
    only pushes down source pixels that lie outside the selected support.  It is
    meant to discourage undermagnified/fragmented solutions without imposing a
    fixed source-plane aperture.

    Mask construction is GPU-friendly:
      1. threshold the detached source to make a support mask;
      2. seed from the brightest source pixel;
      3. repeatedly max-pool the seed inside the support to approximate the
         connected component reachable from the seed;
      4. optionally dilate that component to allow diffuse outskirts;
      5. penalize flux outside the detached allowed component.

    The operation is approximate rather than a true connected-component labeler,
    but it is cheap, batchable, and sufficient for suppressing detached islands.
    """

    _THRESHOLD_ALIASES = {
        "relative": "relative_peak",
        "rel_peak": "relative_peak",
        "peak": "relative_peak",
        "quantile": "percentile",
        "max": "hybrid_max",
        "hybrid": "hybrid_max",
        "min": "hybrid_min",
    }

    def __init__(
        self,
        image_shape,
        pixel_scale,
        weight,
        support_threshold=0.08,
        support_percentile=75.0,
        threshold_mode="relative_peak",
        hard_support=True,
        support_softness=0.02,
        propagation_iters=32,
        dilation_pixels=None,
        dilation_arcsec=None,
        seed_mode="peak",
        norm="l1",
        normalize_flux=True,
        mask_normalize=False,
        detach_mask=True,
        eps=1e-8,
        device="cpu",
        **kwargs,
    ):
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.weight = float(weight)
        self.support_threshold = float(support_threshold)
        self.support_percentile = float(support_percentile)
        mode = str(threshold_mode or "relative_peak").lower()
        self.threshold_mode = self._THRESHOLD_ALIASES.get(mode, mode)
        self.hard_support = bool(hard_support)
        self.support_softness = float(support_softness)
        self.propagation_iters = int(propagation_iters)
        self.dilation_pixels = _float_or_none(dilation_pixels)
        self.dilation_arcsec = _float_or_none(dilation_arcsec)
        if self.dilation_pixels is not None and self.dilation_arcsec is not None:
            raise ValueError("source_main_component.dilation_pixels and dilation_arcsec are mutually exclusive")
        self.seed_mode = str(seed_mode or "peak").lower()
        self.norm = str(norm or "l1").lower()
        self.normalize_flux = bool(normalize_flux)
        self.mask_normalize = bool(mask_normalize)
        self.detach_mask = bool(detach_mask)
        self.eps = float(eps)
        self.device = device

        if self.threshold_mode not in {"relative_peak", "percentile", "hybrid_max", "hybrid_min"}:
            raise ValueError(
                "threshold_mode must be one of relative_peak, percentile, hybrid_max, hybrid_min; "
                f"got {threshold_mode!r}"
            )
        if not (0.0 <= self.support_threshold <= 1.0):
            raise ValueError("support_threshold should be a relative peak fraction in [0, 1]")
        if not (0.0 <= self.support_percentile <= 100.0):
            raise ValueError("support_percentile must be in [0, 100]")
        if self.support_softness <= 0.0:
            raise ValueError("support_softness must be positive")
        if self.propagation_iters < 0:
            raise ValueError("propagation_iters must be non-negative")
        dilation_for_validation = self._dilation_pixels()
        if dilation_for_validation < 0:
            raise ValueError("source_main_component dilation must be non-negative")
        if self.seed_mode not in {"peak"}:
            raise ValueError("Only seed_mode='peak' is currently supported")
        if self.norm not in {"l1", "l2"}:
            raise ValueError("norm must be 'l1' or 'l2'")

        print(
            "[SourceMainComponentRegularizer] "
            f"weight={self.weight:g}, threshold_mode={self.threshold_mode}, "
            f"support_threshold={self.support_threshold:g}, support_percentile={self.support_percentile:g}, "
            f"hard_support={self.hard_support}, propagation_iters={self.propagation_iters}, "
            f"dilation_pixels={self.dilation_pixels}, dilation_arcsec={self.dilation_arcsec}, "
            f"norm={self.norm}, "
            f"normalize_flux={self.normalize_flux}",
            flush=True,
        )

    def _dilation_pixels(self):
        return _resolve_pixels_or_arcsec(
            name="source_main_component.dilation",
            pixels_value=self.dilation_pixels,
            arcsec_value=self.dilation_arcsec,
            pixel_scale=self.pixel_scale,
            default_pixels=3.0,
            integer=True,
            rounding="ceil",
        )

    @staticmethod
    def _per_channel_percentile(x, percentile):
        B, C = x.shape[:2]
        flat = x.flatten(2)
        if flat.shape[-1] == 0:
            raise ValueError("Cannot compute support percentile for an empty source field")
        p = min(max(float(percentile), 0.0), 100.0)
        if p <= 0.0:
            q = flat.amin(dim=-1)
        elif p >= 100.0:
            q = flat.amax(dim=-1)
        else:
            # kthvalue is deterministic and avoids a heavier quantile call.
            n = flat.shape[-1]
            k = int(round((p / 100.0) * (n - 1))) + 1
            k = max(1, min(k, n))
            q = flat.kthvalue(k, dim=-1).values
        return q.view(B, C, 1, 1)

    def _support_threshold_value(self, x_det):
        peak = x_det.flatten(2).amax(dim=-1).view(x_det.shape[0], x_det.shape[1], 1, 1)
        rel_thr = self.support_threshold * peak
        q_thr = self._per_channel_percentile(x_det, self.support_percentile)
        if self.threshold_mode == "relative_peak":
            return rel_thr, peak
        if self.threshold_mode == "percentile":
            return q_thr, peak
        if self.threshold_mode == "hybrid_max":
            return torch.maximum(rel_thr, q_thr), peak
        if self.threshold_mode == "hybrid_min":
            return torch.minimum(rel_thr, q_thr), peak
        raise RuntimeError(f"Unsupported threshold_mode={self.threshold_mode!r}")

    def _build_detached_allowed_mask(self, src):
        B, C, H, W = src.shape
        x_det = src.detach().clamp_min(0.0)
        threshold, peak = self._support_threshold_value(x_det)
        if self.hard_support:
            support = (x_det >= threshold).to(dtype=src.dtype)
        else:
            width = (self.support_softness * peak).clamp_min(self.eps)
            support = torch.sigmoid((x_det - threshold) / width)

        # One peak seed per sample/channel.  If the source is empty, the loss is
        # also zero because src is zero; the arbitrary argmax seed is harmless.
        flat = x_det.flatten(2)
        idx = flat.argmax(dim=-1, keepdim=True)  # [B,C,1]
        seed = torch.zeros_like(flat)
        seed.scatter_(2, idx, 1.0)
        component = seed.view(B, C, H, W) * support

        # Geodesic dilation constrained by the detached high-source support.
        for _ in range(self.propagation_iters):
            component = F.max_pool2d(component, kernel_size=3, stride=1, padding=1) * support

        allowed = component
        dilation_pixels = self._dilation_pixels()
        if dilation_pixels > 0:
            k = 2 * dilation_pixels + 1
            allowed = F.max_pool2d(allowed, kernel_size=k, stride=1, padding=dilation_pixels)

        allowed = allowed.clamp(0.0, 1.0)
        if self.detach_mask:
            allowed = allowed.detach()
        return allowed

    def __call__(self, x, reduce="mean", **kwargs):
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W] tensor, got shape {tuple(x.shape)}")
        src = torch.clamp(x, min=0.0)
        allowed = self._build_detached_allowed_mask(src)
        outside = (1.0 - allowed).clamp_min(0.0)
        if self.mask_normalize:
            denom = outside.detach().flatten(2).mean(dim=2).view(x.shape[0], x.shape[1], 1, 1)
            outside = outside / denom.clamp_min(self.eps)

        active_flux = (x.detach() > 0).to(dtype=x.dtype, device=x.device)
        if self.norm == "l1":
            # Avoid a spurious L1 subgradient on exactly-zero background pixels.
            # Positive tiny background still receives a suppressing gradient.
            penalty = src * active_flux
        else:
            penalty = src * src
        per_channel = (penalty * outside).flatten(2).sum(dim=2)  # [B,C]
        per_batch = per_channel.sum(dim=1)
        if self.normalize_flux:
            flux = src.detach().flatten(2).sum(dim=2).sum(dim=1).clamp_min(self.eps)
            per_batch = per_batch / flux
        per_batch = per_batch * self.weight
        if reduce == "sum":
            return per_batch.sum()
        elif reduce == "mean":
            return per_batch.mean()
        else:
            return per_batch




class _GaussianLowpassMixin:
    @staticmethod
    def _gaussian_kernel1d(sigma, dtype, device):
        sigma = float(sigma or 0.0)
        if sigma <= 0.0:
            return None
        radius = max(1, int(math.ceil(3.0 * sigma)))
        x = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
        k = torch.exp(-0.5 * (x / sigma) ** 2)
        return k / k.sum().clamp_min(1e-12)

    @classmethod
    def _gaussian_blur(cls, x, sigma):
        k = cls._gaussian_kernel1d(sigma, x.dtype, x.device)
        if k is None:
            return x
        C = x.shape[1]
        ky = k.view(1, 1, -1, 1).expand(C, 1, -1, 1)
        kx = k.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        pad = k.numel() // 2
        # Small depthwise regularizer convolutions can trigger slow/unsupported
        # cuDNN v8 plans on some clusters.  Disable cuDNN only for these tiny
        # filters; the diffusion networks still use cuDNN normally.
        if x.is_cuda:
            with torch.backends.cudnn.flags(enabled=False):
                y = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="replicate"), ky, groups=C)
                y = F.conv2d(F.pad(y, (pad, pad, 0, 0), mode="replicate"), kx, groups=C)
        else:
            y = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="replicate"), ky, groups=C)
            y = F.conv2d(F.pad(y, (pad, pad, 0, 0), mode="replicate"), kx, groups=C)
        return y

    def _smooth_kappa(self, kappa, sigma_pixels):
        sigma = float(sigma_pixels or 0.0)
        if sigma <= 0.0:
            return kappa
        return self._gaussian_blur(kappa, sigma)


def _sum_per_batch(x):
    return x.flatten(1).sum(dim=1)


def _mean_per_batch(x, weight=None, eps=1e-12):
    if weight is None:
        return x.flatten(1).mean(dim=1)
    w = weight.to(dtype=x.dtype, device=x.device)
    while w.ndim < x.ndim:
        w = w.unsqueeze(1)
    if w.shape[1] == 1 and x.shape[1] > 1:
        w = w.expand(-1, x.shape[1], -1, -1)
    num = (x * w).flatten(1).sum(dim=1)
    den = w.flatten(1).sum(dim=1).clamp_min(eps)
    return num / den


class CriticalCurveSupportRegularizer(_GaussianLowpassMixin):
    """Weak support regularizer for a smoothed tangential critical curve.

    This regularizer does not force every selected pixel to be critical.  It
    penalizes only the absence of a near-critical point inside the supplied
    support mask.  With ``support_mode='binned'`` it first groups selected pixels
    into circular radial bins and applies the existence test to bin-level
    soft-min values.
    """

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        physical_model=None,
        weight=1.0,
        kappa_smooth_sigma_pixels=None,
        kappa_smooth_sigma_arcsec=None,
        support_mode="existence",
        bin_type="circular",
        num_bins=24,
        eigenvalue="tangential",
        bin_statistic="softmin",
        softmin_temperature=0.03,
        lambda_t_tolerance=0.05,
        smooth_abs_eps=1.0e-6,
        center_mode="image_center",
        center_x=None,
        center_y=None,
        center_search_radius_pixels=None,
        center_search_radius_arcsec=None,
        loss_type="existence",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown critical_curve_support arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.physical_model = physical_model
        self.weight = float(weight)
        self.kappa_smooth_sigma_pixels = _float_or_none(kappa_smooth_sigma_pixels)
        self.kappa_smooth_sigma_arcsec = _float_or_none(kappa_smooth_sigma_arcsec)
        if self.kappa_smooth_sigma_pixels is not None and self.kappa_smooth_sigma_arcsec is not None:
            raise ValueError("critical_curve_support.kappa_smooth_sigma_pixels and kappa_smooth_sigma_arcsec are mutually exclusive")
        self.support_mode = str(support_mode)
        self.bin_type = str(bin_type)
        self.num_bins = int(num_bins)
        self.eigenvalue = str(eigenvalue)
        self.bin_statistic = str(bin_statistic)
        self.softmin_temperature = float(softmin_temperature)
        self.lambda_t_tolerance = float(lambda_t_tolerance)
        self.smooth_abs_eps = float(smooth_abs_eps)
        self.center_mode = normalize_center_mode(center_mode)
        self.center_x = center_x
        self.center_y = center_y
        self.center_search_radius_pixels = _float_or_none(center_search_radius_pixels)
        self.center_search_radius_arcsec = _float_or_none(center_search_radius_arcsec)
        if self.center_search_radius_pixels is not None and self.center_search_radius_arcsec is not None:
            raise ValueError("critical_curve_support.center_search_radius_pixels and center_search_radius_arcsec are mutually exclusive")
        self.loss_type = str(loss_type)
        self.eps = float(eps)
        self._grid_cache = None
        self._validate()

    def _validate(self):
        if self.physical_model is None:
            raise ValueError("critical_curve_support requires physical_model")
        if self.support_mode not in {"existence", "binned"}:
            raise ValueError("critical_curve_support.support_mode must be existence or binned")
        if self.bin_type != "circular":
            raise ValueError("critical_curve_support currently supports only bin_type='circular'")
        if self.eigenvalue != "tangential":
            raise ValueError("critical_curve_support currently supports only eigenvalue='tangential'")
        if self.bin_statistic != "softmin":
            raise ValueError("critical_curve_support currently supports only bin_statistic='softmin'")
        if self.loss_type != "existence":
            raise ValueError("critical_curve_support currently supports only loss_type='existence'")
        if self.num_bins < 1:
            raise ValueError("critical_curve_support.num_bins must be >= 1")
        if self.softmin_temperature <= 0.0:
            raise ValueError("critical_curve_support.softmin_temperature must be > 0")
        if self._kappa_smooth_sigma_pixels() < 0.0:
            raise ValueError("critical_curve_support kappa smoothing scale must be non-negative")

    def _kappa_smooth_sigma_pixels(self):
        return _resolve_pixels_or_arcsec(
            name="critical_curve_support.kappa_smooth_sigma",
            pixels_value=self.kappa_smooth_sigma_pixels,
            arcsec_value=self.kappa_smooth_sigma_arcsec,
            pixel_scale=self.pixel_scale,
            default_pixels=3.0,
        )

    def _filtered_kappa(self, kappa):
        return self._smooth_kappa(kappa, self._kappa_smooth_sigma_pixels())


    def _center_yx(self, B, H, W, dtype, device, **kwargs):
        return resolve_center_yx(
            center_mode=self.center_mode,
            center_x=self.center_x,
            center_y=self.center_y,
            center_search_radius_pixels=getattr(self, "center_search_radius_pixels", None),
            center_search_radius_arcsec=getattr(self, "center_search_radius_arcsec", None),
            pixel_scale=getattr(self, "pixel_scale", None),
            batch_size=B,
            height=H,
            width=W,
            dtype=dtype,
            device=device,
            gt_kappa_center_yx=kwargs.get("gt_kappa_center_yx", None),
            gt_kappa_shape_hw=kwargs.get("gt_kappa_shape_hw", None),
            gt_lens_light_center_yx=kwargs.get("gt_lens_light_center_yx", None),
            gt_lens_light_shape_hw=kwargs.get("gt_lens_light_shape_hw", None),
            kappa_image=kwargs.get("kappa_phys", None),
            lens_light_image=kwargs.get("lens_light_image", None),
            context="critical_curve_support center",
        )

    def _tangential_eigenvalue(self, kappa):
        from .physical_model import gradient_high_order_like_torch
        psi = self.physical_model.potential_from_convergence(kappa, bc="isolated-fft")
        dpsi_dx, dpsi_dy = gradient_high_order_like_torch(psi, dx=self.physical_model.dx_kap, order=4)
        d2psi_dx2, d2psi_dxdy = gradient_high_order_like_torch(dpsi_dx, dx=self.physical_model.dx_kap, order=4)
        d2psi_dydx, d2psi_dy2 = gradient_high_order_like_torch(dpsi_dy, dx=self.physical_model.dx_kap, order=4)
        kappa_eff = 0.5 * (d2psi_dx2 + d2psi_dy2)
        gamma1 = 0.5 * (d2psi_dx2 - d2psi_dy2)
        gamma2 = 0.5 * (d2psi_dxdy + d2psi_dydx)
        shear = torch.sqrt(gamma1 * gamma1 + gamma2 * gamma2 + self.eps)
        return 1.0 - kappa_eff - shear

    def _masked_softmin(self, q, mask):
        # q, mask: [B,1,H,W]
        B = q.shape[0]
        qf = q.flatten(1)
        mf = mask.flatten(1).to(dtype=q.dtype, device=q.device)
        valid = mf > 0
        # masked stable softmin. Invalid pixels get zero weight.
        large = torch.full_like(qf, 1.0e6)
        q_valid = torch.where(valid, qf, large)
        q_min = q_valid.min(dim=1, keepdim=True).values
        weights = torch.exp(-(q_valid - q_min) / self.softmin_temperature) * mf
        den = weights.sum(dim=1).clamp_min(self.eps)
        return (weights * qf).sum(dim=1) / den

    def _base_grid_yx(self, H, W, dtype, device):
        key = (int(H), int(W), str(dtype), str(device))
        cache = getattr(self, "_grid_cache", None)
        if cache is None or cache[0] != key:
            yy, xx = torch.meshgrid(
                torch.arange(H, dtype=dtype, device=device),
                torch.arange(W, dtype=dtype, device=device),
                indexing="ij",
            )
            cache = (key, yy.view(1, 1, H, W), xx.view(1, 1, H, W))
            self._grid_cache = cache
        return cache[1], cache[2]

    def _binned_softmin(self, q, mask, **kwargs):
        """Vectorized circular-bin softmin over an arbitrary support mask.

        The previous implementation looped over the batch and over radial bins,
        with CPU synchronizations from ``.item()``/``bool`` checks.  This version
        computes all bin memberships and bin-level softmins in one tensor pass.
        """
        B, _, H, W = q.shape
        dtype, device = q.dtype, q.device
        cy, cx = self._center_yx(B, H, W, dtype, device, **kwargs)
        yy, xx = self._base_grid_yx(H, W, dtype, device)
        rr = torch.sqrt(
            (yy - cy.view(B, 1, 1, 1)) ** 2
            + (xx - cx.view(B, 1, 1, 1)) ** 2
        )

        qf = q.flatten(1)                         # [B,N]
        rf = rr.flatten(1)                        # [B,N]
        mf = (mask[:, :1].flatten(1) > 0)         # [B,N]
        has_valid = mf.any(dim=1)

        big = torch.as_tensor(1.0e6, dtype=dtype, device=device)
        rmin = torch.where(mf, rf, big).amin(dim=1)
        rmax = torch.where(mf, rf, -big).amax(dim=1)
        # Keep invalid batches numerically finite; they are replaced by q.mean.
        rmin = torch.where(has_valid, rmin, torch.zeros_like(rmin))
        rmax = torch.where(has_valid, rmax, torch.ones_like(rmax))
        width = (rmax - rmin).clamp_min(1.0)

        scaled = (rf - rmin[:, None]) / width[:, None] * float(self.num_bins)
        bin_idx = torch.floor(scaled).clamp(0, self.num_bins - 1).to(torch.long)
        one_hot = F.one_hot(bin_idx, num_classes=self.num_bins).to(dtype=dtype)  # [B,N,J]
        one_hot = one_hot * mf.unsqueeze(-1).to(dtype=dtype)

        q3 = qf.unsqueeze(-1)  # [B,N,1]
        valid3 = one_hot > 0
        q_min = torch.where(valid3, q3, big).amin(dim=1)  # [B,J]
        bin_nonempty = one_hot.sum(dim=1) > 0

        logits = -(q3 - q_min.unsqueeze(1)) / self.softmin_temperature
        logits = torch.where(valid3, logits, -big)
        weights = torch.exp(logits) * one_hot
        den = weights.sum(dim=1).clamp_min(self.eps)       # [B,J]
        bin_d = (weights * q3).sum(dim=1) / den            # [B,J]
        bin_d = torch.where(bin_nonempty, bin_d, big)

        d_min = bin_d.amin(dim=1, keepdim=True)
        bin_logits = -(bin_d - d_min) / self.softmin_temperature
        bin_logits = torch.where(bin_nonempty, bin_logits, -big)
        bin_weights = torch.exp(bin_logits) * bin_nonempty.to(dtype=dtype)
        bin_den = bin_weights.sum(dim=1).clamp_min(self.eps)
        d = (bin_weights * bin_d).sum(dim=1) / bin_den
        return torch.where(has_valid, d, qf.mean(dim=1))

    def __call__(self, x, reduce="mean", regularizer_mask=None, **kwargs):
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"critical_curve_support expects kappa [B,1,H,W], got {tuple(x.shape)}")
        mask = _coerce_regularizer_mask(regularizer_mask, x, name="regularizer_mask")
        if mask is None:
            mask = torch.ones_like(x)
        else:
            mask = mask[:, :1]
        kappa = self._filtered_kappa(x)
        lam_t = self._tangential_eigenvalue(kappa)
        q = torch.sqrt(lam_t * lam_t + self.smooth_abs_eps ** 2)
        if self.support_mode == "existence":
            d = self._masked_softmin(q, mask)
        else:
            d = self._binned_softmin(q, mask, **kwargs)
        per_batch = F.relu(d - self.lambda_t_tolerance) ** 2
        per_batch = per_batch * self.weight
        if reduce == "sum":
            return per_batch.sum()
        if reduce == "mean":
            return per_batch.mean()
        return per_batch


class EinsteinRadiusSupportRegularizer(_GaussianLowpassMixin):
    """Deficit-only Einstein-radius support for convergence.

    ``support_mode='plain'`` uses a uniform disk template inside the target
    Einstein radius. ``support_mode='core_boost'`` uses a shaped boost template.
    The core template can be a fixed Gaussian or a detached kappa-weighted
    template derived from either the prior-side or likelihood-side convergence
    field.
    """

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        physical_model=None,
        weight=1.0,
        mass_proxy_smooth_sigma_pixels=None,
        mass_proxy_smooth_sigma_arcsec=None,
        support_mode="core_boost",
        target_radius_mode="manual",
        target_radius=None,
        target_radius_unit="arcsec",
        allow_mock_gt_target=False,
        center_mode="image_center",
        center_x=None,
        center_y=None,
        center_search_radius_pixels=None,
        center_search_radius_arcsec=None,
        core_template="gaussian",
        core_sigma_fraction_of_target_radius=0.35,
        mass_proxy_mode="uniform_enclosed",
        kappa_weight_reference="prior",
        kappa_weight_positive="softplus",
        kappa_weight_power=1.0,
        kappa_weight_fraction=0.5,
        kappa_weight_smooth_sigma_pixels=None,
        kappa_weight_smooth_sigma_arcsec=None,
        kappa_weight_clip_percentile=99.0,
        loss_type="hinge_deficit",
        margin=0.0,
        target_enclosed_mean=1.0,
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown einstein_radius_support arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.physical_model = physical_model
        self.weight = float(weight)
        self.mass_proxy_smooth_sigma_pixels = _float_or_none(mass_proxy_smooth_sigma_pixels)
        self.mass_proxy_smooth_sigma_arcsec = _float_or_none(mass_proxy_smooth_sigma_arcsec)
        if self.mass_proxy_smooth_sigma_pixels is not None and self.mass_proxy_smooth_sigma_arcsec is not None:
            raise ValueError("einstein_radius_support.mass_proxy_smooth_sigma_pixels and mass_proxy_smooth_sigma_arcsec are mutually exclusive")
        self.support_mode = str(support_mode)
        self.target_radius_mode = str(target_radius_mode)
        self.target_radius = target_radius
        self.target_radius_unit = str(target_radius_unit)
        self.allow_mock_gt_target = bool(allow_mock_gt_target)
        self.center_mode = normalize_center_mode(center_mode)
        self.center_x = center_x
        self.center_y = center_y
        self.center_search_radius_pixels = _float_or_none(center_search_radius_pixels)
        self.center_search_radius_arcsec = _float_or_none(center_search_radius_arcsec)
        if self.center_search_radius_pixels is not None and self.center_search_radius_arcsec is not None:
            raise ValueError("einstein_radius_support.center_search_radius_pixels and center_search_radius_arcsec are mutually exclusive")
        self.core_template = str(core_template)
        if core_sigma_fraction_of_target_radius is None or str(core_sigma_fraction_of_target_radius).lower() in {"none", "null", ""}:
            self.core_sigma_fraction_of_target_radius = None
        else:
            self.core_sigma_fraction_of_target_radius = float(core_sigma_fraction_of_target_radius)
        self.mass_proxy_mode = str(mass_proxy_mode)
        self.kappa_weight_reference = str(kappa_weight_reference)
        self.kappa_weight_positive = str(kappa_weight_positive)
        self.kappa_weight_power = float(kappa_weight_power)
        self.kappa_weight_fraction = float(kappa_weight_fraction)
        self.kappa_weight_smooth_sigma_pixels = _float_or_none(kappa_weight_smooth_sigma_pixels)
        self.kappa_weight_smooth_sigma_arcsec = _float_or_none(kappa_weight_smooth_sigma_arcsec)
        if self.kappa_weight_smooth_sigma_pixels is not None and self.kappa_weight_smooth_sigma_arcsec is not None:
            raise ValueError("einstein_radius_support.kappa_weight_smooth_sigma_pixels and kappa_weight_smooth_sigma_arcsec are mutually exclusive")
        if kappa_weight_clip_percentile is None or str(kappa_weight_clip_percentile).lower() in {"none", "null", ""}:
            self.kappa_weight_clip_percentile = None
        else:
            self.kappa_weight_clip_percentile = float(kappa_weight_clip_percentile)
        self.loss_type = str(loss_type)
        self.margin = float(margin)
        self.target_enclosed_mean = float(target_enclosed_mean)
        self.eps = float(eps)
        self._validate()

    def _validate(self):
        if self.support_mode not in {"plain", "core_boost"}:
            raise ValueError("einstein_radius_support.support_mode must be plain or core_boost")
        if self.target_radius_mode not in {"manual", "gt_einstein_radius"}:
            raise ValueError("einstein_radius_support.target_radius_mode must be manual or gt_einstein_radius")
        if self.target_radius_unit not in {"arcsec", "pixel"}:
            raise ValueError("einstein_radius_support.target_radius_unit must be arcsec or pixel")
        if self.target_radius_mode == "gt_einstein_radius" and not self.allow_mock_gt_target:
            raise ValueError("target_radius_mode='gt_einstein_radius' requires allow_mock_gt_target=true")
        if self.loss_type != "hinge_deficit":
            raise ValueError("einstein_radius_support currently supports only loss_type='hinge_deficit'")
        if self._mass_proxy_smooth_sigma_pixels() < 0.0:
            raise ValueError("einstein_radius_support mass-proxy smoothing scale must be non-negative")
        if self.core_template not in {"gaussian", "kappa_weighted"}:
            raise ValueError("einstein_radius_support.core_template must be gaussian or kappa_weighted")
        if self.support_mode == "plain" and self.core_template != "gaussian":
            raise ValueError("einstein_radius_support.core_template is only configurable when support_mode='core_boost'")
        if self.support_mode == "core_boost" and self.core_template == "gaussian":
            if self.core_sigma_fraction_of_target_radius is None:
                raise ValueError("core_template='gaussian' requires core_sigma_fraction_of_target_radius")
            if self.core_sigma_fraction_of_target_radius <= 0.0:
                raise ValueError("core_sigma_fraction_of_target_radius must be positive")
        if self.mass_proxy_mode not in {"uniform_enclosed", "template"}:
            raise ValueError("einstein_radius_support.mass_proxy_mode must be uniform_enclosed or template")
        if self.kappa_weight_reference not in {"prior", "likelihood"}:
            raise ValueError("einstein_radius_support.kappa_weight_reference must be prior or likelihood")
        if self.kappa_weight_positive not in {"relu", "softplus", "abs"}:
            raise ValueError("einstein_radius_support.kappa_weight_positive must be relu, softplus, or abs")
        if self.kappa_weight_power <= 0.0:
            raise ValueError("einstein_radius_support.kappa_weight_power must be positive")
        if not (0.0 <= self.kappa_weight_fraction <= 1.0):
            raise ValueError("einstein_radius_support.kappa_weight_fraction must be in [0, 1]")
        if self._kappa_weight_smooth_sigma_pixels() < 0.0:
            raise ValueError("einstein_radius_support kappa-weight smoothing scale must be non-negative")
        if self.kappa_weight_clip_percentile is not None:
            if not (0.0 < self.kappa_weight_clip_percentile <= 100.0):
                raise ValueError("einstein_radius_support.kappa_weight_clip_percentile must be in (0, 100]")

    def _mass_proxy_smooth_sigma_pixels(self):
        return _resolve_pixels_or_arcsec(
            name="einstein_radius_support.mass_proxy_smooth_sigma",
            pixels_value=self.mass_proxy_smooth_sigma_pixels,
            arcsec_value=self.mass_proxy_smooth_sigma_arcsec,
            pixel_scale=self.pixel_scale,
            default_pixels=3.0,
        )

    def _kappa_weight_smooth_sigma_pixels(self):
        return _resolve_pixels_or_arcsec(
            name="einstein_radius_support.kappa_weight_smooth_sigma",
            pixels_value=self.kappa_weight_smooth_sigma_pixels,
            arcsec_value=self.kappa_weight_smooth_sigma_arcsec,
            pixel_scale=self.pixel_scale,
            default_pixels=0.0,
        )

    def _center_yx(self, B, H, W, dtype, device, **kwargs):
        return resolve_center_yx(
            center_mode=self.center_mode,
            center_x=self.center_x,
            center_y=self.center_y,
            center_search_radius_pixels=getattr(self, "center_search_radius_pixels", None),
            center_search_radius_arcsec=getattr(self, "center_search_radius_arcsec", None),
            pixel_scale=getattr(self, "pixel_scale", None),
            batch_size=B,
            height=H,
            width=W,
            dtype=dtype,
            device=device,
            gt_kappa_center_yx=kwargs.get("gt_kappa_center_yx", None),
            gt_kappa_shape_hw=kwargs.get("gt_kappa_shape_hw", None),
            gt_lens_light_center_yx=kwargs.get("gt_lens_light_center_yx", None),
            gt_lens_light_shape_hw=kwargs.get("gt_lens_light_shape_hw", None),
            kappa_image=kwargs.get("kappa_phys", None),
            lens_light_image=kwargs.get("lens_light_image", None),
            context="einstein_radius_support center",
        )

    def _target_radius_pixels(self, x, gt_einstein_radius_pixels=None):
        B = x.shape[0]
        dtype, device = x.dtype, x.device
        if self.target_radius_mode == "manual":
            if self.target_radius is None:
                raise ValueError("target_radius_mode='manual' requires target_radius")
            val = torch.as_tensor(float(self.target_radius), dtype=dtype, device=device)
            if self.target_radius_unit == "arcsec":
                val = val / max(self.pixel_scale, self.eps)
            return val.view(1).expand(B)
        if gt_einstein_radius_pixels is None:
            raise ValueError("target_radius_mode='gt_einstein_radius' requires cached GT Einstein radii")
        r = gt_einstein_radius_pixels.to(dtype=dtype, device=device).reshape(-1)
        if r.numel() == 1 and B > 1:
            r = r.expand(B)
        elif r.numel() != B:
            raise ValueError(f"GT Einstein-radius batch size {r.numel()} does not match B={B}")
        return r.clamp_min(1.0)

    def _positive_reference(self, x):
        if self.kappa_weight_positive == "relu":
            return F.relu(x)
        if self.kappa_weight_positive == "softplus":
            return F.softplus(x)
        if self.kappa_weight_positive == "abs":
            return torch.abs(x)
        raise ValueError(f"unknown kappa_weight_positive={self.kappa_weight_positive!r}")

    def _clip_reference(self, q):
        if self.kappa_weight_clip_percentile is None or self.kappa_weight_clip_percentile >= 100.0:
            return q
        B = q.shape[0]
        flat = q.flatten(1)
        # torch.quantile is differentiable, but q is detached before this method;
        # the template must not backpropagate into the reference field.
        clip = torch.quantile(flat, self.kappa_weight_clip_percentile / 100.0, dim=1)
        return torch.minimum(q, clip.view(B, 1, 1, 1))

    def _kappa_weight_reference_tensor(self, x, kappa_prior_ref=None, kappa_likelihood_ref=None):
        if self.kappa_weight_reference == "prior":
            if kappa_prior_ref is None:
                raise ValueError(
                    "einstein_radius_support with core_template='kappa_weighted' and "
                    "kappa_weight_reference='prior' requires kappa_prior_ref from the sampler/operator"
                )
            ref = kappa_prior_ref
        elif self.kappa_weight_reference == "likelihood":
            ref = x if kappa_likelihood_ref is None else kappa_likelihood_ref
        else:
            raise ValueError(f"unknown kappa_weight_reference={self.kappa_weight_reference!r}")
        if ref.ndim == 3:
            ref = ref[:, None]
        if ref.ndim != 4 or ref.shape[1] != 1:
            raise ValueError(f"kappa_weight reference must be [B,1,H,W], got {tuple(ref.shape)}")
        if ref.shape[0] == 1 and x.shape[0] > 1:
            ref = ref.expand(x.shape[0], -1, -1, -1)
        elif ref.shape[0] != x.shape[0]:
            raise ValueError(f"kappa_weight reference batch {ref.shape[0]} does not match B={x.shape[0]}")
        if ref.shape[-2:] != x.shape[-2:]:
            ref = F.interpolate(ref, size=x.shape[-2:], mode="bilinear", align_corners=True)
        return ref.to(dtype=x.dtype, device=x.device).detach()

    def _uniform_disk_template(self, disk):
        T = disk.to(dtype=disk.dtype)
        return T / _sum_per_batch(T).view(-1, 1, 1, 1).clamp_min(self.eps)

    def _boost_template(self, kappa, rr, disk, r_t, *, kappa_prior_ref=None, kappa_likelihood_ref=None):
        dtype = kappa.dtype
        if self.support_mode == "plain":
            return self._uniform_disk_template(disk.to(dtype=dtype))

        if self.core_template == "gaussian":
            sigma_core = (self.core_sigma_fraction_of_target_radius * r_t).clamp_min(1.0)
            T = disk.to(dtype=dtype) * torch.exp(-0.5 * (rr / sigma_core) ** 2)
            return T / _sum_per_batch(T).view(-1, 1, 1, 1).clamp_min(self.eps)

        if self.core_template == "kappa_weighted":
            ref = self._kappa_weight_reference_tensor(
                kappa,
                kappa_prior_ref=kappa_prior_ref,
                kappa_likelihood_ref=kappa_likelihood_ref,
            )
            kappa_weight_smooth_sigma_pixels = self._kappa_weight_smooth_sigma_pixels()
            if kappa_weight_smooth_sigma_pixels > 0.0:
                ref = self._gaussian_blur(ref, kappa_weight_smooth_sigma_pixels)
            q = self._positive_reference(ref)
            q = self._clip_reference(q)
            q = q.clamp_min(0.0) + self.eps
            if self.kappa_weight_power != 1.0:
                q = torch.pow(q, self.kappa_weight_power)

            U = self._uniform_disk_template(disk.to(dtype=dtype))
            V = U * q
            V = V / _sum_per_batch(V).view(-1, 1, 1, 1).clamp_min(self.eps)
            alpha = float(self.kappa_weight_fraction)
            T = (1.0 - alpha) * U + alpha * V
            return T / _sum_per_batch(T).view(-1, 1, 1, 1).clamp_min(self.eps)

        raise ValueError(f"unknown core_template={self.core_template!r}")

    def __call__(
        self,
        x,
        reduce="mean",
        regularizer_mask=None,
        gt_einstein_radius_pixels=None,
        kappa_prior_ref=None,
        kappa_likelihood_ref=None,
        **kwargs,
    ):
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"einstein_radius_support expects kappa [B,1,H,W], got {tuple(x.shape)}")
        kappa_proxy = self._smooth_kappa(x, self._mass_proxy_smooth_sigma_pixels())
        B, _, H, W = kappa_proxy.shape
        dtype, device = kappa_proxy.dtype, kappa_proxy.device
        cy, cx = self._center_yx(B, H, W, dtype, device, **kwargs)
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=dtype, device=device),
            torch.arange(W, dtype=dtype, device=device),
            indexing="ij",
        )
        rr = torch.sqrt(
            (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
            + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
        )
        r_t = self._target_radius_pixels(kappa_proxy, gt_einstein_radius_pixels=gt_einstein_radius_pixels).view(B, 1, 1, 1)
        disk = (rr <= r_t).to(dtype=dtype)
        boost_template = self._boost_template(
            x,
            rr,
            disk,
            r_t,
            kappa_prior_ref=kappa_prior_ref,
            kappa_likelihood_ref=kappa_likelihood_ref,
        )
        boost_current = _sum_per_batch(kappa_proxy * boost_template)

        if self.mass_proxy_mode == "template":
            current = boost_current
        else:
            # Use the physical uniform enclosed mean to decide whether the
            # regularizer is active, but use the selected boost template for the
            # backward direction.  The forward value of this straight-through
            # surrogate is the uniform enclosed mean; its gradient is shaped by
            # ``boost_template``.
            uniform_template = self._uniform_disk_template(disk.to(dtype=dtype))
            uniform_current = _sum_per_batch(kappa_proxy * uniform_template)
            current = uniform_current.detach() + boost_current - boost_current.detach()

        target = torch.full_like(current, self.target_enclosed_mean)
        per_batch = F.relu(target - current - self.margin) ** 2
        per_batch = per_batch * self.weight
        if reduce == "sum":
            return per_batch.sum()

        if reduce == "mean":
            return per_batch.mean()
        return per_batch


class EinsteinRadiusUpperBoundRegularizer(_GaussianLowpassMixin):
    """Penalize convergence maps whose circular Einstein radius exceeds an upper bound.

    This is a mock/diagnostic regularizer intended for controlled experiments
    where a target Einstein radius is known or supplied.  It should be used as a
    weak upper-bound prior, not as a default real-data constraint: in real data,
    an incorrect target radius would directly bias the mass model.

    Two measurement modes are supported:

    ``measure_mode='enclosed_mean'``
        Penalize ``mean(kappa(< upper_radius)) > target_enclosed_mean``.  This
        directly suppresses maps whose circularized Einstein radius reaches the
        upper radius, but its gradient is broad over the enclosed disk.

    ``measure_mode='annulus_mean'``
        Penalize excessive mean convergence in the annulus between
        ``annulus_inner_factor * target_radius`` and ``upper_radius``.  This is
        more localized and is often safer when the failure mode is diffuse mass
        added around the Einstein ring.
    """

    regularizer_name = "einstein_radius_upper_bound"

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        physical_model=None,
        weight=1.0,
        mass_proxy_smooth_sigma_pixels=None,
        mass_proxy_smooth_sigma_arcsec=None,
        target_radius_mode="manual",
        target_radius=None,
        target_radius_unit="arcsec",
        allow_mock_gt_target=False,
        upper_radius_factor=1.10,
        upper_radius_margin_pixels=None,
        upper_radius_margin_arcsec=None,
        measure_mode="enclosed_mean",
        annulus_inner_factor=1.0,
        target_enclosed_mean=1.0,
        target_annulus_mean=0.5,
        center_mode="image_center",
        center_x=None,
        center_y=None,
        center_search_radius_pixels=None,
        center_search_radius_arcsec=None,
        loss_type="hinge_excess_l2",
        margin=0.0,
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown einstein_radius_upper_bound arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.physical_model = physical_model
        self.weight = float(weight)
        self.mass_proxy_smooth_sigma_pixels = _float_or_none(mass_proxy_smooth_sigma_pixels)
        self.mass_proxy_smooth_sigma_arcsec = _float_or_none(mass_proxy_smooth_sigma_arcsec)
        if self.mass_proxy_smooth_sigma_pixels is not None and self.mass_proxy_smooth_sigma_arcsec is not None:
            raise ValueError("einstein_radius_upper_bound.mass_proxy_smooth_sigma_pixels and mass_proxy_smooth_sigma_arcsec are mutually exclusive")
        self.target_radius_mode = str(target_radius_mode)
        self.target_radius = target_radius
        self.target_radius_unit = str(target_radius_unit)
        self.allow_mock_gt_target = bool(allow_mock_gt_target)
        self.upper_radius_factor = float(upper_radius_factor)
        self.upper_radius_margin_pixels = _float_or_none(upper_radius_margin_pixels)
        self.upper_radius_margin_arcsec = _float_or_none(upper_radius_margin_arcsec)
        if self.upper_radius_margin_pixels is not None and self.upper_radius_margin_arcsec is not None:
            raise ValueError("einstein_radius_upper_bound.upper_radius_margin_pixels and upper_radius_margin_arcsec are mutually exclusive")
        self.measure_mode = str(measure_mode)
        self.annulus_inner_factor = float(annulus_inner_factor)
        self.target_enclosed_mean = float(target_enclosed_mean)
        self.target_annulus_mean = float(target_annulus_mean)
        self.center_mode = normalize_center_mode(center_mode)
        self.center_x = center_x
        self.center_y = center_y
        self.center_search_radius_pixels = _float_or_none(center_search_radius_pixels)
        self.center_search_radius_arcsec = _float_or_none(center_search_radius_arcsec)
        if self.center_search_radius_pixels is not None and self.center_search_radius_arcsec is not None:
            raise ValueError("einstein_radius_upper_bound.center_search_radius_pixels and center_search_radius_arcsec are mutually exclusive")
        self.loss_type = str(loss_type)
        self.margin = float(margin)
        self.eps = float(eps)
        self._validate()

    def _validate(self):
        if self.target_radius_mode not in {"manual", "gt_einstein_radius"}:
            raise ValueError("einstein_radius_upper_bound.target_radius_mode must be manual or gt_einstein_radius")
        if self.target_radius_unit not in {"arcsec", "pixel"}:
            raise ValueError("einstein_radius_upper_bound.target_radius_unit must be arcsec or pixel")
        if self.target_radius_mode == "gt_einstein_radius" and not self.allow_mock_gt_target:
            raise ValueError("target_radius_mode='gt_einstein_radius' requires allow_mock_gt_target=true")
        if self.upper_radius_factor <= 0.0:
            raise ValueError("einstein_radius_upper_bound.upper_radius_factor must be positive")
        if self.annulus_inner_factor <= 0.0:
            raise ValueError("einstein_radius_upper_bound.annulus_inner_factor must be positive")
        if self.annulus_inner_factor >= self.upper_radius_factor and self.upper_radius_margin_pixels is None and self.upper_radius_margin_arcsec is None:
            raise ValueError("annulus_inner_factor must be smaller than upper_radius_factor unless an explicit upper-radius margin is used")
        if self.measure_mode not in {"enclosed_mean", "annulus_mean"}:
            raise ValueError("einstein_radius_upper_bound.measure_mode must be enclosed_mean or annulus_mean")
        if self.loss_type not in {"hinge_excess_l1", "hinge_excess_l2"}:
            raise ValueError("einstein_radius_upper_bound.loss_type must be hinge_excess_l1 or hinge_excess_l2")
        if self._mass_proxy_smooth_sigma_pixels() < 0.0:
            raise ValueError("einstein_radius_upper_bound mass-proxy smoothing scale must be non-negative")

    def _mass_proxy_smooth_sigma_pixels(self):
        return _resolve_pixels_or_arcsec(
            name="einstein_radius_upper_bound.mass_proxy_smooth_sigma",
            pixels_value=self.mass_proxy_smooth_sigma_pixels,
            arcsec_value=self.mass_proxy_smooth_sigma_arcsec,
            pixel_scale=self.pixel_scale,
            default_pixels=3.0,
        )

    def _center_yx(self, B, H, W, dtype, device, **kwargs):
        return resolve_center_yx(
            center_mode=self.center_mode,
            center_x=self.center_x,
            center_y=self.center_y,
            center_search_radius_pixels=getattr(self, "center_search_radius_pixels", None),
            center_search_radius_arcsec=getattr(self, "center_search_radius_arcsec", None),
            pixel_scale=getattr(self, "pixel_scale", None),
            batch_size=B,
            height=H,
            width=W,
            dtype=dtype,
            device=device,
            gt_kappa_center_yx=kwargs.get("gt_kappa_center_yx", None),
            gt_kappa_shape_hw=kwargs.get("gt_kappa_shape_hw", None),
            gt_lens_light_center_yx=kwargs.get("gt_lens_light_center_yx", None),
            gt_lens_light_shape_hw=kwargs.get("gt_lens_light_shape_hw", None),
            kappa_image=kwargs.get("kappa_phys", None),
            lens_light_image=kwargs.get("lens_light_image", None),
            context="einstein_radius_upper_bound center",
        )

    def _target_radius_pixels(self, x, gt_einstein_radius_pixels=None):
        B = x.shape[0]
        dtype, device = x.dtype, x.device
        if self.target_radius_mode == "manual":
            if self.target_radius is None:
                raise ValueError("target_radius_mode='manual' requires target_radius")
            val = torch.as_tensor(float(self.target_radius), dtype=dtype, device=device)
            if self.target_radius_unit == "arcsec":
                val = val / max(self.pixel_scale, self.eps)
            return val.view(1).expand(B)
        if gt_einstein_radius_pixels is None:
            raise ValueError("target_radius_mode='gt_einstein_radius' requires cached GT Einstein radii")
        r = gt_einstein_radius_pixels.to(dtype=dtype, device=device).reshape(-1)
        if r.numel() == 1 and B > 1:
            r = r.expand(B)
        elif r.numel() != B:
            raise ValueError(f"GT Einstein-radius batch size {r.numel()} does not match B={B}")
        return r.clamp_min(1.0)

    def _upper_radius_pixels(self, target_radius_pixels):
        upper = target_radius_pixels * float(self.upper_radius_factor)
        if self.upper_radius_margin_pixels is not None:
            upper = target_radius_pixels + float(self.upper_radius_margin_pixels)
        elif self.upper_radius_margin_arcsec is not None:
            upper = target_radius_pixels + float(self.upper_radius_margin_arcsec) / max(self.pixel_scale, self.eps)
        return torch.maximum(upper, target_radius_pixels + 1.0)

    def __call__(
        self,
        x,
        reduce="mean",
        regularizer_mask=None,
        gt_einstein_radius_pixels=None,
        **kwargs,
    ):
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"einstein_radius_upper_bound expects kappa [B,1,H,W], got {tuple(x.shape)}")
        kappa_proxy = self._smooth_kappa(x, self._mass_proxy_smooth_sigma_pixels())
        B, _, H, W = kappa_proxy.shape
        dtype, device = kappa_proxy.dtype, kappa_proxy.device
        cy, cx = self._center_yx(B, H, W, dtype, device, **kwargs)
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=dtype, device=device),
            torch.arange(W, dtype=dtype, device=device),
            indexing="ij",
        )
        rr = torch.sqrt(
            (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
            + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
        )
        r_target = self._target_radius_pixels(kappa_proxy, gt_einstein_radius_pixels=gt_einstein_radius_pixels).view(B, 1, 1, 1)
        r_upper = self._upper_radius_pixels(r_target)
        upper_disk = (rr <= r_upper).to(dtype=dtype)

        if self.measure_mode == "enclosed_mean":
            weight_mask = upper_disk
            current = _mean_per_batch(kappa_proxy, weight=weight_mask, eps=self.eps)
            target = torch.full_like(current, self.target_enclosed_mean)
        else:
            r_inner = torch.minimum(r_target * float(self.annulus_inner_factor), r_upper - 1.0)
            annulus = ((rr >= r_inner) & (rr <= r_upper)).to(dtype=dtype)
            weight_mask = annulus
            current = _mean_per_batch(kappa_proxy, weight=weight_mask, eps=self.eps)
            target = torch.full_like(current, self.target_annulus_mean)

        excess = F.relu(current - target - self.margin)
        if self.loss_type == "hinge_excess_l1":
            per_batch = excess
        else:
            per_batch = excess.pow(2)
        per_batch = per_batch * self.weight
        if reduce == "sum":
            return per_batch.sum()
        if reduce == "mean":
            return per_batch.mean()
        return per_batch


class CentralLensedSourceExclusionRegularizer:
    """Penalize lensed-source flux in the central lens-light/core region.

    The input ``x`` is the image-plane lensed source component, normally
    ``source_conv`` from the forward operator.  The regularizer is intended as an
    early source/lens-light decomposition guide: by default it should target the
    source update only.  With ``target_variables: [convergence]`` and
    ``convergence_update_mode: raytrace``, the same image-plane leakage loss is
    instead applied only during convergence updates, so its gradient reaches κ
    through the canonical ray-traced source image rather than directly updating
    the source latent.
    """

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        core_mask_mode="circular_core",
        center_mode="image_center",
        center_x=None,
        center_y=None,
        center_search_radius_pixels=None,
        center_search_radius_arcsec=None,
        core_radius_pixels=None,
        core_radius_arcsec=None,
        core_radius_er_ratio=None,
        core_softness_pixels=None,
        core_softness_arcsec=None,
        lens_light_core_percentile=80.0,
        lens_light_core_softness=0.05,
        use_amplitude_scaled_source=True,
        source_floor=0.0,
        source_floor_mode="absolute",
        source_floor_relative_arc_peak=0.0,
        penalty_type="l2",
        normalize_by_mask=True,
        convergence_update_mode="raytrace",
        source_field_domain="post_psf",
        kappa_gradient_policy="raw",
        kappa_gradient_gaussian_sigma_pixels=1.0,
        kappa_profile_center_update_mode="fixed_pre_mcmc",
        kappa_profile_center_search_radius_pixels=5.0,
        kappa_profile_center_smoothing_sigma_pixels=1.0,
        kappa_profile_full_radius_pixels=2.0,
        kappa_profile_zero_radius_pixels=4.0,
        kappa_gradient_support_mode="full",
        kappa_gradient_center_mode="observation_center",
        kappa_gradient_center_search_radius_pixels=5.0,
        kappa_gradient_center_smoothing_sigma_pixels=1.0,
        kappa_gradient_full_radius_pixels=2.0,
        kappa_gradient_zero_radius_pixels=4.0,
        kappa_core_boost_target_mean=1.0,
        kappa_core_boost_detach_leakage=True,
        kappa_core_boost_positive="relu",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown central_lensed_source_exclusion arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.core_mask_mode = str(core_mask_mode or "circular_core").lower()
        self.center_mode = normalize_center_mode(center_mode or "image_center")
        self.center_x = center_x
        self.center_y = center_y
        self.center_search_radius_pixels = _float_or_none(center_search_radius_pixels)
        self.center_search_radius_arcsec = _float_or_none(center_search_radius_arcsec)
        if self.center_search_radius_pixels is not None and self.center_search_radius_arcsec is not None:
            raise ValueError(f"{self.regularizer_name}.center_search_radius_pixels and center_search_radius_arcsec are mutually exclusive")
        self.core_radius_pixels = _float_or_none(core_radius_pixels)
        self.core_radius_arcsec = _float_or_none(core_radius_arcsec)
        self.core_radius_er_ratio = _float_or_none(core_radius_er_ratio)
        configured_radius_units = [
            name for name, value in (
                ("core_radius_pixels", self.core_radius_pixels),
                ("core_radius_arcsec", self.core_radius_arcsec),
                ("core_radius_er_ratio", self.core_radius_er_ratio),
            )
            if value is not None
        ]
        if len(configured_radius_units) > 1:
            raise ValueError(
                "central_lensed_source_exclusion core radius accepts only one of "
                "core_radius_pixels, core_radius_arcsec, or core_radius_er_ratio; "
                f"got {configured_radius_units}"
            )
        self.core_softness_pixels = _float_or_none(core_softness_pixels)
        self.core_softness_arcsec = _float_or_none(core_softness_arcsec)
        if self.core_softness_pixels is not None and self.core_softness_arcsec is not None:
            raise ValueError("central_lensed_source_exclusion.core_softness_pixels and core_softness_arcsec are mutually exclusive")
        self.lens_light_core_percentile = float(lens_light_core_percentile)
        self.lens_light_core_softness = float(lens_light_core_softness)
        self.use_amplitude_scaled_source = bool(use_amplitude_scaled_source)
        self.source_floor = float(source_floor or 0.0)
        self.source_floor_mode = str(source_floor_mode or "absolute").strip().lower()
        self.source_floor_relative_arc_peak = float(source_floor_relative_arc_peak or 0.0)
        self.penalty_type = str(penalty_type or "l2").lower()
        self.normalize_by_mask = bool(normalize_by_mask)
        self.convergence_update_mode = str(convergence_update_mode or "raytrace").lower()
        self.source_field_domain = str(source_field_domain or "post_psf").strip().lower()
        self.kappa_gradient_policy = str(kappa_gradient_policy or "raw").strip().lower()
        self.kappa_gradient_gaussian_sigma_pixels = float(kappa_gradient_gaussian_sigma_pixels)
        self.kappa_profile_center_update_mode = str(
            kappa_profile_center_update_mode or "fixed_pre_mcmc"
        ).strip().lower()
        self.kappa_profile_center_search_radius_pixels = float(kappa_profile_center_search_radius_pixels)
        self.kappa_profile_center_smoothing_sigma_pixels = float(kappa_profile_center_smoothing_sigma_pixels)
        self.kappa_profile_full_radius_pixels = float(kappa_profile_full_radius_pixels)
        self.kappa_profile_zero_radius_pixels = float(kappa_profile_zero_radius_pixels)
        self.kappa_gradient_support_mode = str(kappa_gradient_support_mode or "full").strip().lower()
        self.kappa_gradient_center_mode = str(kappa_gradient_center_mode or "observation_center").strip().lower()
        self.kappa_gradient_center_search_radius_pixels = float(kappa_gradient_center_search_radius_pixels)
        self.kappa_gradient_center_smoothing_sigma_pixels = float(kappa_gradient_center_smoothing_sigma_pixels)
        self.kappa_gradient_full_radius_pixels = float(kappa_gradient_full_radius_pixels)
        self.kappa_gradient_zero_radius_pixels = float(kappa_gradient_zero_radius_pixels)
        self.kappa_core_boost_target_mean = float(kappa_core_boost_target_mean)
        self.kappa_core_boost_detach_leakage = bool(kappa_core_boost_detach_leakage)
        self.kappa_core_boost_positive = str(kappa_core_boost_positive or "relu").lower()
        self.eps = float(eps)
        # Profile-mode state is deterministic regularizer state, not a sampled
        # latent.  The radial profile is frozen from the first active pre-MCMC
        # kappa state; only the centre policy may refresh thereafter.
        self._profile_state_token = None
        self._profile_reference_stage = None
        self._profile_reference_outer_iter = None
        self._profile_reference_radial = None
        self._profile_reference_center_yx = None
        self._profile_pre_mcmc_center_yx = None
        self._profile_last_center_yx = None
        self._profile_last_basis = None
        self._profile_last_projection_coefficient = None
        self._gaussian_kernel_cache = {}
        if self.core_mask_mode not in {"circular_core", "lens_light_core"}:
            raise ValueError("central_lensed_source_exclusion.core_mask_mode must be circular_core or lens_light_core")
        if self.penalty_type not in {"l1", "l2", "softplus_l2"}:
            raise ValueError("central_lensed_source_exclusion.penalty_type must be l1, l2, or softplus_l2")
        if self.source_floor_mode not in {"absolute", "relative_arc_peak"}:
            raise ValueError(
                "central_lensed_source_exclusion.source_floor_mode must be absolute or relative_arc_peak"
            )
        if (
            not math.isfinite(self.source_floor_relative_arc_peak)
            or self.source_floor_relative_arc_peak < 0.0
            or self.source_floor_relative_arc_peak > 1.0
        ):
            raise ValueError(
                "central_lensed_source_exclusion.source_floor_relative_arc_peak must be finite in [0, 1]"
            )
        if self.source_floor_mode == "relative_arc_peak":
            if self.source_floor_relative_arc_peak <= 0.0:
                raise ValueError(
                    "central_lensed_source_exclusion source_floor_mode='relative_arc_peak' requires "
                    "source_floor_relative_arc_peak > 0"
                )
            if self.penalty_type == "softplus_l2":
                raise ValueError(
                    "central_lensed_source_exclusion relative_arc_peak floor is incompatible with "
                    "softplus_l2 because that penalty does not deactivate below the floor"
                )
        elif self.source_floor_relative_arc_peak != 0.0:
            raise ValueError(
                "central_lensed_source_exclusion.source_floor_relative_arc_peak is only valid when "
                "source_floor_mode='relative_arc_peak'"
            )
        if self.convergence_update_mode not in {"raytrace", "core_boost"}:
            raise ValueError("central_lensed_source_exclusion.convergence_update_mode must be raytrace or core_boost")
        if self.source_field_domain not in {"post_psf", "pre_psf"}:
            raise ValueError(
                "central_lensed_source_exclusion.source_field_domain must be post_psf or pre_psf"
            )
        if self.kappa_gradient_policy not in {"raw", "gaussian_lowpass", "profile_mode"}:
            raise ValueError(
                "central_lensed_source_exclusion.kappa_gradient_policy must be raw, "
                "gaussian_lowpass, or profile_mode"
            )
        if self.kappa_profile_center_update_mode not in {"fixed_pre_mcmc", "per_mcmc_step"}:
            raise ValueError(
                "central_lensed_source_exclusion.kappa_profile_center_update_mode must be "
                "fixed_pre_mcmc or per_mcmc_step"
            )
        for name, value in (
            ("kappa_gradient_gaussian_sigma_pixels", self.kappa_gradient_gaussian_sigma_pixels),
            ("kappa_profile_center_search_radius_pixels", self.kappa_profile_center_search_radius_pixels),
            ("kappa_profile_center_smoothing_sigma_pixels", self.kappa_profile_center_smoothing_sigma_pixels),
            ("kappa_profile_full_radius_pixels", self.kappa_profile_full_radius_pixels),
            ("kappa_profile_zero_radius_pixels", self.kappa_profile_zero_radius_pixels),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"central_lensed_source_exclusion.{name} must be finite and non-negative")
        if self.kappa_gradient_policy == "gaussian_lowpass" and self.kappa_gradient_gaussian_sigma_pixels <= 0.0:
            raise ValueError(
                "central_lensed_source_exclusion.kappa_gradient_gaussian_sigma_pixels must be positive "
                "for gaussian_lowpass"
            )
        if self.kappa_profile_zero_radius_pixels <= self.kappa_profile_full_radius_pixels:
            raise ValueError(
                "central_lensed_source_exclusion.kappa_profile_zero_radius_pixels must be greater than "
                "kappa_profile_full_radius_pixels"
            )
        if self.kappa_gradient_policy != "raw" and self.convergence_update_mode != "raytrace":
            raise ValueError(
                "central_lensed_source_exclusion transformed kappa-gradient policies require "
                "convergence_update_mode='raytrace'"
            )
        if self.kappa_gradient_policy != "raw" and self.kappa_gradient_support_mode != "full":
            raise ValueError(
                "central_lensed_source_exclusion transformed kappa-gradient policies currently require "
                "kappa_gradient_support_mode='full' so historical support localization is not composed "
                "with the new experiment"
            )
        if self.source_field_domain == "pre_psf" and self.kappa_gradient_support_mode != "full":
            raise ValueError(
                "central_lensed_source_exclusion pre_psf field currently requires "
                "kappa_gradient_support_mode='full'"
            )
        if self.kappa_gradient_support_mode not in {"full", "cosine_core"}:
            raise ValueError(
                "central_lensed_source_exclusion.kappa_gradient_support_mode must be full or cosine_core"
            )
        if self.kappa_gradient_center_mode not in {"observation_center", "local_kappa_peak"}:
            raise ValueError(
                "central_lensed_source_exclusion.kappa_gradient_center_mode must be "
                "observation_center or local_kappa_peak"
            )
        for name, value in (
            ("kappa_gradient_center_search_radius_pixels", self.kappa_gradient_center_search_radius_pixels),
            ("kappa_gradient_center_smoothing_sigma_pixels", self.kappa_gradient_center_smoothing_sigma_pixels),
            ("kappa_gradient_full_radius_pixels", self.kappa_gradient_full_radius_pixels),
            ("kappa_gradient_zero_radius_pixels", self.kappa_gradient_zero_radius_pixels),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"central_lensed_source_exclusion.{name} must be finite and non-negative")
        if self.kappa_gradient_zero_radius_pixels <= self.kappa_gradient_full_radius_pixels:
            raise ValueError(
                "central_lensed_source_exclusion.kappa_gradient_zero_radius_pixels must be greater than "
                "kappa_gradient_full_radius_pixels"
            )
        if self.kappa_gradient_support_mode != "full" and self.convergence_update_mode != "raytrace":
            raise ValueError(
                "central_lensed_source_exclusion localized kappa-gradient support requires "
                "convergence_update_mode='raytrace'"
            )
        if self.kappa_core_boost_positive not in {"relu", "softplus", "identity"}:
            raise ValueError("central_lensed_source_exclusion.kappa_core_boost_positive must be relu, softplus, or identity")

    def _center_yx(
        self,
        B,
        H,
        W,
        dtype,
        device,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        observation_center_yx=None,
        observation_center_shape_hw=None,
    ):
        return resolve_center_yx(
            center_mode=self.center_mode,
            center_x=self.center_x,
            center_y=self.center_y,
            center_search_radius_pixels=getattr(self, "center_search_radius_pixels", None),
            center_search_radius_arcsec=getattr(self, "center_search_radius_arcsec", None),
            pixel_scale=getattr(self, "pixel_scale", None),
            batch_size=B,
            height=H,
            width=W,
            dtype=dtype,
            device=device,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_image=kappa_phys,
            lens_light_image=lens_light_image,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
            context="central_lensed_source_exclusion center",
        )

    def reset_profile_state(self):
        """Clear deterministic profile-mode state for a new inference run/stage token."""
        self._profile_state_token = None
        self._profile_reference_stage = None
        self._profile_reference_outer_iter = None
        self._profile_reference_radial = None
        self._profile_reference_center_yx = None
        self._profile_pre_mcmc_center_yx = None
        self._profile_last_center_yx = None
        self._profile_last_basis = None
        self._profile_last_projection_coefficient = None

    def _profile_local_center_yx(
        self,
        kappa_phys,
        *,
        observation_center_yx,
        observation_center_shape_hw,
    ):
        if observation_center_yx is None:
            raise ValueError(
                "central_lensed_source_exclusion profile mode requires the dataset-resolved observation center"
            )
        B, _, H, W = kappa_phys.shape
        return resolve_local_peak_yx(
            image=kappa_phys,
            anchor_center_yx=observation_center_yx,
            anchor_center_shape_hw=observation_center_shape_hw,
            batch_size=B,
            height=H,
            width=W,
            dtype=kappa_phys.dtype,
            device=kappa_phys.device,
            search_radius_pixels=self.kappa_profile_center_search_radius_pixels,
            smoothing_sigma_pixels=self.kappa_profile_center_smoothing_sigma_pixels,
            context="central_lensed_source_exclusion profile-mode center",
        )

    @staticmethod
    def _radial_distance_grid(reference, center_yx):
        B, _, H, W = reference.shape
        cy, cx = center_yx
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=reference.dtype, device=reference.device),
            torch.arange(W, dtype=reference.dtype, device=reference.device),
            indexing="ij",
        )
        return torch.sqrt(
            (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
            + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
        )

    def _build_frozen_radial_profile(self, kappa_phys, center_yx):
        if kappa_phys.ndim != 4 or int(kappa_phys.shape[1]) != 1:
            raise ValueError(
                "central_lensed_source_exclusion profile mode requires one-channel physical kappa [B,1,H,W]"
            )
        ref = torch.clamp(kappa_phys.detach(), min=0.0)
        rr = self._radial_distance_grid(ref, center_yx)
        n_bins = max(int(math.ceil(self.kappa_profile_zero_radius_pixels)) + 1, 2)
        bins = torch.floor(rr).to(torch.long).clamp_(0, n_bins - 1)
        radial = []
        for idx in range(n_bins):
            selected = bins == idx
            count = selected.flatten(2).sum(dim=2).clamp_min(1)
            value = torch.where(selected, ref, torch.zeros_like(ref)).flatten(2).sum(dim=2) / count
            radial.append(value)
        profile = torch.stack(radial, dim=-1).detach()  # [B,1,R]
        if not bool(torch.isfinite(profile).all()):
            raise ValueError("central_lensed_source_exclusion profile-mode radial profile is non-finite")
        if bool((profile.abs().sum(dim=(1, 2)) <= self.eps).any()):
            raise ValueError("central_lensed_source_exclusion profile-mode radial profile has zero norm")
        return profile

    def prepare_profile_reference(
        self,
        kappa_phys,
        *,
        observation_center_yx,
        observation_center_shape_hw,
        state_token,
        stage,
        outer_iter,
    ):
        """Prepare profile-mode state from the current pre-MCMC physical kappa.

        The radial profile is frozen once per regularizer temporal-state token.
        ``fixed_pre_mcmc`` refreshes only the center once before each outer MCMC;
        ``per_mcmc_step`` resolves the center from the current MCMC kappa instead.
        """
        if self.kappa_gradient_policy != "profile_mode":
            return None
        token = int(state_token)
        if self._profile_state_token != token:
            self.reset_profile_state()
            self._profile_state_token = token
        center = self._profile_local_center_yx(
            kappa_phys.detach(),
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
        )
        if self._profile_reference_radial is None:
            self._profile_reference_radial = self._build_frozen_radial_profile(kappa_phys, center)
            self._profile_reference_center_yx = (center[0].detach().clone(), center[1].detach().clone())
            self._profile_reference_stage = None if stage is None else str(stage)
            self._profile_reference_outer_iter = int(outer_iter)
        if self.kappa_profile_center_update_mode == "fixed_pre_mcmc":
            self._profile_pre_mcmc_center_yx = (center[0].detach().clone(), center[1].detach().clone())
        return self.profile_state_metadata()

    def _profile_center_for_gradient(
        self,
        kappa_phys,
        *,
        observation_center_yx,
        observation_center_shape_hw,
    ):
        if self._profile_reference_radial is None:
            raise RuntimeError(
                "central_lensed_source_exclusion profile mode was used before prepare_profile_reference()"
            )
        if self.kappa_profile_center_update_mode == "per_mcmc_step":
            return self._profile_local_center_yx(
                kappa_phys.detach(),
                observation_center_yx=observation_center_yx,
                observation_center_shape_hw=observation_center_shape_hw,
            )
        center = self._profile_pre_mcmc_center_yx or self._profile_reference_center_yx
        if center is None:
            raise RuntimeError("central_lensed_source_exclusion fixed profile center is unavailable")
        return center

    def _profile_basis(
        self,
        kappa_phys,
        *,
        observation_center_yx,
        observation_center_shape_hw,
    ):
        center = self._profile_center_for_gradient(
            kappa_phys,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
        )
        rr = self._radial_distance_grid(kappa_phys, center)
        profile = self._profile_reference_radial.to(dtype=kappa_phys.dtype, device=kappa_phys.device)
        n_bins = int(profile.shape[-1])
        idx = torch.floor(rr).to(torch.long).clamp_(0, n_bins - 1).flatten(2)
        basis = torch.gather(profile, 2, idx).view_as(kappa_phys)
        inner = float(self.kappa_profile_full_radius_pixels)
        outer = float(self.kappa_profile_zero_radius_pixels)
        phase = ((rr - inner) / (outer - inner)).clamp(0.0, 1.0)
        window = 0.5 * (1.0 + torch.cos(math.pi * phase))
        window = torch.where(rr <= inner, torch.ones_like(window), window)
        window = torch.where(rr >= outer, torch.zeros_like(window), window)
        basis = basis * window
        norm = basis.flatten(1).norm(dim=1, keepdim=True).clamp_min(self.eps)
        basis = (basis.flatten(1) / norm).view_as(basis).detach()
        return basis, (center[0].detach(), center[1].detach())

    def _gaussian_kernel_1d(self, reference):
        sigma = float(self.kappa_gradient_gaussian_sigma_pixels)
        radius = max(int(math.ceil(4.0 * sigma)), 1)
        key = (sigma, str(reference.dtype), str(reference.device), radius)
        cached = self._gaussian_kernel_cache.get(key)
        if cached is not None:
            return cached
        coord = torch.arange(-radius, radius + 1, dtype=reference.dtype, device=reference.device)
        kernel = torch.exp(-0.5 * (coord / sigma) ** 2)
        kernel = (kernel / kernel.sum()).detach()
        self._gaussian_kernel_cache[key] = kernel
        return kernel

    def transform_kappa_gradient(
        self,
        raw_gradient,
        kappa_phys,
        *,
        observation_center_yx=None,
        observation_center_shape_hw=None,
    ):
        """Transform only this regularizer's physical-kappa gradient."""
        if self.kappa_gradient_policy == "raw":
            return raw_gradient, {
                "policy": "raw",
                "center_yx": None,
                "basis": None,
                "projection_coefficient": None,
            }
        if self.kappa_gradient_policy == "gaussian_lowpass":
            kernel = self._gaussian_kernel_1d(raw_gradient)
            channels = int(raw_gradient.shape[1])
            radius = int((kernel.numel() - 1) // 2)
            kh = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
            kv = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
            filtered = F.conv2d(raw_gradient, kh, padding=(0, radius), groups=channels)
            filtered = F.conv2d(filtered, kv, padding=(radius, 0), groups=channels)
            return filtered, {
                "policy": "gaussian_lowpass",
                "center_yx": None,
                "basis": None,
                "projection_coefficient": None,
            }
        basis, center = self._profile_basis(
            kappa_phys,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
        )
        coeff = (raw_gradient * basis).flatten(1).sum(dim=1)
        effective = coeff.view(-1, 1, 1, 1) * basis
        self._profile_last_center_yx = (center[0].detach().clone(), center[1].detach().clone())
        self._profile_last_basis = basis.detach().clone()
        self._profile_last_projection_coefficient = coeff.detach().clone()
        return effective, {
            "policy": "profile_mode",
            "center_yx": self._profile_last_center_yx,
            "basis": self._profile_last_basis,
            "projection_coefficient": self._profile_last_projection_coefficient,
        }

    def profile_state_metadata(self):
        return {
            "initialized": self._profile_reference_radial is not None,
            "state_token": self._profile_state_token,
            "reference_stage": self._profile_reference_stage,
            "reference_outer_iter": self._profile_reference_outer_iter,
            "reference_center_yx": self._profile_reference_center_yx,
            "pre_mcmc_center_yx": self._profile_pre_mcmc_center_yx,
            "last_center_yx": self._profile_last_center_yx,
            "last_basis": self._profile_last_basis,
            "last_projection_coefficient": self._profile_last_projection_coefficient,
        }

    def kappa_gradient_center_yx(
        self,
        kappa_phys,
        *,
        observation_center_yx=None,
        observation_center_shape_hw=None,
    ):
        """Return the detached centre used only for this regularizer's κ gradient support."""
        if kappa_phys is None or kappa_phys.ndim != 4:
            raise ValueError(
                "central_lensed_source_exclusion kappa-gradient support requires kappa_phys [B,C,H,W]"
            )
        B, _, H, W = kappa_phys.shape
        if observation_center_yx is None:
            raise ValueError(
                "central_lensed_source_exclusion kappa-gradient support requires the "
                "dataset-resolved observation center"
            )
        if self.kappa_gradient_center_mode == "observation_center":
            return resolve_center_yx(
                center_mode="observation_center",
                center_x=None,
                center_y=None,
                batch_size=B,
                height=H,
                width=W,
                dtype=kappa_phys.dtype,
                device=kappa_phys.device,
                observation_center_yx=observation_center_yx,
                observation_center_shape_hw=observation_center_shape_hw,
                context="central_lensed_source_exclusion kappa-gradient center",
            )
        return resolve_local_peak_yx(
            image=kappa_phys,
            anchor_center_yx=observation_center_yx,
            anchor_center_shape_hw=observation_center_shape_hw,
            batch_size=B,
            height=H,
            width=W,
            dtype=kappa_phys.dtype,
            device=kappa_phys.device,
            search_radius_pixels=self.kappa_gradient_center_search_radius_pixels,
            smoothing_sigma_pixels=self.kappa_gradient_center_smoothing_sigma_pixels,
            context="central_lensed_source_exclusion local kappa-gradient center",
        )

    def kappa_gradient_support(
        self,
        kappa_phys,
        *,
        observation_center_yx=None,
        observation_center_shape_hw=None,
    ):
        """Return Wκ for the central-exclusion backward pass, without changing forward κ values."""
        if kappa_phys is None or kappa_phys.ndim != 4:
            raise ValueError(
                "central_lensed_source_exclusion kappa-gradient support requires kappa_phys [B,C,H,W]"
            )
        if self.kappa_gradient_support_mode == "full":
            return torch.ones_like(kappa_phys), None
        B, C, H, W = kappa_phys.shape
        cy, cx = self.kappa_gradient_center_yx(
            kappa_phys,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
        )
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=kappa_phys.dtype, device=kappa_phys.device),
            torch.arange(W, dtype=kappa_phys.dtype, device=kappa_phys.device),
            indexing="ij",
        )
        rr = torch.sqrt(
            (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
            + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
        )
        inner = float(self.kappa_gradient_full_radius_pixels)
        outer = float(self.kappa_gradient_zero_radius_pixels)
        phase = ((rr - inner) / (outer - inner)).clamp(0.0, 1.0)
        support = 0.5 * (1.0 + torch.cos(math.pi * phase))
        support = torch.where(rr <= inner, torch.ones_like(support), support)
        support = torch.where(rr >= outer, torch.zeros_like(support), support)
        if C > 1:
            support = support.expand(B, C, H, W)
        return support.detach(), (cy.detach(), cx.detach())

    def kappa_gradient_surrogate(
        self,
        kappa_phys,
        *,
        observation_center_yx=None,
        observation_center_shape_hw=None,
    ):
        """Preserve physical κ values while replacing only this loss's dκ gradient by Wκ."""
        support, center_yx = self.kappa_gradient_support(
            kappa_phys,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
        )
        detached = kappa_phys.detach()
        surrogate = detached + support * (kappa_phys - detached)
        return surrogate, support, center_yx

    def central_image_mask(
        self,
        x,
        *,
        regularizer_mask=None,
        mask_normalize=False,
        **kwargs,
    ):
        """Return the authoritative image-plane mask used by this regularizer.

        Core geometry is regularizer-owned. Optional image-plane support (for
        example ``outside_arc``) is operator-owned and is supplied through
        ``regularizer_mask``. Inference and diagnostics must use this same
        composition path.
        """
        if self.core_mask_mode == "circular_core":
            mask = self._circular_core_mask(x, **kwargs)
        else:
            mask = self._lens_light_core_mask(x, lens_light_image=kwargs.get("lens_light_image"))
        ext_mask = _coerce_regularizer_mask(
            regularizer_mask, x, name="central_lensed_source_exclusion.regularizer_mask"
        )
        if ext_mask is not None:
            mask = mask * ext_mask
        if mask_normalize:
            mask = _normalize_regularizer_mask(mask)
        return mask

    def trajectory_diagnostic_payload(
        self,
        *,
        prior_source_measurement,
        endpoint_source_measurement,
        prior_kappa,
        endpoint_kappa,
        observation_center_yx,
        observation_center_shape_hw,
        regularizer_mask=None,
        mask_normalize=False,
    ):
        """Build causal central-image metrics from canonical recorded sampler states."""
        tensors = {
            "prior_source_measurement": prior_source_measurement,
            "endpoint_source_measurement": endpoint_source_measurement,
            "prior_kappa": prior_kappa,
            "endpoint_kappa": endpoint_kappa,
        }
        if not all(torch.is_tensor(value) and value.ndim == 4 for value in tensors.values()):
            shapes = {name: None if not torch.is_tensor(value) else tuple(value.shape) for name, value in tensors.items()}
            raise ValueError(f"central-exclusion trajectory payload requires [T,C,H,W] tensors, got {shapes}")
        T = int(prior_source_measurement.shape[0])
        if any(int(value.shape[0]) != T for value in tensors.values()):
            raise ValueError("central-exclusion trajectory payload requires matching time axes")

        def source_flux(source_measurement):
            mask = self.central_image_mask(
                source_measurement,
                regularizer_mask=regularizer_mask,
                mask_normalize=mask_normalize,
                observation_center_yx=observation_center_yx,
                observation_center_shape_hw=observation_center_shape_hw,
            )
            if mask.shape[1] == 1 and source_measurement.shape[1] > 1:
                mask = mask.expand(-1, source_measurement.shape[1], -1, -1)
            return (source_measurement.abs() * mask).flatten(1).sum(dim=1).detach()

        def kappa_stats(kappa):
            cy, cx = self.kappa_gradient_center_yx(
                kappa,
                observation_center_yx=observation_center_yx,
                observation_center_shape_hw=observation_center_shape_hw,
            )
            obs_cy, obs_cx = resolve_center_yx(
                center_mode="observation_center", center_x=None, center_y=None,
                batch_size=int(kappa.shape[0]), height=int(kappa.shape[-2]), width=int(kappa.shape[-1]),
                dtype=kappa.dtype, device=kappa.device,
                observation_center_yx=observation_center_yx,
                observation_center_shape_hw=observation_center_shape_hw,
                context="central-exclusion trajectory observation center on kappa grid",
            )
            yy, xx = torch.meshgrid(
                torch.arange(kappa.shape[-2], dtype=kappa.dtype, device=kappa.device),
                torch.arange(kappa.shape[-1], dtype=kappa.dtype, device=kappa.device),
                indexing="ij",
            )
            rr = torch.sqrt(
                (yy.view(1, 1, *yy.shape) - cy.view(-1, 1, 1, 1)) ** 2
                + (xx.view(1, 1, *xx.shape) - cx.view(-1, 1, 1, 1)) ** 2
            )
            out = {}
            for radius in (1.0, 2.0, 4.0):
                mask = (rr <= radius).to(dtype=kappa.dtype)
                if kappa.shape[1] > 1:
                    mask = mask.expand(-1, kappa.shape[1], -1, -1)
                denom = mask.flatten(1).sum(dim=1).clamp_min(self.eps)
                out[f"kappa_mean_r{int(radius)}"] = (kappa * mask).flatten(1).sum(dim=1).div(denom).detach()
            out["center_offset_pixels"] = torch.sqrt((cy - obs_cy) ** 2 + (cx - obs_cx) ** 2).detach()
            return out

        prior = kappa_stats(prior_kappa.detach())
        endpoint = kappa_stats(endpoint_kappa.detach())
        return {
            "prior_flux": source_flux(prior_source_measurement.detach()),
            "endpoint_flux": source_flux(endpoint_source_measurement.detach()),
            "prior_kappa_mean_r1": prior["kappa_mean_r1"],
            "prior_kappa_mean_r2": prior["kappa_mean_r2"],
            "prior_kappa_mean_r4": prior["kappa_mean_r4"],
            "endpoint_kappa_mean_r1": endpoint["kappa_mean_r1"],
            "endpoint_kappa_mean_r2": endpoint["kappa_mean_r2"],
            "endpoint_kappa_mean_r4": endpoint["kappa_mean_r4"],
            "prior_center_offset_pixels": prior["center_offset_pixels"],
            "endpoint_center_offset_pixels": endpoint["center_offset_pixels"],
        }

    def _core_softness_pixels(self):
        return _resolve_pixels_or_arcsec(
            name="central_lensed_source_exclusion.core_softness",
            pixels_value=self.core_softness_pixels,
            arcsec_value=self.core_softness_arcsec,
            pixel_scale=self.pixel_scale,
            default_pixels=0.0,
        )

    def _core_radius_pixels(self, B, dtype, device, gt_einstein_radius_pixels=None):
        if self.core_radius_pixels is not None:
            return torch.full((B,), float(self.core_radius_pixels), dtype=dtype, device=device)
        if self.core_radius_arcsec is not None:
            radius = float(self.core_radius_arcsec) / max(self.pixel_scale, self.eps)
            return torch.full((B,), radius, dtype=dtype, device=device)
        if self.core_radius_er_ratio is not None:
            if gt_einstein_radius_pixels is None:
                raise ValueError(
                    "central_lensed_source_exclusion.core_radius_er_ratio requires "
                    "gt_einstein_radius_pixels from the mock GT Einstein-radius cache"
                )
            er = gt_einstein_radius_pixels
            if not torch.is_tensor(er):
                er = torch.as_tensor(er, dtype=dtype, device=device)
            er = er.to(dtype=dtype, device=device).flatten()
            if er.numel() == 1 and B > 1:
                er = er.expand(B)
            if er.numel() != B:
                raise ValueError(
                    f"gt_einstein_radius_pixels has {er.numel()} values but batch size is {B}"
                )
            return float(self.core_radius_er_ratio) * er
        return torch.full((B,), 12.0, dtype=dtype, device=device)

    def _circular_core_mask(
        self,
        x,
        gt_einstein_radius_pixels=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        observation_center_yx=None,
        observation_center_shape_hw=None,
    ):
        B, _, H, W = x.shape
        dtype, device = x.dtype, x.device
        cy, cx = self._center_yx(
            B,
            H,
            W,
            dtype,
            device,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
        )
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=dtype, device=device),
            torch.arange(W, dtype=dtype, device=device),
            indexing="ij",
        )
        rr = torch.sqrt(
            (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
            + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
        )
        radius = self._core_radius_pixels(B, dtype, device, gt_einstein_radius_pixels=gt_einstein_radius_pixels)
        radius = radius.view(B, 1, 1, 1)
        softness = max(float(self._core_softness_pixels()), 0.0)
        if softness <= 0.0:
            return (rr <= radius).to(dtype=dtype)
        return torch.sigmoid((radius - rr) / max(softness, self.eps)).to(dtype=dtype)

    def _lens_light_core_mask(self, x, lens_light_image=None):
        if lens_light_image is None:
            raise ValueError("mask_mode='lens_light_core' requires lens_light_image")
        light = lens_light_image.detach().to(dtype=x.dtype, device=x.device)
        if light.ndim != 4:
            raise ValueError(f"lens_light_image must be [B,C,H,W], got {tuple(light.shape)}")
        if light.shape[-2:] != x.shape[-2:]:
            light = F.interpolate(light, size=x.shape[-2:], mode="bilinear", align_corners=False)
        ref = torch.clamp(light, min=0.0)
        B = ref.shape[0]
        flat = ref.flatten(1)
        # torch.quantile is differentiability-irrelevant here because ref is detached.
        q = torch.quantile(flat, self.lens_light_core_percentile / 100.0, dim=1).view(B, 1, 1, 1)
        peak = flat.amax(dim=1).view(B, 1, 1, 1).clamp_min(self.eps)
        soft = max(float(self.lens_light_core_softness), self.eps)
        return torch.sigmoid((ref - q) / (soft * peak)).to(dtype=x.dtype)


    def _expanded_central_mask(self, mask, source_img):
        if mask.shape[1] == 1 and source_img.shape[1] > 1:
            return mask.expand(-1, source_img.shape[1], -1, -1)
        if mask.shape[1] == source_img.shape[1]:
            return mask
        raise ValueError(
            f"central_lensed_source_exclusion mask channel count {mask.shape[1]} is not compatible "
            f"with source image channel count {source_img.shape[1]}"
        )

    def source_floor_reference_peak(self, source_img, source_floor_reference_mask=None):
        """Return detached per-band arc-reference peaks for a relative source floor."""
        if self.source_floor_mode != "relative_arc_peak":
            return None
        reference_mask = _coerce_regularizer_mask(
            source_floor_reference_mask,
            source_img,
            name="central_lensed_source_exclusion.source_floor_reference_mask",
        )
        if reference_mask is None:
            raise ValueError(
                "central_lensed_source_exclusion source_floor_mode='relative_arc_peak' requires "
                "the operator-provided source_floor_reference_mask"
            )
        reference_mask = self._expanded_central_mask(reference_mask, source_img)
        selected = reference_mask > 0.0
        selected_count = selected.flatten(2).sum(dim=2)
        if torch.any(selected_count <= 0):
            raise ValueError(
                "central_lensed_source_exclusion relative_arc_peak reference mask has no selected "
                "pixels for at least one batch/band"
            )
        negative_inf = torch.full_like(source_img, -torch.inf)
        peak = torch.where(selected, torch.clamp(source_img, min=0.0), negative_inf).flatten(2).amax(dim=2)
        if not torch.all(torch.isfinite(peak)):
            raise ValueError(
                "central_lensed_source_exclusion relative_arc_peak reference peak is non-finite"
            )
        # The threshold is a fixed control for this backward evaluation. Detaching
        # prevents the optimizer from reducing this loss by brightening the arc.
        return peak.detach().unsqueeze(-1).unsqueeze(-1)

    def effective_source_floor(self, source_img, source_floor_reference_mask=None):
        """Return the per-band floor used by the central source penalty."""
        base = torch.full(
            (int(source_img.shape[0]), int(source_img.shape[1]), 1, 1),
            float(self.source_floor),
            dtype=source_img.dtype,
            device=source_img.device,
        )
        if self.source_floor_mode == "absolute":
            return base
        peak = self.source_floor_reference_peak(source_img, source_floor_reference_mask)
        relative = peak * float(self.source_floor_relative_arc_peak)
        return torch.maximum(base, relative)

    def _central_source_penalty_pixels(self, source_img, source_floor=None):
        floor = self.effective_source_floor(source_img) if source_floor is None else source_floor
        if self.penalty_type == "l1":
            return torch.relu(torch.abs(source_img) - floor)
        if self.penalty_type == "softplus_l2":
            return F.softplus(source_img - floor) ** 2
        return torch.relu(source_img - floor) ** 2

    def central_loss_density(self, source_img, mask, source_floor_reference_mask=None):
        """Per-pixel contribution whose full sum equals the weighted batch loss."""
        floor = self.effective_source_floor(source_img, source_floor_reference_mask)
        pix = self._central_source_penalty_pixels(source_img, floor)
        eval_mask = self._expanded_central_mask(mask, pix)
        density = pix * eval_mask
        if self.normalize_by_mask:
            den = eval_mask.flatten(2).sum(dim=2).clamp_min(self.eps)
            density = density / den[:, :, None, None]
        # The scalar regularizer averages physical bands after spatial reduction.
        return density * (self.weight / max(int(pix.shape[1]), 1))

    def _central_source_leakage(self, source_img, mask, source_floor_reference_mask=None):
        floor = self.effective_source_floor(source_img, source_floor_reference_mask)
        pix = self._central_source_penalty_pixels(source_img, floor)
        eval_mask = self._expanded_central_mask(mask, pix)
        num = (pix * eval_mask).flatten(2).sum(dim=2)
        if self.normalize_by_mask:
            den = eval_mask.flatten(2).sum(dim=2).clamp_min(self.eps)
            per_band = num / den
        else:
            per_band = num
        return per_band.mean(dim=1)

    def _kappa_core_boost_loss(self, kappa_phys, mask, leakage):
        if kappa_phys is None:
            raise ValueError(
                "central_lensed_source_exclusion with convergence_update_mode='core_boost' "
                "requires kappa_phys in the operator call context"
            )
        kappa = kappa_phys.to(dtype=mask.dtype, device=mask.device)
        if kappa.ndim != 4:
            raise ValueError(f"kappa_phys must be [B,C,H,W], got {tuple(kappa.shape)}")
        if mask.shape[1] != 1:
            # The convergence field is semantic one-channel.  A multiband image-plane
            # core mask may have been expanded over source/lens-light channels for
            # source leakage, but the kappa-core boost should use one spatial mask.
            mask = mask.mean(dim=1, keepdim=True)
        if kappa.shape[-2:] != mask.shape[-2:]:
            kappa = F.interpolate(kappa, size=mask.shape[-2:], mode="bilinear", align_corners=False)
        if kappa.shape[1] != 1:
            kappa = kappa.mean(dim=1, keepdim=True)
        if kappa.shape[0] == 1 and mask.shape[0] > 1:
            kappa = kappa.expand(mask.shape[0], -1, -1, -1)
        elif kappa.shape[0] != mask.shape[0]:
            raise ValueError(
                f"kappa_phys batch size {kappa.shape[0]} is not compatible with mask batch {mask.shape[0]}"
            )
        if self.kappa_core_boost_positive == "relu":
            kappa_for_strength = torch.relu(kappa)
        elif self.kappa_core_boost_positive == "softplus":
            kappa_for_strength = F.softplus(kappa)
        else:
            kappa_for_strength = kappa
        den = mask.flatten(1).sum(dim=1).clamp_min(self.eps)
        core_mean = (kappa_for_strength * mask).flatten(1).sum(dim=1) / den
        deficit = torch.relu(self.kappa_core_boost_target_mean - core_mean)
        gate = leakage.detach() if self.kappa_core_boost_detach_leakage else leakage
        return gate * (deficit ** 2)

    def __call__(
        self,
        x,
        reduce="mean",
        amp_a=None,
        lens_light_image=None,
        regularizer_mask=None,
        mask_normalize=False,
        source_floor_reference_mask=None,
        source_image_pre_psf=None,
        current_variable=None,
        kappa_phys=None,
        gt_einstein_radius_pixels=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        observation_center_yx=None,
        observation_center_shape_hw=None,
        **kwargs,
    ):
        if x.ndim != 4:
            raise ValueError(f"central_lensed_source_exclusion expects [B,C,H,W], got {tuple(x.shape)}")
        if self.source_field_domain == "pre_psf":
            if source_image_pre_psf is None or not torch.is_tensor(source_image_pre_psf):
                raise ValueError(
                    "central_lensed_source_exclusion source_field_domain='pre_psf' requires "
                    "source_image_pre_psf from the canonical forward components"
                )
            if tuple(source_image_pre_psf.shape) != tuple(x.shape):
                raise ValueError(
                    "central_lensed_source_exclusion pre-PSF source shape does not match the "
                    f"measurement source shape: {tuple(source_image_pre_psf.shape)} vs {tuple(x.shape)}"
                )
            source_img = source_image_pre_psf
        else:
            source_img = x
        if self.use_amplitude_scaled_source and amp_a is not None:
            a = amp_a.to(dtype=source_img.dtype, device=source_img.device) if torch.is_tensor(amp_a) else torch.as_tensor(amp_a, dtype=source_img.dtype, device=source_img.device)
            while a.ndim < source_img.ndim:
                a = a.unsqueeze(-1)
            source_img = source_img * a

        mask = self.central_image_mask(
            source_img,
            regularizer_mask=regularizer_mask,
            mask_normalize=mask_normalize,
            gt_einstein_radius_pixels=gt_einstein_radius_pixels,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
        )

        source_leakage = self._central_source_leakage(
            source_img, mask, source_floor_reference_mask=source_floor_reference_mask
        )
        if str(current_variable or "").lower() == "convergence" and self.convergence_update_mode == "core_boost":
            per_batch = self._kappa_core_boost_loss(kappa_phys, mask, source_leakage)
        else:
            per_batch = source_leakage
        per_batch = per_batch * self.weight
        if reduce == "sum":
            return per_batch.sum()
        if reduce == "mean":
            return per_batch.mean()
        return per_batch



class _ImagePlaneArcMaskMixin:
    """Shared helpers for image-plane source/lens-light decomposition regularizers."""

    def _coerce_arc_mask(self, regularizer_mask, x, *, name):
        mask = _coerce_regularizer_mask(regularizer_mask, x, name=f"{name}.regularizer_mask")
        if mask is None:
            raise ValueError(
                f"{name} requires an arc mask. Set mask_mode: arc and configure arc_mask_type."
            )
        # Keep the mask channel dimension.  For multiband image-plane
        # regularizers, a [B,1,H,W] geometric mask is broadcast by
        # _coerce_regularizer_mask, while a [B,C,H,W] band-specific mask remains
        # band-specific.  The loss formulas below normalize per band and only
        # reduce after each band's scalar loss is formed.
        return mask.clamp(0.0, 1.0)

    @staticmethod
    def _sum_hw(x):
        return x.flatten(2).sum(dim=2)

    regularizer_channel_reduce = "sum"

    @staticmethod
    def _normalize_channel_reduce(channel_reduce):
        mode = str(channel_reduce or "sum").strip().lower()
        if mode not in {"sum", "mean"}:
            raise ValueError(f"regularizer_channel_reduce must be 'sum' or 'mean', got {mode!r}")
        return mode

    def set_channel_reduce(self, channel_reduce):
        self.regularizer_channel_reduce = self._normalize_channel_reduce(channel_reduce)

    def _reduce_bands(self, per_band):
        if per_band.ndim != 2:
            raise ValueError(f"expected per-band tensor [B,C], got {tuple(per_band.shape)}")
        mode = self._normalize_channel_reduce(getattr(self, "regularizer_channel_reduce", "sum"))
        if mode == "sum":
            return per_band.sum(dim=1)
        return per_band.mean(dim=1)

    @staticmethod
    def _scale_component(img, amp):
        if amp is None:
            return img
        a = amp.to(dtype=img.dtype, device=img.device) if torch.is_tensor(amp) else torch.as_tensor(amp, dtype=img.dtype, device=img.device)
        while a.ndim < img.ndim:
            a = a.unsqueeze(-1)
        return img * a

    @staticmethod
    def _positive_flux(img, floor=0.0, mode="relu"):
        if mode == "abs":
            return torch.relu(torch.abs(img) - float(floor))
        if mode == "softplus":
            return F.softplus(img - float(floor))
        return torch.relu(img - float(floor))

    def _reduce_per_batch(self, per_batch, reduce):
        if reduce == "sum":
            return per_batch.sum()
        if reduce == "mean":
            return per_batch.mean()
        return per_batch


class _ImagePlaneCoreMaskMixin:
    def _center_yx(
        self,
        B,
        H,
        W,
        dtype,
        device,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        observation_center_yx=None,
        observation_center_shape_hw=None,
        *,
        context="image-plane regularizer center",
    ):
        return resolve_center_yx(
            center_mode=self.center_mode,
            center_x=self.center_x,
            center_y=self.center_y,
            center_search_radius_pixels=getattr(self, "center_search_radius_pixels", None),
            center_search_radius_arcsec=getattr(self, "center_search_radius_arcsec", None),
            pixel_scale=getattr(self, "pixel_scale", None),
            batch_size=B,
            height=H,
            width=W,
            dtype=dtype,
            device=device,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_image=kappa_phys,
            lens_light_image=lens_light_image,
            observation_center_yx=observation_center_yx,
            observation_center_shape_hw=observation_center_shape_hw,
            context=context,
        )

    def _core_softness_pixels(self):
        return _resolve_pixels_or_arcsec(
            name=f"{self.regularizer_name}.core_softness",
            pixels_value=getattr(self, "core_softness_pixels", None),
            arcsec_value=getattr(self, "core_softness_arcsec", None),
            pixel_scale=self.pixel_scale,
            default_pixels=0.0,
        )

    def _radius_pixels(self, B, dtype, device, *, gt_einstein_radius_pixels=None, default_pixels=12.0):
        if self.core_radius_pixels is not None:
            return torch.full((B,), float(self.core_radius_pixels), dtype=dtype, device=device)
        if self.core_radius_arcsec is not None:
            radius = float(self.core_radius_arcsec) / max(float(self.pixel_scale), self.eps)
            return torch.full((B,), radius, dtype=dtype, device=device)
        if self.core_radius_er_ratio is not None:
            if gt_einstein_radius_pixels is None:
                raise ValueError(
                    f"{self.regularizer_name}.core_radius_er_ratio requires gt_einstein_radius_pixels"
                )
            er = gt_einstein_radius_pixels
            if not torch.is_tensor(er):
                er = torch.as_tensor(er, dtype=dtype, device=device)
            er = er.to(dtype=dtype, device=device).flatten()
            if er.numel() == 1 and B > 1:
                er = er.expand(B)
            if er.numel() != B:
                raise ValueError(f"gt_einstein_radius_pixels has {er.numel()} values but batch size is {B}")
            return float(self.core_radius_er_ratio) * er
        return torch.full((B,), float(default_pixels), dtype=dtype, device=device)

    def _circular_core_mask(
        self,
        x,
        *,
        gt_einstein_radius_pixels=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
    ):
        B, _, H, W = x.shape
        dtype, device = x.dtype, x.device
        cy, cx = self._center_yx(
            B,
            H,
            W,
            dtype,
            device,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
            context=f"{self.regularizer_name} center",
        )
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=dtype, device=device),
            torch.arange(W, dtype=dtype, device=device),
            indexing="ij",
        )
        rr = torch.sqrt(
            (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
            + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
        )
        radius = self._radius_pixels(
            B,
            dtype,
            device,
            gt_einstein_radius_pixels=gt_einstein_radius_pixels,
            default_pixels=12.0,
        ).view(B, 1, 1, 1)
        softness = max(float(self._core_softness_pixels()), 0.0)
        if softness <= 0.0:
            return (rr <= radius).to(dtype=dtype)
        return torch.sigmoid((radius - rr) / max(softness, self.eps)).to(dtype=dtype)


class SourceLensedFluxOutsideArcRegularizer(_ImagePlaneArcMaskMixin):
    """Penalize source-only lensed flux outside an allowed image-plane arc support.

    This regularizer acts on the rendered source component supplied by the
    operator's image-plane regularizer branch (the PSF-convolved source-only
    image before lens-light addition).  It is intended to suppress source
    solutions that explain residuals by creating lensed light away from the
    observed/GT arc support.  The operator should provide ``mask_mode:
    outside_arc`` with an explicit ``arc_mask_type``; the resulting mask marks
    pixels where source flux is disallowed.
    """

    regularizer_name = "source_lensed_flux_outside_arc"

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        use_amplitude_scaled_source=True,
        source_floor=0.0,
        flux_positive="relu",
        loss_type="hinge_l1",
        normalize_by="outside_pixels",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown source_lensed_flux_outside_arc arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.use_amplitude_scaled_source = bool(use_amplitude_scaled_source)
        self.source_floor = float(source_floor or 0.0)
        self.flux_positive = str(flux_positive or "relu").lower()
        self.loss_type = str(loss_type or "hinge_l1").lower()
        self.normalize_by = str(normalize_by or "outside_pixels").lower()
        self.eps = float(eps)
        if self.flux_positive not in {"relu", "softplus", "abs"}:
            raise ValueError("source_lensed_flux_outside_arc.flux_positive must be relu, softplus, or abs")
        if self.loss_type not in {"hinge_l1", "hinge_l2", "l1", "l2"}:
            raise ValueError("source_lensed_flux_outside_arc.loss_type must be hinge_l1, hinge_l2, l1, or l2")
        if self.normalize_by not in {"none", "outside_pixels", "image_pixels", "source_flux"}:
            raise ValueError(
                "source_lensed_flux_outside_arc.normalize_by must be none, outside_pixels, "
                "image_pixels, or source_flux"
            )
        if self.eps <= 0.0:
            raise ValueError("source_lensed_flux_outside_arc.eps must be positive")

    def __call__(self, x, reduce="mean", amp_a=None, regularizer_mask=None, **kwargs):
        if x.ndim != 4:
            raise ValueError(f"source_lensed_flux_outside_arc expects [B,C,H,W], got {tuple(x.shape)}")
        outside = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        source_img = x
        if self.use_amplitude_scaled_source:
            source_img = self._scale_component(source_img, amp_a)
        flux = self._positive_flux(source_img, floor=self.source_floor, mode=self.flux_positive)
        outside_flux = flux * outside
        if self.loss_type in {"hinge_l2", "l2"}:
            penalty = outside_flux.pow(2)
        else:
            penalty = outside_flux

        numerator = self._sum_hw(penalty)
        if self.normalize_by == "none":
            per_band = numerator
        elif self.normalize_by == "outside_pixels":
            denom = self._sum_hw(outside).clamp_min(self.eps)
            per_band = numerator / denom
        elif self.normalize_by == "image_pixels":
            denom = torch.as_tensor(
                float(x.shape[-2] * x.shape[-1]),
                dtype=x.dtype,
                device=x.device,
            ).clamp_min(self.eps)
            per_band = numerator / denom
        else:  # source_flux
            denom = self._sum_hw(flux).clamp_min(self.eps)
            per_band = numerator / denom

        per_batch = self._reduce_bands(per_band.clamp_min(0.0)) * self.weight
        return self._reduce_per_batch(per_batch, reduce)


class SourceLensedFluxInInvalidPixelsRegularizer(_ImagePlaneArcMaskMixin):
    """Penalize pre-PSF deflected source flux in invalid observation pixels.

    Detector-invalid pixels are separate from any narrower scientific likelihood
    support.  This regularizer encodes the stronger hypothesis that no modeled
    source contribution should land on those detector pixels before PSF
    convolution.  In source-plane mode the operator supplies one pre-PSF image
    per plane and the matching source amplitudes; channel losses are then reduced
    with the existing regularizer channel policy (normally ``sum``).  The loss is
    intentionally unnormalized so every leaked-flux pixel contributes at fixed
    strength, matching the existing unnormalized source-support convention.
    """

    regularizer_name = "source_lensed_flux_in_invalid_pixels"
    diagnostic_names = (
        "invalid_source_flux",
        "invalid_source_flux_fraction",
        "invalid_active_pixel_count",
    )

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        use_amplitude_scaled_source=True,
        source_floor=0.0,
        flux_positive="relu",
        loss_type="l1",
        normalize_by="none",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(
                f"unknown {self.regularizer_name} arguments: {sorted(kwargs.keys())}"
            )
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.use_amplitude_scaled_source = bool(use_amplitude_scaled_source)
        self.source_floor = float(source_floor or 0.0)
        self.flux_positive = str(flux_positive or "relu").lower()
        self.loss_type = str(loss_type or "l1").lower()
        self.normalize_by = str(normalize_by or "none").lower()
        self.eps = float(eps)
        if self.weight < 0.0 or not math.isfinite(self.weight):
            raise ValueError(f"{self.regularizer_name}.weight must be finite and non-negative")
        if self.flux_positive not in {"relu", "softplus", "abs"}:
            raise ValueError(
                f"{self.regularizer_name}.flux_positive must be relu, softplus, or abs"
            )
        if self.loss_type != "l1":
            raise ValueError(f"{self.regularizer_name}.loss_type must be l1")
        if self.normalize_by != "none":
            raise ValueError(f"{self.regularizer_name}.normalize_by must be none")
        if self.eps <= 0.0:
            raise ValueError(f"{self.regularizer_name}.eps must be positive")
        self.last_diagnostics = {}

    def final_masked_flux_diagnostic_payload(
        self,
        *,
        source_image_pre_psf,
        regularizer_mask,
        amp_a=None,
    ):
        """Return the exact physical flux/mask tensors used by this loss.

        This helper intentionally reuses the regularizer's own amplitude and
        positive-flux semantics so final diagnostic rendering cannot drift from
        the production loss.  The caller must provide the authoritative raw
        pre-PSF source-plane rendering and the exact production mask.
        """
        source_img = source_image_pre_psf
        if source_img.ndim != 4:
            raise ValueError(
                f"{self.regularizer_name} diagnostic source must be [B,C,H,W], "
                f"got {tuple(source_img.shape)}"
            )
        selected = self._coerce_arc_mask(
            regularizer_mask, source_img, name=self.regularizer_name
        )
        if self.use_amplitude_scaled_source:
            source_img = self._scale_component(source_img, amp_a)
        flux = self._positive_flux(
            source_img, floor=self.source_floor, mode=self.flux_positive
        )
        return {
            "source_flux": flux.detach(),
            "forbidden_mask": selected.detach(),
            "forbidden_source_flux": (flux * selected).detach(),
        }

    def __call__(
        self,
        x,
        reduce="mean",
        amp_a=None,
        regularizer_mask=None,
        source_image_pre_psf=None,
        **kwargs,
    ):
        if x.ndim != 4:
            raise ValueError(
                f"{self.regularizer_name} expects [B,C,H,W], got {tuple(x.shape)}"
            )
        if source_image_pre_psf is None:
            raise ValueError(
                f"{self.regularizer_name} requires source_image_pre_psf from the forward operator"
            )
        source_img = source_image_pre_psf.to(dtype=x.dtype, device=x.device)
        if source_img.shape != x.shape:
            raise ValueError(
                f"{self.regularizer_name} pre-PSF source shape "
                f"{tuple(source_img.shape)} does not match image-plane shape {tuple(x.shape)}"
            )
        selected = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        if self.use_amplitude_scaled_source:
            source_img = self._scale_component(source_img, amp_a)
        flux = self._positive_flux(source_img, floor=self.source_floor, mode=self.flux_positive)
        selected_flux = flux * selected
        per_band = self._sum_hw(selected_flux)
        per_batch = self._reduce_bands(per_band.clamp_min(0.0))

        total_flux_band = self._sum_hw(flux).clamp_min(self.eps)
        frac_band = per_band / total_flux_band
        active_count_band = self._sum_hw(selected)
        flux_name, fraction_name, count_name = self.diagnostic_names
        self.last_diagnostics = {
            flux_name: self._reduce_bands(per_band).detach(),
            fraction_name: self._reduce_bands(frac_band).detach(),
            count_name: self._reduce_bands(active_count_band).detach(),
        }
        return self._reduce_per_batch(per_batch * self.weight, reduce)


class SourceLensedFluxInForbiddenPixelsRegularizer(SourceLensedFluxInInvalidPixelsRegularizer):
    """Penalize pre-gate source-plane flux on plane-specific forbidden pixels.

    This is intentionally distinct from detector-invalid semantics: an intact
    Einstein ring may be forbidden to the *other* source plane while remaining
    part of the one global measurement likelihood. The operator supplies raw
    per-plane pre-PSF renderings, so likelihood gating cannot hide leakage.
    """

    regularizer_name = "source_lensed_flux_in_forbidden_pixels"
    diagnostic_names = (
        "forbidden_source_flux",
        "forbidden_source_flux_fraction",
        "forbidden_active_pixel_count",
    )


class LensedSourceArcCoverageRegularizer(_ImagePlaneArcMaskMixin, _ImagePlaneCoreMaskMixin):
    """Require a minimum fraction of the lensed source component to lie in an arc mask.

    The input is the image-plane lensed source component.  This is an image-plane
    component regularizer: it constrains what the source component explains after
    ray tracing rather than directly constraining the source latent morphology.
    """

    regularizer_name = "lensed_source_arc_coverage"

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        min_arc_flux_fraction=0.5,
        max_core_flux_fraction=None,
        core_mask_mode="none",
        center_mode="image_center",
        center_x=None,
        center_y=None,
        center_search_radius_pixels=None,
        center_search_radius_arcsec=None,
        core_radius_pixels=None,
        core_radius_arcsec=None,
        core_radius_er_ratio=None,
        core_softness_pixels=None,
        core_softness_arcsec=None,
        use_amplitude_scaled_source=True,
        source_floor=0.0,
        flux_positive="relu",
        loss_type="hinge",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown lensed_source_arc_coverage arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.min_arc_flux_fraction = float(min_arc_flux_fraction)
        self.max_core_flux_fraction = None if max_core_flux_fraction is None else float(max_core_flux_fraction)
        self.core_mask_mode = str(core_mask_mode or "none").lower()
        self.center_mode = normalize_center_mode(center_mode or "image_center")
        self.center_x = center_x
        self.center_y = center_y
        self.center_search_radius_pixels = _float_or_none(center_search_radius_pixels)
        self.center_search_radius_arcsec = _float_or_none(center_search_radius_arcsec)
        if self.center_search_radius_pixels is not None and self.center_search_radius_arcsec is not None:
            raise ValueError(f"{self.regularizer_name}.center_search_radius_pixels and center_search_radius_arcsec are mutually exclusive")
        self.core_radius_pixels = _float_or_none(core_radius_pixels)
        self.core_radius_arcsec = _float_or_none(core_radius_arcsec)
        self.core_radius_er_ratio = _float_or_none(core_radius_er_ratio)
        configured_radius_units = [
            name for name, value in (
                ("core_radius_pixels", self.core_radius_pixels),
                ("core_radius_arcsec", self.core_radius_arcsec),
                ("core_radius_er_ratio", self.core_radius_er_ratio),
            )
            if value is not None
        ]
        if len(configured_radius_units) > 1:
            raise ValueError(
                "lensed_source_arc_coverage core radius accepts only one of "
                "core_radius_pixels, core_radius_arcsec, or core_radius_er_ratio; "
                f"got {configured_radius_units}"
            )
        self.core_softness_pixels = _float_or_none(core_softness_pixels)
        self.core_softness_arcsec = _float_or_none(core_softness_arcsec)
        if self.core_softness_pixels is not None and self.core_softness_arcsec is not None:
            raise ValueError("lensed_source_arc_coverage.core_softness_pixels and core_softness_arcsec are mutually exclusive")
        self.use_amplitude_scaled_source = bool(use_amplitude_scaled_source)
        self.source_floor = float(source_floor or 0.0)
        self.flux_positive = str(flux_positive or "relu").lower()
        self.loss_type = str(loss_type or "hinge").lower()
        self.eps = float(eps)
        if self.core_mask_mode not in {"none", "circular_core"}:
            raise ValueError("lensed_source_arc_coverage.core_mask_mode must be none or circular_core")
        if self.flux_positive not in {"relu", "softplus", "abs"}:
            raise ValueError("lensed_source_arc_coverage.flux_positive must be relu, softplus, or abs")
        if self.loss_type != "hinge":
            raise ValueError("lensed_source_arc_coverage currently supports only loss_type='hinge'")
        if not (0.0 <= self.min_arc_flux_fraction <= 1.0):
            raise ValueError("min_arc_flux_fraction must be in [0, 1]")
        if self.max_core_flux_fraction is not None and not (0.0 <= self.max_core_flux_fraction <= 1.0):
            raise ValueError("max_core_flux_fraction must be in [0, 1]")

    def __call__(
        self,
        x,
        reduce="mean",
        amp_a=None,
        regularizer_mask=None,
        gt_einstein_radius_pixels=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        **kwargs,
    ):
        if x.ndim != 4:
            raise ValueError(f"lensed_source_arc_coverage expects [B,C,H,W], got {tuple(x.shape)}")
        arc = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        source_img = x
        if self.use_amplitude_scaled_source:
            source_img = self._scale_component(source_img, amp_a)
        flux = self._positive_flux(source_img, floor=self.source_floor, mode=self.flux_positive)
        total = self._sum_hw(flux).clamp_min(self.eps)
        arc_flux = self._sum_hw(flux * arc)
        arc_frac = arc_flux / total
        per_band = F.relu(self.min_arc_flux_fraction - arc_frac) ** 2

        if self.core_mask_mode == "circular_core" and self.max_core_flux_fraction is not None:
            core = self._circular_core_mask(
                x,
                gt_einstein_radius_pixels=gt_einstein_radius_pixels,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_kappa_shape_hw=gt_kappa_shape_hw,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                gt_lens_light_shape_hw=gt_lens_light_shape_hw,
                kappa_phys=kappa_phys,
                lens_light_image=lens_light_image,
            )
            if core.shape[1] == 1 and flux.shape[1] > 1:
                core = core.expand(-1, flux.shape[1], -1, -1)
            elif core.shape[1] != flux.shape[1]:
                raise ValueError(
                    f"lensed_source_arc_coverage core mask channel count {core.shape[1]} is incompatible "
                    f"with source channel count {flux.shape[1]}"
                )
            core_flux = self._sum_hw(flux * core)
            core_frac = core_flux / total
            per_band = per_band + F.relu(core_frac - self.max_core_flux_fraction) ** 2

        per_batch = self._reduce_bands(per_band) * self.weight
        return self._reduce_per_batch(per_batch, reduce)


class SourceLensLightArcOwnershipRegularizer(_ImagePlaneArcMaskMixin):
    """Regularize source/lens-light ownership inside an image-plane arc mask.

    Two modes are supported.  ``source_fraction`` is the historical aggregate
    loss that pushes the lensed source to own at least ``min_source_fraction``
    of masked flux.  ``lens_light_excess`` is the anti-stealing mode used for
    absorbed-amplitude experiments: the lensed source is detached and lens light
    is penalized where it exceeds a source-scaled allowance inside the arc mask.
    """

    regularizer_name = "source_lens_light_arc_ownership"

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        mode="source_fraction",
        min_source_fraction=0.5,
        max_lens_to_source_ratio=None,
        use_amplitude_scaled_components=True,
        source_floor=0.0,
        lens_light_floor=0.0,
        flux_positive="relu",
        detach_source=False,
        detach_lens_light=True,
        loss_type="hinge",
        normalize_by="arc_pixels",
        margin_value=0.0,
        margin_fraction=0.0,
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown source_lens_light_arc_ownership arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.mode = str(mode or "source_fraction").lower()
        self.min_source_fraction = float(min_source_fraction)
        if max_lens_to_source_ratio is None:
            if self.min_source_fraction <= 0.0:
                max_lens_to_source_ratio = float("inf")
            else:
                max_lens_to_source_ratio = max(0.0, (1.0 - self.min_source_fraction) / self.min_source_fraction)
        self.max_lens_to_source_ratio = float(max_lens_to_source_ratio)
        self.use_amplitude_scaled_components = bool(use_amplitude_scaled_components)
        self.source_floor = float(source_floor or 0.0)
        self.lens_light_floor = float(lens_light_floor or 0.0)
        self.flux_positive = str(flux_positive or "relu").lower()
        self.detach_source = bool(detach_source)
        self.detach_lens_light = bool(detach_lens_light)
        self.loss_type = str(loss_type or "hinge").lower()
        self.normalize_by = str(normalize_by or "arc_pixels").lower()
        self.margin_value = float(margin_value or 0.0)
        self.margin_fraction = float(margin_fraction or 0.0)
        self.eps = float(eps)
        if self.mode not in {"source_fraction", "lens_light_excess", "lens_excess"}:
            raise ValueError("source_lens_light_arc_ownership.mode must be source_fraction or lens_light_excess")
        if not (0.0 <= self.min_source_fraction <= 1.0):
            raise ValueError("source_lens_light_arc_ownership.min_source_fraction must be in [0, 1]")
        if not math.isfinite(self.max_lens_to_source_ratio) and self.mode in {"lens_light_excess", "lens_excess"}:
            raise ValueError("source_lens_light_arc_ownership.max_lens_to_source_ratio must be finite in lens_light_excess mode")
        if self.max_lens_to_source_ratio < 0.0:
            raise ValueError("source_lens_light_arc_ownership.max_lens_to_source_ratio must be non-negative")
        if self.flux_positive not in {"relu", "softplus", "abs"}:
            raise ValueError("source_lens_light_arc_ownership.flux_positive must be relu, softplus, or abs")
        if self.loss_type not in {"hinge", "hinge_l1", "hinge_l2"}:
            raise ValueError("source_lens_light_arc_ownership.loss_type must be hinge, hinge_l1, or hinge_l2")
        if self.normalize_by not in {"none", "arc_pixels", "source_flux", "lens_light_flux", "total_flux"}:
            raise ValueError(
                "source_lens_light_arc_ownership.normalize_by must be none, arc_pixels, "
                "source_flux, lens_light_flux, or total_flux"
            )
        if self.margin_value < 0.0 or self.margin_fraction < 0.0:
            raise ValueError("source_lens_light_arc_ownership margins must be non-negative")
        if self.eps <= 0.0:
            raise ValueError("source_lens_light_arc_ownership.eps must be positive")

    def __call__(
        self,
        x,
        reduce="mean",
        amp_a=None,
        amp_b=None,
        lens_light_image=None,
        regularizer_mask=None,
        **kwargs,
    ):
        if x.ndim != 4:
            raise ValueError(f"source_lens_light_arc_ownership expects [B,C,H,W], got {tuple(x.shape)}")
        if lens_light_image is None:
            raise ValueError("source_lens_light_arc_ownership requires lens_light_image")
        light = lens_light_image.to(dtype=x.dtype, device=x.device)
        if light.shape[-2:] != x.shape[-2:]:
            light = F.interpolate(light, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if light.shape[0] == 1 and x.shape[0] > 1:
            light = light.expand(x.shape[0], -1, -1, -1)
        if light.shape[1] == 1 and x.shape[1] > 1:
            light = light.expand(-1, x.shape[1], -1, -1)
        if light.shape[:2] != x.shape[:2]:
            raise ValueError(f"lens_light_image shape {tuple(light.shape)} is incompatible with source image {tuple(x.shape)}")

        arc = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        source_img = x.detach() if self.detach_source else x
        light_img = light.detach() if self.detach_lens_light else light
        if self.use_amplitude_scaled_components:
            source_img = self._scale_component(source_img, amp_a)
            light_img = self._scale_component(light_img, amp_b)
        s_flux = self._positive_flux(source_img, floor=self.source_floor, mode=self.flux_positive)
        l_flux = self._positive_flux(light_img, floor=self.lens_light_floor, mode=self.flux_positive)

        if self.mode == "source_fraction":
            s_arc = self._sum_hw(s_flux * arc)
            total_arc = self._sum_hw((s_flux + l_flux) * arc).clamp_min(self.eps)
            frac = s_arc / total_arc
            per_band = F.relu(self.min_source_fraction - frac) ** 2
        else:
            margin = self.margin_value + self.margin_fraction * s_flux.detach()
            excess = F.relu(l_flux - self.max_lens_to_source_ratio * s_flux.detach() - margin) * arc
            if self.loss_type in {"hinge_l2"}:
                numerator = self._sum_hw(excess.pow(2))
            else:
                numerator = self._sum_hw(excess)

            if self.normalize_by == "none":
                denom = torch.ones_like(numerator)
            elif self.normalize_by == "source_flux":
                denom = self._sum_hw(s_flux.detach() * arc).clamp_min(self.eps)
            elif self.normalize_by == "lens_light_flux":
                denom = self._sum_hw(l_flux.detach() * arc).clamp_min(self.eps)
            elif self.normalize_by == "total_flux":
                denom = self._sum_hw((s_flux.detach() + l_flux.detach()) * arc).clamp_min(self.eps)
            else:
                denom = self._sum_hw(arc).clamp_min(self.eps)
            per_band = numerator / denom

        per_batch = self._reduce_bands(per_band.clamp_min(0.0)) * self.weight
        return self._reduce_per_batch(per_batch, reduce)


class SourceLensLightArcCompetitionRegularizer(SourceLensLightArcOwnershipRegularizer):
    """Lens-light anti-stealing alias for source/lens-light arc ownership.

    Defaults target the lens-light component: source flux is detached and lens
    light is penalized where it locally exceeds a source-scaled allowance inside
    the supplied arc mask.
    """

    regularizer_name = "source_lens_light_arc_competition"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("mode", "lens_light_excess")
        kwargs.setdefault("detach_source", True)
        kwargs.setdefault("detach_lens_light", False)
        kwargs.setdefault("loss_type", "hinge_l1")
        kwargs.setdefault("normalize_by", "arc_pixels")
        super().__init__(*args, **kwargs)



class ArcBackprojectionCompactnessRegularizer(_ImagePlaneArcMaskMixin):
    """Penalize broad source-plane scatter of back-projected image-plane arc pixels."""

    regularizer_name = "arc_backprojection_compactness"

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        physical_model=None,
        weight=1.0,
        max_compactness_pixels=None,
        max_compactness_arcsec=None,
        arc_weight_mode="mask",
        detach_arc_weights=True,
        source_floor=0.0,
        loss_type="hinge_l2",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown arc_backprojection_compactness arguments: {sorted(kwargs.keys())}")
        if physical_model is None:
            raise ValueError("arc_backprojection_compactness requires physical_model")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.physical_model = physical_model
        self.weight = float(weight)
        self.max_compactness_pixels = max_compactness_pixels
        self.max_compactness_arcsec = max_compactness_arcsec
        if self.max_compactness_pixels is not None and self.max_compactness_arcsec is not None:
            raise ValueError("arc_backprojection_compactness.max_compactness_pixels and max_compactness_arcsec are mutually exclusive")
        self.arc_weight_mode = str(arc_weight_mode or "mask").lower()
        self.detach_arc_weights = bool(detach_arc_weights)
        self.source_floor = float(source_floor or 0.0)
        self.loss_type = str(loss_type or "hinge_l2").lower()
        self.eps = float(eps)
        self._validate_compactness_threshold_values()
        if self.arc_weight_mode not in {"mask", "source_image"}:
            raise ValueError("arc_backprojection_compactness.arc_weight_mode must be mask or source_image")
        if self.loss_type != "hinge_l2":
            raise ValueError("arc_backprojection_compactness currently supports only loss_type='hinge_l2'")
        self._packed_arc_index_cache = {}

    @staticmethod
    def _threshold_values(value):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            if len(value) < 1:
                raise ValueError("arc_backprojection_compactness threshold list must be non-empty")
            return tuple(float(v) for v in value)
        return (float(value),)

    def _validate_compactness_threshold_values(self):
        values = self._threshold_values(
            self.max_compactness_pixels
            if self.max_compactness_pixels is not None
            else self.max_compactness_arcsec
        )
        if values is None:
            values = (8.0,)
        if any((not np.isfinite(v)) or v <= 0.0 for v in values):
            raise ValueError("arc_backprojection_compactness compactness threshold must be finite and positive")

    def _max_compactness_pixels(self, channel_count=1, *, dtype=None, device=None):
        channel_count = int(channel_count)
        source_pixel_scale = _source_pixel_scale_from_physical_model(
            self.physical_model,
            name="arc_backprojection_compactness.max_compactness",
        )
        raw = (
            self.max_compactness_pixels
            if self.max_compactness_pixels is not None
            else self.max_compactness_arcsec
        )
        values = self._threshold_values(raw)
        if values is None:
            values = (8.0,)
            in_arcsec = False
        else:
            in_arcsec = self.max_compactness_arcsec is not None
        if len(values) == 1:
            values = values * channel_count
        elif len(values) != channel_count:
            raise ValueError(
                "arc_backprojection_compactness threshold list length must match regularizer channels; "
                f"got {len(values)} for C={channel_count}"
            )
        if in_arcsec:
            values = tuple(float(v) / float(source_pixel_scale) for v in values)
        if dtype is None or device is None:
            return values[0] if channel_count == 1 else values
        return torch.as_tensor(values, dtype=dtype, device=device).view(1, channel_count)

    def _compactness_components(
        self,
        x,
        *,
        regularizer_mask=None,
        regularizer_mask_cache_key=None,
        source_pixel_i=None,
        source_pixel_j=None,
    ):
        if x.ndim != 4:
            raise ValueError(f"arc_backprojection_compactness expects [B,C,H,W], got {tuple(x.shape)}")
        if source_pixel_i is None or source_pixel_j is None:
            raise ValueError(
                "arc_backprojection_compactness requires source_pixel_i and source_pixel_j "
                "from the current forward ray trace"
            )
        if source_pixel_i.shape != source_pixel_j.shape:
            raise ValueError(
                f"source-pixel coordinate shapes differ: {tuple(source_pixel_i.shape)} vs "
                f"{tuple(source_pixel_j.shape)}"
            )
        if source_pixel_i.ndim != 4:
            raise ValueError(
                f"source-pixel fields must be [B,C,H,W], got {tuple(source_pixel_i.shape)}"
            )

        arc = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        if arc.shape[-2:] != source_pixel_i.shape[-2:]:
            arc = F.interpolate(arc, size=source_pixel_i.shape[-2:], mode="nearest")
        if arc.shape[0] == 1 and source_pixel_i.shape[0] > 1:
            arc = arc.expand(source_pixel_i.shape[0], -1, -1, -1)
        elif arc.shape[0] != source_pixel_i.shape[0]:
            raise ValueError(
                f"arc_backprojection_compactness mask batch {arc.shape[0]} is incompatible "
                f"with raytrace batch {source_pixel_i.shape[0]}"
            )
        if arc.shape[1] == 1 and x.shape[1] > 1:
            arc = arc.expand(-1, x.shape[1], -1, -1)
        elif arc.shape[1] != x.shape[1]:
            raise ValueError(
                f"arc mask channels {arc.shape[1]} are incompatible with image channels {x.shape[1]}"
            )

        weights = arc
        if self.arc_weight_mode == "source_image":
            weights = weights * torch.relu(x - self.source_floor)
        if self.detach_arc_weights:
            weights = weights.detach()

        packed_cache_key = None
        if regularizer_mask_cache_key is not None:
            packed_cache_key = (
                regularizer_mask_cache_key,
                tuple(int(v) for v in arc.shape),
                str(arc.device),
            )
        active_index = self._packed_arc_index_cache.get(packed_cache_key, None) if packed_cache_key is not None else None
        if active_index is None:
            active_index = (arc > 0).nonzero(as_tuple=False)
            if packed_cache_key is not None:
                self._packed_arc_index_cache[packed_cache_key] = active_index
        B, C = x.shape[:2]
        if int(source_pixel_i.shape[0]) == 1 and B > 1:
            source_pixel_i = source_pixel_i.expand(B, -1, -1, -1)
            source_pixel_j = source_pixel_j.expand(B, -1, -1, -1)
        elif int(source_pixel_i.shape[0]) != B:
            raise ValueError(
                f"source-pixel batch {int(source_pixel_i.shape[0])} does not match B={B}"
            )
        if int(source_pixel_i.shape[1]) == 1 and C > 1:
            source_pixel_i = source_pixel_i.expand(-1, C, -1, -1)
            source_pixel_j = source_pixel_j.expand(-1, C, -1, -1)
        elif int(source_pixel_i.shape[1]) != C:
            raise ValueError(
                f"source-pixel channels {int(source_pixel_i.shape[1])} do not match C={C}"
            )
        if active_index.numel() == 0:
            return {
                "arc": arc,
                "weights": weights,
                "active_index": active_index,
                "coord_i": torch.empty(0, dtype=x.dtype, device=x.device),
                "coord_j": torch.empty(0, dtype=x.dtype, device=x.device),
                "group_idx": torch.empty(0, dtype=torch.long, device=x.device),
                "packed_weights": torch.empty(0, dtype=x.dtype, device=x.device),
                "mu_i": torch.zeros(B * C, dtype=x.dtype, device=x.device),
                "mu_j": torch.zeros(B * C, dtype=x.dtype, device=x.device),
                "compactness": torch.zeros((B, C), dtype=x.dtype, device=x.device),
            }

        b_idx = active_index[:, 0]
        c_idx = active_index[:, 1]
        y_idx = active_index[:, 2]
        x_idx = active_index[:, 3]
        group_idx = b_idx * C + c_idx
        coord_i = source_pixel_i[b_idx, c_idx, y_idx, x_idx]
        coord_j = source_pixel_j[b_idx, c_idx, y_idx, x_idx]
        packed_weights = weights[b_idx, c_idx, y_idx, x_idx]

        num_groups = B * C
        wsum = torch.zeros(num_groups, dtype=x.dtype, device=x.device)
        sum_i = torch.zeros_like(wsum)
        sum_j = torch.zeros_like(wsum)
        wsum.scatter_add_(0, group_idx, packed_weights)
        sum_i.scatter_add_(0, group_idx, packed_weights * coord_i)
        sum_j.scatter_add_(0, group_idx, packed_weights * coord_j)
        denom = wsum.clamp_min(self.eps)
        mu_i = sum_i / denom
        mu_j = sum_j / denom

        packed_var = packed_weights * (
            (coord_i - mu_i[group_idx]) ** 2 + (coord_j - mu_j[group_idx]) ** 2
        )
        var_sum = torch.zeros_like(wsum)
        var_sum.scatter_add_(0, group_idx, packed_var)
        compactness = torch.sqrt(var_sum / denom + self.eps).view(B, C)
        return {
            "arc": arc,
            "weights": weights,
            "active_index": active_index,
            "coord_i": coord_i,
            "coord_j": coord_j,
            "group_idx": group_idx,
            "packed_weights": packed_weights,
            "mu_i": mu_i,
            "mu_j": mu_j,
            "compactness": compactness,
        }

    def __call__(
        self,
        x,
        reduce="mean",
        regularizer_mask=None,
        regularizer_mask_cache_key=None,
        source_pixel_i=None,
        source_pixel_j=None,
        **kwargs,
    ):
        components = self._compactness_components(
            x,
            regularizer_mask=regularizer_mask,
            regularizer_mask_cache_key=regularizer_mask_cache_key,
            source_pixel_i=source_pixel_i,
            source_pixel_j=source_pixel_j,
        )
        compactness = components["compactness"]
        thresholds = self._max_compactness_pixels(
            compactness.shape[1], dtype=compactness.dtype, device=compactness.device
        )
        per_band = F.relu(compactness - thresholds) ** 2
        per_batch = self._reduce_bands(per_band) * self.weight
        return self._reduce_per_batch(per_batch, reduce)

    def save_final_backprojection_diagnostic(
        self,
        *,
        output_dir,
        diagnostic_id,
        diagnostic_key=None,
        observation_image,
        source_image,
        source_phys,
        source_pixel_i,
        source_pixel_j,
        regularizer_mask,
        regularizer_mask_cache_key=None,
        run_index=0,
        sample_offset=0,
        stage_name=None,
        registry=None,
    ):
        """Visualize the exact arc coordinates/compactness used by the loss."""
        import matplotlib.pyplot as plt
        from pathlib import Path

        comps = self._compactness_components(
            source_image,
            regularizer_mask=regularizer_mask,
            regularizer_mask_cache_key=regularizer_mask_cache_key,
            source_pixel_i=source_pixel_i,
            source_pixel_j=source_pixel_j,
        )
        obs = observation_image.detach()
        src = source_phys.detach()
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        if src.ndim == 3:
            src = src.unsqueeze(0)
        B, C = source_image.shape[:2]
        diag_name = str(diagnostic_id or self.regularizer_name)
        out_dir = Path(output_dir)
        if registry is None:
            out_dir.mkdir(parents=True, exist_ok=True)
        source_fov = float(self.physical_model.src_fov)
        image_fov = float(self.physical_model.image_fov)
        source_extent = tuple(float(v) for v in self.physical_model.geometry.source_extent)
        image_extent = (-0.5 * image_fov, 0.5 * image_fov, -0.5 * image_fov, 0.5 * image_fov)
        Hs, Ws = int(src.shape[-2]), int(src.shape[-1])
        source_pixel_scale_x = source_fov / max(Ws - 1, 1)
        source_pixel_scale_y = source_fov / max(Hs - 1, 1)
        saved = []

        active = comps["active_index"]
        for b in range(B):
            sample_index = int(sample_offset) + b
            if C > 1:
                obs2d = obs[b].sum(dim=0).detach().float().cpu().numpy()
                fig, axes = plt.subplots(C, 4, figsize=(18.0, 4.2 * C), squeeze=False)
                threshold_values = self._max_compactness_pixels(C)
                threshold_values = np.asarray(threshold_values, dtype=np.float64).reshape(-1)
                for c in range(C):
                    arc_c = comps["arc"][b, c].detach().float().cpu().numpy()
                    src_c = src[b, c].clamp_min(0).detach().float().cpu().numpy()
                    sel = (comps["active_index"][:, 0] == b) & (comps["active_index"][:, 1] == c)
                    coords_i = comps["coord_i"][sel].detach().float().cpu().numpy()
                    coords_j = comps["coord_j"][sel].detach().float().cpu().numpy()
                    weights = comps["packed_weights"][sel].detach().float().cpu().numpy()
                    compact_c = float(comps["compactness"][b, c].detach().cpu())
                    threshold_c = float(threshold_values[c])
                    mu_idx = b * C + c
                    mu_i_c = float(comps["mu_i"][mu_idx].detach().cpu())
                    mu_j_c = float(comps["mu_j"][mu_idx].detach().cpu())

                    ax = axes[c, 0]
                    imshow_tensor(ax, obs2d, cmap="gray", physical_extent=image_extent)
                    if np.any(arc_c > 0.5):
                        yy = np.linspace(image_extent[2], image_extent[3], arc_c.shape[0])
                        xx = np.linspace(image_extent[0], image_extent[1], arc_c.shape[1])
                        ax.contour(xx, yy, arc_c, levels=[0.5], colors="cyan", linewidths=1.0)
                    ax.set_title(f"Channel {c + 1}: measurement + arc mask")
                    ax.set_xlabel("x [arcsec]"); ax.set_ylabel("y [arcsec]")

                    ax = axes[c, 1]
                    imshow_tensor(ax, src_c, cmap="gray", physical_extent=source_extent)
                    if coords_i.size:
                        x_arc = (coords_i - 0.5 * (Ws - 1)) * source_pixel_scale_x + float(self.physical_model.source_center_x)
                        y_arc = (coords_j - 0.5 * (Hs - 1)) * source_pixel_scale_y + float(self.physical_model.source_center_y)
                        size = 8.0 + 20.0 * (weights / max(float(np.nanmax(weights)), self.eps)) if weights.size else 8.0
                        ax.scatter(x_arc, y_arc, s=size, c="cyan", alpha=0.55, linewidths=0)
                    ax.set_title(f"Channel {c + 1}: source + backprojected arc")
                    ax.set_xlabel("source x [arcsec]"); ax.set_ylabel("source y [arcsec]")

                    ax = axes[c, 2]
                    if coords_i.size:
                        ax.hist2d(coords_i, coords_j, bins=(Ws, Hs), range=((0, Ws), (0, Hs)), cmap="magma")
                        ax.invert_yaxis()
                        ax.scatter([mu_i_c], [mu_j_c], marker="+", c="lime", s=80)
                    ax.set_title(f"Channel {c + 1}: source-plane occupancy")
                    ax.set_xlabel("source pixel i (x)"); ax.set_ylabel("source pixel j (y)")

                    ax = axes[c, 3]
                    ax.axis("off")
                    ax.text(
                        0.05, 0.90,
                        f"channel={c + 1}\nN target points: {coords_i.size}\n"
                        f"RMS compactness: {compact_c:.4f} px\n"
                        f"threshold: {threshold_c:.4f} px\n"
                        f"excess: {max(compact_c-threshold_c, 0.0):.4f} px\n"
                        f"weight mode: {self.arc_weight_mode}\nregularizer weight: {self.weight:.4g}",
                        va="top", ha="left", family="monospace",
                    )
                fig.suptitle(
                    f"{self.regularizer_name}:{diag_name} | run={int(run_index):04d} "
                    f"sample={sample_index:04d} | channel-specific backprojections"
                )
                fig.tight_layout(rect=(0, 0, 1, 0.96))
                payload = {
                    "observation": obs[b : b + 1],
                    "source": src[b : b + 1],
                    "arc": comps["arc"][b : b + 1],
                    "source_pixel_i": source_pixel_i[b : b + 1],
                    "source_pixel_j": source_pixel_j[b : b + 1],
                    "compactness_pixels": comps["compactness"][b : b + 1],
                    "threshold_pixels": torch.as_tensor(threshold_values, dtype=source_image.dtype),
                    "arc_weight_mode": self.arc_weight_mode,
                }
                fingerprint = fingerprint_payload(payload)
                if registry is not None:
                    out_path, should_render = registry.reserve(
                        kind="regularizers/arc_backprojection_compactness",
                        diagnostic_id=diag_name,
                        fingerprint=fingerprint,
                        request={"run": int(run_index), "sample": sample_index, "stage": stage_name},
                        metadata={"dynamic": True, "diag_key": str(diagnostic_key or diag_name), "channels": C},
                    )
                else:
                    out_path = out_dir / f"final_arc_backprojection_{diag_name}_run{int(run_index):04d}_sample{sample_index:04d}.png"
                    should_render = True
                if should_render:
                    fig.savefig(out_path, dpi=150)
                plt.close(fig)
                saved.append(str(out_path))
                continue

            arc = comps["arc"][b].amax(dim=0).detach().float().cpu().numpy()
            obs2d = obs[b].sum(dim=0).detach().float().cpu().numpy()
            src2d = src[b].clamp_min(0).sum(dim=0).detach().float().cpu().numpy()
            sel = active[:, 0] == b if active.numel() else torch.zeros(0, dtype=torch.bool, device=source_image.device)
            coords_i = comps["coord_i"][sel].detach().float().cpu().numpy() if active.numel() else np.asarray([])
            coords_j = comps["coord_j"][sel].detach().float().cpu().numpy() if active.numel() else np.asarray([])
            weights = comps["packed_weights"][sel].detach().float().cpu().numpy() if active.numel() else np.asarray([])
            compact = float(comps["compactness"][b].mean().detach().cpu())
            threshold_values = self._max_compactness_pixels(C)
            threshold = float(np.mean(np.asarray(threshold_values, dtype=np.float64)))
            mu_i = float(comps["mu_i"][b * C : (b + 1) * C].mean().detach().cpu())
            mu_j = float(comps["mu_j"][b * C : (b + 1) * C].mean().detach().cpu())

            payload = {
                "observation": obs[b : b + 1],
                "source": src[b : b + 1],
                "arc": comps["arc"][b : b + 1],
                "source_pixel_i": source_pixel_i[b : b + 1],
                "source_pixel_j": source_pixel_j[b : b + 1],
                "compactness_pixels": compact,
                "threshold_pixels": threshold,
                "arc_weight_mode": self.arc_weight_mode,
            }
            fingerprint = fingerprint_payload(payload)
            if registry is not None:
                out_path, should_render = registry.reserve(
                    kind="regularizers/arc_backprojection_compactness",
                    diagnostic_id=diag_name,
                    fingerprint=fingerprint,
                    request={"run": int(run_index), "sample": sample_index, "stage": stage_name},
                    metadata={
                        "dynamic": True,
                        "diag_key": str(diagnostic_key or diag_name),
                    },
                )
            else:
                out_path = out_dir / f"final_arc_backprojection_{diag_name}_run{int(run_index):04d}_sample{sample_index:04d}.png"
                should_render = True
            if should_render:
                fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0))
                imshow_tensor(axes[0, 0], obs2d, cmap="gray", physical_extent=image_extent)
                try:
                    yy = np.linspace(image_extent[2], image_extent[3], arc.shape[0])
                    xx = np.linspace(image_extent[0], image_extent[1], arc.shape[1])
                    axes[0, 0].contour(xx, yy, arc, levels=[0.5], colors="cyan", linewidths=1.0)
                except Exception:
                    pass
                axes[0, 0].set_title("Measurement + production arc mask")
                axes[0, 0].set_xlabel("x [arcsec]"); axes[0, 0].set_ylabel("y [arcsec]")

                imshow_tensor(axes[0, 1], src2d, cmap="gray", physical_extent=source_extent)
                if coords_i.size:
                    x_arc = (coords_i - 0.5 * (Ws - 1)) * source_pixel_scale_x + float(self.physical_model.source_center_x)
                    y_arc = (coords_j - 0.5 * (Hs - 1)) * source_pixel_scale_y + float(self.physical_model.source_center_y)
                    size = 8.0 + 20.0 * (weights / max(float(np.nanmax(weights)), self.eps)) if weights.size else 8.0
                    axes[0, 1].scatter(x_arc, y_arc, s=size, c="cyan", alpha=0.55, linewidths=0)
                axes[0, 1].set_title("Final source + backprojected arc points")
                axes[0, 1].set_xlabel("source x [arcsec]"); axes[0, 1].set_ylabel("source y [arcsec]")

                if coords_i.size:
                    axes[1, 0].hist2d(coords_i, coords_j, bins=(Ws, Hs), range=((0, Ws), (0, Hs)), cmap="magma")
                    axes[1, 0].invert_yaxis()
                    axes[1, 0].scatter([mu_i], [mu_j], marker="+", c="lime", s=80)
                axes[1, 0].set_title("Backprojected source-plane occupancy")
                axes[1, 0].set_xlabel("source pixel i (x)"); axes[1, 0].set_ylabel("source pixel j (y)")

                axes[1, 1].axis("off")
                axes[1, 1].text(
                    0.05, 0.90,
                    "Arc backprojection compactness\n\n"
                    f"N target points: {coords_i.size}\n"
                    f"RMS compactness: {compact:.4f} px\n"
                    f"threshold: {threshold:.4f} px\n"
                    f"excess: {max(compact-threshold, 0.0):.4f} px\n"
                    f"weight mode: {self.arc_weight_mode}\n"
                    f"regularizer weight: {self.weight:.4g}",
                    va="top", ha="left", family="monospace",
                )
                fig.suptitle(f"{self.regularizer_name}:{diag_name} | run={int(run_index):04d} sample={sample_index:04d}")
                fig.tight_layout(rect=(0, 0, 1, 0.95))
                fig.savefig(out_path, dpi=150)
                plt.close(fig)
            saved.append(str(out_path))
        return saved


class LensLightArcClumpSuppressionRegularizer(_ImagePlaneArcMaskMixin, _ImagePlaneCoreMaskMixin):
    """Suppress clumpy lens-light excess in an arc mask without removing the smooth profile.

    The regularizer is designed for source/lens-light anti-stealing.  It acts on
    the image-plane lens-light component supplied by the operator and penalizes
    only positive excess above a smooth or mask-estimated baseline inside a
    target arc mask.  Per-band scalar losses are formed before the configured channel reduction,
    so multiband fluxes are not coupled inside the regularizer formula.

    Every ellipse position angle consumed here is in the repository canonical
    image-row convention: +x is increasing column and +y is increasing tensor
    row.  Producers using an MGE/PyAutoLens y-up convention must convert once
    before constructing a runtime/profile payload.
    """

    regularizer_name = "lens_light_arc_clump_suppression"
    diagnostic_names = (
        "active_pixel_fraction",
        "history_frames_available",
        "history_frames_used",
        "reference_available",
        "reference_vs_current_profile_rms",
        "profiles_retained",
        "profiles_rejected",
        "fixed_prior_reference_available",
        "fixed_prior_reference_sigma",
        "fixed_prior_reference_noise_scale",
        "ellipse_profile_non_nested_detected",
        "ellipse_profile_non_nested_fallback_used",
        "ellipse_profile_original_nesting_min_eigenvalue",
        "ellipse_profile_original_inner_radius_pixels",
        "ellipse_profile_original_outer_radius_pixels",
        "ellipse_profile_original_inner_axis_ratio",
        "ellipse_profile_original_outer_axis_ratio",
        "ellipse_profile_original_inner_position_angle_deg",
        "ellipse_profile_original_outer_position_angle_deg",
        "ellipse_profile_effective_axis_ratio",
        "ellipse_profile_effective_position_angle_deg",
    )

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        mode="radial_bin_excess",
        residual_mode="clump",
        radial_bins=20,
        baseline_profile_mode="radial_bin_mean",
        baseline_reference="lens_light",
        baseline_prior_sigma=0.1,
        baseline_prior_noise_scale=1.0,
        baseline_prior_first_step_policy="error",
        shared_baseline_profile_id=None,
        baseline_empty_bin_policy="error",
        baseline_profile_evaluation="bin_constant",
        baseline_quantile=0.75,
        baseline_smooth_sigma_bins=0.0,
        baseline_monotonic_projection="none",
        baseline_fit_r0_pixels=1.0,
        baseline_fit_min_radius_pixels=None,
        baseline_fit_min_radius_arcsec=None,
        baseline_fit_max_radius_pixels=None,
        baseline_fit_exclude_radius_mode="none",
        baseline_fit_exclude_radius_ranges_pixels=None,
        baseline_fit_exclude_target_mask_margin_pixels=0.0,
        radial_geometry="circular",
        ellipse_axis_ratio=None,
        ellipse_position_angle_deg=0.0,
        ellipse_min_axis_ratio=0.2,
        ellipse_profile_radii_pixels=None,
        ellipse_profile_axis_ratios=None,
        ellipse_profile_position_angles_deg=None,
        ellipse_mge_profile_inner_radius_pixels=12.0,
        ellipse_mge_profile_num_gaussians=8,
        ellipse_mge_profile_sigma_min_pixels=1.0,
        ellipse_mge_profile_sigma_max_pixels=None,
        ellipse_mge_profile_center_half_width_pixels=0.5,
        ellipse_mge_profile_axis_ratio_min=0.2,
        ellipse_mge_profile_cache=True,
        ellipse_mge_profile_non_nested_policy="error",
        ellipse_moments_source="current_lens_light",
        ellipse_moments_cache=True,
        ellipse_print_moments=True,
        ellipse_save_diagnostic=False,
        mask_save_diagnostic=False,
        diagnostic_central_exclusion_radius_pixels=None,
        diagnostic_central_exclusion_radius_arcsec=None,
        smooth_sigma_pixels=None,
        smooth_sigma_arcsec=None,
        use_amplitude_scaled_lens_light=True,
        lens_light_floor=0.0,
        detach_baseline=True,
        margin_value=0.0,
        margin_fraction=0.0,
        normalize_by="target_flux",
        loss_type="l2",
        center_mode="image_center",
        center_x=None,
        center_y=None,
        center_search_radius_pixels=None,
        center_search_radius_arcsec=None,
        hole_weight=1.0,
        hole_loss_type="same",
        hole_loss_eps=1.0e-12,
        hole_relative_floor=1.0e-3,
        radial_reference_mode="instantaneous",
        history_window=None,
        trim_fraction=None,
        downward_update_rate=None,
        temporal_history_start_fraction=0.0,
        temporal_reference_start_fraction=0.0,
        pre_temporal_reference_mode="instantaneous",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown lens_light_arc_clump_suppression arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.mode = str(mode or "radial_bin_excess").lower()
        self.residual_mode = str(residual_mode or "clump").lower()
        self.radial_bins = int(radial_bins)
        self.baseline_profile_mode = str(baseline_profile_mode or "radial_bin_mean").lower()
        self.baseline_profile_evaluation = str(baseline_profile_evaluation).lower()
        self._radial_evaluation_stencil = None
        self._radial_profile_knots = None
        self.baseline_reference = str(baseline_reference or "lens_light").lower()
        self.baseline_prior_sigma = float(baseline_prior_sigma)
        self.baseline_prior_noise_scale = float(baseline_prior_noise_scale)
        self.baseline_prior_first_step_policy = str(
            baseline_prior_first_step_policy or "error"
        ).strip().lower()
        self.shared_baseline_profile_id = (
            None
            if shared_baseline_profile_id is None
            else str(shared_baseline_profile_id).strip()
        )
        if self.shared_baseline_profile_id == "":
            raise ValueError(
                "lens_light_arc_clump_suppression.shared_baseline_profile_id "
                "must be null or a non-empty string"
            )
        self.baseline_empty_bin_policy = str(
            baseline_empty_bin_policy or "error"
        ).lower()
        self.baseline_quantile = float(baseline_quantile if baseline_quantile is not None else 0.75)
        self.baseline_smooth_sigma_bins = float(baseline_smooth_sigma_bins if baseline_smooth_sigma_bins is not None else 0.0)
        self.baseline_monotonic_projection = str(baseline_monotonic_projection or "none").lower()
        self.baseline_fit_r0_pixels = float(baseline_fit_r0_pixels if baseline_fit_r0_pixels is not None else 1.0)
        self.baseline_fit_min_radius_arcsec = _float_or_none(baseline_fit_min_radius_arcsec)
        self.baseline_fit_min_radius_pixels = _resolve_pixels_or_arcsec(
            name="lens_light_arc_clump_suppression.baseline_fit_min_radius",
            pixels_value=baseline_fit_min_radius_pixels,
            arcsec_value=self.baseline_fit_min_radius_arcsec,
            pixel_scale=self.pixel_scale,
        )
        self.baseline_fit_max_radius_pixels = _float_or_none(baseline_fit_max_radius_pixels)
        self.baseline_fit_exclude_radius_mode = str(baseline_fit_exclude_radius_mode or "none").lower()
        self.baseline_fit_exclude_radius_ranges_pixels = self._parse_baseline_fit_exclude_radius_ranges(
            baseline_fit_exclude_radius_ranges_pixels
        )
        self.baseline_fit_exclude_target_mask_margin_pixels = float(
            baseline_fit_exclude_target_mask_margin_pixels
            if baseline_fit_exclude_target_mask_margin_pixels is not None
            else 0.0
        )
        self.radial_geometry = str(radial_geometry or "circular").lower()
        self.ellipse_axis_ratio = _float_or_none(ellipse_axis_ratio)
        self.ellipse_position_angle_deg = float(ellipse_position_angle_deg if ellipse_position_angle_deg is not None else 0.0)
        self.ellipse_min_axis_ratio = float(ellipse_min_axis_ratio if ellipse_min_axis_ratio is not None else 0.2)
        self.ellipse_profile_radii_pixels = self._parse_ellipse_profile_values(
            ellipse_profile_radii_pixels,
            name="ellipse_profile_radii_pixels",
        )
        self.ellipse_profile_axis_ratios = self._parse_ellipse_profile_values(
            ellipse_profile_axis_ratios,
            name="ellipse_profile_axis_ratios",
        )
        self.ellipse_profile_position_angles_deg = self._parse_ellipse_profile_values(
            ellipse_profile_position_angles_deg,
            name="ellipse_profile_position_angles_deg",
        )
        self.ellipse_mge_profile_inner_radius_pixels = float(ellipse_mge_profile_inner_radius_pixels)
        self.ellipse_mge_profile_num_gaussians = int(ellipse_mge_profile_num_gaussians)
        self.ellipse_mge_profile_sigma_min_pixels = float(ellipse_mge_profile_sigma_min_pixels)
        self.ellipse_mge_profile_sigma_max_pixels = _float_or_none(ellipse_mge_profile_sigma_max_pixels)
        self.ellipse_mge_profile_center_half_width_pixels = float(ellipse_mge_profile_center_half_width_pixels)
        self.ellipse_mge_profile_axis_ratio_min = float(ellipse_mge_profile_axis_ratio_min)
        self.ellipse_mge_profile_cache = _bool_config(ellipse_mge_profile_cache)
        self.ellipse_mge_profile_non_nested_policy = str(
            ellipse_mge_profile_non_nested_policy or "error"
        ).strip().lower()
        self.ellipse_moments_source = str(ellipse_moments_source or "current_lens_light").lower()
        self.ellipse_moments_cache = _bool_config(ellipse_moments_cache)
        self.ellipse_print_moments = _bool_config(ellipse_print_moments)
        self.ellipse_save_diagnostic = _bool_config(ellipse_save_diagnostic)
        self.mask_save_diagnostic = _bool_config(mask_save_diagnostic) or self.ellipse_save_diagnostic
        self.diagnostic_central_exclusion_radius_arcsec = _float_or_none(
            diagnostic_central_exclusion_radius_arcsec
        )
        self.diagnostic_central_exclusion_radius_pixels = _resolve_pixels_or_arcsec(
            name="lens_light_arc_clump_suppression.diagnostic_central_exclusion_radius",
            pixels_value=diagnostic_central_exclusion_radius_pixels,
            arcsec_value=self.diagnostic_central_exclusion_radius_arcsec,
            pixel_scale=self.pixel_scale,
        )
        self._ellipse_moments_cache = None
        self._ellipse_moments_fit_count = 0
        self._ellipse_moments_printed = False
        self._ellipse_moments_last_diagnostic = None
        self._diagnostic_output_dir = None
        self._diagnostic_id = None
        self._diagnostic_data_name = None
        self._diagnostic_registry = None
        self._diagnostic_batch_start = 0
        # Radial-bin geometry and packed-mask metadata are static for the
        # current observation launchers (fixed center, fixed observation-based
        # ellipse moments, and fixed target/baseline masks).  Cache only these
        # detached tensors; radial profile values remain per-call tensors so no
        # autograd graph is retained across inference steps.
        self._radial_geometry_cache = None
        self._radial_packed_mask_cache = {}
        # Lightweight per-call diagnostic vectors. The operator copies these
        # into loss components when return_components=True; values are always
        # detached so diagnostics never retain an inference graph.
        self.last_diagnostics = {}
        self._ellipse_profile_geometry_diagnostics = {}
        self.smooth_sigma_pixels = _float_or_none(smooth_sigma_pixels)
        self.smooth_sigma_arcsec = _float_or_none(smooth_sigma_arcsec)
        if self.smooth_sigma_pixels is not None and self.smooth_sigma_arcsec is not None:
            raise ValueError("lens_light_arc_clump_suppression.smooth_sigma_pixels and smooth_sigma_arcsec are mutually exclusive")
        self.use_amplitude_scaled_lens_light = bool(use_amplitude_scaled_lens_light)
        self.lens_light_floor = float(lens_light_floor or 0.0)
        self.detach_baseline = bool(detach_baseline)
        self.margin_value = float(margin_value or 0.0)
        self.margin_fraction = float(margin_fraction or 0.0)
        self.normalize_by = str(normalize_by or "target_flux").lower()
        self.loss_type = str(loss_type or "l2").lower()
        self.center_mode = normalize_center_mode(center_mode or "image_center")
        self.center_x = center_x
        self.center_y = center_y
        self.center_search_radius_pixels = _float_or_none(center_search_radius_pixels)
        self.center_search_radius_arcsec = _float_or_none(center_search_radius_arcsec)
        if self.center_search_radius_pixels is not None and self.center_search_radius_arcsec is not None:
            raise ValueError("lens_light_arc_clump_suppression.center_search_radius_pixels and center_search_radius_arcsec are mutually exclusive")
        self.hole_weight = float(hole_weight if hole_weight is not None else 1.0)
        self.hole_loss_type = str(hole_loss_type or "same").lower()
        self.hole_loss_eps = float(hole_loss_eps if hole_loss_eps is not None else 1.0e-12)
        self.hole_relative_floor = float(hole_relative_floor if hole_relative_floor is not None else 1.0e-3)
        self.radial_reference_mode = str(radial_reference_mode or "instantaneous").strip().lower()
        self.history_window = None if history_window is None else int(history_window)
        self.trim_fraction = None if trim_fraction is None else float(trim_fraction)
        self.downward_update_rate = _float_or_none(downward_update_rate)
        self.temporal_history_start_fraction = float(temporal_history_start_fraction or 0.0)
        self.temporal_reference_start_fraction = float(temporal_reference_start_fraction or 0.0)
        self.pre_temporal_reference_mode = str(pre_temporal_reference_mode or "instantaneous").strip().lower()
        self.required_history_length = 0
        self._temporal_reference_cache_key = None
        self._temporal_reference_cache = None
        # Stateful asymmetric temporal references are updated at most once per
        # completed DAPS outer iteration.  The operator-owned temporal token
        # resets this state between runs/stages; inner MCMC calls only read the
        # cached outer-iteration reference.
        self._asymmetric_reference_state = None
        self._asymmetric_reference_state_token = None
        self._asymmetric_reference_outer_iter = None
        self.eps = float(eps)

        if self.mode not in {"gaussian_highpass", "mask_mean_excess", "radial_bin_excess", "pointwise_mge"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.mode must be gaussian_highpass, "
                "mask_mean_excess, radial_bin_excess, or pointwise_mge"
            )
        if self.baseline_profile_mode not in {
            "radial_bin_mean",
            "radial_bin_quantile",
            "monotonic_smoothed_quantile",
            "log_powerlaw_fit",
            "log_linear_interp",
        }:
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_profile_mode must be one of "
                "radial_bin_mean, radial_bin_quantile, monotonic_smoothed_quantile, "
                "log_powerlaw_fit, or log_linear_interp"
            )
        if self.baseline_profile_evaluation not in {"bin_constant", "continuous_linear"}:
            raise ValueError("baseline_profile_evaluation must be bin_constant or continuous_linear")
        if self.baseline_profile_evaluation == "continuous_linear":
            if (self.mode != "radial_bin_excess" or self.baseline_profile_mode != "radial_bin_mean"
                    or self.radial_geometry not in {"elliptical_isophote_profile", "elliptical_mge_profile"}
                    or self.radial_reference_mode != "instantaneous"
                    or self.regularizer_name != "lens_light_arc_clump_suppression"):
                raise ValueError("continuous_linear requires instantaneous radial_bin_mean clump/hole "
                                 "with a nested elliptical profile geometry")
        if self.mode == "pointwise_mge":
            if (self.baseline_reference != "lens_light_reference" or not self.detach_baseline
                    or self.radial_reference_mode != "instantaneous"
                    or self.baseline_empty_bin_policy != "error"
                    or self.regularizer_name != "lens_light_arc_clump_suppression"):
                raise ValueError("pointwise_mge requires detached lens_light_reference, instantaneous "
                                 "reference and baseline_empty_bin_policy='error'")
        allowed_baseline_references = {
            "lens_light",
            "current_lens_light",
            "fixed_sigma_prior_lens_light",
            "lens_light_reference",
            "observation",
            "measurement",
            "measurement_minus_source",
            "measurement_subtracted_source",
            "measurement_minus_arc",
            "measurement_subtracted_arc",
        }
        if self.baseline_reference not in allowed_baseline_references:
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_reference must be one of "
                "lens_light, current_lens_light, fixed_sigma_prior_lens_light, lens_light_reference, observation, measurement, "
                "measurement_minus_source, measurement_subtracted_source, "
                "measurement_minus_arc, or measurement_subtracted_arc"
            )
        if self.baseline_prior_sigma <= 0.0 or not math.isfinite(self.baseline_prior_sigma):
            raise ValueError("lens_light_arc_clump_suppression.baseline_prior_sigma must be finite and positive")
        if self.baseline_prior_noise_scale < 0.0 or not math.isfinite(self.baseline_prior_noise_scale):
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_prior_noise_scale must be finite and non-negative"
            )
        if self.baseline_prior_first_step_policy not in {"error", "inactive"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_prior_first_step_policy "
                "must be error or inactive"
            )
        if self.baseline_empty_bin_policy not in {"error", "log_linear_interp"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_empty_bin_policy must be "
                "error or log_linear_interp"
            )
        if (
            self.baseline_empty_bin_policy != "error"
            and self.baseline_profile_mode != "radial_bin_mean"
        ):
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_empty_bin_policy is supported "
                "only with baseline_profile_mode='radial_bin_mean'"
            )
        if not (0.0 < self.baseline_quantile <= 1.0):
            raise ValueError("lens_light_arc_clump_suppression.baseline_quantile must be in (0, 1]")
        if self.baseline_smooth_sigma_bins < 0.0:
            raise ValueError("lens_light_arc_clump_suppression.baseline_smooth_sigma_bins must be non-negative")
        if self.baseline_monotonic_projection not in {"none", "reverse_cummax"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_monotonic_projection must be none or reverse_cummax"
            )
        if self.baseline_fit_r0_pixels <= 0.0:
            raise ValueError("lens_light_arc_clump_suppression.baseline_fit_r0_pixels must be positive")
        if self.baseline_fit_min_radius_pixels is not None and self.baseline_fit_min_radius_pixels < 0.0:
            raise ValueError("lens_light_arc_clump_suppression.baseline_fit_min_radius_pixels must be non-negative")
        if self.baseline_fit_max_radius_pixels is not None and self.baseline_fit_max_radius_pixels <= 0.0:
            raise ValueError("lens_light_arc_clump_suppression.baseline_fit_max_radius_pixels must be positive")
        if (
            self.baseline_fit_min_radius_pixels is not None
            and self.baseline_fit_max_radius_pixels is not None
            and self.baseline_fit_max_radius_pixels <= self.baseline_fit_min_radius_pixels
        ):
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_fit_max_radius_pixels must be > baseline_fit_min_radius_pixels"
            )
        if self.baseline_fit_exclude_radius_mode not in {"none", "manual", "target_mask_extent"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_fit_exclude_radius_mode must be "
                "none, manual, or target_mask_extent"
            )
        if self.baseline_fit_exclude_radius_mode == "manual" and not self.baseline_fit_exclude_radius_ranges_pixels:
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_fit_exclude_radius_ranges_pixels is required "
                "when baseline_fit_exclude_radius_mode='manual'"
            )
        if self.baseline_fit_exclude_target_mask_margin_pixels < 0.0:
            raise ValueError(
                "lens_light_arc_clump_suppression.baseline_fit_exclude_target_mask_margin_pixels must be non-negative"
            )
        if (
            self.diagnostic_central_exclusion_radius_pixels is not None
            and self.diagnostic_central_exclusion_radius_pixels < 0.0
        ):
            raise ValueError(
                "lens_light_arc_clump_suppression.diagnostic_central_exclusion_radius_pixels must be non-negative"
            )
        if self.radial_geometry not in {
            "circular",
            "elliptical_manual",
            "elliptical_moments",
            "elliptical_isophote_profile",
            "elliptical_mge_profile",
        }:
            raise ValueError(
                "lens_light_arc_clump_suppression.radial_geometry must be circular, "
                "elliptical_manual, elliptical_moments, elliptical_isophote_profile, "
                "or elliptical_mge_profile"
            )
        if self.ellipse_moments_source not in {
            "current_lens_light",
            "lens_light",
            "lens_light_image",
            "observation",
            "measurement",
            "host_lens_light",
        }:
            raise ValueError(
                "lens_light_arc_clump_suppression.ellipse_moments_source must be "
                "current_lens_light, lens_light, lens_light_image, observation, measurement, "
                "or host_lens_light"
            )
        if self.radial_geometry == "elliptical_manual" and self.ellipse_axis_ratio is None:
            raise ValueError("ellipse_axis_ratio is required when radial_geometry='elliptical_manual'")
        radial_bin_profile_modes = {
            "radial_bin_mean",
            "radial_bin_quantile",
            "monotonic_smoothed_quantile",
        }
        if self.radial_geometry == "elliptical_isophote_profile":
            self._validate_ellipse_isophote_profile()
            if self.baseline_profile_mode not in radial_bin_profile_modes:
                raise ValueError(
                    "radial_geometry='elliptical_isophote_profile' requires a "
                    "bin-based baseline_profile_mode: radial_bin_mean, "
                    "radial_bin_quantile, or monotonic_smoothed_quantile"
                )
        elif self.radial_geometry == "elliptical_mge_profile":
            if self.baseline_profile_mode not in radial_bin_profile_modes:
                raise ValueError(
                    "radial_geometry='elliptical_mge_profile' requires a "
                    "bin-based baseline_profile_mode: radial_bin_mean, "
                    "radial_bin_quantile, or monotonic_smoothed_quantile"
                )
            if self.ellipse_mge_profile_inner_radius_pixels <= 0.0:
                raise ValueError("ellipse_mge_profile_inner_radius_pixels must be positive")
            if self.ellipse_mge_profile_num_gaussians < 2:
                raise ValueError("ellipse_mge_profile_num_gaussians must be at least 2")
            if self.ellipse_mge_profile_sigma_min_pixels <= 0.0:
                raise ValueError("ellipse_mge_profile_sigma_min_pixels must be positive")
            if (
                self.ellipse_mge_profile_sigma_max_pixels is not None
                and self.ellipse_mge_profile_sigma_max_pixels <= self.ellipse_mge_profile_sigma_min_pixels
            ):
                raise ValueError("ellipse_mge_profile_sigma_max_pixels must exceed sigma_min")
            if self.ellipse_mge_profile_center_half_width_pixels < 0.0:
                raise ValueError("ellipse_mge_profile_center_half_width_pixels must be non-negative")
            if not 0.0 < self.ellipse_mge_profile_axis_ratio_min <= 1.0:
                raise ValueError("ellipse_mge_profile_axis_ratio_min must lie in (0, 1]")
            if self.ellipse_mge_profile_non_nested_policy not in {"error", "single_outer"}:
                raise ValueError(
                    "ellipse_mge_profile_non_nested_policy must be error or single_outer"
                )
        elif any(
            values is not None
            for values in (
                self.ellipse_profile_radii_pixels,
                self.ellipse_profile_axis_ratios,
                self.ellipse_profile_position_angles_deg,
            )
        ):
            raise ValueError(
                "ellipse_profile_* arguments are valid only when "
                "radial_geometry='elliptical_isophote_profile'"
            )
        if self.ellipse_axis_ratio is not None and not (0.0 < self.ellipse_axis_ratio <= 1.0):
            raise ValueError("lens_light_arc_clump_suppression.ellipse_axis_ratio must be in (0, 1]")
        if not (0.0 < self.ellipse_min_axis_ratio <= 1.0):
            raise ValueError("lens_light_arc_clump_suppression.ellipse_min_axis_ratio must be in (0, 1]")
        if self.residual_mode not in {"clump", "excess", "hole", "both", "signed_abs"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.residual_mode must be "
                "clump, excess, hole, both, or signed_abs"
            )
        if self.radial_bins <= 0:
            raise ValueError("lens_light_arc_clump_suppression.radial_bins must be positive")
        if self._smooth_sigma_pixels() <= 0.0:
            raise ValueError("lens_light_arc_clump_suppression smoothing scale must be positive")
        if self.normalize_by not in {"target_flux", "baseline_flux", "target_area", "none"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.normalize_by must be "
                "target_flux, baseline_flux, target_area, or none"
            )
        if self.loss_type not in {"l1", "l2"}:
            raise ValueError("lens_light_arc_clump_suppression.loss_type must be l1 or l2")
        if self.hole_loss_type not in {"same", "l1", "l2", "sqrt", "relative_l1", "relative_l2", "relative_sqrt"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.hole_loss_type must be "
                "same, l1, l2, sqrt, relative_l1, relative_l2, or relative_sqrt"
            )
        if self.hole_weight < 0.0:
            raise ValueError("lens_light_arc_clump_suppression.hole_weight must be non-negative")
        if self.hole_loss_eps <= 0.0:
            raise ValueError("lens_light_arc_clump_suppression.hole_loss_eps must be positive")
        if self.hole_relative_floor <= 0.0:
            raise ValueError("lens_light_arc_clump_suppression.hole_relative_floor must be positive")
        if self.margin_fraction < 0.0:
            raise ValueError("lens_light_arc_clump_suppression.margin_fraction must be non-negative")

        temporal_modes = {
            "rolling_median",
            "rolling_trimmed_mean",
            "rolling_profile_trimmed_mean",
            "asymmetric_rolling_median",
        }
        allowed_reference_modes = {"instantaneous", *temporal_modes}
        if self.radial_reference_mode not in allowed_reference_modes:
            raise ValueError(
                "lens_light_arc_clump_suppression.radial_reference_mode must be one of "
                f"{sorted(allowed_reference_modes)}, got {self.radial_reference_mode!r}"
            )
        if self.pre_temporal_reference_mode not in {"instantaneous", "none"}:
            raise ValueError(
                "lens_light_arc_clump_suppression.pre_temporal_reference_mode must be "
                "instantaneous or none"
            )
        for field_name, value in (
            ("temporal_history_start_fraction", self.temporal_history_start_fraction),
            ("temporal_reference_start_fraction", self.temporal_reference_start_fraction),
        ):
            if not (0.0 <= value <= 1.0):
                raise ValueError(
                    f"lens_light_arc_clump_suppression.{field_name} must be in [0, 1], got {value}"
                )
        if self.radial_reference_mode == "instantaneous":
            if (
                self.history_window is not None
                or self.trim_fraction is not None
                or self.downward_update_rate is not None
            ):
                raise ValueError(
                    "instantaneous radial_reference_mode does not accept history_window, "
                    "trim_fraction, or downward_update_rate"
                )
            if self.temporal_history_start_fraction != 0.0 or self.temporal_reference_start_fraction != 0.0:
                raise ValueError(
                    "instantaneous radial_reference_mode does not accept temporal start fractions"
                )
            if self.pre_temporal_reference_mode != "instantaneous":
                raise ValueError(
                    "instantaneous radial_reference_mode requires pre_temporal_reference_mode='instantaneous'"
                )
        else:
            if self.residual_mode != "hole":
                raise ValueError(
                    "temporal radial_reference_mode values are supported only with residual_mode='hole'"
                )
            if self.mode != "radial_bin_excess" or self.baseline_profile_mode != "radial_bin_mean":
                raise ValueError(
                    "temporal radial_reference_mode values require mode='radial_bin_excess' "
                    "and baseline_profile_mode='radial_bin_mean'"
                )
            if self.baseline_reference not in {"lens_light", "current_lens_light"}:
                raise ValueError(
                    "temporal radial_reference_mode values require a current lens-light baseline_reference"
                )
            if self.history_window is None or self.history_window <= 0:
                raise ValueError(
                    "temporal radial_reference_mode values require a positive history_window"
                )
            if self.radial_reference_mode == "rolling_median":
                if self.trim_fraction is not None or self.downward_update_rate is not None:
                    raise ValueError(
                        "rolling_median does not accept trim_fraction or downward_update_rate"
                    )
            elif self.radial_reference_mode == "asymmetric_rolling_median":
                if self.trim_fraction is not None:
                    raise ValueError("asymmetric_rolling_median does not accept trim_fraction")
                if self.downward_update_rate is None or not (0.0 < self.downward_update_rate <= 1.0):
                    raise ValueError(
                        "asymmetric_rolling_median requires downward_update_rate in (0, 1]"
                    )
                if self.temporal_reference_start_fraction <= 0.0:
                    raise ValueError(
                        "asymmetric_rolling_median requires temporal_reference_start_fraction > 0 "
                        "so the persistent reference can initialize from the final completed "
                        "instantaneous endpoint before the handoff"
                    )
                if self.pre_temporal_reference_mode != "instantaneous":
                    raise ValueError(
                        "asymmetric_rolling_median requires pre_temporal_reference_mode='instantaneous'"
                    )
            else:
                if self.downward_update_rate is not None:
                    raise ValueError(
                        "trimmed temporal radial_reference_mode values do not accept downward_update_rate"
                    )
                if self.trim_fraction is None or not (0.0 <= self.trim_fraction < 0.5):
                    raise ValueError(
                        "trimmed temporal radial_reference_mode values require trim_fraction in [0, 0.5)"
                    )
            self.required_history_length = int(self.history_window)

    @staticmethod
    def _parse_ellipse_profile_values(values, *, name):
        if values is None:
            return None
        try:
            parsed = tuple(float(value) for value in values)
        except TypeError as exc:
            raise ValueError(
                f"lens_light_arc_clump_suppression.{name} must be a numeric sequence"
            ) from exc
        if not parsed:
            raise ValueError(
                f"lens_light_arc_clump_suppression.{name} must not be empty"
            )
        if not all(math.isfinite(value) for value in parsed):
            raise ValueError(
                f"lens_light_arc_clump_suppression.{name} must contain only finite values"
            )
        return parsed

    def _validate_ellipse_isophote_profile(self):
        radii = self.ellipse_profile_radii_pixels
        axis_ratios = self.ellipse_profile_axis_ratios
        angles = self.ellipse_profile_position_angles_deg
        if radii is None or axis_ratios is None or angles is None:
            raise ValueError(
                "radial_geometry='elliptical_isophote_profile' requires "
                "ellipse_profile_radii_pixels, ellipse_profile_axis_ratios, and "
                "ellipse_profile_position_angles_deg"
            )
        if not (len(radii) == len(axis_ratios) == len(angles)):
            raise ValueError(
                "ellipse isophote profile radii, axis ratios, and position angles "
                "must have identical lengths"
            )
        if any(radius <= 0.0 for radius in radii):
            raise ValueError("ellipse_profile_radii_pixels must be strictly positive")
        if any(r1 <= r0 for r0, r1 in zip(radii[:-1], radii[1:])):
            raise ValueError("ellipse_profile_radii_pixels must be strictly increasing")
        if any(
            q < self.ellipse_min_axis_ratio or q > 1.0
            for q in axis_ratios
        ):
            raise ValueError(
                "ellipse_profile_axis_ratios must lie within "
                f"[{self.ellipse_min_axis_ratio}, 1]"
            )

        # A varying PA/q profile is useful only if consecutive control
        # isophotes are actually nested.  Crossed ellipses make radial-bin
        # membership ambiguous, so reject them rather than silently filling
        # gaps or double-counting pixels.
        covariances = [
            self._ellipse_covariance_numpy(radius, q, angle)
            for radius, q, angle in zip(radii, axis_ratios, angles)
        ]
        previous = np.zeros((2, 2), dtype=np.float64)
        for index, covariance in enumerate(covariances):
            delta = covariance - previous
            eigenvalues = np.linalg.eigvalsh(delta)
            scale = max(float(np.linalg.eigvalsh(covariance).max()), 1.0)
            if float(eigenvalues.min()) < -1.0e-10 * scale:
                raise ValueError(
                    "ellipse isophote profile control ellipses are not nested at "
                    f"index {index}; increase the outer control radius or reduce the "
                    "q/PA change"
                )
            previous = covariance

    @staticmethod
    def _ellipse_covariance_numpy(radius, axis_ratio, angle_degrees):
        theta = math.radians(float(angle_degrees))
        ct = math.cos(theta)
        st = math.sin(theta)
        rotation = np.asarray([[ct, st], [-st, ct]], dtype=np.float64)
        scales = np.diag(
            [float(radius) ** 2, (float(radius) * float(axis_ratio)) ** 2]
        )
        return rotation.T @ scales @ rotation

    def _smooth_sigma_pixels(self):
        return _resolve_pixels_or_arcsec(
            name="lens_light_arc_clump_suppression.smooth_sigma",
            pixels_value=self.smooth_sigma_pixels,
            arcsec_value=self.smooth_sigma_arcsec,
            pixel_scale=self.pixel_scale,
            default_pixels=3.0,
        )

    def _coerce_light(self, x, lens_light_image, amp_b):
        if lens_light_image is None:
            raise ValueError("lens_light_arc_clump_suppression requires lens_light_image")
        light = lens_light_image.to(dtype=x.dtype, device=x.device)
        if light.shape[-2:] != x.shape[-2:]:
            light = F.interpolate(light, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if light.shape[0] == 1 and x.shape[0] > 1:
            light = light.expand(x.shape[0], -1, -1, -1)
        elif light.shape[0] != x.shape[0]:
            raise ValueError(
                f"lens_light_image batch {light.shape[0]} is incompatible with image-plane batch {x.shape[0]}"
            )
        if light.shape[1] == 1 and x.shape[1] > 1:
            light = light.expand(-1, x.shape[1], -1, -1)
        elif light.shape[1] != x.shape[1]:
            raise ValueError(
                f"lens_light_image channels {light.shape[1]} are incompatible with image-plane channels {x.shape[1]}"
            )
        if self.use_amplitude_scaled_lens_light:
            light = self._scale_component(light, amp_b)
        return light

    def _coerce_baseline_reference_tensor(self, ref, light, *, label):
        ref = ref.to(dtype=light.dtype, device=light.device)
        if ref.ndim == 2:
            ref = ref.view(1, 1, ref.shape[0], ref.shape[1])
        elif ref.ndim == 3:
            ref = ref.unsqueeze(1)
        elif ref.ndim != 4:
            raise ValueError(
                f"lens_light_arc_clump_suppression {label} baseline reference must be "
                f"2D, 3D, or 4D, got {tuple(ref.shape)}"
            )
        if ref.shape[-2:] != light.shape[-2:]:
            ref = F.interpolate(ref, size=light.shape[-2:], mode="bilinear", align_corners=False)
        if ref.shape[0] == 1 and light.shape[0] > 1:
            ref = ref.expand(light.shape[0], -1, -1, -1)
        elif ref.shape[0] != light.shape[0]:
            raise ValueError(
                f"lens_light_arc_clump_suppression {label} baseline reference batch {ref.shape[0]} "
                f"is incompatible with light batch {light.shape[0]}"
            )
        if ref.shape[1] == 1 and light.shape[1] > 1:
            ref = ref.expand(-1, light.shape[1], -1, -1)
        elif ref.shape[1] != light.shape[1]:
            ref = ref.mean(dim=1, keepdim=True).expand(-1, light.shape[1], -1, -1)
        return ref

    def fixed_sigma_prior_reference_request(self):
        """Return the auxiliary prior-reference request owned by this baseline mode."""
        if self.baseline_reference != "fixed_sigma_prior_lens_light":
            return None
        return {
            "sigma": float(self.baseline_prior_sigma),
            "noise_scale": float(self.baseline_prior_noise_scale),
            "first_step_policy": self.baseline_prior_first_step_policy,
        }

    def _augment_fixed_prior_reference_diagnostics(self, light, *, reference_available=None):
        batch = int(light.shape[0])
        dtype = light.dtype
        device = light.device
        configured = self.baseline_reference == "fixed_sigma_prior_lens_light"
        if reference_available is None:
            reference_available = configured
        active = 1.0 if configured and bool(reference_available) else 0.0
        diagnostics = dict(getattr(self, "last_diagnostics", {}) or {})
        diagnostics.update(
            {
                "fixed_prior_reference_available": torch.full(
                    (batch,), active, dtype=dtype, device=device
                ),
                "fixed_prior_reference_sigma": torch.full(
                    (batch,),
                    float(self.baseline_prior_sigma) if active else 0.0,
                    dtype=dtype,
                    device=device,
                ),
                "fixed_prior_reference_noise_scale": torch.full(
                    (batch,),
                    float(self.baseline_prior_noise_scale) if active else 0.0,
                    dtype=dtype,
                    device=device,
                ),
            }
        )
        self.last_diagnostics = diagnostics

    def _baseline_reference_image(
        self,
        light,
        observation_image=None,
        source_image=None,
        amp_a=None,
        amp_b=None,
        target_mask=None,
        fixed_sigma_prior_lens_light_image=None,
        lens_light_reference_image=None,
    ):
        """Return the image used to estimate the radial baseline profile.

        The default uses the current rendered lens light.  ``measurement`` uses
        the measurement image as the profile reference.  ``measurement_minus_source``
        subtracts the current rendered lensed source before fitting the profile.
        ``measurement_minus_arc`` subtracts the rendered lensed source only inside
        the current target mask; use it only for controlled tests where arc-source
        subtraction is intentional.
        """
        source = self.baseline_reference
        if source in {"lens_light", "current_lens_light"}:
            return light
        if source == "fixed_sigma_prior_lens_light":
            if fixed_sigma_prior_lens_light_image is None:
                raise RuntimeError(
                    "lens_light_arc_clump_suppression baseline_reference="
                    "fixed_sigma_prior_lens_light requires the sampler-provided detached prior reference"
                )
            ref = self._coerce_baseline_reference_tensor(
                fixed_sigma_prior_lens_light_image,
                light,
                label="fixed_sigma_prior_lens_light_image",
            )
            if self.use_amplitude_scaled_lens_light:
                ref = self._scale_component(ref, amp_b)
            return ref.detach()
        if source == "lens_light_reference":
            if lens_light_reference_image is None:
                raise RuntimeError(
                    "lens_light_arc_clump_suppression baseline_reference=lens_light_reference "
                    "requires an explicitly configured full lens-light reference"
                )
            # Full-fit references are already amplitude-scaled physical images.
            # Never multiply them by amp_b again.
            return self._coerce_baseline_reference_tensor(
                lens_light_reference_image, light, label="lens_light_reference_image"
            ).detach()
        if observation_image is None:
            raise ValueError(
                "lens_light_arc_clump_suppression baseline_reference=measurement/observation "
                "or measurement-minus-source requires observation_image from the operator"
            )
        ref = self._coerce_baseline_reference_tensor(observation_image, light, label="observation")
        if source in {"observation", "measurement"}:
            return ref.clamp_min(0.0)
        if source_image is None:
            raise ValueError(
                "lens_light_arc_clump_suppression baseline_reference=measurement_minus_source/"
                "measurement_minus_arc requires source_image from the operator"
            )
        src = self._coerce_baseline_reference_tensor(source_image, light, label="source_image")
        src = self._scale_component(src, amp_a)
        if source in {"measurement_minus_arc", "measurement_subtracted_arc"}:
            if target_mask is None:
                raise ValueError(
                    "lens_light_arc_clump_suppression baseline_reference=measurement_minus_arc "
                    "requires the target mask"
                )
            arc = target_mask.to(dtype=light.dtype, device=light.device)
            if arc.shape[-2:] != light.shape[-2:]:
                arc = F.interpolate(arc, size=light.shape[-2:], mode="nearest")
            if arc.shape[0] == 1 and light.shape[0] > 1:
                arc = arc.expand(light.shape[0], -1, -1, -1)
            elif arc.shape[0] != light.shape[0]:
                raise ValueError(
                    f"measurement_minus_arc target mask batch {arc.shape[0]} is incompatible with light batch {light.shape[0]}"
                )
            if arc.shape[1] == 1 and light.shape[1] > 1:
                arc = arc.expand(-1, light.shape[1], -1, -1)
            elif arc.shape[1] != light.shape[1]:
                raise ValueError(
                    f"measurement_minus_arc target mask channels {arc.shape[1]} are incompatible with light channels {light.shape[1]}"
                )
            src = src * arc
        return (ref - src).clamp_min(0.0)

    def _baseline_mask(self, baseline_regularizer_mask, target_mask):
        if baseline_regularizer_mask is None:
            if self.mode == "gaussian_highpass":
                return target_mask
            raise ValueError(
                "lens_light_arc_clump_suppression requires baseline_regularizer_mask "
                "for mask_mean_excess and radial_bin_excess modes"
            )
        base = baseline_regularizer_mask.to(dtype=target_mask.dtype, device=target_mask.device)
        if base.shape[-2:] != target_mask.shape[-2:]:
            base = F.interpolate(base, size=target_mask.shape[-2:], mode="nearest")
        if base.shape[0] == 1 and target_mask.shape[0] > 1:
            base = base.expand(target_mask.shape[0], -1, -1, -1)
        elif base.shape[0] != target_mask.shape[0]:
            raise ValueError(
                f"baseline_regularizer_mask batch {base.shape[0]} is incompatible with target mask batch {target_mask.shape[0]}"
            )
        if base.shape[1] == 1 and target_mask.shape[1] > 1:
            base = base.expand(-1, target_mask.shape[1], -1, -1)
        elif base.shape[1] != target_mask.shape[1]:
            raise ValueError(
                f"baseline_regularizer_mask channels {base.shape[1]} are incompatible with target mask channels {target_mask.shape[1]}"
            )
        return base.clamp(0.0, 1.0)

    def _gaussian_blur(self, light):
        sigma = float(self._smooth_sigma_pixels())
        radius = max(int(math.ceil(3.0 * sigma)), 1)
        grid = torch.arange(-radius, radius + 1, dtype=light.dtype, device=light.device)
        kernel = torch.exp(-0.5 * (grid / sigma) ** 2)
        kernel = kernel / kernel.sum().clamp_min(self.eps)
        C = light.shape[1]
        kx = kernel.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        ky = kernel.view(1, 1, -1, 1).expand(C, 1, -1, 1)
        padded = F.pad(light, (radius, radius, 0, 0), mode="reflect")
        out = F.conv2d(padded, kx, groups=C)
        padded = F.pad(out, (0, 0, radius, radius), mode="reflect")
        out = F.conv2d(padded, ky, groups=C)
        return out

    def _mask_mean_baseline(self, light, base):
        den = self._sum_hw(base).clamp_min(self.eps)
        mean = self._sum_hw(light * base) / den
        return mean.view(mean.shape[0], mean.shape[1], 1, 1).expand_as(light)

    def _loss_from_residual(self, residual, loss_type):
        if loss_type == "l1":
            return residual
        if loss_type == "l2":
            return residual.pow(2)
        raise ValueError(f"unknown residual loss type {loss_type!r}")

    def _hole_loss_from_residual(self, hole, baseline_scale):
        loss_type = self.loss_type if self.hole_loss_type == "same" else self.hole_loss_type
        if loss_type in {"l1", "l2"}:
            return self._loss_from_residual(hole, loss_type)
        if loss_type == "sqrt":
            return torch.sqrt(hole.clamp_min(0.0) + self.hole_loss_eps) - math.sqrt(self.hole_loss_eps)

        baseline_den = torch.relu(baseline_scale.detach()).clamp_min(self.hole_relative_floor)
        rel_hole = hole.clamp_min(0.0) / baseline_den
        if loss_type == "relative_l1":
            return rel_hole
        if loss_type == "relative_l2":
            return rel_hole.pow(2)
        if loss_type == "relative_sqrt":
            return torch.sqrt(rel_hole + self.hole_loss_eps) - math.sqrt(self.hole_loss_eps)
        raise ValueError(f"unknown hole loss type {loss_type!r}")


    def set_diagnostic_output_dir(self, output_dir, diagnostic_id=None, diagnostic_key=None):
        self._diagnostic_output_dir = None if output_dir is None else str(output_dir)
        self._diagnostic_id = None if diagnostic_id is None else str(diagnostic_id)
        self._diagnostic_key = (
            self._diagnostic_id if diagnostic_key is None else str(diagnostic_key)
        )
        self._save_fixed_ellipse_diagnostic_if_ready()

    def set_diagnostic_sample_indices(self, sample_indices):
        self._diagnostic_sample_indices = (
            None if sample_indices is None else frozenset(int(v) for v in sample_indices)
        )

    def set_diagnostic_registry(self, registry):
        if registry is not None and not isinstance(registry, DiagnosticArtifactRegistry):
            raise TypeError("regularizer diagnostic registry must be DiagnosticArtifactRegistry or None")
        self._diagnostic_registry = registry
        self._save_fixed_ellipse_diagnostic_if_ready()

    def set_diagnostic_batch_context(self, *, batch_start=0):
        self._diagnostic_batch_start = int(batch_start)
        if self._diagnostic_batch_start < 0:
            raise ValueError("regularizer diagnostic batch_start must be non-negative")

    def set_diagnostic_context(self, *, data_name=None):
        self._diagnostic_data_name = None if data_name is None else str(data_name).strip()
        self._save_fixed_ellipse_diagnostic_if_ready()

    def _static_diagnostic_request(self, global_index):
        request = {
            "sample_index": int(global_index),
            "data_name": self._diagnostic_data_name,
        }
        if str(self._diagnostic_data_name or "").strip().lower() == "fits_observation":
            request["scope"] = "shared"
        return request

    def _store_ellipse_moments_diagnostic(self, ref, base, q, theta, cy, cx, target=None):
        if not (self.ellipse_save_diagnostic or self.mask_save_diagnostic):
            return
        try:
            target_cpu = None if target is None else target.detach().float().cpu()
            self._ellipse_moments_last_diagnostic = {
                "reference": ref.detach().float().cpu(),
                "baseline_mask": base.detach().float().cpu(),
                "target_mask": target_cpu,
                "q": q.detach().float().cpu(),
                "theta": theta.detach().float().cpu(),
                "center_y": cy.detach().float().cpu(),
                "center_x": cx.detach().float().cpu(),
                "central_exclusion_radius_pixels": self.diagnostic_central_exclusion_radius_pixels,
                "source": self.ellipse_moments_source,
                "radial_geometry": self.radial_geometry,
            }
        except Exception:
            self._ellipse_moments_last_diagnostic = None

    @staticmethod
    def _diagnostic_image_slice(tensor, batch_index, channel_index):
        if tensor.ndim == 4:
            b = min(batch_index, tensor.shape[0] - 1)
            c = min(channel_index, tensor.shape[1] - 1)
            return tensor[b, c].numpy()
        if tensor.ndim == 3:
            b = min(batch_index, tensor.shape[0] - 1)
            return tensor[b].numpy()
        return tensor.squeeze().numpy()

    @staticmethod
    def _diagnostic_scalar(tensor, batch_index, channel_index):
        if tensor.ndim >= 2 and tensor.shape[0] > batch_index and tensor.shape[1] > channel_index:
            return float(tensor[batch_index, channel_index].reshape(-1)[0].item())
        if tensor.ndim >= 1 and tensor.shape[0] > batch_index:
            return float(tensor[batch_index].reshape(-1)[0].item())
        return float(tensor.reshape(-1)[0].item())

    @staticmethod
    def _draw_central_exclusion_circle(ax, cx, cy, radius_pixels):
        if radius_pixels is None:
            return False
        radius = float(radius_pixels)
        if radius <= 0.0:
            return False
        import matplotlib.patches as patches
        circ = patches.Circle(
            (float(cx), float(cy)),
            radius,
            fill=False,
            edgecolor="magenta",
            linewidth=1.2,
            linestyle="--",
            alpha=0.95,
        )
        ax.add_patch(circ)
        return True

    def _save_single_ellipse_moments_diagnostic(self, out_dir, diag, *, batch_index=0, channel_index=0, suffix=""):
        import matplotlib.pyplot as plt
        import numpy as np

        ref = diag["reference"]
        base = diag["baseline_mask"]
        q = diag["q"]
        theta = diag["theta"]
        cy = diag["center_y"]
        cx = diag["center_x"]
        image = self._diagnostic_image_slice(ref, batch_index, channel_index)
        mask = self._diagnostic_image_slice(base, batch_index, channel_index)
        q0 = self._diagnostic_scalar(q, batch_index, channel_index)
        theta0 = self._diagnostic_scalar(theta, batch_index, channel_index)
        cy0 = self._diagnostic_scalar(cy, batch_index, channel_index)
        cx0 = self._diagnostic_scalar(cx, batch_index, channel_index)
        H, W = image.shape[-2:]
        radii = np.linspace(max(4.0, 0.10 * min(H, W)), 0.45 * min(H, W), 4)
        t = np.linspace(0.0, 2.0 * np.pi, 256)
        ct, st = np.cos(theta0), np.sin(theta0)
        fig, ax = plt.subplots(figsize=(6, 6))
        imshow_tensor(ax, image, cmap="gray")
        try:
            ax.contour(mask, levels=[0.5], colors="cyan", linewidths=1.0)
        except Exception:
            pass
        target_mask = diag.get("target_mask")
        if target_mask is not None:
            try:
                target = self._diagnostic_image_slice(target_mask, batch_index, channel_index)
                ax.contour(target, levels=[0.5], colors="yellow", linewidths=1.0)
            except Exception:
                pass
        for a in radii:
            xp = a * np.cos(t)
            yp = q0 * a * np.sin(t)
            x = cx0 + xp * ct - yp * st
            y = cy0 + xp * st + yp * ct
            ax.plot(x, y, color="white", linewidth=1.0, alpha=0.9)
        ax.scatter([cx0], [cy0], marker="+", color="lime", s=80)
        circle_radius = diag.get("central_exclusion_radius_pixels")
        circle_drawn = self._draw_central_exclusion_circle(ax, cx0, cy0, circle_radius)
        pa = theta0 * 180.0 / np.pi
        title_suffix = " magenta dashed=central exclusion" if circle_drawn else ""
        ax.set_title(
            f"{self.regularizer_name} {self._diagnostic_id or ''}{suffix}\n"
            f"source={diag['source']} q={q0:.3f} e={1.0-q0:.3f} PA={pa:.2f} deg "
            f"center=({cx0:.1f},{cy0:.1f}){title_suffix}"
        )
        ax.set_xlim(-0.5, W - 0.5)
        ax.set_ylim(H - 0.5, -0.5)
        ax.set_xticks([]); ax.set_yticks([])
        name = self._diagnostic_id or self.regularizer_name
        out_path = out_dir / f"ellipse_moments_{name}{suffix}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return str(out_path)

    def _save_single_mask_geometry_diagnostic(self, out_dir, diag, *, batch_index=0, channel_index=0, suffix=""):
        import matplotlib.pyplot as plt
        import numpy as np

        ref = diag["reference"]
        base = diag["baseline_mask"]
        target = diag.get("target_mask")
        if target is None:
            return None
        image = self._diagnostic_image_slice(ref, batch_index, channel_index)
        baseline_mask = self._diagnostic_image_slice(base, batch_index, channel_index)
        target_mask = self._diagnostic_image_slice(target, batch_index, channel_index)
        H, W = image.shape[-2:]
        cy0 = self._diagnostic_scalar(diag["center_y"], batch_index, channel_index)
        cx0 = self._diagnostic_scalar(diag["center_x"], batch_index, channel_index)
        circle_radius = diag.get("central_exclusion_radius_pixels")
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        panels = [
            (image, "reference", "gray"),
            (target_mask, "target mask", "gray"),
            (baseline_mask, "baseline mask", "gray"),
        ]
        for ax, (arr, title, cmap) in zip(axes, panels):
            imshow_tensor(ax, arr, cmap=cmap)
            ax.set_title(title)
            ax.set_xlim(-0.5, W - 0.5)
            ax.set_ylim(H - 0.5, -0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            self._draw_central_exclusion_circle(ax, cx0, cy0, circle_radius)
        try:
            axes[0].contour(baseline_mask, levels=[0.5], colors="cyan", linewidths=1.0)
        except Exception:
            pass
        try:
            axes[0].contour(target_mask, levels=[0.5], colors="yellow", linewidths=1.0)
        except Exception:
            pass
        name = self._diagnostic_id or self.regularizer_name
        circle_note = ", magenta dashed=central exclusion" if circle_radius is not None else ""
        fig.suptitle(
            f"{self.regularizer_name} {name}{suffix} mask geometry\n"
            f"yellow=target, cyan=baseline{circle_note}"
        )
        out_path = out_dir / f"mask_geometry_{name}{suffix}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return str(out_path)

    def save_ellipse_moments_diagnostic(self):
        if not (self.ellipse_save_diagnostic or self.mask_save_diagnostic):
            return None
        if self._diagnostic_output_dir is None or self._ellipse_moments_last_diagnostic is None:
            return None
        try:
            from pathlib import Path
            out_dir = Path(self._diagnostic_output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            diag = self._ellipse_moments_last_diagnostic
            ref = diag["reference"]
            batch_count = int(ref.shape[0]) if ref.ndim >= 3 else 1
            registry = self._diagnostic_registry
            if registry is None:
                registry = DiagnosticArtifactRegistry(out_dir.parent)
                self._diagnostic_registry = registry
            saved_paths = []
            diag_id = self._diagnostic_id or self.regularizer_name
            for batch_index in range(batch_count):
                global_index = int(self._diagnostic_batch_start) + batch_index
                selected = getattr(self, "_diagnostic_sample_indices", None)
                if selected is not None and global_index not in selected:
                    continue
                payload = {
                    "reference": ref[batch_index : batch_index + 1] if ref.ndim >= 3 else ref,
                    "baseline_mask": diag["baseline_mask"][batch_index : batch_index + 1],
                    "target_mask": None if diag.get("target_mask") is None else diag["target_mask"][batch_index : batch_index + 1],
                    "q": diag["q"][batch_index : batch_index + 1],
                    "theta": diag["theta"][batch_index : batch_index + 1],
                    "center_y": diag["center_y"][batch_index : batch_index + 1],
                    "center_x": diag["center_x"][batch_index : batch_index + 1],
                    "central_exclusion_radius_pixels": diag.get("central_exclusion_radius_pixels"),
                    "source": diag.get("source"),
                    "radial_geometry": diag.get("radial_geometry"),
                }
                fingerprint = fingerprint_payload(payload)
                request = self._static_diagnostic_request(global_index)
                if self.ellipse_save_diagnostic:
                    path, should_render = registry.reserve(
                        kind="regularizers/ellipse_geometry",
                        diagnostic_id=diag_id,
                        fingerprint=fingerprint,
                        request=request,
                        metadata={
                            "radial_geometry": str(diag.get("radial_geometry")),
                            "source": str(diag.get("source")),
                            "diag_key": str(getattr(self, "_diagnostic_key", diag_id) or diag_id),
                        },
                    )
                    if should_render:
                        rendered = self._save_single_ellipse_moments_diagnostic(
                            path.parent, diag, batch_index=batch_index, channel_index=0, suffix="__registry_tmp"
                        )
                        Path(rendered).replace(path)
                    saved_paths.append(str(path))
                if self.mask_save_diagnostic:
                    mask_fp = fingerprint_payload({"geometry": payload, "kind": "mask_geometry"})
                    path, should_render = registry.reserve(
                        kind="regularizers/mask_geometry",
                        diagnostic_id=diag_id,
                        fingerprint=mask_fp,
                        request=request,
                        metadata={
                            "radial_geometry": str(diag.get("radial_geometry")),
                            "source": str(diag.get("source")),
                            "diag_key": str(getattr(self, "_diagnostic_key", diag_id) or diag_id),
                        },
                    )
                    if should_render:
                        rendered = self._save_single_mask_geometry_diagnostic(
                            path.parent, diag, batch_index=batch_index, channel_index=0, suffix="__registry_tmp"
                        )
                        if rendered is not None:
                            Path(rendered).replace(path)
                    saved_paths.append(str(path))
            print(
                f"[{self.regularizer_name}:{diag_id}] registered measurement diagnostics "
                f"items={batch_count} files={len(saved_paths)}",
                flush=True,
            )
            return saved_paths
        except Exception as exc:
            print(f"[{self.regularizer_name}] failed to save ellipse diagnostic: {exc}", flush=True)
            return None

    def _save_fixed_ellipse_diagnostic_if_ready(self):
        """Persist fixed-reference ellipse diagnostics when their payload exists.

        The artifact registry deduplicates by the actual diagnostic payload, so
        this lifecycle is independent of observation/mock/replay mode and of
        sampler batch size.  Reconstruction-dependent ``current_lens_light``
        moments remain end-of-job diagnostics because their payload changes with
        the inferred state.
        """
        if self.ellipse_moments_source not in {"observation", "measurement", "host_lens_light"}:
            return None
        return self.save_ellipse_moments_diagnostic()


    def _coerce_ellipse_reference(self, light, base, lens_light_image=None, observation_image=None):
        source = self.ellipse_moments_source
        ref = None
        if source in {"observation", "measurement"}:
            ref = observation_image
            if ref is None:
                raise ValueError(
                    "radial_geometry='elliptical_moments' with ellipse_moments_source='observation' "
                    "requires observation_image from the operator"
                )
        elif source == "host_lens_light":
            ref = lens_light_image
            if ref is None:
                raise ValueError(
                    "radial_geometry='elliptical_moments' with "
                    "ellipse_moments_source='host_lens_light' requires the materialized "
                    "pre-injection host lens-light image"
                )
        elif source in {"lens_light_image", "lens_light", "current_lens_light"}:
            ref = lens_light_image if lens_light_image is not None else light
        if ref is None:
            ref = light
        ref = ref.to(dtype=light.dtype, device=light.device)
        if ref.ndim == 3:
            ref = ref[:, None]
        if ref.ndim != 4:
            raise ValueError(f"ellipse moments reference must be [B,C,H,W] or [B,H,W], got {tuple(ref.shape)}")
        if ref.shape[-2:] != light.shape[-2:]:
            ref = F.interpolate(ref, size=light.shape[-2:], mode="bilinear", align_corners=False)
        if ref.shape[0] == 1 and light.shape[0] > 1:
            ref = ref.expand(light.shape[0], -1, -1, -1)
        elif ref.shape[0] != light.shape[0]:
            raise ValueError(f"ellipse moments reference batch {ref.shape[0]} is incompatible with light batch {light.shape[0]}")
        if ref.shape[1] == 1 and light.shape[1] > 1:
            ref = ref.expand(-1, light.shape[1], -1, -1)
        elif ref.shape[1] != light.shape[1]:
            # Use a shared moment fit across bands when the observation/reference
            # has a different band count from the rendered lens-light branch.
            ref = ref.mean(dim=1, keepdim=True).expand(-1, light.shape[1], -1, -1)
        return ref

    def _fit_ellipse_moments(self, light, base, dx, dy, *, lens_light_image=None, observation_image=None):
        B, C, H, W = light.shape
        cache = self._ellipse_moments_cache
        if self.ellipse_moments_cache and cache is not None:
            q_cached, theta_cached, shape_cached, device_cached, dtype_cached = cache
            if shape_cached == (B, C, H, W) and str(device_cached) == str(light.device) and dtype_cached == light.dtype:
                return q_cached, theta_cached

        ref = self._coerce_ellipse_reference(light, base, lens_light_image=lens_light_image, observation_image=observation_image)
        w = torch.relu(ref) * base
        den = self._sum_hw(w).clamp_min(self.eps).view(B, C, 1, 1)
        dx_bc = dx.expand(B, C, H, W)
        dy_bc = dy.expand(B, C, H, W)
        cov_xx = self._sum_hw(w * dx_bc.pow(2)).view(B, C, 1, 1) / den
        cov_yy = self._sum_hw(w * dy_bc.pow(2)).view(B, C, 1, 1) / den
        cov_xy = self._sum_hw(w * dx_bc * dy_bc).view(B, C, 1, 1) / den
        delta = torch.sqrt((cov_xx - cov_yy).pow(2) + 4.0 * cov_xy.pow(2) + self.eps)
        lam_major = 0.5 * (cov_xx + cov_yy + delta).clamp_min(self.eps)
        lam_minor = 0.5 * (cov_xx + cov_yy - delta).clamp_min(self.eps)
        q = torch.sqrt(lam_minor / lam_major).clamp(min=self.ellipse_min_axis_ratio, max=1.0)
        theta = 0.5 * torch.atan2(2.0 * cov_xy, cov_xx - cov_yy)
        if self.ellipse_moments_cache:
            self._ellipse_moments_cache = (q.detach(), theta.detach(), (B, C, H, W), light.device, light.dtype)
            q, theta = self._ellipse_moments_cache[0], self._ellipse_moments_cache[1]
        self._ellipse_moments_fit_count += 1
        self._maybe_print_ellipse_moments(q, theta)
        return q, theta

    def _maybe_print_ellipse_moments(self, q, theta):
        if not self.ellipse_print_moments or self._ellipse_moments_printed:
            return
        try:
            q_np = q.detach().flatten().cpu().numpy()
            pa_np = (theta.detach().flatten().cpu().numpy() * 180.0 / math.pi)
            def pct(a, p):
                return float(np.nanpercentile(a, p)) if a.size else float("nan")
            diag_id = self._diagnostic_id or self.regularizer_name
            batch_count = int(q.shape[0]) if q.ndim >= 1 else 1
            print(
                f"[{self.regularizer_name}:{diag_id}] fitted elliptical_moments "
                f"source={self.ellipse_moments_source} cache={self.ellipse_moments_cache} "
                f"batch={batch_count}: "
                f"q median={pct(q_np,50):.4g} p16={pct(q_np,16):.4g} p84={pct(q_np,84):.4g}; "
                f"PA_deg median={pct(pa_np,50):.4g} p16={pct(pa_np,16):.4g} p84={pct(pa_np,84):.4g}",
                flush=True,
            )
            self._ellipse_moments_printed = True
        except Exception:
            # Diagnostics should never affect inference.
            self._ellipse_moments_printed = True

    def _radial_radius_map(
        self,
        light,
        base,
        *,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        observation_image=None,
        target=None,
        ellipse_profile_runtime=None,
    ):
        if self.radial_geometry in {"elliptical_isophote_profile", "elliptical_mge_profile"}:
            raise RuntimeError(
                "elliptical_isophote_profile radial coordinates are constructed "
                "together with their bin assignment in _radial_bin_geometry"
            )
        B, C, H, W = light.shape
        dtype, device = light.dtype, light.device
        cy, cx = self._center_yx(
            B,
            H,
            W,
            dtype,
            device,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
            context=f"{self.regularizer_name} center",
        )
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=dtype, device=device),
            torch.arange(W, dtype=dtype, device=device),
            indexing="ij",
        )
        dy = yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)
        dx = xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)
        if self.radial_geometry == "circular":
            return torch.sqrt(dy.pow(2) + dx.pow(2))

        if self.radial_geometry == "elliptical_manual":
            q = float(self.ellipse_axis_ratio)
            theta = math.radians(float(self.ellipse_position_angle_deg))
            ct = torch.as_tensor(math.cos(theta), dtype=dtype, device=device)
            st = torch.as_tensor(math.sin(theta), dtype=dtype, device=device)
            xp = dx * ct + dy * st
            yp = -dx * st + dy * ct
            return torch.sqrt(xp.pow(2) + (yp / max(q, self.ellipse_min_axis_ratio)).pow(2))

        # elliptical_moments: estimate one ellipse per batch/channel from an
        # explicit reference image and the baseline mask.  In observation mode
        # this should be ellipse_moments_source='observation', so the fit is
        # derived once from the masked observation image and then cached.
        q, theta = self._fit_ellipse_moments(
            light,
            base,
            dx,
            dy,
            lens_light_image=lens_light_image,
            observation_image=observation_image,
        )
        if self.ellipse_save_diagnostic or self.mask_save_diagnostic:
            ref = self._coerce_ellipse_reference(
                light,
                base,
                lens_light_image=lens_light_image,
                observation_image=observation_image,
            )
            self._store_ellipse_moments_diagnostic(ref, base, q, theta, cy, cx, target=target)
            self._save_fixed_ellipse_diagnostic_if_ready()
        ct = torch.cos(theta)
        st = torch.sin(theta)
        dx_bc = dx.expand(B, C, H, W)
        dy_bc = dy.expand(B, C, H, W)
        xp = dx_bc * ct + dy_bc * st
        yp = -dx_bc * st + dy_bc * ct
        return torch.sqrt(xp.pow(2) + (yp / q).pow(2))

    @staticmethod
    def _ellipse_profile_covariance_torch(radius, axis_ratio, angle_degrees, *, dtype, device):
        """Return ellipse covariance for canonical image-row position angle."""
        theta = math.radians(float(angle_degrees))
        ct = torch.as_tensor(math.cos(theta), dtype=dtype, device=device)
        st = torch.as_tensor(math.sin(theta), dtype=dtype, device=device)
        rotation = torch.stack(
            (
                torch.stack((ct, st)),
                torch.stack((-st, ct)),
            )
        )
        scales = torch.diag(
            torch.as_tensor(
                [
                    float(radius) ** 2,
                    (float(radius) * float(axis_ratio)) ** 2,
                ],
                dtype=dtype,
                device=device,
            )
        )
        return rotation.transpose(0, 1) @ scales @ rotation

    def _ellipse_profile_center_yx(
        self,
        light,
        *,
        ellipse_profile_runtime=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
    ):
        """Resolve the exact center used by the production ellipse profile.

        A prepared full-reference profile owns its fitted center.  Legacy/manual
        profiles without an explicit runtime center retain the configured center
        resolver.
        """
        B, _, H, W = light.shape
        dtype, device = light.dtype, light.device
        if ellipse_profile_runtime is not None and ellipse_profile_runtime.get("center_yx") is not None:
            center = torch.as_tensor(
                ellipse_profile_runtime["center_yx"], dtype=dtype, device=device
            )
            if center.ndim == 1:
                center = center.view(1, 2).expand(B, -1)
            if tuple(center.shape) != (B, 2) or not bool(torch.isfinite(center).all()):
                raise ValueError(
                    "runtime ellipse MGE profile center_yx must be a finite [B,2] tensor"
                )
            if bool(
                (center[:, 0] < 0.0).any()
                or (center[:, 0] > H - 1).any()
                or (center[:, 1] < 0.0).any()
                or (center[:, 1] > W - 1).any()
            ):
                raise ValueError(
                    "runtime ellipse MGE profile center_yx lies outside the current image grid"
                )
            return center[:, 0], center[:, 1]
        return self._center_yx(
            B,
            H,
            W,
            dtype,
            device,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
            context=f"{self.regularizer_name} center",
        )


    def _elliptical_isophote_profile_geometry(
        self,
        light,
        *,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        ellipse_profile_runtime=None,
    ):
        """Return a complete, unique radial-bin partition for varying ellipses.

        Each configured control point describes one centered ellipse through
        ``(semi-major radius, q, PA)``.  Consecutive control covariance
        matrices are required to be nested.  Between controls we interpolate
        the covariance matrix linearly in squared semi-major radius.  This
        preserves nesting, so every image pixel belongs to exactly one radial
        shell even when q and PA vary with radius.

        The fitted profile is held fixed beyond its last control radius.  The
        final outer ellipse is expanded only far enough to enclose the image;
        this guarantees full-pixel coverage without using outer pixels to fit
        the scientific q/PA profile.
        """
        B, C, H, W = light.shape
        dtype, device = light.dtype, light.device
        cy, cx = self._ellipse_profile_center_yx(
            light,
            ellipse_profile_runtime=ellipse_profile_runtime,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
        )

        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=dtype, device=device),
            torch.arange(W, dtype=dtype, device=device),
            indexing="ij",
        )
        dy = yy.view(1, H, W) - cy.view(B, 1, 1)
        dx = xx.view(1, H, W) - cx.view(B, 1, 1)
        coords = torch.stack((dx, dy), dim=-1)

        if ellipse_profile_runtime is None:
            radii_by_batch = [tuple(float(v) for v in self.ellipse_profile_radii_pixels)] * B
            qs_by_batch = [tuple(float(v) for v in self.ellipse_profile_axis_ratios)] * B
            pas_by_batch = [tuple(float(v) for v in self.ellipse_profile_position_angles_deg)] * B
        else:
            radii_raw = torch.as_tensor(ellipse_profile_runtime["radii_pixels"], dtype=dtype, device=device)
            qs_raw = torch.as_tensor(ellipse_profile_runtime["axis_ratios"], dtype=dtype, device=device)
            pas_raw = torch.as_tensor(ellipse_profile_runtime["position_angles_deg"], dtype=dtype, device=device)
            if radii_raw.ndim == 1:
                radii_raw = radii_raw.unsqueeze(0).expand(B, -1)
                qs_raw = qs_raw.unsqueeze(0).expand(B, -1)
                pas_raw = pas_raw.unsqueeze(0).expand(B, -1)
            if tuple(radii_raw.shape) != tuple(qs_raw.shape) or tuple(radii_raw.shape) != tuple(pas_raw.shape):
                raise ValueError("runtime ellipse MGE profile arrays must have matching [B,K] shapes")
            if int(radii_raw.shape[0]) != B or int(radii_raw.shape[1]) < 2:
                raise ValueError(f"runtime ellipse MGE profile must be [B,K>=2], got {tuple(radii_raw.shape)}")
            radii_by_batch = [tuple(float(v) for v in row.detach().cpu().tolist()) for row in radii_raw]
            qs_by_batch = [tuple(float(v) for v in row.detach().cpu().tolist()) for row in qs_raw]
            pas_by_batch = [tuple(float(v) for v in row.detach().cpu().tolist()) for row in pas_raw]

        # The outer scientific geometry is held fixed beyond the last control
        # point. Determine only the semi-major scale needed to enclose every
        # pixel for each batch centre. Runtime MGE profiles may differ per item.
        boundary_radii = []
        continuous_radii = []
        inverse_covariances = []
        non_nested_detected = []
        non_nested_fallback_used = []
        original_min_eigenvalues = []
        original_inner_radii = []
        original_outer_radii = []
        original_inner_qs = []
        original_outer_qs = []
        original_inner_pas = []
        original_outer_pas = []
        effective_qs = []
        effective_pas = []
        nesting_tolerance = -1.0e-7
        for b in range(B):
            radii = radii_by_batch[b]
            qs = qs_by_batch[b]
            pas = pas_by_batch[b]
            if any(r <= 0.0 for r in radii) or any(radii[i + 1] <= radii[i] for i in range(len(radii) - 1)):
                raise ValueError("runtime ellipse profile radii must be positive and strictly increasing")
            if any((q <= 0.0 or q > 1.0) for q in qs):
                raise ValueError("runtime ellipse profile axis ratios must lie in (0, 1]")

            original_control_covariances = [torch.zeros((2, 2), dtype=dtype, device=device)] + [
                self._ellipse_profile_covariance_torch(radius, q, pa, dtype=dtype, device=device)
                for radius, q, pa in zip(radii, qs, pas)
            ]
            original_min_eigenvalue = min(
                float(
                    torch.linalg.eigvalsh(
                        original_control_covariances[idx] - original_control_covariances[idx - 1]
                    ).min().detach().cpu()
                )
                for idx in range(1, len(original_control_covariances))
            )
            is_non_nested = original_min_eigenvalue < nesting_tolerance
            qs_effective = qs
            pas_effective = pas
            fallback_used = False
            if is_non_nested:
                if self.ellipse_mge_profile_non_nested_policy == "error":
                    raise ValueError("elliptical MGE profile contains crossing/non-nested control isophotes")
                if self.ellipse_mge_profile_non_nested_policy != "single_outer":
                    raise ValueError(
                        "unknown ellipse MGE non-nested policy "
                        f"{self.ellipse_mge_profile_non_nested_policy!r}"
                    )
                qs_effective = tuple(float(qs[-1]) for _ in qs)
                pas_effective = tuple(float(pas[-1]) for _ in pas)
                fallback_used = True

            control_covariances = [torch.zeros((2, 2), dtype=dtype, device=device)] + [
                self._ellipse_profile_covariance_torch(radius, q, pa, dtype=dtype, device=device)
                for radius, q, pa in zip(radii, qs_effective, pas_effective)
            ]
            control_radius_sq = [0.0] + [radius ** 2 for radius in radii]
            for idx in range(1, len(control_covariances)):
                delta = control_covariances[idx] - control_covariances[idx - 1]
                if float(torch.linalg.eigvalsh(delta).min().detach().cpu()) < nesting_tolerance:
                    raise ValueError(
                        "elliptical MGE profile non-nested fallback did not produce nested control isophotes"
                    )

            theta = math.radians(float(pas_effective[-1]))
            ct = torch.as_tensor(math.cos(theta), dtype=dtype, device=device)
            st = torch.as_tensor(math.sin(theta), dtype=dtype, device=device)
            xp = dx[b] * ct + dy[b] * st
            yp = -dx[b] * st + dy[b] * ct
            outer_rr = torch.sqrt(
                xp.pow(2)
                + (yp / max(float(qs_effective[-1]), self.ellipse_min_axis_ratio)).pow(2)
            )
            cover = max(float(outer_rr.max().detach().cpu()), float(radii[-1])) * (1.0 + 1.0e-6)
            boundaries = torch.linspace(cover / float(self.radial_bins), cover, int(self.radial_bins), dtype=dtype, device=device)
            covariances_b = []
            for radius_tensor in boundaries:
                radius = float(radius_tensor.detach().cpu())
                radius_sq = radius ** 2
                if radius <= radii[-1]:
                    upper = int(np.searchsorted(radii, radius, side="left")) + 1
                    upper = min(upper, len(control_covariances) - 1)
                    lower = upper - 1
                    lo_sq = control_radius_sq[lower]
                    hi_sq = control_radius_sq[upper]
                    alpha = 0.0 if hi_sq <= lo_sq else (radius_sq - lo_sq) / (hi_sq - lo_sq)
                    alpha = min(max(alpha, 0.0), 1.0)
                    covariance = (1.0 - alpha) * control_covariances[lower] + alpha * control_covariances[upper]
                else:
                    covariance = control_covariances[-1] * float(radius_sq / max(radii[-1] ** 2, self.eps))
                covariances_b.append(covariance)
            covariance_stack = torch.stack(covariances_b, dim=0)
            inverse_covariances.append(torch.linalg.inv(covariance_stack))
            boundary_radii.append(boundaries)
            if self.baseline_profile_evaluation == "continuous_linear":
                continuous_radii.append(self._continuous_isophote_radius(
                    coords[b], control_covariances, control_radius_sq, cover))

            non_nested_detected.append(1.0 if is_non_nested else 0.0)
            non_nested_fallback_used.append(1.0 if fallback_used else 0.0)
            original_min_eigenvalues.append(original_min_eigenvalue)
            original_inner_radii.append(float(radii[0]))
            original_outer_radii.append(float(radii[-1]))
            original_inner_qs.append(float(qs[0]))
            original_outer_qs.append(float(qs[-1]))
            original_inner_pas.append(float(pas[0]))
            original_outer_pas.append(float(pas[-1]))
            effective_qs.append(float(qs_effective[-1]))
            effective_pas.append(float(pas_effective[-1]))

        self._ellipse_profile_geometry_diagnostics = {
            "ellipse_profile_non_nested_detected": torch.as_tensor(
                non_nested_detected, dtype=dtype, device=device
            ),
            "ellipse_profile_non_nested_fallback_used": torch.as_tensor(
                non_nested_fallback_used, dtype=dtype, device=device
            ),
            "ellipse_profile_original_nesting_min_eigenvalue": torch.as_tensor(
                original_min_eigenvalues, dtype=dtype, device=device
            ),
            "ellipse_profile_original_inner_radius_pixels": torch.as_tensor(
                original_inner_radii, dtype=dtype, device=device
            ),
            "ellipse_profile_original_outer_radius_pixels": torch.as_tensor(
                original_outer_radii, dtype=dtype, device=device
            ),
            "ellipse_profile_original_inner_axis_ratio": torch.as_tensor(
                original_inner_qs, dtype=dtype, device=device
            ),
            "ellipse_profile_original_outer_axis_ratio": torch.as_tensor(
                original_outer_qs, dtype=dtype, device=device
            ),
            "ellipse_profile_original_inner_position_angle_deg": torch.as_tensor(
                original_inner_pas, dtype=dtype, device=device
            ),
            "ellipse_profile_original_outer_position_angle_deg": torch.as_tensor(
                original_outer_pas, dtype=dtype, device=device
            ),
            "ellipse_profile_effective_axis_ratio": torch.as_tensor(
                effective_qs, dtype=dtype, device=device
            ),
            "ellipse_profile_effective_position_angle_deg": torch.as_tensor(
                effective_pas, dtype=dtype, device=device
            ),
        }

        inverse_covariances = torch.stack(inverse_covariances, dim=0)
        boundary_radii = torch.stack(boundary_radii, dim=0)
        quadratic = torch.einsum(
            "bhwi,bnij,bhwj->bnhw",
            coords,
            inverse_covariances,
            coords,
        )
        inside = quadratic <= (1.0 + 1.0e-6)
        covered = inside.any(dim=1)
        if not bool(covered.all()):
            missing = int((~covered).sum().item())
            raise RuntimeError(
                "elliptical_isophote_profile failed to cover every image pixel; "
                f"missing={missing}"
            )

        # ``argmax`` gives the first enclosing boundary because True=1 and the
        # boundaries are nested from inner to outer.
        bin_index_2d = inside.to(dtype=torch.int64).argmax(dim=1)
        rr_upper = torch.gather(
            boundary_radii,
            1,
            bin_index_2d.flatten(1),
        ).view(B, H, W)
        rr = rr_upper[:, None].expand(B, C, H, W)
        if self.baseline_profile_evaluation == "continuous_linear":
            rr = torch.stack(continuous_radii)[:, None].expand(B, C, H, W)
            lower_edges = torch.cat((torch.zeros_like(boundary_radii[:, :1]),
                                     boundary_radii[:, :-1]), dim=-1)
            self._radial_profile_knots = (0.5 * (lower_edges + boundary_radii))[:, None].expand(B, C, -1)
        bin_index = bin_index_2d[:, None].expand(B, C, H, W)
        return rr, bin_index

    @staticmethod
    def _continuous_isophote_radius(coords, control_covariances, control_radius_sq, cover):
        """Invert the existing nested covariance family once per fixed geometry.

        Solve in squared semi-major radius, matching the control interpolation.
        Double precision keeps this setup calculation independent of the image
        brightness dtype; the returned radius retains the caller's dtype.
        """
        controls = torch.stack(control_covariances).to(dtype=torch.float64)
        knots = torch.as_tensor(control_radius_sq, dtype=torch.float64, device=coords.device)
        outer_sq = max(float(cover) ** 2, float(control_radius_sq[-1]))
        if outer_sq > float(control_radius_sq[-1]):
            controls = torch.cat((controls, controls[-1:] * (outer_sq / control_radius_sq[-1])))
            knots = torch.cat((knots, knots.new_tensor([outer_sq])))
        xy = coords.to(dtype=torch.float64)
        lo = torch.zeros_like(xy[..., 0]); hi = torch.full_like(lo, outer_sq)
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            upper = torch.searchsorted(knots, mid.contiguous()).clamp(1, knots.numel() - 1)
            lower = upper - 1
            alpha = (mid - knots[lower]) / (knots[upper] - knots[lower])
            cov = controls[lower] + alpha[..., None, None] * (controls[upper] - controls[lower])
            a, b, d = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
            determinant = (a * d - b * b).clamp_min(torch.finfo(torch.float64).tiny)
            quadratic = (d * xy[..., 0]**2 - 2*b*xy[..., 0]*xy[..., 1]
                         + a * xy[..., 1]**2) / determinant
            outside = quadratic > 1.0
            lo = torch.where(outside, mid, lo); hi = torch.where(outside, hi, mid)
        radius = torch.sqrt(0.5 * (lo + hi))
        radius = torch.where((xy == 0).all(dim=-1), torch.zeros_like(radius), radius)
        return radius.to(dtype=coords.dtype)

    def _radial_geometry_is_cacheable(self):
        """Return whether radial-bin geometry is fixed for this regularizer.

        The prepared two-anchor MGE profile is immutable for one sampling
        batch, so ``elliptical_mge_profile`` is cacheable as long as the cache
        signature also owns the exact runtime profile tensors.  Evolving
        lens-light moments remain intentionally uncached.
        """
        if self.radial_geometry == "elliptical_mge_profile":
            return True
        if self.center_mode not in {"image_center", "given_pixel"}:
            return False
        if self.radial_geometry in {
            "circular",
            "elliptical_manual",
            "elliptical_isophote_profile",
        }:
            return True
        return bool(
            self.radial_geometry == "elliptical_moments"
            and self.ellipse_moments_cache
            and self.ellipse_moments_source in {"observation", "measurement", "host_lens_light"}
        )

    @staticmethod
    def _ellipse_profile_runtime_signature(profile):
        if profile is None:
            return None
        if not isinstance(profile, dict):
            raise TypeError("ellipse_profile_runtime must be a mapping of prepared profile tensors")
        signature = []
        for key in ("radii_pixels", "axis_ratios", "position_angles_deg"):
            value = profile.get(key, None)
            if not torch.is_tensor(value):
                raise RuntimeError(f"ellipse_profile_runtime is missing tensor {key!r}")
            signature.append((
                key,
                int(value.data_ptr()),
                int(value.storage_offset()),
                tuple(value.shape),
                tuple(value.stride()),
                str(value.device),
                str(value.dtype),
            ))
        center = profile.get("center_yx", None)
        if center is not None:
            if not torch.is_tensor(center):
                raise RuntimeError("ellipse_profile_runtime center_yx must be a tensor when present")
            signature.append((
                "center_yx",
                int(center.data_ptr()),
                int(center.storage_offset()),
                tuple(center.shape),
                tuple(center.stride()),
                str(center.device),
                str(center.dtype),
            ))
        return tuple(signature)

    @staticmethod
    def _tensor_cache_signature(tensor):
        return (
            tuple(tensor.shape),
            str(tensor.device),
            str(tensor.dtype),
        )

    def _radial_bin_geometry(
        self,
        light,
        base,
        *,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        observation_image=None,
        target=None,
        ellipse_profile_runtime=None,
    ):
        """Return ``(radius_map, bin_index)`` with safe static caching."""
        signature = (
            self._tensor_cache_signature(light),
            self.baseline_profile_evaluation, int(self.radial_bins),
            self._ellipse_profile_runtime_signature(ellipse_profile_runtime)
            if self.radial_geometry == "elliptical_mge_profile"
            else None,
        )
        cache = self._radial_geometry_cache
        profile_owner_matches = (
            self.radial_geometry != "elliptical_mge_profile"
            or (
                cache is not None
                and cache.get("ellipse_profile_owner", None) is ellipse_profile_runtime
            )
        )
        if (
            self._radial_geometry_is_cacheable()
            and cache is not None
            and profile_owner_matches
            and cache.get("signature") == signature
        ):
            return cache["radius_map"], cache["bin_index"]

        B, C, H, W = light.shape
        if self.radial_geometry in {"elliptical_isophote_profile", "elliptical_mge_profile"}:
            if self.radial_geometry == "elliptical_mge_profile" and ellipse_profile_runtime is None:
                raise RuntimeError("elliptical_mge_profile requires a prepared runtime MGE profile")
            rr, bin_index = self._elliptical_isophote_profile_geometry(
                light,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_kappa_shape_hw=gt_kappa_shape_hw,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                gt_lens_light_shape_hw=gt_lens_light_shape_hw,
                kappa_phys=kappa_phys,
                lens_light_image=lens_light_image,
                ellipse_profile_runtime=ellipse_profile_runtime,
            )
        else:
            rr = self._radial_radius_map(
                light,
                base,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_kappa_shape_hw=gt_kappa_shape_hw,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                gt_lens_light_shape_hw=gt_lens_light_shape_hw,
                kappa_phys=kappa_phys,
                lens_light_image=lens_light_image,
                observation_image=observation_image,
                target=target,
            )
            if rr.shape[1] == 1 and C > 1:
                rr = rr.expand(B, C, H, W)
            elif rr.shape[1] != C:
                raise ValueError(f"radial radius channel count {rr.shape[1]} is incompatible with light channels {C}")

            max_r = rr.flatten(2).amax(dim=2).clamp_min(self.eps).view(B, C, 1, 1)
            scaled = torch.clamp(rr / max_r, 0.0, 1.0 - self.eps)
            bin_index = torch.floor(scaled * float(self.radial_bins)).long().clamp(0, self.radial_bins - 1)

        self._radial_evaluation_stencil = None
        if self.baseline_profile_evaluation == "continuous_linear":
            knots = self._radial_profile_knots.contiguous()
            radii = rr.flatten(2).contiguous()
            upper = torch.searchsorted(knots, radii).clamp(0, self.radial_bins - 1)
            lower = (upper - 1).clamp_min(0)
            left = torch.gather(knots, 2, lower); right = torch.gather(knots, 2, upper)
            alpha = ((radii-left) / (right-left).clamp_min(self.eps)).clamp(0, 1)
            offset = torch.arange(B*C, device=light.device).view(B,C,1) * self.radial_bins
            self._radial_evaluation_stencil = (
                (lower+offset).reshape_as(bin_index), (upper+offset).reshape_as(bin_index),
                alpha.reshape_as(rr).detach())
        if self._radial_geometry_is_cacheable():
            self._radial_geometry_cache = {
                "signature": signature,
                # Retain the prepared profile owner while the cache is live so
                # allocator pointer reuse cannot make a different profile look
                # identical to the cached tensor signature.
                "ellipse_profile_owner": (
                    ellipse_profile_runtime
                    if self.radial_geometry == "elliptical_mge_profile"
                    else None
                ),
                "radius_map": rr.detach(),
                "bin_index": bin_index.detach(),
            }
            # Packed masks reference the cached bin assignment and must be
            # rebuilt whenever the geometry cache changes.
            self._radial_packed_mask_cache.clear()
        return rr, bin_index

    def _packed_radial_mask(self, mask, bin_index, *, cache_name):
        """Return packed active-mask metadata for sparse radial operations.

        The mask is detached by construction.  Reusing packed indices makes
        the cost of radial means and target losses scale mainly with the active
        baseline/target pixels rather than with every image pixel and radial
        bin.  ``torch.equal`` is one full-mask comparison per call, replacing
        the previous Python/bin loop and repeated device synchronizations.
        """
        detached = mask.detach()
        detached_bins = bin_index.detach()
        signature = self._tensor_cache_signature(detached)
        bin_signature = self._tensor_cache_signature(detached_bins)
        cache = self._radial_packed_mask_cache.get(cache_name)
        if (
            cache is not None
            and cache.get("signature") == signature
            and cache.get("bin_signature") == bin_signature
            and torch.equal(detached, cache["mask"])
            and torch.equal(detached_bins, cache["bin_index"])
        ):
            return cache

        B, C, H, W = detached.shape
        pixels_per_channel = H * W
        flat_mask = detached.reshape(-1)
        positions = torch.nonzero(flat_mask > 0, as_tuple=False).flatten()
        if positions.numel() == 0:
            raise ValueError(
                f"lens_light_arc_clump_suppression {cache_name} mask contains no active pixels"
            )
        bc_index = torch.div(positions, pixels_per_channel, rounding_mode="floor")
        bins = bin_index.reshape(-1).index_select(0, positions)
        combined_bin = bc_index * int(self.radial_bins) + bins
        weights = flat_mask.index_select(0, positions)
        packed = {
            "signature": signature,
            "bin_signature": bin_signature,
            "mask": detached.clone(),
            "bin_index": detached_bins.clone(),
            "positions": positions,
            "bc_index": bc_index,
            "combined_bin": combined_bin,
            "weights": weights,
            "batch": B,
            "channels": C,
            "pixels_per_channel": pixels_per_channel,
        }
        self._radial_packed_mask_cache[cache_name] = packed
        return packed

    def _smooth_radial_profile(self, profile):
        sigma = float(self.baseline_smooth_sigma_bins)
        if sigma <= 0.0:
            return profile
        B, C, N = profile.shape
        if N <= 2:
            return profile
        radius = max(int(math.ceil(3.0 * sigma)), 1)
        radius = min(radius, max(N - 1, 1))
        grid = torch.arange(-radius, radius + 1, dtype=profile.dtype, device=profile.device)
        kernel = torch.exp(-0.5 * (grid / sigma) ** 2)
        kernel = kernel / kernel.sum().clamp_min(self.eps)
        x = profile.reshape(B * C, 1, N)
        if N > 1:
            x = F.pad(x, (radius, radius), mode="reflect")
        else:
            x = F.pad(x, (radius, radius), mode="replicate")
        out = F.conv1d(x, kernel.view(1, 1, -1))
        return out.view(B, C, N)

    def _project_radial_profile(self, profile):
        if self.baseline_monotonic_projection == "none":
            return profile
        if self.baseline_monotonic_projection == "reverse_cummax":
            return torch.flip(torch.cummax(torch.flip(profile, dims=[-1]), dim=-1).values, dims=[-1])
        raise ValueError(f"unknown monotonic projection {self.baseline_monotonic_projection!r}")

    def _profile_fit_mask_for_interp(self, base, rr, target):
        fit_mask = base > 0
        if self.baseline_fit_min_radius_pixels is not None:
            fit_mask = fit_mask & (rr >= float(self.baseline_fit_min_radius_pixels))
        if self.baseline_fit_max_radius_pixels is not None:
            fit_mask = fit_mask & (rr <= float(self.baseline_fit_max_radius_pixels))
        if target is not None:
            fit_mask = self._apply_baseline_fit_radius_exclusion(fit_mask, rr, target)
        return fit_mask.to(dtype=base.dtype)

    def _log_linear_interp_profile(self, profile, valid, rr):
        B, C, N = profile.shape
        out = profile.clone()
        max_r = rr.flatten(2).amax(dim=2).clamp_min(self.eps)
        bin_pos = torch.arange(N, dtype=profile.dtype, device=profile.device).view(1, 1, N)
        r_centers = (bin_pos + 0.5) * (max_r.view(B, C, 1) / float(max(N, 1)))
        floor = float(self.hole_relative_floor)
        for b in range(B):
            for c in range(C):
                valid_idx = torch.nonzero(valid[b, c], as_tuple=False).flatten()
                if int(valid_idx.numel()) == 0:
                    fill = profile[b, c].mean().clamp_min(0.0)
                    out[b, c] = fill.expand(N)
                    continue
                for j in range(N):
                    if bool(valid[b, c, j]):
                        continue
                    left = valid_idx[valid_idx < j]
                    right = valid_idx[valid_idx > j]
                    if int(left.numel()) and int(right.numel()):
                        il = int(left[-1].item())
                        ir = int(right[0].item())
                        rl = r_centers[b, c, il]
                        rrj = r_centers[b, c, ir]
                        alpha = ((r_centers[b, c, j] - rl) / (rrj - rl).clamp_min(self.eps)).clamp(0.0, 1.0)
                        yl = torch.log(profile[b, c, il].clamp_min(0.0) + floor)
                        yr = torch.log(profile[b, c, ir].clamp_min(0.0) + floor)
                        out[b, c, j] = torch.exp(yl + alpha * (yr - yl)) - floor
                    elif int(left.numel()):
                        out[b, c, j] = profile[b, c, int(left[-1].item())]
                    else:
                        out[b, c, j] = profile[b, c, int(right[0].item())]
        return out.clamp_min(0.0)

    def _log_linear_interp_baseline(self, light, base, rr, target, bin_index):
        fit_base = self._profile_fit_mask_for_interp(base, rr, target)
        profile, valid = self._radial_profile_from_bins(light, fit_base, bin_index)
        profile = self._log_linear_interp_profile(profile, valid, rr)
        profile = self._smooth_radial_profile(profile)
        profile = self._project_radial_profile(profile)
        return self._profile_to_image(profile, bin_index)

    def _apply_empty_bin_policy(self, profile, valid):
        """Fill explicitly permitted interior gaps in a radial mean profile.

        ``log_linear_interp`` assumes a smooth positive radial light profile and
        interpolates only bins bracketed by directly measured baseline bins.
        Leading/trailing gaps remain unsupported and therefore still fail when
        touched by a target mask.  The policy is explicit; ``error`` performs
        no filling.
        """
        if self.baseline_empty_bin_policy == "error":
            return profile, valid

        if self.baseline_empty_bin_policy != "log_linear_interp":
            raise ValueError(
                "unknown lens-light radial baseline empty-bin policy "
                f"{self.baseline_empty_bin_policy!r}"
            )

        bins = profile.shape[-1]
        index = torch.arange(bins, device=profile.device, dtype=torch.long)
        index = index.view(1, 1, bins).expand_as(valid)

        left_seed = torch.where(valid, index, torch.full_like(index, -1))
        left_index = torch.cummax(left_seed, dim=-1).values
        right_seed = torch.where(valid, index, torch.full_like(index, bins))
        right_index = torch.flip(
            torch.cummin(torch.flip(right_seed, dims=[-1]), dim=-1).values,
            dims=[-1],
        )

        fillable = (~valid) & (left_index >= 0) & (right_index < bins)
        safe_left = left_index.clamp(min=0, max=max(bins - 1, 0))
        safe_right = right_index.clamp(min=0, max=max(bins - 1, 0))
        left_value = torch.gather(profile, dim=2, index=safe_left)
        right_value = torch.gather(profile, dim=2, index=safe_right)
        denominator = (right_index - left_index).clamp_min(1).to(dtype=profile.dtype)
        alpha = (index - left_index).to(dtype=profile.dtype) / denominator

        floor = float(self.hole_relative_floor)
        left_log = torch.log(left_value.clamp_min(0.0) + floor)
        right_log = torch.log(right_value.clamp_min(0.0) + floor)
        interpolated = (
            torch.exp(left_log + alpha * (right_log - left_log)) - floor
        ).clamp_min(0.0)
        filled = torch.where(fillable, interpolated, profile)
        supported = valid | fillable
        return filled, supported

    def _radial_profile_from_bins(self, light, base, bin_index):
        B, C, H, W = light.shape
        dtype, device = light.dtype, light.device
        mode = self.baseline_profile_mode
        if mode == "monotonic_smoothed_quantile":
            statistic = "quantile"
        elif mode == "radial_bin_quantile":
            statistic = "quantile"
        else:
            statistic = "mean"

        if statistic == "mean":
            packed = self._packed_radial_mask(base, bin_index, cache_name="baseline")
            values = light.reshape(-1).index_select(0, packed["positions"])
            weights = packed["weights"].to(dtype=dtype, device=device)
            combined_bin = packed["combined_bin"]
            bc_index = packed["bc_index"]
            flat_profile_size = B * C * int(self.radial_bins)

            weighted_sum = torch.zeros(flat_profile_size, dtype=dtype, device=device)
            weight_sum = torch.zeros(flat_profile_size, dtype=dtype, device=device)
            weighted_sum.scatter_add_(0, combined_bin, values * weights)
            weight_sum.scatter_add_(0, combined_bin, weights)

            global_weighted_sum = torch.zeros(B * C, dtype=dtype, device=device)
            global_weight_sum = torch.zeros(B * C, dtype=dtype, device=device)
            global_weighted_sum.scatter_add_(0, bc_index, values * weights)
            global_weight_sum.scatter_add_(0, bc_index, weights)
            global_mean = global_weighted_sum / global_weight_sum.clamp_min(self.eps)

            valid_flat = weight_sum > 0
            if mode in {"radial_bin_mean", "log_linear_interp"}:
                # Empty mean-profile bins are not assigned a hidden global
                # fallback.  They are either rejected or filled by the
                # explicitly configured empty-bin policy.
                fallback = torch.zeros_like(weighted_sum)
            else:
                fallback = global_mean[:, None].expand(
                    B * C,
                    int(self.radial_bins),
                ).reshape(-1)
            profile_flat = torch.where(
                valid_flat,
                weighted_sum / weight_sum.clamp_min(self.eps),
                fallback,
            )
            profile = profile_flat.view(B, C, int(self.radial_bins))
            valid = valid_flat.view(B, C, int(self.radial_bins))
        else:
            # Quantiles are not reducible with scatter_add.  Keep the explicit
            # path for the less common quantile profile modes while the default
            # radial_bin_mean uses the vectorized sparse implementation above.
            global_mean = self._sum_hw(light * base) / self._sum_hw(base).clamp_min(self.eps)
            profile = torch.zeros((B, C, self.radial_bins), dtype=dtype, device=device)
            valid = torch.zeros((B, C, self.radial_bins), dtype=torch.bool, device=device)
            for b in range(B):
                for c in range(C):
                    fallback = global_mean[b, c]
                    for ibin in range(self.radial_bins):
                        selected = (bin_index[b, c] == ibin) & (base[b, c] > 0)
                        if bool(selected.any()):
                            vals = light[b, c][selected]
                            profile[b, c, ibin] = torch.quantile(vals, self.baseline_quantile)
                            valid[b, c, ibin] = True
                        else:
                            profile[b, c, ibin] = fallback
        if mode == "monotonic_smoothed_quantile":
            profile = self._smooth_radial_profile(profile)
            profile = self._project_radial_profile(profile)
        return profile, valid

    def _profile_to_image(self, profile, bin_index):
        B, C, H, W = bin_index.shape
        gather_idx = bin_index.view(B, C, H * W)
        img = torch.gather(profile, dim=2, index=gather_idx)
        return img.view(B, C, H, W)

    def _evaluate_radial_profile(self, profile, supported, bin_index, positions):
        """Evaluate the selected baseline at packed target positions.

        Never bridge unsupported knots. At a supported endpoint shell the
        nearest supported knot is held constant over its remaining half-shell.
        No profile values or autograd graphs are cached here.
        """
        bins = bin_index.reshape(-1).index_select(0, positions)
        bc = torch.div(positions, bin_index.shape[-2] * bin_index.shape[-1], rounding_mode="floor")
        own = bc * self.radial_bins + bins
        if not bool(supported.reshape(-1)[own].all()):
            raise ValueError("radial baseline evaluation touches an unsupported target shell")
        if self.baseline_profile_evaluation == "bin_constant":
            return profile.reshape(-1)[own]
        if self._radial_evaluation_stencil is None:
            raise RuntimeError("continuous radial evaluation requires prepared geometry")
        lower, upper, alpha = (v.reshape(-1).index_select(0, positions)
                               for v in self._radial_evaluation_stencil)
        valid = supported.reshape(-1)
        # Only supported coverage endpoints permit one-sided constant extension.
        support = supported.reshape(-1, self.radial_bins)
        indices = torch.arange(self.radial_bins, device=profile.device)[None].expand_as(support)
        first = torch.where(support, indices, self.radial_bins).amin(dim=-1)
        last = torch.where(support, indices, -1).amax(dim=-1)
        lower = torch.where((bins == first[bc]) & ~valid[lower], own, lower)
        upper = torch.where((bins == last[bc]) & ~valid[upper], own, upper)
        if not bool((valid[lower] & valid[upper]).all()):
            raise ValueError("continuous radial baseline has an unsupported interpolation bracket")
        values = profile.reshape(-1)
        return (1-alpha)*values[lower] + alpha*values[upper]

    @staticmethod
    def _parse_baseline_fit_exclude_radius_ranges(ranges):
        if ranges is None:
            return []
        parsed = []
        for item in ranges:
            try:
                pair = list(item)
            except TypeError as exc:
                raise ValueError(
                    "lens_light_arc_clump_suppression.baseline_fit_exclude_radius_ranges_pixels "
                    "must be a list of [r_min, r_max] pairs"
                ) from exc
            if len(pair) != 2:
                raise ValueError(
                    "lens_light_arc_clump_suppression.baseline_fit_exclude_radius_ranges_pixels "
                    "must be a list of [r_min, r_max] pairs"
                )
            r_min = float(pair[0])
            r_max = float(pair[1])
            if r_min < 0.0 or r_max <= r_min:
                raise ValueError(
                    "lens_light_arc_clump_suppression.baseline_fit_exclude_radius_ranges_pixels entries "
                    "must satisfy 0 <= r_min < r_max"
                )
            parsed.append((r_min, r_max))
        return parsed

    def _apply_baseline_fit_radius_exclusion(self, fit_mask, rr, target):
        mode = self.baseline_fit_exclude_radius_mode
        if mode == "none":
            return fit_mask
        if mode == "manual":
            keep = torch.ones_like(fit_mask, dtype=torch.bool)
            for r_min, r_max in self.baseline_fit_exclude_radius_ranges_pixels:
                keep = keep & ~((rr >= r_min) & (rr <= r_max))
            return fit_mask & keep

        # target_mask_extent: exclude the radial footprint of the loss target from
        # the power-law fit only. The target loss mask and final profile
        # evaluation are unchanged. Radii have already been computed with the
        # regularizer's configured center and radial geometry.
        margin = float(self.baseline_fit_exclude_target_mask_margin_pixels)
        out = fit_mask.clone()
        B, C = fit_mask.shape[:2]
        for b in range(B):
            for c in range(C):
                target_bc = target[b, c] > 0
                if not bool(target_bc.any()):
                    continue
                rr_target = rr[b, c][target_bc]
                r_min = max(float(rr_target.min().item()) - margin, 0.0)
                r_max = float(rr_target.max().item()) + margin
                out[b, c] = out[b, c] & ~((rr[b, c] >= r_min) & (rr[b, c] <= r_max))
        return out

    def _log_powerlaw_baseline(self, light, base, rr, target):
        B, C, H, W = light.shape
        dtype, device = light.dtype, light.device
        xlog = torch.log(rr + float(self.baseline_fit_r0_pixels))
        ylog = torch.log(torch.relu(light) + self.hole_relative_floor)
        fit_mask = base > 0
        if self.baseline_fit_min_radius_pixels is not None:
            fit_mask = fit_mask & (rr >= float(self.baseline_fit_min_radius_pixels))
        if self.baseline_fit_max_radius_pixels is not None:
            fit_mask = fit_mask & (rr <= float(self.baseline_fit_max_radius_pixels))
        fit_mask = self._apply_baseline_fit_radius_exclusion(fit_mask, rr, target)
        baseline = torch.zeros_like(light)
        fallback_profile, _ = self._radial_profile_from_bins(
            light,
            base,
            torch.floor(
                torch.clamp(rr / rr.flatten(2).amax(dim=2).view(B, C, 1, 1).clamp_min(self.eps), 0.0, 1.0 - self.eps)
                * float(self.radial_bins)
            ).long().clamp(0, self.radial_bins - 1),
        )
        fallback = self._profile_to_image(
            self._project_radial_profile(self._smooth_radial_profile(fallback_profile)),
            torch.floor(
                torch.clamp(rr / rr.flatten(2).amax(dim=2).view(B, C, 1, 1).clamp_min(self.eps), 0.0, 1.0 - self.eps)
                * float(self.radial_bins)
            ).long().clamp(0, self.radial_bins - 1),
        )
        for b in range(B):
            for c in range(C):
                m = fit_mask[b, c]
                if int(m.sum().item()) < 4:
                    baseline[b, c] = fallback[b, c]
                    continue
                xb = xlog[b, c][m]
                yb = ylog[b, c][m]
                wb = base[b, c][m].clamp_min(0.0)
                sw = wb.sum().clamp_min(self.eps)
                mx = (wb * xb).sum() / sw
                my = (wb * yb).sum() / sw
                vx = (wb * (xb - mx).pow(2)).sum().clamp_min(self.eps)
                slope = ((wb * (xb - mx) * (yb - my)).sum() / vx).clamp_max(0.0)
                intercept = my - slope * mx
                baseline[b, c] = torch.exp(intercept + slope * xlog[b, c]) - self.hole_relative_floor
        return baseline.clamp_min(0.0)

    def _radial_bin_baseline(
        self,
        light,
        base,
        *,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        observation_image=None,
        target=None,
        ellipse_profile_runtime=None,
    ):
        rr, bin_index = self._radial_bin_geometry(
            light,
            base,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
            observation_image=observation_image,
            target=target,
            ellipse_profile_runtime=ellipse_profile_runtime,
        )
        if self.baseline_profile_mode == "log_powerlaw_fit":
            if target is None:
                raise ValueError(
                    "lens_light_arc_clump_suppression requires target mask for log_powerlaw_fit baseline exclusion"
                )
            return self._log_powerlaw_baseline(light, base, rr, target)
        if self.baseline_profile_mode == "log_linear_interp":
            if target is None:
                raise ValueError(
                    "lens_light_arc_clump_suppression requires target mask for log_linear_interp baseline exclusion"
                )
            return self._log_linear_interp_baseline(light, base, rr, target, bin_index)
        profile, valid_bins = self._radial_profile_from_bins(light, base, bin_index)
        profile, _supported_bins = self._apply_empty_bin_policy(profile, valid_bins)
        return self._profile_to_image(profile, bin_index)

    @staticmethod
    def _scatter_sum_by_bc(values, bc_index, batch_channels):
        out = torch.zeros(batch_channels, dtype=values.dtype, device=values.device)
        out.scatter_add_(0, bc_index, values)
        return out

    @staticmethod
    def _tensor_workspace_identity(tensor):
        return (
            int(tensor.data_ptr()),
            int(tensor.storage_offset()),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            str(tensor.device),
            str(tensor.dtype),
        )

    def _shared_baseline_configuration(self):
        """Return the exact profile configuration required for workspace reuse."""
        return (
            self.baseline_profile_mode,
            self.baseline_reference,
            float(self.baseline_prior_sigma),
            float(self.baseline_prior_noise_scale),
            self.baseline_empty_bin_policy,
            self.baseline_profile_evaluation,
            int(self.radial_bins),
            self.radial_geometry,
            self.center_mode,
            self.center_x,
            self.center_y,
            self.center_search_radius_pixels,
            self.center_search_radius_arcsec,
            self.ellipse_axis_ratio,
            float(self.ellipse_position_angle_deg),
            float(self.ellipse_min_axis_ratio),
            self.ellipse_profile_radii_pixels,
            self.ellipse_profile_axis_ratios,
            self.ellipse_profile_position_angles_deg,
            self.ellipse_mge_profile_inner_radius_pixels,
            self.ellipse_mge_profile_num_gaussians,
            self.ellipse_mge_profile_sigma_min_pixels,
            self.ellipse_mge_profile_sigma_max_pixels,
            self.ellipse_mge_profile_center_half_width_pixels,
            self.ellipse_mge_profile_axis_ratio_min,
            bool(self.ellipse_mge_profile_cache),
            self.ellipse_mge_profile_non_nested_policy,
            self.ellipse_moments_source,
            bool(self.ellipse_moments_cache),
            float(self.baseline_quantile),
            float(self.baseline_smooth_sigma_bins),
            self.baseline_monotonic_projection,
            bool(self.detach_baseline),
        )

    def _radial_profile_for_call(
        self,
        baseline_reference,
        base,
        bin_index,
        *,
        radial_baseline_workspace=None,
        baseline_regularizer_mask_identity=None,
    ):
        """Compute or reuse one full-field radial profile within one loss call.

        Reuse is explicit through ``shared_baseline_profile_id``.  Entries are
        graph-local because the operator creates a fresh workspace for every
        aggregate regularizer evaluation.  A group mismatch raises; it never
        falls back to an independently computed profile under the same group.
        """
        group = self.shared_baseline_profile_id
        if group is None:
            profile, valid_bins = self._radial_profile_from_bins(
                baseline_reference,
                base,
                bin_index,
            )
            return self._apply_empty_bin_policy(profile, valid_bins)
        if self.baseline_profile_mode != "radial_bin_mean":
            raise ValueError(
                "shared_baseline_profile_id is supported only with "
                "baseline_profile_mode='radial_bin_mean'"
            )
        if radial_baseline_workspace is None:
            raise ValueError(
                "shared_baseline_profile_id requires the operator radial baseline workspace"
            )
        if baseline_regularizer_mask_identity is None:
            raise ValueError(
                "shared_baseline_profile_id requires a baseline mask identity"
            )

        workspace_key = (
            str(group),
            self._tensor_workspace_identity(baseline_reference),
            baseline_regularizer_mask_identity,
        )
        configuration = self._shared_baseline_configuration()
        entry = radial_baseline_workspace.get(workspace_key)
        if entry is None:
            profile, valid_bins = self._radial_profile_from_bins(
                baseline_reference,
                base,
                bin_index,
            )
            profile, valid_bins = self._apply_empty_bin_policy(profile, valid_bins)
            radial_baseline_workspace[workspace_key] = {
                "configuration": configuration,
                "baseline_mask": base.detach().clone(),
                "bin_index": bin_index.detach().clone(),
                "profile": profile,
                "valid_bins": valid_bins,
            }
            return profile, valid_bins

        if entry["configuration"] != configuration:
            raise ValueError(
                f"shared radial baseline profile group {group!r} has incompatible "
                "regularizer profile configuration"
            )
        if not torch.equal(base.detach(), entry["baseline_mask"]):
            raise ValueError(
                f"shared radial baseline profile group {group!r} received different "
                "baseline masks"
            )
        if not torch.equal(bin_index.detach(), entry["bin_index"]):
            raise ValueError(
                f"shared radial baseline profile group {group!r} received different "
                "radial-bin geometry"
            )
        return entry["profile"], entry["valid_bins"]

    @staticmethod
    def _median_stack(values):
        ordered = torch.sort(values, dim=0).values
        n = int(ordered.shape[0])
        if n <= 0:
            raise ValueError("cannot take a temporal median over an empty stack")
        if n % 2:
            return ordered[n // 2]
        return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])

    @staticmethod
    def _median_1d(values):
        ordered = torch.sort(values.reshape(-1)).values
        n = int(ordered.numel())
        if n <= 0:
            raise ValueError("cannot take a temporal median over an empty vector")
        if n % 2:
            return ordered[n // 2]
        return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])

    @staticmethod
    def _outer_fraction(outer_iter, total_outer_steps):
        if outer_iter is None or total_outer_steps is None:
            raise RuntimeError(
                "temporal lens-light radial references require authoritative outer-iteration context"
            )
        step = int(outer_iter)
        total = int(total_outer_steps)
        if total <= 0 or step < 0 or step >= total:
            raise RuntimeError(
                f"invalid temporal regularizer outer context step={step} total_outer_steps={total}"
            )
        # Match the sampler's DAPS normalized-fraction convention: step / N.
        return float(step) / float(total)

    def _coerce_history_lens_light(self, hist_light, base):
        if not torch.is_tensor(hist_light):
            raise RuntimeError("temporal regularizer history is missing tensor lens_light_image")
        hist_light = hist_light.detach().to(dtype=base.dtype, device=base.device)
        if hist_light.shape == base.shape:
            return hist_light
        if (
            hist_light.ndim == 4
            and hist_light.shape[0] == base.shape[0]
            and hist_light.shape[1] == 1
            and base.shape[1] > 1
            and hist_light.shape[-2:] == base.shape[-2:]
        ):
            return hist_light.expand(-1, base.shape[1], -1, -1)
        raise RuntimeError(
            "temporal lens-light history shape does not match the current image-plane geometry: "
            f"history={tuple(hist_light.shape)} current={tuple(base.shape)}"
        )

    def _eligible_temporal_history(self, history, *, total_outer_steps):
        selected = []
        total = int(total_outer_steps)
        for item in list(history or []):
            if not isinstance(item, dict):
                raise RuntimeError("temporal regularizer history entries must be mappings")
            if str(item.get("stage", "")).lower() != "daps":
                continue
            outer = int(item.get("outer_iter", -1))
            if outer < 0:
                raise RuntimeError("temporal regularizer history entry is missing outer_iter")
            if float(outer) / float(total) + 1.0e-12 < self.temporal_history_start_fraction:
                continue
            selected.append(item)
        if self.history_window is not None and len(selected) > self.history_window:
            selected = selected[-self.history_window :]
        return selected

    def _history_profile_stack(self, selected, base, bin_index):
        profiles = []
        valid_reference = None
        for item in selected:
            hist_light = self._coerce_history_lens_light(item.get("lens_light_image", None), base)
            profile, valid = self._radial_profile_from_bins(hist_light, base, bin_index)
            profile, valid = self._apply_empty_bin_policy(profile, valid)
            if valid_reference is None:
                valid_reference = valid.detach()
            elif not torch.equal(valid_reference, valid.detach()):
                raise RuntimeError(
                    "temporal lens-light radial support changed across completed DAPS endpoints"
                )
            profiles.append(profile.detach())
        if not profiles:
            return None
        return torch.stack(profiles, dim=0)

    def _whole_profile_trimmed_mean(self, profiles):
        n_hist, batch, channels, _bins = profiles.shape
        provisional = self._median_stack(profiles)
        reject = int(math.floor(float(self.trim_fraction) * n_hist))
        out = torch.empty_like(provisional)
        for b in range(batch):
            for c in range(channels):
                center = provisional[b, c]
                center_good = torch.isfinite(center) & (center > self.eps)
                if not bool(center_good.any()):
                    raise RuntimeError(
                        "whole-profile temporal reference has no positive finite radial bins"
                    )
                center_scale = self._median_1d(center[center_good]).clamp_min(self.eps)
                center_log = torch.log((center / center_scale).clamp_min(self.eps))
                scores = []
                for t in range(n_hist):
                    prof = profiles[t, b, c]
                    good = center_good & torch.isfinite(prof) & (prof > self.eps)
                    if not bool(good.any()):
                        scores.append(torch.full((), float("inf"), dtype=prof.dtype, device=prof.device))
                        continue
                    scale = self._median_1d(prof[good]).clamp_min(self.eps)
                    log_prof = torch.log((prof / scale).clamp_min(self.eps))
                    scores.append(self._median_1d(torch.abs(log_prof[good] - center_log[good])))
                score_tensor = torch.stack(scores)
                keep_count = n_hist - reject
                if keep_count <= 0:
                    raise RuntimeError("whole-profile temporal trimming rejected every history profile")
                keep = torch.argsort(score_tensor, stable=True)[:keep_count]
                out[b, c] = profiles.index_select(0, keep)[:, b, c].mean(dim=0)
        return out, n_hist - reject, reject

    def _aggregate_temporal_profiles(self, profiles):
        n_hist = int(profiles.shape[0])
        if self.radial_reference_mode in {"rolling_median", "asymmetric_rolling_median"}:
            return self._median_stack(profiles), n_hist, 0
        if self.radial_reference_mode == "rolling_trimmed_mean":
            trim = int(math.floor(float(self.trim_fraction) * n_hist))
            ordered = torch.sort(profiles, dim=0).values
            if trim > 0:
                retained = ordered[trim : n_hist - trim]
            else:
                retained = ordered
            if int(retained.shape[0]) <= 0:
                raise RuntimeError("per-radius temporal trimming rejected every history value")
            return retained.mean(dim=0), int(retained.shape[0]), int(2 * trim)
        if self.radial_reference_mode == "rolling_profile_trimmed_mean":
            return self._whole_profile_trimmed_mean(profiles)
        raise RuntimeError(f"unsupported temporal radial reference mode {self.radial_reference_mode!r}")

    @staticmethod
    def _per_batch_temporal_quantile(values, q):
        flat = values.reshape(values.shape[0], -1)
        return torch.quantile(flat, float(q), dim=1)

    def _asymmetric_reference_update(
        self,
        profiles,
        *,
        selected,
        regularizer_temporal_state_token,
        regularizer_outer_iter,
        regularizer_outer_total,
    ):
        """Return one persistent asymmetric reference for the current DAPS outer step.

        The handoff reference is the *last completed likelihood endpoint* from
        the instantaneous phase.  Subsequent outer iterations compare the
        causal rolling-median candidate with the previous persistent reference:
        upward moves are accepted immediately while downward moves are damped by
        ``downward_update_rate``.  State changes once per outer iteration only;
        repeated inner-MCMC calls read the cached result.
        """
        if regularizer_temporal_state_token is None:
            raise RuntimeError(
                "asymmetric_rolling_median requires an authoritative regularizer_temporal_state_token"
            )
        token = int(regularizer_temporal_state_token)
        outer = int(regularizer_outer_iter)
        total = int(regularizer_outer_total)
        start_outer = int(math.ceil(self.temporal_reference_start_fraction * total - 1.0e-12))

        if self._asymmetric_reference_state_token != token:
            self._asymmetric_reference_state = None
            self._asymmetric_reference_state_token = token
            self._asymmetric_reference_outer_iter = None

        latest_outer = int(selected[-1]["outer_iter"])
        if latest_outer != outer - 1:
            raise RuntimeError(
                "asymmetric_rolling_median requires the latest completed DAPS endpoint "
                f"to be outer_iter={outer - 1}, got {latest_outer}"
            )

        zero = torch.zeros(profiles.shape[1], dtype=profiles.dtype, device=profiles.device)
        if self._asymmetric_reference_state is None:
            if outer != start_outer:
                raise RuntimeError(
                    "asymmetric_rolling_median persistent state must initialize exactly at "
                    f"the temporal handoff outer_iter={start_outer}, got {outer}"
                )
            # The final completed endpoint of the instantaneous phase is the
            # causal handoff reference.  We deliberately do not initialize from
            # a median of already-contaminated history.
            reference = profiles[-1].detach()
            self._asymmetric_reference_state = reference
            self._asymmetric_reference_outer_iter = outer
            extra = {
                "asymmetric_reference_initialized": torch.ones_like(zero),
                "asymmetric_upward_bin_fraction": zero.clone(),
                "asymmetric_downward_bin_fraction": zero.clone(),
                "asymmetric_downward_gap_p50": zero.clone(),
                "asymmetric_downward_gap_p90": zero.clone(),
                "asymmetric_downward_update_p50": zero.clone(),
                "asymmetric_downward_update_p90": zero.clone(),
                "asymmetric_candidate_vs_reference_rms": zero.clone(),
                "asymmetric_downward_update_rate": torch.full_like(
                    zero, float(self.downward_update_rate)
                ),
            }
            return reference, 1, 1, 0, extra

        previous_outer = int(self._asymmetric_reference_outer_iter)
        if outer == previous_outer:
            raise RuntimeError(
                "asymmetric_rolling_median attempted to update persistent state twice "
                f"for outer_iter={outer}; repeated inner calls must use the outer cache"
            )
        if outer != previous_outer + 1:
            raise RuntimeError(
                "asymmetric_rolling_median outer iterations must be processed consecutively: "
                f"previous={previous_outer}, current={outer}"
            )

        candidate = self._median_stack(profiles).detach()
        previous = self._asymmetric_reference_state.to(
            dtype=candidate.dtype, device=candidate.device
        )
        delta = candidate - previous
        upward_or_equal = delta >= 0
        upward = delta > 0
        downward = delta < 0
        downward_gap = torch.relu(-delta)
        eta = float(self.downward_update_rate)
        reference = torch.where(
            upward_or_equal,
            candidate,
            previous + eta * delta,
        ).detach()

        flat_up = upward.reshape(upward.shape[0], -1).to(dtype=candidate.dtype)
        flat_down = downward.reshape(downward.shape[0], -1).to(dtype=candidate.dtype)
        downward_update = eta * downward_gap
        candidate_rms = torch.sqrt(
            torch.mean((candidate - reference).pow(2).reshape(candidate.shape[0], -1), dim=1).clamp_min(0.0)
        )
        extra = {
            "asymmetric_reference_initialized": torch.ones_like(zero),
            "asymmetric_upward_bin_fraction": flat_up.mean(dim=1),
            "asymmetric_downward_bin_fraction": flat_down.mean(dim=1),
            "asymmetric_downward_gap_p50": self._per_batch_temporal_quantile(downward_gap, 0.50),
            "asymmetric_downward_gap_p90": self._per_batch_temporal_quantile(downward_gap, 0.90),
            "asymmetric_downward_update_p50": self._per_batch_temporal_quantile(downward_update, 0.50),
            "asymmetric_downward_update_p90": self._per_batch_temporal_quantile(downward_update, 0.90),
            "asymmetric_candidate_vs_reference_rms": candidate_rms,
            "asymmetric_downward_update_rate": torch.full_like(zero, eta),
        }

        self._asymmetric_reference_state = reference
        self._asymmetric_reference_outer_iter = outer
        return reference, int(profiles.shape[0]), int(profiles.shape[0]), 0, extra

    def _reference_diagnostics(self, current_profile, reference_profile, *, available, used, retained, rejected):
        batch = int(current_profile.shape[0])
        dtype = current_profile.dtype
        device = current_profile.device
        if reference_profile is None:
            rms = torch.zeros(batch, dtype=dtype, device=device)
        else:
            diff = reference_profile.detach() - current_profile.detach()
            rms_band = torch.sqrt(torch.mean(diff.pow(2), dim=-1).clamp_min(0.0))
            rms = self._reduce_bands(rms_band).detach()
        return {
            "history_frames_available": torch.full((batch,), float(available), dtype=dtype, device=device),
            "history_frames_used": torch.full((batch,), float(used), dtype=dtype, device=device),
            "reference_available": torch.full((batch,), 1.0 if reference_profile is not None else 0.0, dtype=dtype, device=device),
            "reference_vs_current_profile_rms": rms,
            "profiles_retained": torch.full((batch,), float(retained), dtype=dtype, device=device),
            "profiles_rejected": torch.full((batch,), float(rejected), dtype=dtype, device=device),
        }

    def _resolve_radial_reference(
        self,
        current_profile,
        base,
        bin_index,
        *,
        regularizer_outer_history=None,
        regularizer_temporal_state_token=None,
        regularizer_stage=None,
        regularizer_outer_iter=None,
        regularizer_outer_total=None,
    ):
        if self.radial_reference_mode == "instantaneous":
            diagnostics = self._reference_diagnostics(
                current_profile, current_profile, available=0, used=0, retained=0, rejected=0
            )
            return current_profile, diagnostics

        if str(regularizer_stage or "").lower() != "daps":
            raise RuntimeError("temporal lens-light radial references are DAPS-only")
        ratio = self._outer_fraction(regularizer_outer_iter, regularizer_outer_total)
        history = tuple(regularizer_outer_history or ())
        selected = self._eligible_temporal_history(
            history, total_outer_steps=regularizer_outer_total
        )
        available = len(selected)

        if ratio + 1.0e-12 < self.temporal_reference_start_fraction:
            if self.pre_temporal_reference_mode == "instantaneous":
                diagnostics = self._reference_diagnostics(
                    current_profile, current_profile, available=available, used=0, retained=0, rejected=0
                )
                return current_profile, diagnostics
            diagnostics = self._reference_diagnostics(
                current_profile, None, available=available, used=0, retained=0, rejected=0
            )
            return None, diagnostics

        if not selected:
            diagnostics = self._reference_diagnostics(
                current_profile, None, available=0, used=0, retained=0, rejected=0
            )
            return None, diagnostics

        latest_outer = int(selected[-1]["outer_iter"])
        cache_key = (
            int(regularizer_temporal_state_token or 0),
            int(regularizer_outer_iter),
            int(regularizer_outer_total),
            latest_outer,
            len(selected),
            str(current_profile.device),
            str(current_profile.dtype),
        )
        cached = self._temporal_reference_cache if self._temporal_reference_cache_key == cache_key else None
        if cached is None:
            profiles = self._history_profile_stack(selected, base, bin_index)
            if self.radial_reference_mode == "asymmetric_rolling_median":
                reference, used, retained, rejected, extra_diagnostics = self._asymmetric_reference_update(
                    profiles,
                    selected=selected,
                    regularizer_temporal_state_token=regularizer_temporal_state_token,
                    regularizer_outer_iter=regularizer_outer_iter,
                    regularizer_outer_total=regularizer_outer_total,
                )
            else:
                reference, retained, rejected = self._aggregate_temporal_profiles(profiles)
                used = int(profiles.shape[0])
                extra_diagnostics = {}
            cached = {
                "reference": reference.detach(),
                "used": int(used),
                "retained": int(retained),
                "rejected": int(rejected),
                "extra_diagnostics": {
                    key: value.detach() for key, value in extra_diagnostics.items()
                },
            }
            self._temporal_reference_cache_key = cache_key
            self._temporal_reference_cache = cached
        reference = cached["reference"].to(dtype=current_profile.dtype, device=current_profile.device)
        diagnostics = self._reference_diagnostics(
            current_profile,
            reference,
            available=available,
            used=cached["used"],
            retained=cached["retained"],
            rejected=cached["rejected"],
        )
        diagnostics.update({
            key: value.to(dtype=current_profile.dtype, device=current_profile.device)
            for key, value in cached.get("extra_diagnostics", {}).items()
        })
        return reference, diagnostics

    def _radial_bin_mean_sparse_per_batch(
        self,
        light,
        baseline_reference,
        base,
        target,
        *,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        observation_image=None,
        radial_baseline_workspace=None,
        baseline_regularizer_mask_identity=None,
        ellipse_profile_runtime=None,
        regularizer_outer_history=None,
        regularizer_temporal_state_token=None,
        regularizer_stage=None,
        regularizer_outer_iter=None,
        regularizer_outer_total=None,
    ):
        """Evaluate radial-bin-mean clump/hole loss only on active pixels.

        This is the optimized path used by the observation launchers.  The
        baseline mean is accumulated only from active baseline pixels and the
        residual is evaluated only at active target pixels.  It is algebraically
        equivalent to constructing full baseline/residual images for
        ``baseline_profile_mode='radial_bin_mean'`` while avoiding those dense
        intermediates.
        """
        B, C = light.shape[:2]
        batch_channels = B * C
        _rr, bin_index = self._radial_bin_geometry(
            baseline_reference,
            base,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
            observation_image=observation_image,
            target=target,
            ellipse_profile_runtime=ellipse_profile_runtime,
        )
        current_profile, valid_bins = self._radial_profile_for_call(
            baseline_reference,
            base,
            bin_index,
            radial_baseline_workspace=radial_baseline_workspace,
            baseline_regularizer_mask_identity=baseline_regularizer_mask_identity,
        )
        profile, reference_diagnostics = self._resolve_radial_reference(
            current_profile,
            base,
            bin_index,
            regularizer_outer_history=regularizer_outer_history,
            regularizer_temporal_state_token=regularizer_temporal_state_token,
            regularizer_stage=regularizer_stage,
            regularizer_outer_iter=regularizer_outer_iter,
            regularizer_outer_total=regularizer_outer_total,
        )
        if profile is None:
            self.last_diagnostics = {
                "active_pixel_fraction": torch.zeros(B, dtype=light.dtype, device=light.device),
                **reference_diagnostics,
                **self._ellipse_profile_geometry_diagnostics,
            }
            return torch.zeros(B, dtype=light.dtype, device=light.device)

        target_packed = self._packed_radial_mask(target, bin_index, cache_name="target")
        target_bins = torch.unique(target_packed["combined_bin"])
        target_valid = valid_bins.reshape(-1).index_select(0, target_bins)
        if not bool(target_valid.all()):
            missing_combined = target_bins[~target_valid]
            missing_bc = torch.div(
                missing_combined,
                int(self.radial_bins),
                rounding_mode="floor",
            )
            missing_bin = missing_combined.remainder(int(self.radial_bins))
            pairs = list(zip(
                missing_bc.detach().cpu().tolist(),
                missing_bin.detach().cpu().tolist(),
            ))
            preview = pairs[:16]
            suffix = "" if len(pairs) <= 16 else f" ... ({len(pairs)} total)"
            raise ValueError(
                "lens_light_arc_clump_suppression full-field baseline mask does not "
                "support every radial bin touched by the target mask; missing "
                f"(batch_channel, radial_bin)={preview}{suffix}"
            )
        target_positions = target_packed["positions"]
        target_weights = target_packed["weights"].to(dtype=light.dtype, device=light.device)
        target_bc = target_packed["bc_index"]
        target_light = light.reshape(-1).index_select(0, target_positions)
        target_baseline = self._evaluate_radial_profile(
            profile, valid_bins, bin_index, target_positions)

        margin = self.margin_value + self.margin_fraction * torch.relu(target_baseline)
        residual = target_light - target_baseline
        clump = torch.relu(residual - margin - self.lens_light_floor)
        hole = torch.relu(-residual - margin)
        clump_loss = self._loss_from_residual(clump, self.loss_type)
        hole_loss = self._hole_loss_from_residual(hole, target_baseline) * self.hole_weight
        if self.residual_mode in {"clump", "excess"}:
            residual_loss = clump_loss
        elif self.residual_mode == "hole":
            residual_loss = hole_loss
        else:
            residual_loss = clump_loss + hole_loss

        numerator = self._scatter_sum_by_bc(
            residual_loss * target_weights,
            target_bc,
            batch_channels,
        )

        if self.normalize_by == "target_flux":
            denom = self._scatter_sum_by_bc(
                torch.relu(target_light.detach()) * target_weights,
                target_bc,
                batch_channels,
            ).clamp_min(self.eps)
        elif self.normalize_by == "baseline_flux":
            base_packed = self._packed_radial_mask(base, bin_index, cache_name="baseline")
            base_light = light.detach().reshape(-1).index_select(0, base_packed["positions"])
            denom = self._scatter_sum_by_bc(
                torch.relu(base_light) * base_packed["weights"].to(dtype=light.dtype, device=light.device),
                base_packed["bc_index"],
                batch_channels,
            ).clamp_min(self.eps)
        elif self.normalize_by == "target_area":
            denom = self._scatter_sum_by_bc(
                target_weights,
                target_bc,
                batch_channels,
            ).clamp_min(self.eps)
        else:
            denom = torch.ones_like(numerator)

        active = (residual_loss.detach() > 0).to(dtype=light.dtype)
        active_num = self._scatter_sum_by_bc(
            active * target_weights, target_bc, batch_channels
        )
        active_den = self._scatter_sum_by_bc(
            target_weights, target_bc, batch_channels
        ).clamp_min(self.eps)
        active_frac = (active_num / active_den).view(B, C)
        self.last_diagnostics = {
            "active_pixel_fraction": self._reduce_bands(active_frac).detach(),
            **reference_diagnostics,
            **self._ellipse_profile_geometry_diagnostics,
        }

        per_band = (numerator / denom).view(B, C)
        return self._reduce_bands(per_band.clamp_min(0.0)) * self.weight

    def _pointwise_mge_baseline(self, light, reference):
        if reference is None:
            raise ValueError("pointwise_mge requires the fitted physical lens_light_reference_image")
        if reference.shape[-2:] != light.shape[-2:]:
            raise ValueError("pointwise_mge reference must already match the measurement grid")
        baseline = self._baseline_reference_image(light.detach(), lens_light_reference_image=reference)
        if not bool(torch.isfinite(baseline).all()) or bool((baseline < 0).any()):
            raise ValueError("pointwise_mge reference must be finite and nonnegative")
        return baseline.detach()

    def final_pointwise_baseline_diagnostic_payload(self, x, *, lens_light_image,
            regularizer_mask, lens_light_reference_image, amp_b=None):
        """Exact physical pixel reference; no shell estimation or geometry required."""
        light = self._coerce_light(x, lens_light_image, amp_b)
        target = self._coerce_arc_mask(regularizer_mask, light, name=self.regularizer_name)
        target = target.expand_as(light)
        baseline = self._pointwise_mge_baseline(light, lens_light_reference_image)
        margin = self.margin_value + self.margin_fraction * torch.relu(baseline)
        lower = baseline - margin
        upper = baseline + margin + self.lens_light_floor
        return dict(baseline_reference_image=baseline, current_lens_light_image=light.detach(),
                    target_mask=target.detach(), lower_threshold_image=lower,
                    upper_threshold_image=upper, mode="pointwise_mge")

    def final_radial_baseline_diagnostic_payload(
        self,
        x,
        *,
        lens_light_image,
        regularizer_mask,
        baseline_regularizer_mask,
        observation_image=None,
        source_image=None,
        amp_a=None,
        amp_b=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        ellipse_profile_runtime=None,
        fixed_sigma_prior_lens_light_image=None,
        lens_light_reference_image=None,
    ):
        """Return the exact final radial-bin baseline quantities used by the loss.

        This diagnostic intentionally reuses the production radial-bin geometry,
        baseline-reference selector, empty-bin policy, and margin formula.  It
        is available for the maintained instantaneous radial-bin-mean path. A
        temporal reference represents sampler history rather than a function of
        the final state alone and is therefore not reconstructed here.
        """
        if self.mode != "radial_bin_excess" or self.baseline_profile_mode != "radial_bin_mean":
            return None
        if self.radial_reference_mode != "instantaneous":
            return None
        if x.ndim != 4:
            raise ValueError(
                "final lens-light radial-baseline diagnostic expects [B,C,H,W] input"
            )

        target = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        light = self._coerce_light(x, lens_light_image, amp_b)
        base = self._baseline_mask(baseline_regularizer_mask, target)
        if base.shape[1] == 1 and light.shape[1] > 1:
            base = base.expand(-1, light.shape[1], -1, -1)
        if target.shape[1] == 1 and light.shape[1] > 1:
            target = target.expand(-1, light.shape[1], -1, -1)

        light_for_baseline = light.detach() if self.detach_baseline else light
        baseline_reference = self._baseline_reference_image(
            light_for_baseline,
            observation_image=observation_image,
            source_image=source_image,
            amp_a=amp_a,
            amp_b=amp_b,
            target_mask=target,
            fixed_sigma_prior_lens_light_image=fixed_sigma_prior_lens_light_image,
            lens_light_reference_image=lens_light_reference_image,
        )
        rr, bin_index = self._radial_bin_geometry(
            baseline_reference,
            base,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=light_for_baseline,
            observation_image=observation_image,
            target=target,
            ellipse_profile_runtime=ellipse_profile_runtime,
        )

        raw_reference_profile, direct_valid = self._radial_profile_from_bins(
            baseline_reference, base, bin_index
        )
        effective_baseline, supported_bins = self._apply_empty_bin_policy(
            raw_reference_profile, direct_valid
        )
        current_profile_raw, current_valid = self._radial_profile_from_bins(
            light.detach(), base, bin_index
        )
        current_profile, current_supported = self._apply_empty_bin_policy(
            current_profile_raw, current_valid
        )

        # Match the sparse production loss: every target bin must be supported
        # by the effective baseline. This is a diagnostic assertion, not a
        # plotting-time repair.
        target_packed = self._packed_radial_mask(target, bin_index, cache_name="target")
        target_bins = torch.unique(target_packed["combined_bin"])
        target_valid = supported_bins.reshape(-1).index_select(0, target_bins)
        if not bool(target_valid.all()):
            raise ValueError(
                "final radial-baseline diagnostic found a target bin unsupported "
                "by the production baseline"
            )

        B, C = light.shape[:2]
        flat_size = B * C * int(self.radial_bins)
        target_weight = torch.zeros(flat_size, dtype=light.dtype, device=light.device)
        target_weight.scatter_add_(
            0,
            target_packed["combined_bin"],
            target_packed["weights"].to(dtype=light.dtype, device=light.device),
        )
        target_weight = target_weight.view(B, C, int(self.radial_bins))
        target_coverage = target_weight / target_weight.sum(dim=-1, keepdim=True).clamp_min(self.eps)

        # rr is constant within each production shell for the maintained
        # elliptical profile implementation. Compute a generic mean shell
        # radius over all image pixels so this remains valid for circular/manual
        # geometries too.
        flat_bin = bin_index.reshape(-1)
        bc_index = torch.arange(B * C, device=light.device).view(B, C, 1, 1).expand_as(bin_index).reshape(-1)
        combined = bc_index * int(self.radial_bins) + flat_bin
        radius_sum = torch.zeros(flat_size, dtype=light.dtype, device=light.device)
        radius_count = torch.zeros(flat_size, dtype=light.dtype, device=light.device)
        radius_sum.scatter_add_(0, combined, rr.reshape(-1).to(dtype=light.dtype))
        radius_count.scatter_add_(0, combined, torch.ones_like(rr.reshape(-1), dtype=light.dtype))
        radius_pixels = (radius_sum / radius_count.clamp_min(1.0)).view(B, C, int(self.radial_bins))

        consumed = self._evaluate_radial_profile(
            effective_baseline, supported_bins, bin_index, target_packed["positions"])
        consumed_margin = self.margin_value + self.margin_fraction * torch.relu(consumed)
        consumed_maps = {}
        for name, values in (("evaluated_baseline_image", consumed),
                             ("evaluated_lower_threshold_image", consumed-consumed_margin),
                             ("evaluated_upper_threshold_image", consumed+consumed_margin+float(self.lens_light_floor))):
            image = torch.full_like(light, float("nan"))
            image.reshape(-1).index_copy_(0, target_packed["positions"], values.detach())
            consumed_maps[name] = image
        margin = self.margin_value + self.margin_fraction * torch.relu(effective_baseline)
        lower_threshold = effective_baseline - margin
        upper_threshold = effective_baseline + margin + float(self.lens_light_floor)

        # Preserve the exact production geometry for a separate final geometry
        # diagnostic.  The plotting layer receives these tensors directly and
        # therefore never re-derives radial bins or ellipse parameters.
        if self.radial_geometry == "elliptical_mge_profile":
            cy, cx = self._ellipse_profile_center_yx(
                light,
                ellipse_profile_runtime=ellipse_profile_runtime,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_kappa_shape_hw=gt_kappa_shape_hw,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                gt_lens_light_shape_hw=gt_lens_light_shape_hw,
                kappa_phys=kappa_phys,
                lens_light_image=light_for_baseline,
            )
        else:
            cy, cx = self._center_yx(
                B,
                light.shape[-2],
                light.shape[-1],
                light.dtype,
                light.device,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_kappa_shape_hw=gt_kappa_shape_hw,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                gt_lens_light_shape_hw=gt_lens_light_shape_hw,
                kappa_phys=kappa_phys,
                lens_light_image=light_for_baseline,
                context=f"{self.regularizer_name} center",
            )
        center_yx = torch.stack((cy, cx), dim=-1)

        nan = torch.full_like(raw_reference_profile, float("nan"))
        return {
            "baseline_profile_evaluation": self.baseline_profile_evaluation,
            "profile_knot_radius_pixels": (self._radial_profile_knots.detach()
                if self.baseline_profile_evaluation == "continuous_linear" else radius_pixels.detach()),
            "continuous_radius_image": rr.detach(),
            **consumed_maps,
            "radius_pixels": radius_pixels.detach(),
            "current_profile": torch.where(current_supported, current_profile, nan).detach(),
            "raw_reference_profile": torch.where(direct_valid, raw_reference_profile, nan).detach(),
            "effective_baseline_profile": torch.where(supported_bins, effective_baseline, nan).detach(),
            "lower_threshold": torch.where(supported_bins, lower_threshold, nan).detach(),
            "upper_threshold": torch.where(supported_bins, upper_threshold, nan).detach(),
            "direct_valid_bins": direct_valid.detach(),
            "supported_bins": supported_bins.detach(),
            "target_bin_coverage": target_coverage.detach(),
            "radial_bin_index": bin_index.detach(),
            "center_yx": center_yx.detach(),
            "target_mask": target.detach(),
            "baseline_mask": base.detach(),
            "baseline_reference_image": baseline_reference.detach(),
            "current_lens_light_image": light.detach(),
            "ellipse_profile_geometry_diagnostics": {
                key: value.detach()
                for key, value in self._ellipse_profile_geometry_diagnostics.items()
            },
        }

    def __call__(
        self,
        x,
        reduce="mean",
        amp_a=None,
        amp_b=None,
        lens_light_image=None,
        host_lens_light_image=None,
        regularizer_mask=None,
        baseline_regularizer_mask=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        observation_image=None,
        radial_baseline_workspace=None,
        baseline_regularizer_mask_identity=None,
        ellipse_profile_runtime=None,
        regularizer_outer_history=None,
        regularizer_temporal_state_token=None,
        regularizer_stage=None,
        regularizer_outer_iter=None,
        regularizer_outer_total=None,
        fixed_sigma_prior_lens_light_image=None,
        lens_light_reference_image=None,
        **kwargs,
    ):
        if x.ndim != 4:
            raise ValueError(f"lens_light_arc_clump_suppression expects [B,C,H,W], got {tuple(x.shape)}")
        target = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        light = self._coerce_light(x, lens_light_image, amp_b)
        base = self._baseline_mask(baseline_regularizer_mask, target)
        if base.shape[1] == 1 and light.shape[1] > 1:
            base = base.expand(-1, light.shape[1], -1, -1)
        if target.shape[1] == 1 and light.shape[1] > 1:
            target = target.expand(-1, light.shape[1], -1, -1)

        if (
            self.baseline_reference == "fixed_sigma_prior_lens_light"
            and fixed_sigma_prior_lens_light_image is None
        ):
            if self.baseline_prior_first_step_policy != "inactive":
                raise RuntimeError(
                    "lens_light_arc_clump_suppression fixed-sigma prior baseline "
                    "is unavailable and baseline_prior_first_step_policy!='inactive'"
                )
            zero = torch.zeros(light.shape[0], dtype=light.dtype, device=light.device)
            self.last_diagnostics = {
                "active_pixel_fraction": zero.clone(),
                "fixed_prior_reference_available": zero.clone(),
                "fixed_prior_reference_sigma": torch.full_like(
                    zero, float(self.baseline_prior_sigma)
                ),
                "fixed_prior_reference_noise_scale": torch.full_like(
                    zero, float(self.baseline_prior_noise_scale)
                ),
            }
            return self._reduce_per_batch(zero, reduce)

        light_for_baseline = light.detach() if self.detach_baseline else light
        ellipse_lens_light_image = light_for_baseline
        if self.radial_geometry == "elliptical_moments" and self.ellipse_moments_source == "host_lens_light":
            if host_lens_light_image is None:
                raise ValueError(
                    "ellipse_moments_source='host_lens_light' requires "
                    "host_lens_light_image from the materialized synthetic mask bundle"
                )
            ellipse_lens_light_image = host_lens_light_image
        if self.mode == "pointwise_mge":
            baseline_reference = self._pointwise_mge_baseline(light, lens_light_reference_image)
        else:
            baseline_reference = self._baseline_reference_image(
                light_for_baseline,
                observation_image=observation_image,
                source_image=kwargs.get("source_image", None),
                amp_a=amp_a,
                amp_b=amp_b,
                target_mask=target,
                fixed_sigma_prior_lens_light_image=fixed_sigma_prior_lens_light_image,
                lens_light_reference_image=lens_light_reference_image,
            )
        if self.mode == "radial_bin_excess" and self.baseline_profile_mode == "radial_bin_mean":
            per_batch = self._radial_bin_mean_sparse_per_batch(
                light,
                baseline_reference,
                base,
                target,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_kappa_shape_hw=gt_kappa_shape_hw,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                gt_lens_light_shape_hw=gt_lens_light_shape_hw,
                kappa_phys=kappa_phys,
                lens_light_image=ellipse_lens_light_image,
                observation_image=observation_image,
                radial_baseline_workspace=radial_baseline_workspace,
                baseline_regularizer_mask_identity=baseline_regularizer_mask_identity,
                ellipse_profile_runtime=ellipse_profile_runtime,
                regularizer_outer_history=regularizer_outer_history,
                regularizer_temporal_state_token=regularizer_temporal_state_token,
                regularizer_stage=regularizer_stage,
                regularizer_outer_iter=regularizer_outer_iter,
                regularizer_outer_total=regularizer_outer_total,
            )
            self._augment_fixed_prior_reference_diagnostics(
                light, reference_available=fixed_sigma_prior_lens_light_image is not None
            )
            return self._reduce_per_batch(per_batch, reduce)
        if self.mode == "pointwise_mge":
            baseline = baseline_reference
            baseline_scale = baseline
        elif self.mode == "gaussian_highpass":
            baseline = self._gaussian_blur(baseline_reference)
            baseline_scale = self._sum_hw(torch.relu(baseline) * target) / self._sum_hw(target).clamp_min(self.eps)
            baseline_scale = baseline_scale.view(baseline_scale.shape[0], baseline_scale.shape[1], 1, 1)
        elif self.mode == "mask_mean_excess":
            baseline = self._mask_mean_baseline(baseline_reference, base)
            baseline_scale = baseline
        else:
            baseline = self._radial_bin_baseline(
                baseline_reference,
                base,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_kappa_shape_hw=gt_kappa_shape_hw,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                gt_lens_light_shape_hw=gt_lens_light_shape_hw,
                kappa_phys=kappa_phys,
                lens_light_image=ellipse_lens_light_image,
                observation_image=observation_image,
                target=target,
                ellipse_profile_runtime=ellipse_profile_runtime,
            )
            baseline_scale = baseline

        margin = self.margin_value + self.margin_fraction * torch.relu(baseline_scale)
        residual = light - baseline
        clump = torch.relu(residual - margin - self.lens_light_floor)
        hole = torch.relu(-residual - margin)
        clump_loss = self._loss_from_residual(clump, self.loss_type)
        hole_loss = self._hole_loss_from_residual(hole, baseline_scale) * self.hole_weight
        if self.residual_mode in {"clump", "excess"}:
            residual_loss = clump_loss
        elif self.residual_mode == "hole":
            residual_loss = hole_loss
        else:
            residual_loss = clump_loss + hole_loss
        numerator = self._sum_hw(residual_loss * target)

        if self.normalize_by == "target_flux":
            denom = self._sum_hw(torch.relu(light.detach()) * target).clamp_min(self.eps)
        elif self.normalize_by == "baseline_flux":
            denom = self._sum_hw(torch.relu(light.detach()) * base).clamp_min(self.eps)
        elif self.normalize_by == "target_area":
            denom = self._sum_hw(target).clamp_min(self.eps)
        else:
            denom = torch.ones_like(numerator)
        active = (residual_loss.detach() > 0).to(dtype=light.dtype) * target
        active_frac_band = self._sum_hw(active) / self._sum_hw(target).clamp_min(self.eps)
        self.last_diagnostics = {
            "active_pixel_fraction": self._reduce_bands(active_frac_band).detach(),
            **self._ellipse_profile_geometry_diagnostics,
        }
        self._augment_fixed_prior_reference_diagnostics(
            light, reference_available=fixed_sigma_prior_lens_light_image is not None
        )
        per_band = numerator / denom
        per_batch = self._reduce_bands(per_band.clamp_min(0.0)) * self.weight
        return self._reduce_per_batch(per_batch, reduce)


class LensLightRadialCurvatureRegularizer(LensLightArcClumpSuppressionRegularizer):
    """Unnormalised squared second difference of the intrinsic elliptical log-flux profile.

    Only centre bins touched by the configured target contribute. Neighbors are
    context, not additional targets. Unlike the clump/hole reference profile,
    this profile uses ALL detector-valid pixels, including arc-marked pixels:
    excluding those pixels can erase the very annular source leakage penalized
    here and leaves unsupported radial stencils. The profile is differentiable.
    """

    regularizer_name = "lens_light_radial_curvature"
    diagnostic_names = ("curvature_sum", "curvature_target_bins", "curvature_max_abs")

    def __init__(self, *args, curvature_log_floor=1.0e-6, **kwargs):
        super().__init__(*args, **kwargs)
        self.curvature_log_floor = float(curvature_log_floor)
        if not math.isfinite(self.curvature_log_floor) or self.curvature_log_floor <= 0:
            raise ValueError("curvature_log_floor must be finite and positive")
        if self.radial_geometry != "elliptical_mge_profile":
            raise ValueError("lens_light_radial_curvature requires elliptical_mge_profile")
        if self.baseline_profile_mode != "radial_bin_mean":
            raise ValueError("lens_light_radial_curvature requires radial_bin_mean")
        if self.radial_bins < 3:
            raise ValueError("lens_light_radial_curvature requires >=3 radial bins")

    def __call__(self, x, reduce="mean", amp_b=None, lens_light_image=None,
                 regularizer_mask=None, baseline_regularizer_mask=None,
                 curvature_profile_support_mask=None,
                 gt_kappa_center_yx=None, gt_kappa_shape_hw=None,
                 gt_lens_light_center_yx=None, gt_lens_light_shape_hw=None,
                 kappa_phys=None, observation_image=None,
                 ellipse_profile_runtime=None, **kwargs):
        if x.ndim != 4:
            raise ValueError("lens_light_radial_curvature expects [B,C,H,W]")
        target = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        light = self._coerce_light(x, lens_light_image, amp_b)
        if curvature_profile_support_mask is None:
            raise ValueError(
                "lens_light_radial_curvature requires the detector-valid curvature_profile_support_mask"
            )
        # Do not use the arc-excluded clump/hole baseline mask here. A
        # curvature penalty needs the complete reconstructed annular mean,
        # including the arcs that could have been absorbed into lens light.
        base = self._baseline_mask(curvature_profile_support_mask, target)
        if base.shape[1] == 1 and light.shape[1] > 1:
            base = base.expand(-1, light.shape[1], -1, -1)
        if target.shape[1] == 1 and light.shape[1] > 1:
            target = target.expand(-1, light.shape[1], -1, -1)
        _, bins = self._radial_bin_geometry(
            light, base, gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys, lens_light_image=light.detach(),
            observation_image=observation_image, target=target,
            ellipse_profile_runtime=ellipse_profile_runtime,
        )
        profile, supported = self._radial_profile_from_bins(light, base, bins)
        active = torch.zeros_like(supported)
        packed = self._packed_radial_mask(target, bins, cache_name="curvature_target")
        if packed["combined_bin"].numel():
            active.reshape(-1)[torch.unique(packed["combined_bin"])] = True
        if bool((active[..., 0] | active[..., -1]).any()):
            bad = torch.nonzero(active[..., 0] | active[..., -1], as_tuple=False).tolist()
            raise ValueError(
                "curvature target touches first/last radial bin; "
                f"three-bin stencil unavailable for (sample,band)={bad}"
            )
        required = active[..., 1:-1]
        support_triplet = supported[..., :-2] & supported[..., 1:-1] & supported[..., 2:]
        if bool((required & ~support_triplet).any()):
            bad = torch.nonzero(required & ~support_triplet, as_tuple=False).tolist()
            # Offset middle-stencil index by one to report real bin IDs.
            bad = [(b, c, k + 1) for b, c, k in bad]
            raise ValueError(
                "curvature target bin lacks detector-valid adjacent radial bins "
                f"(sample,band,bin)={bad[:16]} (total={len(bad)})"
            )
        log_profile = torch.log(profile.clamp_min(0) + self.curvature_log_floor)
        curvature = log_profile[..., 2:] - 2 * log_profile[..., 1:-1] + log_profile[..., :-2]
        selected = torch.where(required, curvature, torch.zeros_like(curvature))
        # Explicit sum over target bins. No division by bin count or target area.
        per_band = selected.square().sum(dim=-1)
        self.last_diagnostics = {
            "curvature_sum": self._reduce_bands(per_band.detach()),
            "curvature_target_bins": self._reduce_bands(required.sum(dim=-1).to(light.dtype)),
            "curvature_max_abs": self._reduce_bands(selected.detach().abs().amax(dim=-1)),
        }
        return self._reduce_per_batch(self._reduce_bands(per_band) * self.weight, reduce)


class SourceLensLightSwapRegularizer(LensLightArcClumpSuppressionRegularizer):
    """DAPS-only causal source→lens ownership-transfer regularizer.

    Detection gates are detached.  The differentiable residual uses the joint
    ownership coordinate ``u=(Delta L-Delta S)/2`` so gradient descent moves
    lens light down and source light up without deliberately stepping along the
    rendered-brightness direction.
    """

    regularizer_name = "source_lens_light_swap"

    def __init__(
        self,
        *args,
        lags=(1, 3, 5),
        threshold_sigma=1.0,
        cancellation_ratio=0.5,
        radial_blindspot_only=True,
        **kwargs,
    ):
        kwargs.setdefault("residual_mode", "clump")
        super().__init__(*args, **kwargs)
        self.lags = tuple(int(v) for v in lags)
        self.threshold_sigma = float(threshold_sigma)
        self.cancellation_ratio = float(cancellation_ratio)
        self.radial_blindspot_only = bool(radial_blindspot_only)
        if not self.lags or any(v <= 0 for v in self.lags) or len(set(self.lags)) != len(self.lags):
            raise ValueError("source_lens_light_swap.lags must be unique positive integers")
        if self.threshold_sigma <= 0.0:
            raise ValueError("source_lens_light_swap.threshold_sigma must be positive")
        if not (0.0 <= self.cancellation_ratio <= 1.0):
            raise ValueError("source_lens_light_swap.cancellation_ratio must be in [0, 1]")
        if not self.radial_blindspot_only:
            raise ValueError("source_lens_light_swap currently requires radial_blindspot_only=true")
        if self.baseline_profile_mode != "radial_bin_mean":
            raise ValueError("source_lens_light_swap requires baseline_profile_mode='radial_bin_mean'")
        if self.baseline_reference not in {"lens_light", "current_lens_light"}:
            raise ValueError("source_lens_light_swap requires a current lens-light radial baseline")
        self.required_history_length = max(self.lags)
        # The causal history and target-pixel packing are fixed throughout all
        # inner MCMC steps of one DAPS outer iteration.  Cache only detached
        # tensors and invalidate explicitly at the outer-iteration/token
        # boundary; no autograd graph is retained.
        self._swap_history_cache_key = None
        self._swap_history_cache = {}
        self._swap_packed_history_cache_key = None
        self._swap_packed_history_cache = {}
        self._swap_static_threshold_cache_key = None
        self._swap_static_threshold_cache = None
        self._swap_target_packed_cache_key = None
        self._swap_target_packed_cache = None
        self._swap_baseline_packed_cache_key = None
        self._swap_baseline_packed_cache = None
        # One Jacobi inner step evaluates source and lens-light gradients at
        # the same frozen semantic state.  Cache only detached ownership-gate
        # work so the two VJPs can share temporal matching/baseline diagnostics
        # without retaining or reusing an autograd graph.
        self._swap_inner_workspace_cache_key = None
        self._swap_inner_workspace_cache = None
        self.diagnostic_names = (
            "active_pixel_fraction",
            "matched_exchange_strength",
            "lens_to_source_exchange_strength",
            "radial_rejected_fraction",
            "cancellation_pass_fraction",
            "best_lag_mean",
        ) + tuple(f"best_lag_{lag}_fraction" for lag in self.lags)

    def _history_by_step(self, history, *, temporal_state_token, current_step):
        history = tuple(history or ())
        last_step = None
        if history and isinstance(history[-1], dict):
            last_step = history[-1].get("outer_iter", None)
        key = (
            int(temporal_state_token or 0),
            int(current_step),
            len(history),
            None if last_step is None else int(last_step),
        )
        if key == self._swap_history_cache_key:
            return self._swap_history_cache
        out = {}
        for item in history:
            if isinstance(item, dict) and item.get("outer_iter", None) is not None:
                out[int(item["outer_iter"])] = item
        self._swap_history_cache_key = key
        self._swap_history_cache = out
        # Packed temporal vectors depend on the same history generation.
        self._swap_packed_history_cache_key = None
        self._swap_packed_history_cache = {}
        return out

    @staticmethod
    def _coerce_history_component(value, ref, name):
        if value is None:
            raise RuntimeError(f"temporal swap history is missing {name}")
        value = value.detach().to(dtype=ref.dtype, device=ref.device)
        if value.shape == ref.shape:
            return value
        if value.shape[0] == ref.shape[0] and value.shape[1] == 1 and ref.shape[1] > 1 and value.shape[-2:] == ref.shape[-2:]:
            return value.expand(-1, ref.shape[1], -1, -1)
        raise RuntimeError(
            f"temporal swap history {name} shape {tuple(value.shape)} does not match {tuple(ref.shape)}"
        )

    def _detached_inner_workspace(
        self,
        *,
        light,
        src,
        base,
        target,
        bin_index,
        radial_baseline_workspace,
        baseline_regularizer_mask_identity,
        regularizer_mask_cache_key,
        noise_sigma,
        noise_sigma_static,
        regularizer_outer_history,
        regularizer_outer_iter,
        regularizer_temporal_state_token,
    ):
        """Build detached swap gates/history for one semantic MCMC state.

        Nothing returned by this helper carries an autograd graph.  Under
        Jacobi updates the source and lens-light VJPs see the same frozen
        semantic state, so this workspace can be reused by both calls.  The
        differentiable ownership coordinate is constructed later from the
        live source/lens tensors.
        """
        light_detached = light.detach()
        src_detached = src.detach()
        profile, valid_bins = self._radial_profile_for_call(
            light_detached,
            base,
            bin_index,
            radial_baseline_workspace=radial_baseline_workspace,
            baseline_regularizer_mask_identity=baseline_regularizer_mask_identity,
        )

        target_packed_key = None
        if regularizer_mask_cache_key is not None:
            target_packed_key = (
                regularizer_mask_cache_key,
                int(bin_index.data_ptr()),
                tuple(bin_index.shape),
                str(bin_index.device),
            )
        if (
            target_packed_key is not None
            and target_packed_key == self._swap_target_packed_cache_key
            and isinstance(self._swap_target_packed_cache, dict)
        ):
            packed = self._swap_target_packed_cache
        else:
            packed = self._packed_radial_mask(target, bin_index, cache_name="target")
            if target_packed_key is not None:
                self._swap_target_packed_cache_key = target_packed_key
                self._swap_target_packed_cache = packed
        touched = packed.get("touched_bins", None)
        if touched is None:
            touched = torch.unique(packed["combined_bin"])
            packed["touched_bins"] = touched
        if not bool(valid_bins.reshape(-1).index_select(0, touched).all()):
            raise ValueError("source_lens_light_swap target reaches unsupported radial baseline bins")

        pos = packed["positions"]
        weights = packed["weights"].to(dtype=light.dtype, device=light.device)
        bc = packed["bc_index"]
        combined_bin = packed["combined_bin"]
        cur_l_detached = light_detached.reshape(-1).index_select(0, pos)
        cur_s_detached = src_detached.reshape(-1).index_select(0, pos)
        baseline = profile.reshape(-1).index_select(0, combined_bin).detach()
        radial_clump = torch.relu(
            cur_l_detached
            - baseline
            - self.margin_value
            - self.margin_fraction * torch.relu(baseline)
            - self.lens_light_floor
        )
        blind = (radial_clump <= 0).detach()

        if noise_sigma is None:
            raise RuntimeError("source_lens_light_swap requires the measurement noise sigma map")
        noise = torch.as_tensor(noise_sigma, dtype=light.dtype, device=light.device)
        if noise.ndim == 0:
            noise = torch.ones_like(light_detached) * noise
        else:
            while noise.ndim < light.ndim:
                noise = noise.unsqueeze(0)
            if noise.shape[0] == 1 and light.shape[0] > 1:
                noise = noise.expand(light.shape[0], *noise.shape[1:])
            if noise.shape[1] == 1 and light.shape[1] > 1:
                noise = noise.expand(-1, light.shape[1], -1, -1)
            if noise.shape != light.shape:
                raise RuntimeError(
                    f"source_lens_light_swap noise shape {tuple(noise.shape)} does not match {tuple(light.shape)}"
                )

        threshold_cache_key = None
        if bool(noise_sigma_static):
            threshold_cache_key = (
                regularizer_mask_cache_key,
                int(pos.data_ptr()),
                int(pos.numel()),
                str(light.device),
                str(light.dtype),
                float(self.threshold_sigma),
            )
        if (
            threshold_cache_key is not None
            and threshold_cache_key == self._swap_static_threshold_cache_key
            and torch.is_tensor(self._swap_static_threshold_cache)
        ):
            thr = self._swap_static_threshold_cache
        else:
            thr = self.threshold_sigma * noise.reshape(-1).index_select(0, pos).detach().clamp_min(self.eps)
            if threshold_cache_key is not None:
                self._swap_static_threshold_cache_key = threshold_cache_key
                self._swap_static_threshold_cache = thr

        current_step = int(regularizer_outer_iter)
        history = self._history_by_step(
            regularizer_outer_history,
            temporal_state_token=regularizer_temporal_state_token,
            current_step=current_step,
        )
        packed_history_key = (
            int(regularizer_temporal_state_token or 0),
            current_step,
            regularizer_mask_cache_key,
            int(pos.data_ptr()),
            int(pos.numel()),
            str(light.device),
            str(light.dtype),
        )
        if packed_history_key != self._swap_packed_history_cache_key:
            packed_history = {}
            for lag in self.lags:
                item = history.get(current_step - int(lag), None)
                if item is None:
                    continue
                hist_l = self._coerce_history_component(
                    item.get("lens_light_image", None), light_detached, "lens_light_image"
                )
                hist_s = self._coerce_history_component(
                    item.get("source_image", None), src_detached, "source_image"
                )
                packed_history[int(lag)] = (
                    hist_l.reshape(-1).index_select(0, pos).detach(),
                    hist_s.reshape(-1).index_select(0, pos).detach(),
                )
            self._swap_packed_history_cache_key = packed_history_key
            self._swap_packed_history_cache = packed_history
        else:
            packed_history = self._swap_packed_history_cache

        B, C = light.shape[:2]
        batch_channels = int(B * C)
        valid_lags = [int(lag) for lag in self.lags if int(lag) in packed_history]
        if not valid_lags:
            zero = torch.zeros(B, dtype=light.dtype, device=light.device)
            diagnostics = {
                "active_pixel_fraction": zero,
                "matched_exchange_strength": zero,
                "lens_to_source_exchange_strength": zero,
                "radial_rejected_fraction": zero,
                "cancellation_pass_fraction": zero,
                "best_lag_mean": zero,
            }
            for lag in self.lags:
                diagnostics[f"best_lag_{lag}_fraction"] = zero
            return {
                "packed": packed,
                "valid_lags": (),
                "diagnostics": diagnostics,
            }

        # Streaming lag reduction avoids allocating six [num_lags, num_target]
        # stacks.  All ownership-gate decisions are intentionally detached.
        best_matched = torch.zeros_like(cur_l_detached)
        selected_hist_l = torch.zeros_like(cur_l_detached)
        selected_hist_s = torch.zeros_like(cur_s_detached)
        selected_lag = torch.full_like(cur_l_detached, float(valid_lags[0]))
        reverse_best = torch.zeros_like(cur_l_detached)
        directional_any = torch.zeros_like(cur_l_detached, dtype=torch.bool)
        cancellation_any = torch.zeros_like(cur_l_detached, dtype=torch.bool)

        for lag in valid_lags:
            h_l, h_s = packed_history[lag]
            d_l = cur_l_detached - h_l
            d_s = cur_s_detached - h_s
            d_t = d_l + d_s
            directional = ((d_l > thr) & (-d_s > thr)).detach()
            cancellation = (
                torch.abs(d_t)
                < self.cancellation_ratio * (torch.abs(d_l) + torch.abs(d_s) + self.eps)
            ).detach()
            matched = torch.where(
                directional & cancellation,
                torch.minimum(torch.relu(d_l - thr), torch.relu(-d_s - thr)),
                torch.zeros_like(d_l),
            ).detach()
            reverse_directional = ((-d_l > thr) & (d_s > thr)).detach()
            reverse = torch.where(
                reverse_directional & cancellation,
                torch.minimum(torch.relu(-d_l - thr), torch.relu(d_s - thr)),
                torch.zeros_like(d_l),
            ).detach()

            # Strict > preserves the previous torch.max first-lag tie rule.
            better = matched > best_matched
            best_matched = torch.where(better, matched, best_matched)
            selected_hist_l = torch.where(better, h_l, selected_hist_l)
            selected_hist_s = torch.where(better, h_s, selected_hist_s)
            selected_lag = torch.where(
                better,
                torch.full_like(selected_lag, float(lag)),
                selected_lag,
            )
            reverse_best = torch.maximum(reverse_best, reverse)
            directional_any = directional_any | directional
            cancellation_any = cancellation_any | (directional & cancellation)

        candidate = (best_matched > 0).detach()
        gate = (candidate & blind).detach()
        denom_local = torch.relu(baseline).clamp_min(self.hole_relative_floor).detach()

        if self.normalize_by == "baseline_flux":
            baseline_packed_key = None
            if baseline_regularizer_mask_identity is not None:
                baseline_packed_key = (
                    baseline_regularizer_mask_identity,
                    int(bin_index.data_ptr()),
                    tuple(bin_index.shape),
                    str(bin_index.device),
                )
            if (
                baseline_packed_key is not None
                and baseline_packed_key == self._swap_baseline_packed_cache_key
                and isinstance(self._swap_baseline_packed_cache, dict)
            ):
                base_packed = self._swap_baseline_packed_cache
            else:
                base_packed = self._packed_radial_mask(base, bin_index, cache_name="baseline")
                if baseline_packed_key is not None:
                    self._swap_baseline_packed_cache_key = baseline_packed_key
                    self._swap_baseline_packed_cache = base_packed
            base_light = light_detached.reshape(-1).index_select(0, base_packed["positions"])
            norm = self._scatter_sum_by_bc(
                torch.relu(base_light)
                * base_packed["weights"].to(dtype=light.dtype, device=light.device),
                base_packed["bc_index"],
                batch_channels,
            ).clamp_min(self.eps)
        elif self.normalize_by == "target_area":
            norm = self._scatter_sum_by_bc(weights, bc, batch_channels).clamp_min(self.eps)
        elif self.normalize_by == "none":
            norm = torch.ones(batch_channels, dtype=light.dtype, device=light.device)
        else:
            raise ValueError("source_lens_light_swap normalize_by must be baseline_flux, target_area, or none")

        target_count = self._scatter_sum_by_bc(weights, bc, batch_channels).clamp_min(self.eps)
        active_count = self._scatter_sum_by_bc(gate.to(dtype=light.dtype) * weights, bc, batch_channels)
        candidate_count = self._scatter_sum_by_bc(candidate.to(dtype=light.dtype) * weights, bc, batch_channels)
        rejected_count = self._scatter_sum_by_bc((candidate & ~blind).to(dtype=light.dtype) * weights, bc, batch_channels)
        directional_count = self._scatter_sum_by_bc(directional_any.to(dtype=light.dtype) * weights, bc, batch_channels)
        cancellation_count = self._scatter_sum_by_bc(cancellation_any.to(dtype=light.dtype) * weights, bc, batch_channels)
        matched_strength = self._scatter_sum_by_bc(best_matched * gate.to(dtype=light.dtype) * weights, bc, batch_channels)
        reverse_strength = self._scatter_sum_by_bc(reverse_best * weights, bc, batch_channels)
        lag_weight = best_matched * gate.to(dtype=light.dtype) * weights
        lag_num = self._scatter_sum_by_bc(selected_lag * lag_weight, bc, batch_channels)
        lag_den = self._scatter_sum_by_bc(lag_weight, bc, batch_channels).clamp_min(self.eps)

        def reduce_bc(values):
            return self._reduce_bands(values.view(B, C))

        diagnostics = {
            "active_pixel_fraction": reduce_bc(active_count / target_count).detach(),
            "matched_exchange_strength": reduce_bc(matched_strength).detach(),
            "lens_to_source_exchange_strength": reduce_bc(reverse_strength).detach(),
            "radial_rejected_fraction": reduce_bc(
                rejected_count / candidate_count.clamp_min(self.eps)
            ).detach(),
            "cancellation_pass_fraction": reduce_bc(
                cancellation_count / directional_count.clamp_min(self.eps)
            ).detach(),
            "best_lag_mean": reduce_bc(lag_num / lag_den).detach(),
        }
        for lag in self.lags:
            chosen = (selected_lag == float(lag)) & gate
            chosen_count = self._scatter_sum_by_bc(
                chosen.to(dtype=light.dtype) * weights, bc, batch_channels
            )
            diagnostics[f"best_lag_{lag}_fraction"] = reduce_bc(
                chosen_count / active_count.clamp_min(self.eps)
            ).detach()

        return {
            "packed": packed,
            "valid_lags": tuple(valid_lags),
            "selected_hist_l": selected_hist_l.detach(),
            "selected_hist_s": selected_hist_s.detach(),
            "threshold": thr.detach(),
            "gate": gate.detach(),
            "denom_local": denom_local,
            "norm": norm.detach(),
            "diagnostics": diagnostics,
        }

    def __call__(
        self,
        x,
        reduce="mean",
        amp_a=None,
        amp_b=None,
        lens_light_image=None,
        source_image=None,
        host_lens_light_image=None,
        regularizer_mask=None,
        baseline_regularizer_mask=None,
        radial_baseline_workspace=None,
        baseline_regularizer_mask_identity=None,
        ellipse_profile_runtime=None,
        regularizer_outer_history=None,
        regularizer_outer_iter=None,
        regularizer_temporal_state_token=None,
        regularizer_inner_state_token=None,
        regularizer_stage=None,
        regularizer_mask_cache_key=None,
        noise_sigma=None,
        noise_sigma_static=False,
        **kwargs,
    ):
        if str(regularizer_stage or "").lower() != "daps":
            raise RuntimeError("source_lens_light_swap is a DAPS-only temporal regularizer")
        if regularizer_outer_iter is None:
            raise RuntimeError("source_lens_light_swap requires an outer-iteration context")
        if x.ndim != 4:
            raise ValueError(f"source_lens_light_swap expects [B,C,H,W], got {tuple(x.shape)}")
        target = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        light = self._coerce_light(x, lens_light_image, amp_b)
        src = source_image if source_image is not None else x
        src = src.to(dtype=x.dtype, device=x.device)
        if src.shape != light.shape:
            if src.shape[0] == light.shape[0] and src.shape[1] == 1 and light.shape[1] > 1 and src.shape[-2:] == light.shape[-2:]:
                src = src.expand(-1, light.shape[1], -1, -1)
            else:
                raise ValueError(f"source_lens_light_swap source/lens shape mismatch: {tuple(src.shape)} vs {tuple(light.shape)}")
        src = self._scale_component(src, amp_a)
        base = self._baseline_mask(baseline_regularizer_mask, target)
        if base.shape[1] == 1 and light.shape[1] > 1:
            base = base.expand(-1, light.shape[1], -1, -1)
        if target.shape[1] == 1 and light.shape[1] > 1:
            target = target.expand(-1, light.shape[1], -1, -1)
        light_for_baseline = light.detach() if self.detach_baseline else light
        ellipse_lens_light_image = light_for_baseline
        if self.radial_geometry == "elliptical_moments" and self.ellipse_moments_source == "host_lens_light":
            if host_lens_light_image is None:
                raise ValueError("ellipse_moments_source='host_lens_light' requires host_lens_light_image")
            ellipse_lens_light_image = host_lens_light_image
        _rr, bin_index = self._radial_bin_geometry(
            light_for_baseline,
            base,
            lens_light_image=ellipse_lens_light_image,
            observation_image=kwargs.get("observation_image", None),
            target=target,
            ellipse_profile_runtime=ellipse_profile_runtime,
            gt_kappa_center_yx=kwargs.get("gt_kappa_center_yx", None),
            gt_kappa_shape_hw=kwargs.get("gt_kappa_shape_hw", None),
            gt_lens_light_center_yx=kwargs.get("gt_lens_light_center_yx", None),
            gt_lens_light_shape_hw=kwargs.get("gt_lens_light_shape_hw", None),
            kappa_phys=kwargs.get("kappa_phys", None),
        )
        workspace_key = None
        if regularizer_inner_state_token is not None:
            workspace_key = (
                int(regularizer_temporal_state_token or 0),
                int(regularizer_outer_iter),
                int(regularizer_inner_state_token),
                regularizer_mask_cache_key,
                baseline_regularizer_mask_identity,
                int(bin_index.data_ptr()),
                tuple(bin_index.shape),
                str(bin_index.device),
                str(light.dtype),
            )
        if (
            workspace_key is not None
            and workspace_key == self._swap_inner_workspace_cache_key
            and isinstance(self._swap_inner_workspace_cache, dict)
        ):
            workspace = self._swap_inner_workspace_cache
        else:
            workspace = self._detached_inner_workspace(
                light=light,
                src=src,
                base=base,
                target=target,
                bin_index=bin_index,
                radial_baseline_workspace=radial_baseline_workspace,
                baseline_regularizer_mask_identity=baseline_regularizer_mask_identity,
                regularizer_mask_cache_key=regularizer_mask_cache_key,
                noise_sigma=noise_sigma,
                noise_sigma_static=noise_sigma_static,
                regularizer_outer_history=regularizer_outer_history,
                regularizer_outer_iter=regularizer_outer_iter,
                regularizer_temporal_state_token=regularizer_temporal_state_token,
            )
            if workspace_key is not None:
                self._swap_inner_workspace_cache_key = workspace_key
                self._swap_inner_workspace_cache = workspace

        self.last_diagnostics = workspace["diagnostics"]
        if not workspace["valid_lags"]:
            zero = torch.zeros(light.shape[0], dtype=light.dtype, device=light.device)
            return self._reduce_per_batch(zero, reduce)

        packed = workspace["packed"]
        pos = packed["positions"]
        weights = packed["weights"].to(dtype=light.dtype, device=light.device)
        bc = packed["bc_index"]
        cur_l = light.reshape(-1).index_select(0, pos)
        cur_s = src.reshape(-1).index_select(0, pos)
        u = 0.5 * (
            (cur_l - workspace["selected_hist_l"])
            - (cur_s - workspace["selected_hist_s"])
        )
        q = torch.relu(u - workspace["threshold"]) / workspace["denom_local"]
        residual_loss = q.pow(2) * workspace["gate"].to(dtype=light.dtype)
        batch_channels = int(light.shape[0] * light.shape[1])
        numerator = self._scatter_sum_by_bc(
            residual_loss * weights, bc, batch_channels
        )
        per_band = (numerator / workspace["norm"]).view(
            light.shape[0], light.shape[1]
        )
        per_batch = self._reduce_bands(per_band.clamp_min(0.0)) * self.weight
        return self._reduce_per_batch(per_batch, reduce)


class SourceLensedFluxInLensLightHolesRegularizer(LensLightArcClumpSuppressionRegularizer):
    """Penalize lensed-source flux inside detached lens-light radial holes.

    The lens-light hole mask is derived from the same radial/smooth baseline
    computation as ``lens_light_arc_clump_suppression``.  The mask is detached
    by default so the source regularizer cannot move the lens-light baseline to
    game the loss.  This regularizer should be used as a separate image-plane
    source regularizer rather than as a coupled boost/suppression rule.
    """

    regularizer_name = "source_lensed_flux_in_lens_light_holes"

    def __init__(
        self,
        *args,
        use_amplitude_scaled_source=True,
        source_floor=0.0,
        flux_positive="relu",
        detach_hole_mask=True,
        hole_mask_power=1.0,
        normalize_by="hole_weight",
        **kwargs,
    ):
        kwargs.setdefault("residual_mode", "hole")
        super().__init__(*args, **kwargs)
        self.use_amplitude_scaled_source = bool(use_amplitude_scaled_source)
        self.source_floor = float(source_floor or 0.0)
        self.flux_positive = str(flux_positive or "relu").lower()
        self.detach_hole_mask = bool(detach_hole_mask)
        self.hole_mask_power = float(hole_mask_power)
        self.normalize_by = str(normalize_by or "hole_weight").lower()
        if self.flux_positive not in {"relu", "softplus", "abs"}:
            raise ValueError("source_lensed_flux_in_lens_light_holes.flux_positive must be relu, softplus, or abs")
        if self.hole_mask_power <= 0.0:
            raise ValueError("source_lensed_flux_in_lens_light_holes.hole_mask_power must be positive")
        if self.normalize_by not in {"none", "arc_pixels", "hole_weight", "source_flux"}:
            raise ValueError(
                "source_lensed_flux_in_lens_light_holes.normalize_by must be "
                "none, arc_pixels, hole_weight, or source_flux"
            )

    def __call__(
        self,
        x,
        reduce="mean",
        amp_a=None,
        amp_b=None,
        lens_light_image=None,
        regularizer_mask=None,
        baseline_regularizer_mask=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        observation_image=None,
        **kwargs,
    ):
        if x.ndim != 4:
            raise ValueError(f"source_lensed_flux_in_lens_light_holes expects [B,C,H,W], got {tuple(x.shape)}")
        target = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        light = self._coerce_light(x, lens_light_image, amp_b)
        base = self._baseline_mask(baseline_regularizer_mask, target)
        if base.shape[1] == 1 and light.shape[1] > 1:
            base = base.expand(-1, light.shape[1], -1, -1)
        if target.shape[1] == 1 and light.shape[1] > 1:
            target = target.expand(-1, light.shape[1], -1, -1)
        if x.shape[1] == 1 and target.shape[1] > 1:
            source_img = x.expand(-1, target.shape[1], -1, -1)
        elif x.shape[1] == target.shape[1]:
            source_img = x
        else:
            raise ValueError(
                f"source image channels {x.shape[1]} are incompatible with hole mask channels {target.shape[1]}"
            )

        light_for_baseline = light.detach() if self.detach_baseline else light
        baseline_reference = self._baseline_reference_image(
            light_for_baseline,
            observation_image=observation_image,
            source_image=kwargs.get("source_image", None),
            amp_a=amp_a,
            target_mask=target,
        )
        if self.mode == "gaussian_highpass":
            baseline = self._gaussian_blur(baseline_reference)
            baseline_scale = self._sum_hw(torch.relu(baseline) * target) / self._sum_hw(target).clamp_min(self.eps)
            baseline_scale = baseline_scale.view(baseline_scale.shape[0], baseline_scale.shape[1], 1, 1)
        elif self.mode == "mask_mean_excess":
            baseline = self._mask_mean_baseline(baseline_reference, base)
            baseline_scale = baseline
        else:
            baseline = self._radial_bin_baseline(
                baseline_reference,
                base,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_kappa_shape_hw=gt_kappa_shape_hw,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                gt_lens_light_shape_hw=gt_lens_light_shape_hw,
                kappa_phys=kappa_phys,
                lens_light_image=light_for_baseline,
                observation_image=observation_image,
            )
            baseline_scale = baseline

        margin = self.margin_value + self.margin_fraction * torch.relu(baseline_scale)
        hole_mask = torch.relu(baseline - light - margin) * target
        if self.hole_mask_power != 1.0:
            hole_mask = hole_mask.clamp_min(0.0).pow(self.hole_mask_power)
        if self.detach_hole_mask:
            hole_mask = hole_mask.detach()

        if self.use_amplitude_scaled_source:
            source_img = self._scale_component(source_img, amp_a)
        source_flux = self._positive_flux(source_img, floor=self.source_floor, mode=self.flux_positive)
        if source_flux.shape[-2:] != hole_mask.shape[-2:]:
            source_flux = F.interpolate(source_flux, size=hole_mask.shape[-2:], mode="bilinear", align_corners=False)
        if source_flux.shape[1] == 1 and hole_mask.shape[1] > 1:
            source_flux = source_flux.expand(-1, hole_mask.shape[1], -1, -1)

        weighted_source = source_flux * hole_mask
        if self.loss_type == "l1":
            numerator = self._sum_hw(weighted_source)
        else:
            numerator = self._sum_hw(weighted_source.pow(2))

        if self.normalize_by == "none":
            denom = torch.ones_like(numerator)
        elif self.normalize_by == "arc_pixels":
            denom = self._sum_hw(target).clamp_min(self.eps)
        elif self.normalize_by == "source_flux":
            denom = self._sum_hw(source_flux.detach() * target).clamp_min(self.eps)
        else:
            denom = self._sum_hw(hole_mask.detach()).clamp_min(self.eps)
        per_band = numerator / denom
        per_batch = self._reduce_bands(per_band.clamp_min(0.0)) * self.weight
        return self._reduce_per_batch(per_batch, reduce)


class LensLightOutsideFootprintEnvelopeRegularizer(_ImagePlaneArcMaskMixin):
    """Softly limit lens-light flux outside the embedded measurement footprint.

    The cap is estimated from a thin ring just inside the measurement footprint
    and is detached before applying the outside-footprint hinge loss.  This
    prevents unconstrained outer lens-light pixels from becoming brighter than
    the observed boundary while still allowing diffuse low-level outskirts.
    """

    regularizer_name = "lens_light_outside_footprint_envelope"

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        boundary_width_pixels=3,
        envelope_quantile=0.95,
        cap_multiplier=1.0,
        cap_margin=0.0,
        loss_type="hinge_l2",
        normalize_by="outside_pixels",
        flux_positive="relu",
        use_amplitude_scaled_lens_light=True,
        detach_boundary=True,
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown lens_light_outside_footprint_envelope arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.boundary_width_pixels = int(boundary_width_pixels)
        self.envelope_quantile = float(envelope_quantile)
        self.cap_multiplier = float(cap_multiplier)
        self.cap_margin = float(cap_margin)
        self.loss_type = str(loss_type or "hinge_l2").lower()
        self.normalize_by = str(normalize_by or "outside_pixels").lower()
        self.flux_positive = str(flux_positive or "relu").lower()
        self.use_amplitude_scaled_lens_light = bool(use_amplitude_scaled_lens_light)
        self.detach_boundary = bool(detach_boundary)
        self.eps = float(eps)

        if self.boundary_width_pixels <= 0:
            raise ValueError("lens_light_outside_footprint_envelope.boundary_width_pixels must be positive")
        if not (0.0 <= self.envelope_quantile <= 1.0):
            raise ValueError("lens_light_outside_footprint_envelope.envelope_quantile must be in [0, 1]")
        if self.cap_multiplier < 0.0:
            raise ValueError("lens_light_outside_footprint_envelope.cap_multiplier must be non-negative")
        if self.cap_margin < 0.0:
            raise ValueError("lens_light_outside_footprint_envelope.cap_margin must be non-negative")
        if self.loss_type not in {"hinge_l1", "hinge_l2"}:
            raise ValueError("lens_light_outside_footprint_envelope.loss_type must be hinge_l1 or hinge_l2")
        if self.normalize_by not in {"outside_pixels", "violation_pixels", "none"}:
            raise ValueError(
                "lens_light_outside_footprint_envelope.normalize_by must be outside_pixels, violation_pixels, or none"
            )
        if self.flux_positive not in {"relu", "softplus", "abs", "none"}:
            raise ValueError("lens_light_outside_footprint_envelope.flux_positive must be relu, softplus, abs, or none")

    def _positive_light(self, img):
        if self.flux_positive == "none":
            return img
        return self._positive_flux(img, floor=0.0, mode=self.flux_positive)

    @staticmethod
    def _erode_binary(mask, radius):
        radius = int(radius)
        if radius <= 0:
            return mask
        k = 2 * radius + 1
        keep = -F.max_pool2d(-mask.float(), kernel_size=k, stride=1, padding=radius)
        return (keep > 0.5).to(dtype=mask.dtype)

    def _boundary_cap(self, flux, boundary):
        B, C, _, _ = flux.shape
        caps = []
        flat_flux = flux.flatten(2)
        flat_boundary = boundary.flatten(2) > 0.0
        fallback = flat_flux.amax(dim=2).detach()
        for b in range(B):
            row = []
            for c in range(C):
                vals = flat_flux[b, c][flat_boundary[b, c]]
                vals = vals[torch.isfinite(vals)]
                if vals.numel() == 0:
                    cap = fallback[b, c]
                else:
                    cap = torch.quantile(vals, self.envelope_quantile)
                row.append(cap)
            caps.append(torch.stack(row, dim=0))
        caps = torch.stack(caps, dim=0)
        if self.detach_boundary:
            caps = caps.detach()
        return (caps * self.cap_multiplier + self.cap_margin).view(B, C, 1, 1)

    def __call__(
        self,
        x,
        reduce="mean",
        amp_b=None,
        measurement_footprint_mask=None,
        **kwargs,
    ):
        allowed_context = {
            "current_variable",
            "kappa_phys",
            "source_phys",
            "lens_light_image",
            "observation_image",
            "gt_kappa_center_yx",
            "gt_kappa_shape_hw",
            "gt_lens_light_center_yx",
            "gt_lens_light_shape_hw",
            "gt_einstein_radius_pixels",
        }
        unknown = set(kwargs.keys()) - allowed_context
        if unknown:
            raise ValueError(f"unknown lens_light_outside_footprint_envelope call arguments: {sorted(unknown)}")
        if x.ndim != 4:
            raise ValueError(f"lens_light_outside_footprint_envelope expects [B,C,H,W], got {tuple(x.shape)}")
        if measurement_footprint_mask is None:
            raise ValueError(
                "lens_light_outside_footprint_envelope requires measurement_footprint_mask from the operator"
            )
        field = self._scale_component(x, amp_b) if self.use_amplitude_scaled_lens_light else x
        flux = self._positive_light(field)
        footprint = _coerce_regularizer_mask(
            measurement_footprint_mask,
            flux,
            name="lens_light_outside_footprint_envelope.measurement_footprint_mask",
        ).clamp(0.0, 1.0)
        inside = (footprint > 0.5).to(dtype=flux.dtype)
        outside = 1.0 - inside
        eroded = self._erode_binary(inside, self.boundary_width_pixels)
        boundary = (inside - eroded).clamp(0.0, 1.0)
        cap_ref = flux.detach() if self.detach_boundary else flux
        cap = self._boundary_cap(cap_ref, boundary)
        excess = torch.relu(flux - cap) * outside
        if self.loss_type == "hinge_l1":
            numerator = self._sum_hw(excess)
        else:
            numerator = self._sum_hw(excess.pow(2))
        if self.normalize_by == "none":
            denom = torch.ones_like(numerator)
        elif self.normalize_by == "violation_pixels":
            denom = self._sum_hw((excess.detach() > 0.0).to(dtype=flux.dtype)).clamp_min(self.eps)
        else:
            denom = self._sum_hw(outside).clamp_min(self.eps)
        per_band = numerator / denom
        per_batch = self._reduce_bands(per_band.clamp_min(0.0)) * self.weight
        return self._reduce_per_batch(per_batch, reduce)


class CentralSourceSuppressionRegularizer(_ImagePlaneArcMaskMixin, _ImagePlaneCoreMaskMixin):
    """Penalize lensed-source flux in a small central image-plane aperture.

    The input ``x`` is the rendered lensed-source component on the observation
    image grid.  The regularizer is intended to suppress demagnified central
    source leakage.  For the recommended use case, set
    ``target_variables: [convergence]`` so the loss shapes the mass mapping
    rather than directly dimming the source latent.
    """

    regularizer_name = "central_source_suppression"

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        center_mode="kappa_peak",
        center_x=None,
        center_y=None,
        center_search_radius_pixels=None,
        center_search_radius_arcsec=None,
        radius_pixels=6.0,
        radius_arcsec=None,
        core_softness_pixels=None,
        core_softness_arcsec=None,
        allowed_fraction_of_arc_peak=0.02,
        arc_peak_quantile=0.95,
        loss_type="huber",
        huber_delta=0.03,
        source_floor=0.0,
        flux_positive="relu",
        use_amplitude_scaled_source=True,
        detach_source=True,
        normalize_by="mask_area",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown central_source_suppression arguments: {sorted(kwargs.keys())}")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.center_mode = normalize_center_mode(center_mode or "kappa_peak")
        self.center_x = center_x
        self.center_y = center_y
        self.center_search_radius_pixels = _float_or_none(center_search_radius_pixels)
        self.center_search_radius_arcsec = _float_or_none(center_search_radius_arcsec)
        if self.center_search_radius_pixels is not None and self.center_search_radius_arcsec is not None:
            raise ValueError("central_source_suppression.center_search_radius_pixels and center_search_radius_arcsec are mutually exclusive")
        self.core_radius_pixels = _float_or_none(radius_pixels)
        self.core_radius_arcsec = _float_or_none(radius_arcsec)
        if self.core_radius_pixels is not None and self.core_radius_arcsec is not None:
            raise ValueError("central_source_suppression.radius_pixels and radius_arcsec are mutually exclusive")
        if self.core_radius_pixels is None and self.core_radius_arcsec is None:
            self.core_radius_pixels = 6.0
        self.core_radius_er_ratio = None
        self.core_softness_pixels = _float_or_none(core_softness_pixels)
        self.core_softness_arcsec = _float_or_none(core_softness_arcsec)
        if self.core_softness_pixels is not None and self.core_softness_arcsec is not None:
            raise ValueError("central_source_suppression.core_softness_pixels and core_softness_arcsec are mutually exclusive")
        self.allowed_fraction_of_arc_peak = float(allowed_fraction_of_arc_peak)
        self.arc_peak_quantile = float(arc_peak_quantile)
        self.loss_type = str(loss_type or "huber").lower()
        self.huber_delta = float(huber_delta)
        self.source_floor = float(source_floor or 0.0)
        self.flux_positive = str(flux_positive or "relu").lower()
        self.use_amplitude_scaled_source = bool(use_amplitude_scaled_source)
        self.detach_source = bool(detach_source)
        self.normalize_by = str(normalize_by or "mask_area").lower()
        self.eps = float(eps)

        if self.allowed_fraction_of_arc_peak < 0.0:
            raise ValueError("central_source_suppression.allowed_fraction_of_arc_peak must be non-negative")
        if not (0.0 <= self.arc_peak_quantile <= 1.0):
            raise ValueError("central_source_suppression.arc_peak_quantile must be in [0, 1]")
        if self.loss_type not in {"l1", "l2", "huber"}:
            raise ValueError("central_source_suppression.loss_type must be l1, l2, or huber")
        if self.huber_delta <= 0.0:
            raise ValueError("central_source_suppression.huber_delta must be positive")
        if self.flux_positive not in {"relu", "softplus", "abs"}:
            raise ValueError("central_source_suppression.flux_positive must be relu, softplus, or abs")
        if self.normalize_by not in {"mask_area", "none"}:
            raise ValueError("central_source_suppression.normalize_by must be mask_area or none")

    def _center_mask(
        self,
        x,
        *,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
    ):
        return self._circular_core_mask(
            x,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
        )

    def _arc_peak(self, flux, arc):
        B, C, H, W = flux.shape
        peaks = []
        flat_flux = flux.flatten(2)
        flat_arc = arc.flatten(2) > 0.0
        fallback = flat_flux.amax(dim=2)
        for b in range(B):
            row = []
            for c in range(C):
                vals = flat_flux[b, c][flat_arc[b, c]]
                vals = vals[vals > self.eps]
                if vals.numel() == 0:
                    row.append(fallback[b, c])
                else:
                    row.append(torch.quantile(vals, self.arc_peak_quantile))
            peaks.append(torch.stack(row, dim=0))
        return torch.stack(peaks, dim=0).detach()

    def _penalty(self, excess):
        if self.loss_type == "l1":
            return excess
        if self.loss_type == "l2":
            return excess.pow(2)
        delta = torch.as_tensor(self.huber_delta, dtype=excess.dtype, device=excess.device)
        abs_x = excess.abs()
        quad = torch.minimum(abs_x, delta)
        lin = abs_x - quad
        return 0.5 * quad.pow(2) / delta + lin

    def __call__(
        self,
        x,
        reduce="mean",
        amp_a=None,
        regularizer_mask=None,
        source_image_detached_source=None,
        current_variable=None,
        gt_kappa_center_yx=None,
        gt_kappa_shape_hw=None,
        gt_lens_light_center_yx=None,
        gt_lens_light_shape_hw=None,
        kappa_phys=None,
        lens_light_image=None,
        **kwargs,
    ):
        if x.ndim != 4:
            raise ValueError(f"central_source_suppression expects [B,C,H,W], got {tuple(x.shape)}")
        source_img = x
        if self.detach_source:
            if source_image_detached_source is None:
                raise ValueError(
                    "central_source_suppression.detach_source requires source_image_detached_source "
                    "from the operator"
                )
            source_img = source_image_detached_source.to(dtype=x.dtype, device=x.device)
            if source_img.shape != x.shape:
                raise ValueError(
                    f"source_image_detached_source shape {tuple(source_img.shape)} does not match "
                    f"central_source_suppression input shape {tuple(x.shape)}"
                )
        if self.use_amplitude_scaled_source:
            source_img = self._scale_component(source_img, amp_a)
        flux = self._positive_flux(source_img, floor=self.source_floor, mode=self.flux_positive)
        center = self._center_mask(
            x,
            gt_kappa_center_yx=gt_kappa_center_yx,
            gt_kappa_shape_hw=gt_kappa_shape_hw,
            gt_lens_light_center_yx=gt_lens_light_center_yx,
            gt_lens_light_shape_hw=gt_lens_light_shape_hw,
            kappa_phys=kappa_phys,
            lens_light_image=lens_light_image,
        )
        if center.shape[1] == 1 and flux.shape[1] > 1:
            center = center.expand(-1, flux.shape[1], -1, -1)
        elif center.shape[1] != flux.shape[1]:
            raise ValueError(
                f"central_source_suppression center mask channels {center.shape[1]} are incompatible "
                f"with source image channels {flux.shape[1]}"
            )

        arc = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        if arc.shape[1] == 1 and flux.shape[1] > 1:
            arc = arc.expand(-1, flux.shape[1], -1, -1)
        elif arc.shape[1] != flux.shape[1]:
            raise ValueError(
                f"central_source_suppression arc mask channels {arc.shape[1]} are incompatible "
                f"with source image channels {flux.shape[1]}"
            )

        arc_peak = self._arc_peak(flux.detach(), arc.detach()).view(flux.shape[0], flux.shape[1], 1, 1)
        allowed = self.allowed_fraction_of_arc_peak * arc_peak
        excess = torch.relu(flux - allowed) * center
        numerator = self._sum_hw(self._penalty(excess))
        if self.normalize_by == "mask_area":
            denom = self._sum_hw(center).clamp_min(self.eps)
            per_band = numerator / denom
        else:
            per_band = numerator
        per_batch = self._reduce_bands(per_band) * self.weight
        return self._reduce_per_batch(per_batch, reduce)


class SourceCentroidPositionRegularizer:
    """Constrain only the global source-light centroid to an explicit region."""

    regularizer_name = "source_centroid_position"
    diagnostic_names = (
        "centroid_x_arcsec",
        "centroid_y_arcsec",
        "target_x_arcsec",
        "target_y_arcsec",
        "centroid_displacement_arcsec",
        "radius_arcsec",
        "outside_radius_hinge",
    )

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        weight=1.0,
        center_x_arcsec=None,
        center_y_arcsec=None,
        radius_arcsec=None,
        source_grid_center_x_arcsec=0.0,
        source_grid_center_y_arcsec=0.0,
        loss_type="outside_l1",
        normalize_by="none",
        source_floor=0.0,
        flux_positive="relu",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown source_centroid_position arguments: {sorted(kwargs.keys())}")
        if center_x_arcsec is None or center_y_arcsec is None or radius_arcsec is None:
            raise ValueError(
                "source_centroid_position requires explicit center_x_arcsec, "
                "center_y_arcsec, and radius_arcsec"
            )
        self.image_shape = tuple(int(v) for v in image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.weight = float(weight)
        self.center_x_arcsec = float(center_x_arcsec)
        self.center_y_arcsec = float(center_y_arcsec)
        self.source_grid_center_x_arcsec = float(source_grid_center_x_arcsec)
        self.source_grid_center_y_arcsec = float(source_grid_center_y_arcsec)
        if not np.isfinite(self.source_grid_center_x_arcsec) or not np.isfinite(self.source_grid_center_y_arcsec):
            raise ValueError("source_centroid_position source-grid center must be finite")
        self.radius_arcsec = float(radius_arcsec)
        if self.radius_arcsec <= 0.0:
            raise ValueError("source_centroid_position.radius_arcsec must be positive")
        self.loss_type = str(loss_type or "outside_l1").strip().lower()
        if self.loss_type != "outside_l1":
            raise ValueError("source_centroid_position.loss_type must be outside_l1")
        self.normalize_by = str(normalize_by or "none").strip().lower()
        if self.normalize_by != "none":
            raise ValueError("source_centroid_position.normalize_by must be none")
        self.source_floor = float(source_floor or 0.0)
        self.flux_positive = str(flux_positive or "relu").strip().lower()
        if self.flux_positive not in {"relu", "softplus", "abs"}:
            raise ValueError("source_centroid_position.flux_positive must be relu, softplus, or abs")
        self.eps = float(eps)
        self.last_diagnostics = {}

    def _positive_flux(self, x):
        if self.flux_positive == "abs":
            return torch.relu(torch.abs(x) - self.source_floor)
        if self.flux_positive == "softplus":
            return F.softplus(x - self.source_floor)
        return torch.relu(x - self.source_floor)

    def _centroid_components(self, x):
        if x.ndim != 4:
            raise ValueError(f"source_centroid_position expects source [B,C,H,W], got {tuple(x.shape)}")
        _, _, H, W = x.shape
        if (H, W) != self.image_shape:
            raise ValueError(
                f"source_centroid_position expected source shape {self.image_shape}, got {(H, W)}"
            )
        flux = self._positive_flux(x).sum(dim=1)
        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=x.dtype, device=x.device),
            torch.arange(W, dtype=x.dtype, device=x.device),
            indexing="ij",
        )
        x_arcsec = (xx - 0.5 * float(W - 1)) * self.pixel_scale + self.source_grid_center_x_arcsec
        y_arcsec = (yy - 0.5 * float(H - 1)) * self.pixel_scale + self.source_grid_center_y_arcsec
        total = flux.flatten(1).sum(dim=1)
        safe_total = total.clamp_min(self.eps)
        centroid_x = (flux * x_arcsec).flatten(1).sum(dim=1) / safe_total
        centroid_y = (flux * y_arcsec).flatten(1).sum(dim=1) / safe_total
        has_flux = total > self.eps
        target_x = torch.full_like(centroid_x, self.center_x_arcsec)
        target_y = torch.full_like(centroid_y, self.center_y_arcsec)
        # An exactly empty source carries no meaningful centroid and therefore
        # receives no positional force until positive source flux exists.
        centroid_x = torch.where(has_flux, centroid_x, target_x)
        centroid_y = torch.where(has_flux, centroid_y, target_y)
        displacement = torch.sqrt(
            (centroid_x - target_x).pow(2) + (centroid_y - target_y).pow(2) + self.eps
        )
        hinge = torch.relu(displacement / self.radius_arcsec - 1.0)
        return {
            "flux": flux,
            "has_flux": has_flux,
            "centroid_x_arcsec": centroid_x,
            "centroid_y_arcsec": centroid_y,
            "target_x_arcsec": target_x,
            "target_y_arcsec": target_y,
            "centroid_displacement_arcsec": displacement,
            "radius_arcsec": torch.full_like(displacement, self.radius_arcsec),
            "outside_radius_hinge": hinge,
        }

    def __call__(self, x, reduce="mean", **kwargs):
        components = self._centroid_components(x)
        hinge = components["outside_radius_hinge"]
        per_batch = self.weight * hinge
        self.last_diagnostics = {
            name: components[name].detach() for name in self.diagnostic_names
        }
        if reduce == "sum":
            return per_batch.sum()
        if reduce == "mean":
            return per_batch.mean()
        return per_batch

    def save_final_position_diagnostic(
        self,
        *,
        output_dir,
        diagnostic_id,
        diagnostic_key=None,
        source_phys,
        run_index=0,
        sample_offset=0,
        stage_name=None,
        registry=None,
    ):
        """Visualize the exact source centroid geometry used by the penalty."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        from pathlib import Path

        source = source_phys.detach()
        if source.ndim == 3:
            source = source.unsqueeze(0)
        components = self._centroid_components(source)
        B, _, H, W = source.shape
        x_half = 0.5 * float(W - 1) * self.pixel_scale
        y_half = 0.5 * float(H - 1) * self.pixel_scale
        extent = (
            self.source_grid_center_x_arcsec - x_half,
            self.source_grid_center_x_arcsec + x_half,
            self.source_grid_center_y_arcsec - y_half,
            self.source_grid_center_y_arcsec + y_half,
        )
        diag_name = str(diagnostic_id or self.regularizer_name)
        out_dir = Path(output_dir)
        if registry is None:
            out_dir.mkdir(parents=True, exist_ok=True)
        saved = []

        for b in range(B):
            sample_index = int(sample_offset) + b
            source_2d = source[b].sum(dim=0).detach().float().cpu().numpy()
            flux_2d = components["flux"][b].detach().float().cpu().numpy()
            centroid_x = float(components["centroid_x_arcsec"][b].detach().cpu())
            centroid_y = float(components["centroid_y_arcsec"][b].detach().cpu())
            target_x = float(components["target_x_arcsec"][b].detach().cpu())
            target_y = float(components["target_y_arcsec"][b].detach().cpu())
            displacement = float(components["centroid_displacement_arcsec"][b].detach().cpu())
            hinge = float(components["outside_radius_hinge"][b].detach().cpu())
            has_flux = bool(components["has_flux"][b].detach().cpu())

            payload = {
                "source": source[b : b + 1],
                "positive_flux": components["flux"][b : b + 1],
                "centroid_x_arcsec": centroid_x,
                "centroid_y_arcsec": centroid_y,
                "target_x_arcsec": target_x,
                "target_y_arcsec": target_y,
                "radius_arcsec": self.radius_arcsec,
                "outside_radius_hinge": hinge,
                "flux_positive": self.flux_positive,
                "source_floor": self.source_floor,
            }
            fingerprint = fingerprint_payload(payload)
            if registry is not None:
                out_path, should_render = registry.reserve(
                    kind="regularizers/source_centroid_position",
                    diagnostic_id=diag_name,
                    fingerprint=fingerprint,
                    request={"run": int(run_index), "sample": sample_index, "stage": stage_name},
                    metadata={
                        "dynamic": True,
                        "diag_key": str(diagnostic_key or diag_name),
                    },
                )
            else:
                out_path = out_dir / (
                    f"final_source_centroid_{diag_name}_run{int(run_index):04d}_sample{sample_index:04d}.png"
                )
                should_render = True

            if should_render:
                fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
                ax = axes[0]
                imshow_tensor(ax, source_2d, cmap="gray", physical_extent=extent)
                ax.add_patch(
                    Circle(
                        (target_x, target_y),
                        self.radius_arcsec,
                        fill=False,
                        edgecolor="cyan",
                        linewidth=1.5,
                        linestyle="--",
                    )
                )
                ax.scatter([target_x], [target_y], marker="+", s=110, c="cyan", label="target")
                ax.scatter([centroid_x], [centroid_y], marker="x", s=80, c="lime", label="source centroid")
                ax.plot([target_x, centroid_x], [target_y, centroid_y], color="lime", linewidth=1.0, alpha=0.8)
                ax.set_title("Final source + centroid constraint")
                ax.set_xlabel("source x [arcsec]")
                ax.set_ylabel("source y [arcsec]")
                ax.legend(loc="best", fontsize=8)

                ax = axes[1]
                imshow_tensor(ax, flux_2d, cmap="magma", physical_extent=extent)
                ax.add_patch(
                    Circle(
                        (target_x, target_y),
                        self.radius_arcsec,
                        fill=False,
                        edgecolor="cyan",
                        linewidth=1.5,
                        linestyle="--",
                    )
                )
                ax.scatter([target_x], [target_y], marker="+", s=110, c="cyan")
                ax.scatter([centroid_x], [centroid_y], marker="x", s=80, c="lime")
                ax.set_title("Positive flux used for centroid")
                ax.set_xlabel("source x [arcsec]")
                ax.set_ylabel("source y [arcsec]")
                text = (
                    "Source centroid position\n"
                    f"centroid: ({centroid_x:+.5f}, {centroid_y:+.5f}) arcsec\n"
                    f"target:   ({target_x:+.5f}, {target_y:+.5f}) arcsec\n"
                    f"displacement: {displacement:.5f} arcsec\n"
                    f"radius: {self.radius_arcsec:.5f} arcsec\n"
                    f"outside hinge: {hinge:.5f}\n"
                    f"regularizer weight: {self.weight:.4g}\n"
                    f"positive flux present: {has_flux}"
                )
                ax.text(
                    0.02,
                    0.02,
                    text,
                    transform=ax.transAxes,
                    va="bottom",
                    ha="left",
                    family="monospace",
                    fontsize=8,
                    color="white",
                    bbox={"facecolor": "black", "alpha": 0.65, "pad": 4},
                )

                fig.suptitle(
                    f"{self.regularizer_name}:{diag_name} | run={int(run_index):04d} sample={sample_index:04d}"
                )
                fig.tight_layout(rect=(0, 0, 1, 0.94))
                fig.savefig(out_path, dpi=150)
                plt.close(fig)
            saved.append(str(out_path))
        return saved


class SourceArcSupportFromBackprojectionRegularizer(_ImagePlaneArcMaskMixin, _GaussianLowpassMixin):
    """Encourage source-plane flux to overlap the back-projected arc-mask support."""

    regularizer_name = "source_arc_support_from_backprojection"
    diagnostic_names = (
        "eligible_arc_pixels",
        "used_arc_pixels",
        "arc_pixel_cap_applied",
        "support_mean",
        "brightness_mean",
        "coverage_mean",
    )
    _FLUX_MEAN_CHUNK_SIZE = 256

    def __init__(
        self,
        image_shape,
        pixel_scale,
        device="cpu",
        physical_model=None,
        weight=1.0,
        source_support_sigma_pixels=None,
        source_support_sigma_arcsec=None,
        source_support_mode="density",
        source_support_b_free=None,
        source_support_c_min=None,
        source_support_dilation_pixels=0,
        source_support_dilation_arcsec=None,
        source_support_soft_sigma_pixels=0.0,
        source_support_soft_sigma_arcsec=None,
        max_arc_pixels=_MAX_ARC_PIXELS_UNSET,
        detach_backprojection=True,
        source_floor=0.0,
        flux_positive="relu",
        loss_type="dice",
        normalize_by="source_flux",
        inside_compact_weight=0.0,
        inside_compact_loss_type="l1",
        inside_compact_area_mode="none",
        inside_compact_area_scale=1.0,
        inside_compact_area_arcsec2=None,
        inside_compact_gt_source_area_policy="rel_peak",
        inside_compact_gt_source_threshold=0.01,
        inside_compact_support_threshold=0.5,
        inside_compact_normalize_by="none",
        eps=1.0e-12,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"unknown source_arc_support_from_backprojection arguments: {sorted(kwargs.keys())}")
        if physical_model is None:
            raise ValueError("source_arc_support_from_backprojection requires physical_model")
        self.image_shape = tuple(image_shape)
        self.pixel_scale = float(pixel_scale)
        self.device = device
        self.physical_model = physical_model
        self.weight = float(weight)
        self.source_support_sigma_pixels = _float_or_none(source_support_sigma_pixels)
        self.source_support_sigma_arcsec = _float_or_none(source_support_sigma_arcsec)
        if self.source_support_sigma_pixels is not None and self.source_support_sigma_arcsec is not None:
            raise ValueError("source_arc_support_from_backprojection.source_support_sigma_pixels and source_support_sigma_arcsec are mutually exclusive")
        self.source_support_mode = str(source_support_mode or "density").lower()
        self.source_support_b_free = _float_or_none(source_support_b_free)
        self.source_support_c_min = _float_or_none(source_support_c_min)
        self.source_support_dilation_pixels = _float_or_none(source_support_dilation_pixels)
        self.source_support_dilation_arcsec = _float_or_none(source_support_dilation_arcsec)
        if self.source_support_dilation_pixels is not None and self.source_support_dilation_arcsec is not None:
            raise ValueError("source_arc_support_from_backprojection.source_support_dilation_pixels and source_support_dilation_arcsec are mutually exclusive")
        self.source_support_soft_sigma_pixels = _float_or_none(source_support_soft_sigma_pixels)
        self.source_support_soft_sigma_arcsec = _float_or_none(source_support_soft_sigma_arcsec)
        if self.source_support_soft_sigma_pixels is not None and self.source_support_soft_sigma_arcsec is not None:
            raise ValueError("source_arc_support_from_backprojection.source_support_soft_sigma_pixels and source_support_soft_sigma_arcsec are mutually exclusive")
        if max_arc_pixels is _MAX_ARC_PIXELS_UNSET:
            # Preserve the established density-mode cap while defining the new
            # flux_mean mode scientifically with all eligible rays by default.
            self.max_arc_pixels = 512 if self.source_support_mode == "density" else None
        elif not _is_configured(max_arc_pixels):
            self.max_arc_pixels = None
        else:
            self.max_arc_pixels = int(max_arc_pixels)
        self.detach_backprojection = bool(detach_backprojection)
        self.source_floor = float(source_floor or 0.0)
        self.flux_positive = str(flux_positive or "relu").lower()
        self.loss_type = str(loss_type or "dice").lower()
        self.normalize_by = str(normalize_by or "source_flux").lower()
        self.inside_compact_weight = float(inside_compact_weight or 0.0)
        self.inside_compact_loss_type = str(inside_compact_loss_type or "l1").lower()
        self.inside_compact_area_mode = str(inside_compact_area_mode or "none").lower()
        self.inside_compact_area_scale = float(inside_compact_area_scale if inside_compact_area_scale is not None else 1.0)
        self.inside_compact_area_arcsec2 = _float_or_none(inside_compact_area_arcsec2)
        self.inside_compact_gt_source_area_policy = str(inside_compact_gt_source_area_policy or "rel_peak").strip().lower()
        self.inside_compact_gt_source_threshold = float(inside_compact_gt_source_threshold)
        self.inside_compact_support_threshold = float(inside_compact_support_threshold)
        self.inside_compact_normalize_by = str(inside_compact_normalize_by or "none").lower()
        self.eps = float(eps)
        if self.source_support_mode not in {"density", "rasterized", "flux_mean"}:
            raise ValueError(
                "source_arc_support_from_backprojection.source_support_mode must be "
                "density, rasterized, or flux_mean"
            )
        if self.source_support_mode in {"density", "flux_mean"} and self._source_support_sigma_pixels() <= 0.0:
            raise ValueError(
                "source_arc_support_from_backprojection density/flux_mean support requires "
                "a positive source_support_sigma"
            )
        if self.source_support_mode == "flux_mean":
            if self.source_support_b_free is None or self.source_support_b_free <= 0.0:
                raise ValueError(
                    "source_arc_support_from_backprojection flux_mean requires "
                    "source_support_b_free > 0"
                )
            if self.source_support_c_min is None or self.source_support_c_min < 0.0:
                raise ValueError(
                    "source_arc_support_from_backprojection flux_mean requires "
                    "source_support_c_min >= 0"
                )
        if self._source_support_dilation_pixels() < 0:
            raise ValueError("source_arc_support_from_backprojection.source_support_dilation must be non-negative")
        if self._source_support_soft_sigma_pixels() < 0.0:
            raise ValueError("source_arc_support_from_backprojection.source_support_soft_sigma must be non-negative")
        if self.max_arc_pixels is not None and self.max_arc_pixels <= 0:
            raise ValueError("max_arc_pixels must be positive")
        if self.flux_positive not in {"relu", "softplus", "abs"}:
            raise ValueError("source_arc_support_from_backprojection.flux_positive must be relu, softplus, or abs")
        if self.loss_type not in {"dice", "outside_l1", "outside_l2"}:
            raise ValueError("source_arc_support_from_backprojection.loss_type must be dice, outside_l1, or outside_l2")
        if self.normalize_by not in {"source_flux", "outside_pixels", "support_pixels", "none"}:
            raise ValueError("source_arc_support_from_backprojection.normalize_by must be source_flux, outside_pixels, support_pixels, or none")
        if self.inside_compact_loss_type not in {"l1", "l2"}:
            raise ValueError("source_arc_support_from_backprojection.inside_compact_loss_type must be l1 or l2")
        if self.inside_compact_area_mode not in {"none", "backproject_area_scaled", "fixed_area", "gt_source_area_scaled"}:
            raise ValueError(
                "source_arc_support_from_backprojection.inside_compact_area_mode must be "
                "none, backproject_area_scaled, fixed_area, or gt_source_area_scaled"
            )
        if self.inside_compact_area_mode == "fixed_area" and self.inside_compact_area_arcsec2 is None:
            raise ValueError("inside_compact_area_mode='fixed_area' requires inside_compact_area_arcsec2")
        if self.inside_compact_area_scale < 0.0:
            raise ValueError("source_arc_support_from_backprojection.inside_compact_area_scale must be non-negative")
        if self.inside_compact_gt_source_area_policy not in _GT_SOURCE_AREA_POLICIES:
            raise ValueError(
                "source_arc_support_from_backprojection.inside_compact_gt_source_area_policy must be one of "
                f"{sorted(_GT_SOURCE_AREA_POLICIES)}, got {self.inside_compact_gt_source_area_policy!r}"
            )
        if self.inside_compact_gt_source_threshold < 0.0:
            raise ValueError("source_arc_support_from_backprojection.inside_compact_gt_source_threshold must be non-negative")
        if self.inside_compact_gt_source_area_policy == "flux_fraction" and not (0.0 < self.inside_compact_gt_source_threshold <= 1.0):
            raise ValueError(
                "source_arc_support_from_backprojection.inside_compact_gt_source_threshold must be in (0, 1] "
                "when inside_compact_gt_source_area_policy='flux_fraction'"
            )
        if self.inside_compact_weight < 0.0:
            raise ValueError("source_arc_support_from_backprojection.inside_compact_weight must be non-negative")
        if not (0.0 <= self.inside_compact_support_threshold <= 1.0):
            raise ValueError("source_arc_support_from_backprojection.inside_compact_support_threshold must be in [0, 1]")
        if self.inside_compact_normalize_by not in {"inside_noncompact_pixels", "inside_pixels", "source_flux", "none"}:
            raise ValueError(
                "source_arc_support_from_backprojection.inside_compact_normalize_by must be "
                "inside_noncompact_pixels, inside_pixels, source_flux, or none"
            )
        self._rasterized_arc_index_cache = {}
        self.last_diagnostics = {}
        self._last_flux_mean_maps = None

    def _source_support_sigma_pixels(self):
        source_pixel_scale = _source_pixel_scale_from_physical_model(
            self.physical_model,
            name="source_arc_support_from_backprojection.source_support_sigma",
        )
        return _resolve_pixels_or_arcsec(
            name="source_arc_support_from_backprojection.source_support_sigma",
            pixels_value=self.source_support_sigma_pixels,
            arcsec_value=self.source_support_sigma_arcsec,
            pixel_scale=source_pixel_scale,
            default_pixels=2.0,
        )

    def _source_support_dilation_pixels(self):
        source_pixel_scale = _source_pixel_scale_from_physical_model(
            self.physical_model,
            name="source_arc_support_from_backprojection.source_support_dilation",
        )
        return _resolve_pixels_or_arcsec(
            name="source_arc_support_from_backprojection.source_support_dilation",
            pixels_value=self.source_support_dilation_pixels,
            arcsec_value=self.source_support_dilation_arcsec,
            pixel_scale=source_pixel_scale,
            default_pixels=0,
            integer=True,
            rounding="round",
        )

    def _source_support_soft_sigma_pixels(self):
        source_pixel_scale = _source_pixel_scale_from_physical_model(
            self.physical_model,
            name="source_arc_support_from_backprojection.source_support_soft_sigma",
        )
        return _resolve_pixels_or_arcsec(
            name="source_arc_support_from_backprojection.source_support_soft_sigma",
            pixels_value=self.source_support_soft_sigma_pixels,
            arcsec_value=self.source_support_soft_sigma_arcsec,
            pixel_scale=source_pixel_scale,
            default_pixels=0.0,
        )

    @staticmethod
    def _coerce_backprojection_arc_mask(arc_mask, source_phys, source_pixel_i, *, name):
        B, C = source_phys.shape[:2]
        mask = arc_mask.to(dtype=source_phys.dtype, device=source_phys.device)
        if source_pixel_i.ndim != 4:
            raise ValueError(f"{name} source-pixel coordinates must be [B,C,H,W]")
        if mask.shape[-2:] != source_pixel_i.shape[-2:]:
            mask = F.interpolate(mask, size=source_pixel_i.shape[-2:], mode="nearest")
        if mask.shape[0] == 1 and B > 1:
            mask = mask.expand(B, -1, -1, -1)
        elif mask.shape[0] != B:
            raise ValueError(
                f"{name} arc mask batch {mask.shape[0]} is incompatible with source batch {B}"
            )
        if mask.shape[1] == 1 and C > 1:
            mask = mask.expand(-1, C, -1, -1)
        elif mask.shape[1] != C:
            raise ValueError(
                f"{name} arc mask channels {mask.shape[1]} are incompatible with source channels {C}"
            )
        if source_pixel_i.shape[0] == 1 and B > 1:
            source_pixel_i = source_pixel_i.expand(B, -1, -1, -1)
        elif source_pixel_i.shape[0] != B:
            raise ValueError(
                f"{name} source-pixel batch {source_pixel_i.shape[0]} is incompatible with source batch {B}"
            )
        if source_pixel_i.shape[1] not in {1, C}:
            raise ValueError(
                f"{name} source-pixel channels {source_pixel_i.shape[1]} are incompatible with source channels {C}"
            )
        return mask.clamp(0.0, 1.0)

    def _packed_backprojection_rays(
        self,
        source_phys,
        source_pixel_i,
        source_pixel_j,
        arc_mask,
        *,
        source_flux_proxy=None,
    ):
        """Pack all active image rays across B*C without Python channel loops."""
        B, C = source_phys.shape[:2]
        i_s = source_pixel_i.to(dtype=source_phys.dtype, device=source_phys.device)
        j_s = source_pixel_j.to(dtype=source_phys.dtype, device=source_phys.device)
        if i_s.shape != j_s.shape:
            raise ValueError(
                f"source-pixel coordinate shapes differ: {tuple(i_s.shape)} vs {tuple(j_s.shape)}"
            )
        if i_s.ndim != 4:
            raise ValueError(f"source-pixel coordinates must be [B,C,H,W], got {tuple(i_s.shape)}")
        if i_s.shape[0] == 1 and B > 1:
            i_s = i_s.expand(B, -1, -1, -1)
            j_s = j_s.expand(B, -1, -1, -1)
        elif i_s.shape[0] != B:
            raise ValueError(f"source-pixel batch {i_s.shape[0]} does not match B={B}")
        if i_s.shape[1] == 1 and C > 1:
            i_s = i_s.expand(-1, C, -1, -1)
            j_s = j_s.expand(-1, C, -1, -1)
        elif i_s.shape[1] != C:
            raise ValueError(f"source-pixel channels {i_s.shape[1]} do not match C={C}")
        arc = self._coerce_backprojection_arc_mask(
            arc_mask, source_phys, i_s, name="source_arc_support_from_backprojection"
        )
        if self.detach_backprojection:
            i_s = i_s.detach()
            j_s = j_s.detach()

        active = (arc > 0.5).nonzero(as_tuple=False)
        num_groups = B * C
        eligible_counts = torch.zeros(num_groups, dtype=torch.long, device=source_phys.device)
        if active.numel() == 0:
            return {
                "arc": arc,
                "active": active,
                "group_idx": torch.empty(0, dtype=torch.long, device=source_phys.device),
                "coord_i": torch.empty(0, dtype=source_phys.dtype, device=source_phys.device),
                "coord_j": torch.empty(0, dtype=source_phys.dtype, device=source_phys.device),
                "flux": None,
                "eligible_counts": eligible_counts.view(B, C),
                "used_counts": eligible_counts.view(B, C),
                "cap_flags": torch.zeros((B, C), dtype=source_phys.dtype, device=source_phys.device),
            }

        b_idx, c_idx, y_idx, x_idx = active.unbind(dim=1)
        group_idx = b_idx * C + c_idx
        eligible_counts = torch.bincount(group_idx, minlength=num_groups)

        selected_rows = torch.arange(active.shape[0], device=source_phys.device)
        cap = self.max_arc_pixels
        cap_flags = eligible_counts > int(cap) if cap is not None else torch.zeros_like(eligible_counts, dtype=torch.bool)
        if cap is not None and bool(cap_flags.any()):
            cap = int(cap)
            if cap < 1:
                raise ValueError("max_arc_pixels must be positive when configured")
            starts = torch.cumsum(eligible_counts, dim=0) - eligible_counts
            k = torch.arange(cap, device=source_phys.device).view(1, cap)
            counts2 = eligible_counts.view(-1, 1)
            if cap == 1:
                sampled_local = torch.zeros_like(k).expand(num_groups, -1)
            else:
                sampled_local = torch.round(
                    k.to(source_phys.dtype)
                    * (counts2.to(source_phys.dtype) - 1.0).clamp_min(0.0)
                    / float(cap - 1)
                ).long()
            uncapped_local = k.expand(num_groups, -1)
            local = torch.where(counts2 > cap, sampled_local, uncapped_local)
            valid = local < counts2
            selected_rows = (starts.view(-1, 1) + local)[valid]
            active = active[selected_rows]
            b_idx, c_idx, y_idx, x_idx = active.unbind(dim=1)
            group_idx = b_idx * C + c_idx

        coord_i = i_s[b_idx, c_idx, y_idx, x_idx]
        coord_j = j_s[b_idx, c_idx, y_idx, x_idx]
        flux = None
        if source_flux_proxy is not None:
            proxy = source_flux_proxy.to(dtype=source_phys.dtype, device=source_phys.device)
            if proxy.ndim == 3:
                proxy = proxy.unsqueeze(1)
            if proxy.ndim != 4 or proxy.shape[-2:] != arc.shape[-2:]:
                raise ValueError(
                    "source_arc_support_from_backprojection flux_mean source_flux_proxy must be "
                    f"[B,C,H,W] on the image grid, got {tuple(proxy.shape)}"
                )
            if proxy.shape[0] == 1 and B > 1:
                proxy = proxy.expand(B, -1, -1, -1)
            elif proxy.shape[0] != B:
                raise ValueError(f"flux_mean source_flux_proxy batch {proxy.shape[0]} does not match B={B}")
            if proxy.shape[1] == 1 and C > 1:
                proxy = proxy.expand(-1, C, -1, -1)
            elif proxy.shape[1] != C:
                raise ValueError(f"flux_mean source_flux_proxy channels {proxy.shape[1]} do not match C={C}")
            proxy = torch.relu(proxy).detach()
            flux = proxy[b_idx, c_idx, y_idx, x_idx]

        used_counts = torch.bincount(group_idx, minlength=num_groups)
        return {
            "arc": arc,
            "active": active,
            "group_idx": group_idx,
            "coord_i": coord_i,
            "coord_j": coord_j,
            "flux": flux,
            "eligible_counts": eligible_counts.view(B, C),
            "used_counts": used_counts.view(B, C),
            "cap_flags": cap_flags.view(B, C).to(dtype=source_phys.dtype),
        }

    def _postprocess_source_support(self, support):
        dilation = int(self._source_support_dilation_pixels())
        if dilation > 0:
            k = 2 * dilation + 1
            support = F.max_pool2d(support, kernel_size=k, stride=1, padding=dilation)
        sigma = float(self._source_support_soft_sigma_pixels())
        if sigma > 0.0:
            support = self._gaussian_blur(support, sigma)
            peak = support.flatten(2).amax(dim=2).view(support.shape[0], support.shape[1], 1, 1)
            support = support / peak.clamp_min(self.eps)
        return support.clamp(0.0, 1.0)

    def _select_arc_ray_indices(self, n, device):
        """Return deterministic selected-ray indices and whether a cap applied."""
        n = int(n)
        if self.max_arc_pixels is None or n <= int(self.max_arc_pixels):
            return None, False
        idx = torch.linspace(0, n - 1, int(self.max_arc_pixels), device=device).round().long()
        return idx, True

    def _source_support_density(self, source_phys, source_pixel_i, source_pixel_j, arc_mask):
        B, C, Hs, Ws = source_phys.shape
        packed = self._packed_backprojection_rays(
            source_phys, source_pixel_i, source_pixel_j, arc_mask
        )
        coverage = torch.zeros((B * C, Hs, Ws), dtype=source_phys.dtype, device=source_phys.device)
        if packed["coord_i"].numel() > 0:
            yy, xx = torch.meshgrid(
                torch.arange(Hs, dtype=source_phys.dtype, device=source_phys.device),
                torch.arange(Ws, dtype=source_phys.dtype, device=source_phys.device),
                indexing="ij",
            )
            sigma2 = float(self._source_support_sigma_pixels()) ** 2
            chunk = max(1, int(self._FLUX_MEAN_CHUNK_SIZE))
            for start in range(0, int(packed["coord_i"].numel()), chunk):
                stop = min(start + chunk, int(packed["coord_i"].numel()))
                bi = packed["coord_i"][start:stop]
                bj = packed["coord_j"][start:stop]
                d2 = (xx[None] - bi[:, None, None]) ** 2 + (yy[None] - bj[:, None, None]) ** 2
                kernel = torch.exp(-0.5 * d2 / max(sigma2, self.eps))
                coverage.index_add_(0, packed["group_idx"][start:stop], kernel)
        peaks = coverage.flatten(1).amax(dim=1).view(B * C, 1, 1).clamp_min(self.eps)
        density = (coverage / peaks).view(B, C, Hs, Ws)
        return self._postprocess_source_support(density)

    def _source_support_flux_mean(
        self,
        source_phys,
        source_pixel_i,
        source_pixel_j,
        arc_mask,
        source_flux_proxy,
        *,
        chunk_size=None,
    ):
        """Exact Gaussian coverage/mean-flux support with packed B*C accumulation."""
        if source_flux_proxy is None:
            raise ValueError(
                "source_arc_support_from_backprojection flux_mean requires source_flux_proxy "
                "from measurement minus the forward-modelled lens-light contribution"
            )
        B, C, Hs, Ws = source_phys.shape
        packed = self._packed_backprojection_rays(
            source_phys,
            source_pixel_i,
            source_pixel_j,
            arc_mask,
            source_flux_proxy=source_flux_proxy,
        )
        coverage_sum = torch.zeros((B * C, Hs, Ws), dtype=source_phys.dtype, device=source_phys.device)
        weighted_flux_sum = torch.zeros_like(coverage_sum)
        if packed["coord_i"].numel() > 0:
            yy, xx = torch.meshgrid(
                torch.arange(Hs, dtype=source_phys.dtype, device=source_phys.device),
                torch.arange(Ws, dtype=source_phys.dtype, device=source_phys.device),
                indexing="ij",
            )
            sigma2 = float(self._source_support_sigma_pixels()) ** 2
            chunk = max(1, int(chunk_size or self._FLUX_MEAN_CHUNK_SIZE))
            for start in range(0, int(packed["coord_i"].numel()), chunk):
                stop = min(start + chunk, int(packed["coord_i"].numel()))
                bi = packed["coord_i"][start:stop]
                bj = packed["coord_j"][start:stop]
                flux = packed["flux"][start:stop]
                d2 = (xx[None] - bi[:, None, None]) ** 2 + (yy[None] - bj[:, None, None]) ** 2
                kernel = torch.exp(-0.5 * d2 / max(sigma2, self.eps))
                groups = packed["group_idx"][start:stop]
                coverage_sum.index_add_(0, groups, kernel)
                weighted_flux_sum.index_add_(0, groups, kernel * flux[:, None, None])

        brightness_raw = weighted_flux_sum / coverage_sum.clamp_min(self.eps)
        brightness_peak = brightness_raw.flatten(1).amax(dim=1).view(B * C, 1, 1).clamp_min(self.eps)
        coverage_peak = coverage_sum.flatten(1).amax(dim=1).view(B * C, 1, 1).clamp_min(self.eps)
        brightness = brightness_raw / brightness_peak
        coverage = coverage_sum / coverage_peak
        brightness_support = torch.clamp(brightness / float(self.source_support_b_free), 0.0, 1.0)
        if float(self.source_support_c_min) == 0.0:
            coverage_support = torch.ones_like(coverage)
        else:
            coverage_support = torch.clamp(coverage / float(self.source_support_c_min), 0.0, 1.0)
        support = self._postprocess_source_support(
            (brightness_support * coverage_support).view(B, C, Hs, Ws)
        )
        brightness = brightness.view(B, C, Hs, Ws)
        coverage = coverage.view(B, C, Hs, Ws)
        proxy = source_flux_proxy.to(dtype=source_phys.dtype, device=source_phys.device)
        if proxy.ndim == 3:
            proxy = proxy.unsqueeze(1)
        if proxy.shape[0] == 1 and B > 1:
            proxy = proxy.expand(B, -1, -1, -1)
        if proxy.shape[1] == 1 and C > 1:
            proxy = proxy.expand(-1, C, -1, -1)
        proxy = torch.relu(proxy).detach()
        self._last_flux_mean_maps = {
            "brightness": brightness.detach(),
            "coverage": coverage.detach(),
            "support": support.detach(),
            "source_flux_proxy": proxy.detach(),
        }
        eligible_counts = packed["eligible_counts"].to(dtype=source_phys.dtype)
        used_counts = packed["used_counts"].to(dtype=source_phys.dtype)
        self.last_diagnostics = {
            "eligible_arc_pixels": self._reduce_bands(eligible_counts).detach(),
            "used_arc_pixels": self._reduce_bands(used_counts).detach(),
            "arc_pixel_cap_applied": packed["cap_flags"].amax(dim=1).detach(),
            "support_mean": support.flatten(2).mean(dim=2).mean(dim=1).detach(),
            "brightness_mean": brightness.flatten(2).mean(dim=2).mean(dim=1).detach(),
            "coverage_mean": coverage.flatten(2).mean(dim=2).mean(dim=1).detach(),
        }
        return support

    def _source_support_rasterized(
        self,
        source_phys,
        source_pixel_i,
        source_pixel_j,
        arc_mask,
        arc_mask_cache_key=None,
    ):
        B, C, Hs, Ws = source_phys.shape
        i_s = source_pixel_i.to(dtype=source_phys.dtype, device=source_phys.device)
        j_s = source_pixel_j.to(dtype=source_phys.dtype, device=source_phys.device)
        arc_mask = self._coerce_backprojection_arc_mask(
            arc_mask,
            source_phys,
            i_s,
            name="source_arc_support_from_backprojection",
        )
        if self.detach_backprojection:
            i_s = i_s.detach()
            j_s = j_s.detach()

        packed_cache_key = None
        if arc_mask_cache_key is not None:
            packed_cache_key = (
                arc_mask_cache_key,
                tuple(int(v) for v in arc_mask.shape),
                str(arc_mask.device),
            )
        active_index = self._rasterized_arc_index_cache.get(packed_cache_key, None) if packed_cache_key is not None else None
        if active_index is None:
            active_index = (arc_mask > 0.5).nonzero(as_tuple=False)
            if packed_cache_key is not None:
                self._rasterized_arc_index_cache[packed_cache_key] = active_index
        support_flat = torch.zeros(B * C * Hs * Ws, dtype=source_phys.dtype, device=source_phys.device)
        if active_index.numel() == 0:
            return self._postprocess_source_support(support_flat.view(B, C, Hs, Ws))

        b_idx = active_index[:, 0]
        c_idx = active_index[:, 1]
        y_img = active_index[:, 2]
        x_img = active_index[:, 3]
        if i_s.shape[1] == 1 and C > 1:
            i_s = i_s.expand(-1, C, -1, -1)
            j_s = j_s.expand(-1, C, -1, -1)
        source_x = torch.round(i_s[b_idx, c_idx, y_img, x_img]).long()
        source_y = torch.round(j_s[b_idx, c_idx, y_img, x_img]).long()
        valid = (source_x >= 0) & (source_x < Ws) & (source_y >= 0) & (source_y < Hs)
        if bool(valid.any()):
            bc_index = b_idx[valid] * C + c_idx[valid]
            source_index = source_y[valid] * Ws + source_x[valid]
            global_index = bc_index * (Hs * Ws) + source_index
            support_flat.scatter_(0, global_index, 1.0)
        return self._postprocess_source_support(support_flat.view(B, C, Hs, Ws))

    def _source_support(
        self,
        source_phys,
        source_pixel_i,
        source_pixel_j,
        arc_mask,
        arc_mask_cache_key=None,
        source_flux_proxy=None,
        flux_mean_chunk_size=None,
    ):
        self._last_flux_mean_maps = None
        self.last_diagnostics = {}
        if self.source_support_mode == "density":
            return self._source_support_density(
                source_phys,
                source_pixel_i,
                source_pixel_j,
                arc_mask,
            )
        if self.source_support_mode == "flux_mean":
            return self._source_support_flux_mean(
                source_phys,
                source_pixel_i,
                source_pixel_j,
                arc_mask,
                source_flux_proxy,
                chunk_size=flux_mean_chunk_size,
            )
        if self.source_support_mode == "rasterized":
            return self._source_support_rasterized(
                source_phys,
                source_pixel_i,
                source_pixel_j,
                arc_mask,
                arc_mask_cache_key=arc_mask_cache_key,
            )
        raise RuntimeError(f"Unsupported source_support_mode={self.source_support_mode!r}")

    def build_final_backprojection_diagnostic_components(
        self,
        *,
        source_phys,
        source_pixel_i,
        source_pixel_j,
        regularizer_mask,
        regularizer_mask_cache_key=None,
        source_flux_proxy=None,
        gt_source_reference=None,
        gt_source_pixel_scale=None,
    ):
        """Build the exact source-plane support used by this regularizer.

        This post-inference helper intentionally reuses the production
        backprojection, dilation, softening, positivity, and compact-area
        methods rather than recreating the support approximately in plotting
        code.  The caller is responsible for supplying the canonical
        image-plane regularizer mask constructed by the operator.
        """
        if source_phys is None:
            raise ValueError(
                "source_arc_support_from_backprojection final diagnostic requires source_phys"
            )
        if source_pixel_i is None or source_pixel_j is None:
            raise ValueError(
                "source_arc_support_from_backprojection final diagnostic requires source-pixel fields"
            )
        if source_phys.ndim != 4:
            raise ValueError(
                "source_arc_support_from_backprojection final diagnostic expects source_phys "
                f"[B,C,H,W], got {tuple(source_phys.shape)}"
            )
        arc = self._coerce_backprojection_arc_mask(
            regularizer_mask,
            source_phys,
            source_pixel_i,
            name="source_arc_support_from_backprojection",
        )
        support = self._source_support(
            source_phys,
            source_pixel_i,
            source_pixel_j,
            arc,
            arc_mask_cache_key=regularizer_mask_cache_key,
            source_flux_proxy=source_flux_proxy,
        )
        if support.shape[1] == 1 and source_phys.shape[1] > 1:
            support = support.expand(-1, source_phys.shape[1], -1, -1)
        elif support.shape[1] != source_phys.shape[1]:
            raise ValueError(
                f"source support channels {support.shape[1]} are incompatible with "
                f"source channels {source_phys.shape[1]}"
            )
        src_flux = self._positive_flux(
            source_phys,
            floor=self.source_floor,
            mode=self.flux_positive,
        )
        compact = self._inside_compact_mask(
            src_flux,
            support,
            gt_source_reference=gt_source_reference,
            gt_source_pixel_scale=gt_source_pixel_scale,
        )
        outside_flux = src_flux * (1.0 - support).clamp(0.0, 1.0)
        out = {
            "arc_mask": arc.detach(),
            "source_support": support.detach(),
            "source_flux": src_flux.detach(),
            "outside_flux": outside_flux.detach(),
            "compact_mask": None if compact is None else compact.detach(),
        }
        if self.source_support_mode == "flux_mean" and self._last_flux_mean_maps is not None:
            out.update(
                source_flux_proxy=self._last_flux_mean_maps["source_flux_proxy"],
                brightness=self._last_flux_mean_maps["brightness"],
                coverage=self._last_flux_mean_maps["coverage"],
            )
        return out

    @staticmethod
    def _diagnostic_reduce_sum_channels(tensor, batch_index):
        arr = tensor[batch_index].detach().float().cpu().numpy()
        if arr.ndim == 2:
            return arr
        return np.clip(arr, 0.0, None).sum(axis=0)

    @staticmethod
    def _diagnostic_reduce_union_channels(tensor, batch_index):
        arr = tensor[batch_index].detach().float().cpu().numpy()
        if arr.ndim == 2:
            return arr
        return np.max(arr, axis=0)

    def save_final_backprojection_diagnostic(
        self,
        *,
        output_dir,
        diagnostic_id,
        diagnostic_key=None,
        observation_image,
        source_phys,
        source_pixel_i,
        source_pixel_j,
        regularizer_mask,
        regularizer_mask_cache_key=None,
        source_flux_proxy=None,
        source_likelihood_gradient_weight=None,
        run_index=0,
        sample_offset=0,
        gt_source_reference=None,
        gt_source_pixel_scale=None,
        stage_name=None,
        registry=None,
    ):
        """Save exact final source-support diagnostics used by production.

        ``flux_mean`` diagnostics expose the production B/C/M maps together
        with the actual image-plane source likelihood-gradient weight.  The
        companion NPZ stores the unreduced tensors so follow-up trajectory
        analysis does not have to infer support geometry from PNGs.
        """
        import matplotlib.pyplot as plt
        from pathlib import Path

        components = self.build_final_backprojection_diagnostic_components(
            source_phys=source_phys,
            source_pixel_i=source_pixel_i,
            source_pixel_j=source_pixel_j,
            regularizer_mask=regularizer_mask,
            regularizer_mask_cache_key=regularizer_mask_cache_key,
            source_flux_proxy=source_flux_proxy,
            gt_source_reference=gt_source_reference,
            gt_source_pixel_scale=gt_source_pixel_scale,
        )
        obs = observation_image.to(dtype=source_phys.dtype, device=source_phys.device)
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        if obs.ndim != 4:
            raise ValueError(
                f"final source-backprojection diagnostic observation must be [B,C,H,W], got {tuple(obs.shape)}"
            )
        if obs.shape[0] == 1 and source_phys.shape[0] > 1:
            obs = obs.expand(source_phys.shape[0], -1, -1, -1)
        elif obs.shape[0] != source_phys.shape[0]:
            raise ValueError(
                f"final source-backprojection diagnostic observation batch {obs.shape[0]} "
                f"does not match reconstruction batch {source_phys.shape[0]}"
            )

        source_likelihood_weight = source_likelihood_gradient_weight
        if source_likelihood_weight is not None:
            source_likelihood_weight = source_likelihood_weight.to(
                dtype=source_phys.dtype, device=source_phys.device
            )
            if source_likelihood_weight.ndim == 3:
                source_likelihood_weight = source_likelihood_weight.unsqueeze(0)
            if source_likelihood_weight.ndim != 4:
                raise ValueError(
                    "source_likelihood_gradient_weight must be [B,C,H,W], got "
                    f"{tuple(source_likelihood_weight.shape)}"
                )
            if source_likelihood_weight.shape[0] == 1 and source_phys.shape[0] > 1:
                source_likelihood_weight = source_likelihood_weight.expand(
                    source_phys.shape[0], -1, -1, -1
                )
            elif source_likelihood_weight.shape[0] != source_phys.shape[0]:
                raise ValueError(
                    "source_likelihood_gradient_weight batch does not match source batch: "
                    f"{source_likelihood_weight.shape[0]} vs {source_phys.shape[0]}"
                )

        out_dir = Path(output_dir)
        if registry is None:
            out_dir.mkdir(parents=True, exist_ok=True)
        source_fov = float(self.physical_model.src_fov)
        image_fov = float(self.physical_model.image_fov)
        source_extent = tuple(float(v) for v in self.physical_model.geometry.source_extent)
        image_extent = (-0.5 * image_fov, 0.5 * image_fov, -0.5 * image_fov, 0.5 * image_fov)
        saved = []
        diag_name = str(diagnostic_id or self.regularizer_name)
        for batch_index in range(int(source_phys.shape[0])):
            sample_index = int(sample_offset) + batch_index
            channel_count = int(source_phys.shape[1])
            if channel_count > 1:
                observation = self._diagnostic_reduce_sum_channels(obs, batch_index)
                flux_mean_diag = self.source_support_mode == "flux_mean"
                rows_per_channel = 2 if flux_mean_diag else 1
                fig, axes = plt.subplots(
                    rows_per_channel * channel_count, 4,
                    figsize=(18.0, 4.2 * rows_per_channel * channel_count),
                    squeeze=False,
                )
                for c in range(channel_count):
                    row0 = rows_per_channel * c
                    arc_c = components["arc_mask"][batch_index, c].detach().float().cpu().numpy()
                    support_c = components["source_support"][batch_index, c].detach().float().cpu().numpy()
                    source_c = components["source_flux"][batch_index, c].detach().float().cpu().numpy()
                    outside_c = components["outside_flux"][batch_index, c].detach().float().cpu().numpy()
                    compact_c = None if components.get("compact_mask") is None else components["compact_mask"][batch_index, c].detach().float().cpu().numpy()

                    ax = axes[row0, 0]
                    imshow_tensor(ax, observation, cmap="gray", physical_extent=image_extent)
                    if np.any(arc_c > 0.5):
                        yy = np.linspace(image_extent[2], image_extent[3], arc_c.shape[0])
                        xx = np.linspace(image_extent[0], image_extent[1], arc_c.shape[1])
                        ax.contour(xx, yy, arc_c, levels=[0.5], colors="cyan", linewidths=1.0)
                    ax.set_title(f"Channel {c + 1}: observation + regularizer arc")

                    ax = axes[row0, 1]
                    imshow_tensor(ax, source_c, cmap="gray", physical_extent=source_extent)
                    if np.any(support_c > 0.5):
                        yy = np.linspace(source_extent[2], source_extent[3], support_c.shape[0])
                        xx = np.linspace(source_extent[0], source_extent[1], support_c.shape[1])
                        ax.contour(xx, yy, support_c, levels=[0.5], colors="cyan", linewidths=1.0)
                    if compact_c is not None and np.any(compact_c > 0.5):
                        yy = np.linspace(source_extent[2], source_extent[3], compact_c.shape[0])
                        xx = np.linspace(source_extent[0], source_extent[1], compact_c.shape[1])
                        ax.contour(xx, yy, compact_c, levels=[0.5], colors="lime", linewidths=1.0)
                    ax.set_title(f"Channel {c + 1}: source + support")

                    if flux_mean_diag:
                        proxy_c = components["source_flux_proxy"][batch_index, c].detach().float().cpu().numpy()
                        brightness_c = components["brightness"][batch_index, c].detach().float().cpu().numpy()
                        coverage_c = components["coverage"][batch_index, c].detach().float().cpu().numpy()
                        likelihood_c = None
                        if source_likelihood_weight is not None:
                            lw = source_likelihood_weight
                            if int(lw.shape[1]) == 1:
                                likelihood_c = lw[batch_index, 0].detach().float().cpu().numpy()
                            else:
                                likelihood_c = lw[batch_index, c].detach().float().cpu().numpy()
                        ax = axes[row0, 2]
                        imshow_tensor(ax, proxy_c, cmap="gray", physical_extent=image_extent)
                        ax.set_title(f"Channel {c + 1}: positive measurement - lens light")
                        ax = axes[row0, 3]
                        if likelihood_c is None:
                            ax.axis("off")
                            ax.text(0.5, 0.5, "likelihood-gradient weight\nnot supplied", ha="center", va="center")
                        else:
                            im = imshow_tensor(ax, likelihood_c, cmap="magma", physical_extent=image_extent)
                            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                        ax.set_title(f"Channel {c + 1}: likelihood-gradient weight")

                        row1 = row0 + 1
                        for col, (arr, title, cmap) in enumerate((
                            (brightness_c, "mean-flux B", "viridis"),
                            (coverage_c, "coverage C", "viridis"),
                            (support_c, "effective support M", "magma"),
                            (outside_c, "penalized outside flux", "inferno"),
                        )):
                            ax = axes[row1, col]
                            im = imshow_tensor(ax, arr, cmap=cmap, physical_extent=source_extent)
                            ax.set_title(f"Channel {c + 1}: {title}")
                            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    else:
                        ax = axes[row0, 2]
                        im = imshow_tensor(ax, support_c, cmap="magma", physical_extent=source_extent)
                        ax.set_title(f"Channel {c + 1}: backprojected support")
                        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                        ax = axes[row0, 3]
                        im = imshow_tensor(ax, outside_c, cmap="inferno", physical_extent=source_extent)
                        ax.set_title(f"Channel {c + 1}: penalized outside flux")
                        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                for ax in axes.reshape(-1):
                    if ax.has_data():
                        ax.set_xlabel("x [arcsec]")
                        ax.set_ylabel("y [arcsec]")
                fig.suptitle(
                    f"{self.regularizer_name}:{diag_name} final backprojection | "
                    f"run={int(run_index):04d} sample={sample_index:04d} | "
                    f"support={self.source_support_mode} | channels={channel_count}",
                    fontsize=11,
                )
                fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))

                payload = {
                    "observation": obs[batch_index : batch_index + 1],
                    "source_phys": source_phys[batch_index : batch_index + 1],
                    "source_pixel_i": source_pixel_i[batch_index : batch_index + 1],
                    "source_pixel_j": source_pixel_j[batch_index : batch_index + 1],
                    "arc_mask": components["arc_mask"][batch_index : batch_index + 1],
                    "source_support": components["source_support"][batch_index : batch_index + 1],
                    "source_flux": components["source_flux"][batch_index : batch_index + 1],
                    "outside_flux": components["outside_flux"][batch_index : batch_index + 1],
                    "compact_mask": None if components.get("compact_mask") is None else components["compact_mask"][batch_index : batch_index + 1],
                    "source_likelihood_gradient_weight": None if source_likelihood_weight is None else source_likelihood_weight[batch_index : batch_index + 1],
                    "source_support_mode": self.source_support_mode,
                }
                if flux_mean_diag:
                    payload.update(
                        source_flux_proxy=components["source_flux_proxy"][batch_index : batch_index + 1],
                        brightness=components["brightness"][batch_index : batch_index + 1],
                        coverage=components["coverage"][batch_index : batch_index + 1],
                    )
                fingerprint = fingerprint_payload(payload)
                request = {"run": int(run_index), "sample": sample_index, "stage": stage_name}
                metadata = {
                    "dynamic": True,
                    "support_mode": self.source_support_mode,
                    "diag_key": str(diagnostic_key or diag_name),
                    "channels": channel_count,
                }
                npz_path = None
                should_write_npz = False
                if registry is not None:
                    out_path, should_render = registry.reserve(
                        kind="regularizers/source_backprojection_final", diagnostic_id=diag_name,
                        fingerprint=fingerprint, request=request, metadata=metadata,
                    )
                    if flux_mean_diag:
                        npz_path, should_write_npz = registry.reserve(
                            kind="regularizers/source_backprojection_final_data", diagnostic_id=diag_name,
                            fingerprint=fingerprint, extension=".npz", request=request, metadata=metadata,
                        )
                else:
                    out_path = out_dir / f"final_source_backprojection_{diag_name}_run{int(run_index):04d}_sample{sample_index:04d}.png"
                    should_render = True
                    if flux_mean_diag:
                        npz_path = out_path.with_suffix(".npz")
                        should_write_npz = True
                if should_render:
                    fig.savefig(out_path, dpi=150)
                plt.close(fig)
                if should_write_npz and npz_path is not None:
                    npz_payload = {}
                    for key, value in payload.items():
                        if torch.is_tensor(value):
                            npz_payload[key] = value.detach().cpu().numpy()
                        elif value is None:
                            continue
                        elif isinstance(value, (str, int, float, bool, np.number)):
                            npz_payload[key] = np.asarray(value)
                    npz_payload.update(
                        support_sigma_pixels=np.asarray(float(self._source_support_sigma_pixels())),
                        support_b_free=np.asarray(np.nan if self.source_support_b_free is None else float(self.source_support_b_free)),
                        support_c_min=np.asarray(np.nan if self.source_support_c_min is None else float(self.source_support_c_min)),
                        support_dilation_pixels=np.asarray(int(self._source_support_dilation_pixels())),
                        stage=np.asarray("" if stage_name is None else str(stage_name)),
                        run=np.asarray(int(run_index)), sample=np.asarray(sample_index),
                    )
                    np.savez_compressed(npz_path, **npz_payload)
                saved.append(str(out_path))
                if npz_path is not None:
                    saved.append(str(npz_path))
                continue

            observation = self._diagnostic_reduce_sum_channels(obs, batch_index)
            arc = self._diagnostic_reduce_union_channels(components["arc_mask"], batch_index)
            support = self._diagnostic_reduce_union_channels(components["source_support"], batch_index)
            source = self._diagnostic_reduce_sum_channels(components["source_flux"], batch_index)
            outside = self._diagnostic_reduce_sum_channels(components["outside_flux"], batch_index)
            compact = components.get("compact_mask", None)
            compact_2d = (
                None
                if compact is None
                else self._diagnostic_reduce_union_channels(compact, batch_index)
            )
            source_likelihood_2d = (
                None
                if source_likelihood_weight is None
                else self._diagnostic_reduce_union_channels(
                    source_likelihood_weight, batch_index
                )
            )

            flux_mean_diag = self.source_support_mode == "flux_mean"
            if flux_mean_diag:
                fig, axes = plt.subplots(2, 4, figsize=(18.0, 9.0))
            else:
                fig, axes = plt.subplots(2, 2, figsize=(10.0, 9.0))

            ax = axes[0, 0]
            imshow_tensor(ax, observation, cmap="gray", physical_extent=image_extent)
            if np.any(arc > 0.5):
                yy = np.linspace(image_extent[2], image_extent[3], arc.shape[0])
                xx = np.linspace(image_extent[0], image_extent[1], arc.shape[1])
                ax.contour(xx, yy, arc, levels=[0.5], colors="cyan", linewidths=1.0)
            ax.set_title("Observation + production arc mask")
            ax.set_xlabel("x [arcsec]")
            ax.set_ylabel("y [arcsec]")

            if flux_mean_diag:
                proxy = self._diagnostic_reduce_sum_channels(
                    components["source_flux_proxy"], batch_index
                )
                brightness = self._diagnostic_reduce_union_channels(
                    components["brightness"], batch_index
                )
                coverage = self._diagnostic_reduce_union_channels(
                    components["coverage"], batch_index
                )

                ax = axes[0, 1]
                if source_likelihood_2d is None:
                    ax.text(
                        0.5, 0.5, "source likelihood-gradient weight\nnot supplied",
                        transform=ax.transAxes, ha="center", va="center",
                    )
                    ax.set_title("Source likelihood-gradient weight")
                else:
                    im = imshow_tensor(
                        ax, source_likelihood_2d, cmap="magma",
                        vmin=0.0, vmax=max(1.0, float(np.nanmax(source_likelihood_2d))),
                        physical_extent=image_extent,
                    )
                    ax.set_title("Actual source likelihood-gradient weight")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_xlabel("x [arcsec]")
                ax.set_ylabel("y [arcsec]")

                ax = axes[0, 2]
                im = imshow_tensor(ax, proxy, cmap="gray", physical_extent=image_extent)
                ax.set_title("Positive measurement − forward lens light")
                ax.set_xlabel("x [arcsec]")
                ax.set_ylabel("y [arcsec]")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                source_axis = axes[0, 3]
                ax = source_axis
                imshow_tensor(ax, source, cmap="gray", physical_extent=source_extent)
                if np.any(support > 0.5):
                    yy = np.linspace(source_extent[2], source_extent[3], support.shape[0])
                    xx = np.linspace(source_extent[0], source_extent[1], support.shape[1])
                    ax.contour(xx, yy, support, levels=[0.5], colors="cyan", linewidths=1.0)
                if compact_2d is not None and np.any(compact_2d > 0.5):
                    yy = np.linspace(source_extent[2], source_extent[3], compact_2d.shape[0])
                    xx = np.linspace(source_extent[0], source_extent[1], compact_2d.shape[1])
                    ax.contour(xx, yy, compact_2d, levels=[0.5], colors="lime", linewidths=1.0)
                ax.set_title("Final source (cyan=M, green=compact)")
                ax.set_xlabel("source x [arcsec]")
                ax.set_ylabel("source y [arcsec]")

                ax = axes[1, 0]
                im = imshow_tensor(ax, brightness, cmap="viridis", vmin=0.0, vmax=1.0, physical_extent=source_extent)
                ax.set_title("Normalized mean-flux map B")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = axes[1, 1]
                im = imshow_tensor(ax, coverage, cmap="viridis", vmin=0.0, vmax=1.0, physical_extent=source_extent)
                ax.set_title("Normalized coverage map C")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = axes[1, 2]
                im = imshow_tensor(ax, support, cmap="magma", vmin=0.0, vmax=1.0, physical_extent=source_extent)
                ax.set_title("Continuous effective support M")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = axes[1, 3]
                im = imshow_tensor(ax, outside, cmap="inferno", physical_extent=source_extent)
                ax.set_title("Source flux penalized outside M")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                for ax in axes[1, :]:
                    ax.set_xlabel("source x [arcsec]")
                    ax.set_ylabel("source y [arcsec]")
            else:
                ax = axes[0, 1]
                im = imshow_tensor(ax, support, cmap="magma", vmin=0.0, vmax=1.0, physical_extent=source_extent)
                ax.set_title("Arc mask backprojected through final κ")
                ax.set_xlabel("source x [arcsec]")
                ax.set_ylabel("source y [arcsec]")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = axes[1, 0]
                imshow_tensor(ax, source, cmap="gray", physical_extent=source_extent)
                if np.any(support > 0.5):
                    yy = np.linspace(source_extent[2], source_extent[3], support.shape[0])
                    xx = np.linspace(source_extent[0], source_extent[1], support.shape[1])
                    ax.contour(xx, yy, support, levels=[0.5], colors="cyan", linewidths=1.0)
                ax.set_title("Final reconstructed source")
                ax.set_xlabel("source x [arcsec]")
                ax.set_ylabel("source y [arcsec]")

                ax = axes[1, 1]
                im = imshow_tensor(ax, outside, cmap="inferno", physical_extent=source_extent)
                ax.set_title("Source flux penalized outside support")
                ax.set_xlabel("source x [arcsec]")
                ax.set_ylabel("source y [arcsec]")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            fig.suptitle(
                f"{self.regularizer_name}:{diag_name} final backprojection | "
                f"run={int(run_index):04d} sample={sample_index:04d} | "
                f"support={self.source_support_mode}, dilation={int(self._source_support_dilation_pixels())} px",
                fontsize=11,
            )
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

            payload = {
                "observation": obs[batch_index : batch_index + 1],
                "source_phys": source_phys[batch_index : batch_index + 1],
                "source_pixel_i": source_pixel_i[batch_index : batch_index + 1],
                "source_pixel_j": source_pixel_j[batch_index : batch_index + 1],
                "arc_mask": components["arc_mask"][batch_index : batch_index + 1],
                "source_support": components["source_support"][batch_index : batch_index + 1],
                "source_flux": components["source_flux"][batch_index : batch_index + 1],
                "outside_flux": components["outside_flux"][batch_index : batch_index + 1],
                "compact_mask": None if components.get("compact_mask") is None else components["compact_mask"][batch_index : batch_index + 1],
                "source_likelihood_gradient_weight": None if source_likelihood_weight is None else source_likelihood_weight[batch_index : batch_index + 1],
                "source_support_mode": self.source_support_mode,
            }
            if flux_mean_diag:
                payload.update(
                    source_flux_proxy=components["source_flux_proxy"][batch_index : batch_index + 1],
                    brightness=components["brightness"][batch_index : batch_index + 1],
                    coverage=components["coverage"][batch_index : batch_index + 1],
                )
            fingerprint = fingerprint_payload(payload)
            request = {"run": int(run_index), "sample": sample_index, "stage": stage_name}
            metadata = {
                "dynamic": True,
                "support_mode": self.source_support_mode,
                "diag_key": str(diagnostic_key or diag_name),
            }
            npz_path = None
            should_write_npz = False
            if registry is not None:
                out_path, should_render = registry.reserve(
                    kind="regularizers/source_backprojection_final",
                    diagnostic_id=diag_name,
                    fingerprint=fingerprint,
                    request=request,
                    metadata=metadata,
                )
                if flux_mean_diag:
                    npz_path, should_write_npz = registry.reserve(
                        kind="regularizers/source_backprojection_final_data",
                        diagnostic_id=diag_name,
                        fingerprint=fingerprint,
                        extension=".npz",
                        request=request,
                        metadata=metadata,
                    )
            else:
                out_path = out_dir / (
                    f"final_source_backprojection_{diag_name}_run{int(run_index):04d}_sample{sample_index:04d}.png"
                )
                if flux_mean_diag:
                    npz_path = out_path.with_suffix(".npz")
                    should_write_npz = True
                should_render = True

            if should_render:
                fig.savefig(out_path, dpi=150)
            plt.close(fig)
            if should_write_npz and npz_path is not None:
                npz_payload = {}
                for key, value in payload.items():
                    if torch.is_tensor(value):
                        npz_payload[key] = value.detach().cpu().numpy()
                    elif value is None:
                        continue
                    elif isinstance(value, (str, int, float, bool, np.number)):
                        npz_payload[key] = np.asarray(value)
                npz_payload.update(
                    support_sigma_pixels=np.asarray(float(self._source_support_sigma_pixels())),
                    support_b_free=np.asarray(
                        np.nan if self.source_support_b_free is None else float(self.source_support_b_free)
                    ),
                    support_c_min=np.asarray(
                        np.nan if self.source_support_c_min is None else float(self.source_support_c_min)
                    ),
                    support_dilation_pixels=np.asarray(int(self._source_support_dilation_pixels())),
                    stage=np.asarray("" if stage_name is None else str(stage_name)),
                    run=np.asarray(int(run_index)),
                    sample=np.asarray(sample_index),
                )
                np.savez_compressed(npz_path, **npz_payload)
            saved.append(str(out_path))
            if npz_path is not None:
                saved.append(str(npz_path))
        return saved

    def _outside_denominator(self, src_flux, support, outside):
        if self.normalize_by == "none":
            return None
        if self.normalize_by == "source_flux":
            return self._sum_hw(src_flux).clamp_min(self.eps)
        if self.normalize_by == "outside_pixels":
            return self._sum_hw(outside).clamp_min(self.eps)
        if self.normalize_by == "support_pixels":
            return self._sum_hw(support).clamp_min(self.eps)
        raise RuntimeError(f"Unsupported normalize_by={self.normalize_by!r}")

    def _gt_source_area_arcsec2(self, src_flux, gt_source_reference=None, gt_source_pixel_scale=None):
        return _gt_source_area_arcsec2_from_reference(
            gt_source_reference,
            src_flux,
            gt_source_pixel_scale,
            area_policy=self.inside_compact_gt_source_area_policy,
            threshold=self.inside_compact_gt_source_threshold,
            context="inside_compact_area_mode='gt_source_area_scaled'",
        )

    def _inside_compact_allowed_pixels(self, src_flux, support, gt_source_reference=None, gt_source_pixel_scale=None):
        inside = (support.detach() >= self.inside_compact_support_threshold).to(dtype=support.dtype)
        inside_pixels = self._sum_hw(inside)
        if self.inside_compact_area_mode == "backproject_area_scaled":
            return torch.round(inside_pixels * float(self.inside_compact_area_scale)).clamp_min(0.0)
        source_pixel_scale = _source_pixel_scale_from_physical_model(
            self.physical_model,
            name="source_arc_support_from_backprojection.inside_compact_area",
        )
        pixel_area = max(float(source_pixel_scale) ** 2, self.eps)
        if self.inside_compact_area_mode == "fixed_area":
            count = float(self.inside_compact_area_arcsec2) / pixel_area
            return torch.full_like(inside_pixels, count).round().clamp_min(0.0)
        if self.inside_compact_area_mode == "gt_source_area_scaled":
            area = self._gt_source_area_arcsec2(
                src_flux,
                gt_source_reference=gt_source_reference,
                gt_source_pixel_scale=gt_source_pixel_scale,
            )
            count = area * float(self.inside_compact_area_scale) / pixel_area
            return count.round().to(dtype=support.dtype).clamp_min(0.0)
        raise RuntimeError(f"Unsupported inside_compact_area_mode={self.inside_compact_area_mode!r}")

    def _inside_compact_mask(self, src_flux, support, gt_source_reference=None, gt_source_pixel_scale=None):
        if self.inside_compact_weight <= 0.0 or self.inside_compact_area_mode == "none":
            return None
        inside = support.detach() >= self.inside_compact_support_threshold
        allowed_pixels = self._inside_compact_allowed_pixels(
            src_flux,
            support,
            gt_source_reference=gt_source_reference,
            gt_source_pixel_scale=gt_source_pixel_scale,
        )
        B, C, H, W = src_flux.shape
        G = B * C
        N = H * W
        inside_flat = inside.reshape(G, N)
        scope_counts = inside_flat.sum(dim=1)
        keep = torch.minimum(
            allowed_pixels.reshape(G).to(dtype=torch.long),
            scope_counts.to(dtype=torch.long),
        ).clamp_min(0)
        scores = src_flux.detach().reshape(G, N)
        neg_inf = torch.full((), float("-inf"), dtype=scores.dtype, device=scores.device)
        masked_scores = torch.where(inside_flat, scores, neg_inf)
        order = torch.argsort(masked_scores, dim=1, descending=True)
        rank = torch.empty_like(order)
        rank_values = torch.arange(N, device=scores.device, dtype=order.dtype).view(1, N).expand(G, -1)
        rank.scatter_(1, order, rank_values)
        compact_flat = inside_flat & (rank < keep.view(G, 1))
        compact = compact_flat.reshape(B, C, H, W).to(dtype=src_flux.dtype)
        # Only source pixels inside the backprojected support can be protected by
        # this branch; outside-support flux remains controlled by the outside loss.
        return compact

    def _inside_compact_denominator(self, src_flux, inside, noncompact_inside):
        if self.inside_compact_normalize_by == "none":
            return None
        if self.inside_compact_normalize_by == "inside_noncompact_pixels":
            return self._sum_hw(noncompact_inside).clamp_min(self.eps)
        if self.inside_compact_normalize_by == "inside_pixels":
            return self._sum_hw(inside).clamp_min(self.eps)
        if self.inside_compact_normalize_by == "source_flux":
            return self._sum_hw(src_flux).clamp_min(self.eps)
        raise RuntimeError(f"Unsupported inside_compact_normalize_by={self.inside_compact_normalize_by!r}")

    def _inside_compact_loss(self, src_flux, support, gt_source_reference=None, gt_source_pixel_scale=None):
        compact = self._inside_compact_mask(
            src_flux,
            support,
            gt_source_reference=gt_source_reference,
            gt_source_pixel_scale=gt_source_pixel_scale,
        )
        if compact is None:
            return None
        inside = (support.detach() >= self.inside_compact_support_threshold).to(dtype=src_flux.dtype)
        noncompact_inside = (inside - compact).clamp_min(0.0)
        if self.inside_compact_loss_type == "l1":
            penalty = src_flux * noncompact_inside
        elif self.inside_compact_loss_type == "l2":
            penalty = src_flux.pow(2) * noncompact_inside
        else:
            raise RuntimeError(f"Unsupported inside_compact_loss_type={self.inside_compact_loss_type!r}")
        per_band = self._sum_hw(penalty)
        denom = self._inside_compact_denominator(src_flux, inside, noncompact_inside)
        if denom is not None:
            per_band = per_band / denom
        return per_band.clamp_min(0.0) * self.inside_compact_weight

    def __call__(
        self,
        x,
        reduce="mean",
        regularizer_mask=None,
        regularizer_mask_cache_key=None,
        source_phys=None,
        source_pixel_i=None,
        source_pixel_j=None,
        source_flux_proxy=None,
        **kwargs,
    ):
        if source_phys is None:
            raise ValueError("source_arc_support_from_backprojection requires source_phys")
        if source_pixel_i is None or source_pixel_j is None:
            raise ValueError(
                "source_arc_support_from_backprojection requires source_pixel_i and source_pixel_j "
                "from the current forward ray trace"
            )
        if x.ndim != 4:
            raise ValueError(f"source_arc_support_from_backprojection expects image-plane x [B,C,H,W], got {tuple(x.shape)}")
        arc = self._coerce_arc_mask(regularizer_mask, x, name=self.regularizer_name)
        source = source_phys.to(dtype=x.dtype, device=x.device)
        if source.shape[0] == 1 and x.shape[0] > 1:
            source = source.expand(x.shape[0], -1, -1, -1)
        if source.shape[0] != x.shape[0]:
            raise ValueError(f"source_phys batch {source.shape[0]} is incompatible with image-plane batch {x.shape[0]}")
        support = self._source_support(
            source,
            source_pixel_i,
            source_pixel_j,
            arc,
            arc_mask_cache_key=regularizer_mask_cache_key,
            source_flux_proxy=source_flux_proxy,
        )
        if self.source_support_mode != "flux_mean":
            eligible = (arc > 0.5).to(dtype=source.dtype).flatten(2).sum(dim=2)
            if self.source_support_mode == "density" and self.max_arc_pixels is not None:
                used = torch.minimum(
                    eligible,
                    torch.full_like(eligible, float(self.max_arc_pixels)),
                )
                capped = (eligible > float(self.max_arc_pixels)).to(dtype=source.dtype).amax(dim=1)
            else:
                used = eligible
                capped = torch.zeros(source.shape[0], dtype=source.dtype, device=source.device)
            zeros = torch.zeros(source.shape[0], dtype=source.dtype, device=source.device)
            self.last_diagnostics = {
                "eligible_arc_pixels": self._reduce_bands(eligible).detach(),
                "used_arc_pixels": self._reduce_bands(used).detach(),
                "arc_pixel_cap_applied": capped.detach(),
                "support_mean": support.flatten(2).mean(dim=2).mean(dim=1).detach(),
                "brightness_mean": zeros,
                "coverage_mean": zeros,
            }
        if support.shape[1] == 1 and source.shape[1] > 1:
            support = support.expand(-1, source.shape[1], -1, -1)
        elif support.shape[1] != source.shape[1]:
            raise ValueError(
                f"source support channels {support.shape[1]} are incompatible with source channels {source.shape[1]}"
            )
        src_flux = self._positive_flux(source, floor=self.source_floor, mode=self.flux_positive)
        if self.loss_type == "dice":
            num = 2.0 * self._sum_hw(src_flux * support)
            den = self._sum_hw(src_flux + support).clamp_min(self.eps)
            outside_per_band = 1.0 - num / den
        else:
            outside = 1.0 - support.clamp(0.0, 1.0)
            if self.loss_type == "outside_l1":
                penalty = src_flux * outside
            elif self.loss_type == "outside_l2":
                penalty = src_flux.pow(2) * outside
            else:
                raise RuntimeError(f"Unsupported source_arc_support loss_type={self.loss_type!r}")
            outside_per_band = self._sum_hw(penalty)
            denom = self._outside_denominator(src_flux, support, outside)
            if denom is not None:
                outside_per_band = outside_per_band / denom
        per_band = outside_per_band.clamp_min(0.0) * self.weight

        inside_per_band = self._inside_compact_loss(
            src_flux,
            support,
            gt_source_reference=kwargs.get("gt_source_reference", None),
            gt_source_pixel_scale=kwargs.get("gt_source_pixel_scale", None),
        )
        if inside_per_band is not None:
            per_band = per_band + inside_per_band

        per_batch = self._reduce_bands(per_band.clamp_min(0.0))
        return self._reduce_per_batch(per_batch, reduce)


class MultibandMorphologyConsistencyRegularizer:
    """Pairwise morphology consistency for multiband light fields.

    The regularizer computes all selected band-pair losses in one vectorized
    pass. Static pair indices and pair weights are cached on construction; only
    the current pair loss is recomputed because the field changes each sampler
    step.
    """

    _VALID_MODES = {"pairwise_normalized_l1", "pairwise_normalized_l2", "pairwise_ratio_smoothness"}
    _VALID_PAIR_MODES = {"all_pairs", "reference"}
    _VALID_PAIR_WEIGHT_MODES = {"uniform", "reference_boost"}
    _VALID_PAIR_REDUCES = {"mean", "sum"}

    def __init__(
        self,
        weight=1.0,
        mode="pairwise_normalized_l1",
        bands=None,
        pair_mode="all_pairs",
        reference_band=None,
        pair_weights=None,
        pair_reduce="mean",
        eps=1.0e-6,
        ratio_eps=1.0e-3,
        positive="relu",
        mask_normalize=False,
    ):
        self.weight = float(weight)
        self.mode = str(mode).strip().lower()
        if self.mode not in self._VALID_MODES:
            raise ValueError(f"multiband_morphology_consistency.mode must be one of {sorted(self._VALID_MODES)}, got {self.mode!r}")
        self.bands = [str(b) for b in bands] if bands is not None else None
        if self.bands is not None and len(self.bands) < 2:
            raise ValueError("multiband_morphology_consistency.bands must contain at least two bands")
        self.band_to_index = {b: i for i, b in enumerate(self.bands or [])}
        if self.bands is not None and len(self.band_to_index) != len(self.bands):
            raise ValueError("multiband_morphology_consistency.bands contains duplicates")
        self.pair_mode = str(pair_mode).strip().lower()
        if self.pair_mode not in self._VALID_PAIR_MODES:
            raise ValueError(f"multiband_morphology_consistency.pair_mode must be one of {sorted(self._VALID_PAIR_MODES)}, got {self.pair_mode!r}")
        self.reference_band = None if reference_band is None else str(reference_band)
        self.pair_weight_cfg = {} if pair_weights is None else dict(pair_weights)
        self.pair_reduce = str(pair_reduce or "mean").strip().lower()
        if self.pair_reduce not in self._VALID_PAIR_REDUCES:
            raise ValueError(f"multiband_morphology_consistency.pair_reduce must be one of {sorted(self._VALID_PAIR_REDUCES)}, got {self.pair_reduce!r}")
        self.eps = float(eps)
        self.ratio_eps = float(ratio_eps)
        if self.eps <= 0.0 or self.ratio_eps <= 0.0:
            raise ValueError("multiband_morphology_consistency eps and ratio_eps must be positive")
        self.positive = str(positive).strip().lower()
        if self.positive not in {"relu", "abs", "none"}:
            raise ValueError("multiband_morphology_consistency.positive must be relu, abs, or none")
        self.mask_normalize = bool(mask_normalize)
        self._cached_C = None
        self._pair_i_cpu = None
        self._pair_j_cpu = None
        self._pair_w_cpu = None
        if self.bands is not None:
            self._build_pair_cache(len(self.bands))

    def _positive_field(self, x):
        if self.positive == "relu":
            return torch.relu(x)
        if self.positive == "abs":
            return torch.abs(x)
        return x

    def _build_pair_cache(self, C):
        C = int(C)
        if C < 2:
            raise ValueError("multiband_morphology_consistency requires at least two channels")
        if self.bands is not None and C != len(self.bands):
            raise ValueError(f"multiband_morphology_consistency expected C={len(self.bands)} channels from bands={self.bands}, got C={C}")
        if self.pair_mode == "reference":
            if self.reference_band is None:
                raise ValueError("pair_mode='reference' requires reference_band")
            if self.bands is None:
                try:
                    ref_idx = int(self.reference_band)
                except Exception as exc:
                    raise ValueError("reference_band must be an integer index when bands are not provided") from exc
            else:
                if self.reference_band not in self.band_to_index:
                    raise ValueError(f"reference_band {self.reference_band!r} is not in bands={self.bands}")
                ref_idx = self.band_to_index[self.reference_band]
            pairs = [(i, ref_idx) for i in range(C) if i != ref_idx]
        else:
            pairs = [(i, j) for i in range(C) for j in range(i + 1, C)]
        if not pairs:
            raise ValueError("multiband_morphology_consistency produced no band pairs")
        wi = []
        mode = str(self.pair_weight_cfg.get("mode", "uniform")).strip().lower()
        if mode not in self._VALID_PAIR_WEIGHT_MODES:
            raise ValueError(f"pair_weights.mode must be one of {sorted(self._VALID_PAIR_WEIGHT_MODES)}, got {mode!r}")
        ref_weight = float(self.pair_weight_cfg.get("reference_weight", 1.0))
        non_ref_weight = float(self.pair_weight_cfg.get("non_reference_weight", 1.0))
        ref_name = self.pair_weight_cfg.get("reference_band", self.reference_band)
        ref_idx_for_weight = None
        if ref_name is not None:
            ref_name = str(ref_name)
            if self.bands is not None:
                if ref_name not in self.band_to_index:
                    raise ValueError(f"pair_weights.reference_band {ref_name!r} is not in bands={self.bands}")
                ref_idx_for_weight = self.band_to_index[ref_name]
            else:
                ref_idx_for_weight = int(ref_name)
        for i, j in pairs:
            if mode == "reference_boost" and ref_idx_for_weight is not None:
                wi.append(ref_weight if (i == ref_idx_for_weight or j == ref_idx_for_weight) else non_ref_weight)
            else:
                wi.append(1.0)
        if any(w < 0.0 for w in wi) or sum(wi) <= 0.0:
            raise ValueError("pair weights must be non-negative and have positive total weight")
        self._cached_C = C
        self._pair_i_cpu = torch.tensor([i for i, _ in pairs], dtype=torch.long)
        self._pair_j_cpu = torch.tensor([j for _, j in pairs], dtype=torch.long)
        self._pair_w_cpu = torch.tensor(wi, dtype=torch.float32)

    def _pair_tensors(self, x):
        C = int(x.shape[1])
        if self._cached_C != C:
            self._build_pair_cache(C)
        return (
            self._pair_i_cpu.to(device=x.device),
            self._pair_j_cpu.to(device=x.device),
            self._pair_w_cpu.to(dtype=x.dtype, device=x.device),
        )

    def _reduce_pairs(self, per_pair, pair_w):
        weighted = per_pair * pair_w.view(1, -1)
        if self.pair_reduce == "sum":
            return weighted.sum(dim=1)
        return weighted.sum(dim=1) / pair_w.sum().clamp_min(self.eps)

    def _reduce(self, per_batch, reduce):
        if reduce == "sum":
            return per_batch.sum()
        if reduce == "mean":
            return per_batch.mean()
        return per_batch

    def __call__(self, x, reduce="mean", regularizer_mask=None, **kwargs):
        if x.ndim != 4:
            raise ValueError(f"multiband_morphology_consistency expects [B,C,H,W], got {tuple(x.shape)}")
        if x.shape[1] < 2:
            raise ValueError("multiband_morphology_consistency requires a multiband tensor with C>=2")
        field = self._positive_field(x)
        pair_i, pair_j, pair_w = self._pair_tensors(field)
        if regularizer_mask is not None:
            mask = _coerce_regularizer_mask(regularizer_mask, field, name="multiband_morphology_consistency.regularizer_mask")
            if self.mask_normalize:
                mask = _normalize_regularizer_mask(mask)
            pair_mask = torch.minimum(mask[:, pair_i], mask[:, pair_j])
        else:
            pair_mask = None

        if self.mode in {"pairwise_normalized_l1", "pairwise_normalized_l2"}:
            denom = field.flatten(2).sum(dim=2).view(field.shape[0], field.shape[1], 1, 1).clamp_min(self.eps)
            morph = field / denom
            diff = morph[:, pair_i] - morph[:, pair_j]
            loss_map = diff.abs() if self.mode == "pairwise_normalized_l1" else diff.pow(2)
        elif self.mode == "pairwise_ratio_smoothness":
            log_field = torch.log(field.clamp_min(self.ratio_eps))
            ratio = log_field[:, pair_i] - log_field[:, pair_j]
            dx = ratio[..., :, 1:] - ratio[..., :, :-1]
            dy = ratio[..., 1:, :] - ratio[..., :-1, :]
            if pair_mask is not None:
                mx = pair_mask[..., :, 1:] * pair_mask[..., :, :-1]
                my = pair_mask[..., 1:, :] * pair_mask[..., :-1, :]
                per_pair = (
                    (dx.abs() * mx).flatten(2).sum(dim=2) / mx.flatten(2).sum(dim=2).clamp_min(self.eps)
                    + (dy.abs() * my).flatten(2).sum(dim=2) / my.flatten(2).sum(dim=2).clamp_min(self.eps)
                )
            else:
                per_pair = dx.abs().flatten(2).mean(dim=2) + dy.abs().flatten(2).mean(dim=2)
            per_batch = self._reduce_pairs(per_pair, pair_w)
            return self._reduce(self.weight * per_batch, reduce)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported multiband morphology mode {self.mode!r}")

        if pair_mask is not None:
            per_pair = (loss_map * pair_mask).flatten(2).sum(dim=2) / pair_mask.flatten(2).sum(dim=2).clamp_min(self.eps)
        else:
            per_pair = loss_map.flatten(2).mean(dim=2)
        per_batch = self._reduce_pairs(per_pair, pair_w)
        return self._reduce(self.weight * per_batch, reduce)


# --- The Global REGULARIZERS Dictionary ---
REGULARIZERS = {
    "gaussian_covar": CovarianceKernelRegularizer,
    "exp_covar": CovarianceKernelRegularizer,
    "spatial": SpatialRegularizer,
    "gradient_l2": GradientL2Regularizer,
    "gradient_l1": GradientL1Regularizer,
    "laplacian_l2": LaplacianL2Regularizer,
    "laplacian_l1": LaplacianL1Regularizer,
    "neighbor_l2": NeighborL2Regularizer,
    "neighbor_l1": NeighborL1Regularizer,
    "prior_consistency": PriorConsistencyRegularizer,
    "radial_monotonic": RadialMonotonicRegularizer,
    "masked_radial_excess": MaskedRadialExcessRegularizer,
    "source_compactness": SourceCompactnessRegularizer,
    "source_main_component": SourceMainComponentRegularizer,
    "quasar_pairwise_cluster": QuasarPairwiseOverlapRegularizer,
    "critical_curve_support": CriticalCurveSupportRegularizer,
    "einstein_radius_support": EinsteinRadiusSupportRegularizer,
    "einstein_radius_upper_bound": EinsteinRadiusUpperBoundRegularizer,
    "central_lensed_source_exclusion": CentralLensedSourceExclusionRegularizer,
    "central_source_suppression": CentralSourceSuppressionRegularizer,
    "lensed_source_arc_coverage": LensedSourceArcCoverageRegularizer,
    "source_lensed_flux_outside_arc": SourceLensedFluxOutsideArcRegularizer,
    "source_lensed_flux_in_invalid_pixels": SourceLensedFluxInInvalidPixelsRegularizer,
    "source_lensed_flux_in_forbidden_pixels": SourceLensedFluxInForbiddenPixelsRegularizer,
    "arc_backprojection_compactness": ArcBackprojectionCompactnessRegularizer,
    "source_lens_light_arc_ownership": SourceLensLightArcOwnershipRegularizer,
    "source_lens_light_arc_competition": SourceLensLightArcCompetitionRegularizer,
    "lens_light_arc_clump_suppression": LensLightArcClumpSuppressionRegularizer,
    "lens_light_radial_curvature": LensLightRadialCurvatureRegularizer,
    "source_lens_light_swap": SourceLensLightSwapRegularizer,
    "source_lensed_flux_in_lens_light_holes": SourceLensedFluxInLensLightHolesRegularizer,
    "source_centroid_position": SourceCentroidPositionRegularizer,
    "source_arc_support_from_backprojection": SourceArcSupportFromBackprojectionRegularizer,
    "lens_light_outside_footprint_envelope": LensLightOutsideFootprintEnvelopeRegularizer,
    "multiband_morphology_consistency": MultibandMorphologyConsistencyRegularizer,
}

