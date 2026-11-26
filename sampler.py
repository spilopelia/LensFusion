import torch
import numpy as np
import math
import warnings
import torch.nn as nn
import torch.nn.functional as F

from cores.trajectory import Trajectory
from cores.scheduler import get_diffusion_scheduler, DiffusionPFODE
from cores.mcmc import MCMCSampler, StrongLensingMCMCSampler, StrongLensingPnPMCMCSampler
from cores.prior_adapter import (
    SemanticLensPriorAdapter,
    normalize_lens_prior_mode,
    lens_light_present,
    mcmc_variables_for_mode,
    normalize_coupled_lens_input_mode,
    wrap_independent_source_plane_prior,
)
from cores.denoiser_edm import Denoiser_EDM
from cores.pnpdm_policy import PnPDMUpdatePolicy
from cores.regularizer_prior_reference import prepare_fixed_sigma_prior_lens_reference
from cores.lens_light_likelihood import prepare_lens_light_regularizer_for_stage
from cores.terminal_projection import (
    apply_pf_ode_terminal_projection,
    normalize_terminal_projection,
)
from forward_operator import LatentWrapper
from utils.utils import einstein_radius_hard, half_light_radius
from utils.measurement_metrics import measurement_chi2_torch
from utils.progress import progress, progress_range
from utils.runtime_profiler import profiled_call, runtime_checkpoint, runtime_section, runtime_wall_section
from cores.gaussian_diffusion import get_named_beta_schedule, space_timesteps, SpacedDiffusion
from forward_operator.regularizers import regularizer_schedule_factor


import copy


def _make_recorded_trajectory(kwargs):
    """Construct a trajectory using the output-policy gradient recording mode."""
    mode = kwargs.pop("trajectory_gradient_storage_mode", "full")
    outer_sampling = kwargs.pop("trajectory_gradient_outer_sampling", "all")
    return Trajectory(
        gradient_storage_mode=mode,
        gradient_outer_sampling=outer_sampling,
    )


def _warn_nonfatal_diagnostic_once(owner, name, message):
    """Warn once per sampler/diagnostic when optional derived work fails."""
    warned = getattr(owner, "_nonfatal_derived_diagnostic_warnings", None)
    if warned is None:
        warned = set()
        setattr(owner, "_nonfatal_derived_diagnostic_warnings", warned)
    key = str(name)
    if key in warned:
        return
    warned.add(key)
    warnings.warn(
        f"Optional diagnostic {key!r} is unavailable for one or more "
        f"samples; continuing inference. {message}",
        RuntimeWarning,
        stacklevel=3,
    )


def _evaluate_nonfatal(owner, name, evaluator, *args, **kwargs):
    """Run one optional evaluator callback without owning sampler completion."""
    try:
        return evaluator(*args, **kwargs)
    except Exception as error:
        _warn_nonfatal_diagnostic_once(
            owner,
            name,
            f"{type(error).__name__}: {error}",
        )
        return None


def _derive_lensing_scalar_nonfatal(
    owner,
    name,
    tensor,
    *,
    metric_fn,
    pixel_scale,
):
    """Evaluate one optional per-sample lensing scalar without owning inference.

    Structural/API errors remain strict.  Only ``ValueError`` raised by the
    canonical derived-quantity calculation is failure-isolated.  A batch-level
    failure is retried per sample so one degenerate morphology does not erase
    valid diagnostics for the rest of the batch.  Trajectory persistence is
    intentionally outside this helper and therefore remains strict.
    """
    if not torch.is_tensor(tensor):
        raise TypeError(f"{name} diagnostic input must be a torch.Tensor")
    if tensor.ndim != 4:
        raise ValueError(
            f"{name} diagnostic input must have shape [B,C,H,W], got {tuple(tensor.shape)}"
        )
    if any(int(size) <= 0 for size in tensor.shape):
        raise ValueError(
            f"{name} diagnostic input must have non-empty dimensions, "
            f"got {tuple(tensor.shape)}"
        )
    if not torch.is_floating_point(tensor):
        raise TypeError(f"{name} diagnostic input must be floating point")
    scale = float(pixel_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{name} diagnostic pixel_scale must be positive and finite")

    batch_size = int(tensor.shape[0])

    def _validate_result(value, *, expected_batch):
        if not torch.is_tensor(value):
            raise TypeError(f"{name} diagnostic must return a torch.Tensor")
        if tuple(value.shape) != (int(expected_batch),):
            raise ValueError(
                f"{name} diagnostic returned shape {tuple(value.shape)}, "
                f"expected {(int(expected_batch),)}"
            )
        return value

    try:
        batch_value = metric_fn(tensor, pixel_scale=scale)
    except ValueError as batch_error:
        # A malformed/non-finite sampler state is scientific-state corruption,
        # not a harmless diagnostic edge case.  Check this only on the rare
        # failure path to avoid an extra GPU synchronization every iteration.
        if not bool(torch.isfinite(tensor).all().item()):
            raise FloatingPointError(
                f"{name} diagnostic received non-finite sampler state"
            ) from batch_error

        per_sample = []
        failed = []
        first_error = batch_error
        for sample_index in range(batch_size):
            sample = tensor[sample_index : sample_index + 1]
            try:
                sample_value = metric_fn(sample, pixel_scale=scale)
            except ValueError as sample_error:
                if not bool(torch.isfinite(sample).all().item()):
                    raise FloatingPointError(
                        f"{name} diagnostic received non-finite sampler state "
                        f"for sample {sample_index}"
                    ) from sample_error
                value = torch.full(
                    (1,),
                    float("nan"),
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                failed.append(sample_index)
                if first_error is batch_error:
                    first_error = sample_error
            else:
                value = _validate_result(sample_value, expected_batch=1)
            per_sample.append(value)
        result = torch.cat(per_sample, dim=0)
        _warn_nonfatal_diagnostic_once(
            owner,
            name,
            f"failed sample indices={failed}; "
            f"{type(first_error).__name__}: {first_error}",
        )
    else:
        result = _validate_result(batch_value, expected_batch=batch_size)

    return result




def _sl_update_label_cfg_scales(model, ratio):
    """Update scheduled label-CFG scales stored in default conditioning."""
    if model is None:
        return
    modules = []
    if hasattr(model, "modules"):
        try:
            modules = list(model.modules())
        except Exception:
            modules = [model]
    elif isinstance(model, dict):
        modules = [m for k, m in model.items() if not str(k).startswith("_")]
    else:
        modules = [model]
    seen = set()
    for module in modules:
        mid = id(module)
        if mid in seen:
            continue
        seen.add(mid)
        cond = getattr(module, "_default_conditioning", None)
        if not isinstance(cond, dict):
            continue
        cfg = cond.get("_label_cfg", None)
        if not isinstance(cfg, dict):
            continue
        sched = cfg.get("scale_schedule", None)
        if isinstance(sched, dict) and sched:
            cfg["scale"] = float(regularizer_schedule_factor(sched, float(ratio), default_warmup_mode="linear"))


class _TemporarilySlicedDefaultConditioning:
    """Temporarily slice model default conditioning to a subset of batch items.

    This is needed for ER-guard redraw, where PF-ODE is run only on bad items.
    Redshift/default conditioning is normally attached to the model for the full
    mini-batch; without slicing, the UNet may see x with batch n_bad but a
    conditioning tensor with batch B, producing internal skip-connection shape
    mismatches.
    """

    def __init__(self, model, index):
        self.model = model
        self.index = index
        self._saved = []

    @staticmethod
    def _slice_value(value, index):
        if torch.is_tensor(value):
            if value.ndim >= 1 and value.shape[0] >= int(index.max().item()) + 1:
                idx = index.to(device=value.device, dtype=torch.long)
                return value.index_select(0, idx)
            return value
        if isinstance(value, dict):
            return {k: _TemporarilySlicedDefaultConditioning._slice_value(v, index) for k, v in value.items()}
        if isinstance(value, list):
            return [_TemporarilySlicedDefaultConditioning._slice_value(v, index) for v in value]
        if isinstance(value, tuple):
            return tuple(_TemporarilySlicedDefaultConditioning._slice_value(v, index) for v in value)
        return value

    def __enter__(self):
        if self.model is None or self.index is None:
            return self
        modules = []
        if hasattr(self.model, "modules"):
            try:
                modules = list(self.model.modules())
            except Exception:
                modules = [self.model]
        else:
            modules = [self.model]

        seen = set()
        for module in modules:
            mid = id(module)
            if mid in seen:
                continue
            seen.add(mid)
            if not hasattr(module, "_default_conditioning"):
                continue
            old = getattr(module, "_default_conditioning", None)
            self._saved.append((module, old))
            if isinstance(old, dict):
                setattr(module, "_default_conditioning", self._slice_value(old, self.index))
        return self

    def __exit__(self, exc_type, exc, tb):
        for module, old in reversed(self._saved):
            setattr(module, "_default_conditioning", old)
        self._saved.clear()
        return False



class DAPS(nn.Module):
    """
    Decoupled Annealing Posterior Sampling (DAPS) implementation.

    Combines diffusion models and MCMC updates for posterior sampling from noisy measurements.
    """

    def __init__(self, annealing_scheduler_config, diffusion_scheduler_config, mcmc_sampler_config):
        """
        Initializes the DAPS sampler with the provided scheduler and sampler configurations.

        Args:
            annealing_scheduler_config (dict): Configuration for annealing scheduler.
            diffusion_scheduler_config (dict): Configuration for diffusion scheduler.
            mcmc_sampler_config (dict): Configuration for MCMC sampler.
        """
        super().__init__()
        annealing_scheduler_config, diffusion_scheduler_config = self._check(
            annealing_scheduler_config,
            diffusion_scheduler_config,
        )
        self.annealing_scheduler = get_diffusion_scheduler(**annealing_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.mcmc_sampler = MCMCSampler(**mcmc_sampler_config)

    def sample(self, model, x_start, operator, measurement, evaluator=None, record=False, verbose=False, **kwargs):
        """
        Performs sampling using the DAPS method.

        Args:
            model (nn.Module): Diffusion model.
            x_start (torch.Tensor): Initial tensor/state.
            operator (nn.Module): Measurement operator.
            measurement (torch.Tensor): Observed measurement tensor.
            evaluator (Evaluator, optional): Evaluator for performance metrics.
            record (bool, optional): If True, records the sampling trajectory.
            verbose (bool, optional): Enables progress bar and logs.
            **kwargs:
                gt (torch.Tensor, optional): Ground truth data for evaluation.

        Returns:
            torch.Tensor: Final sampled tensor/state.
        """
        if record:
            self.trajectory = _make_recorded_trajectory(kwargs)
        pbar = (
            progress_range(self.annealing_scheduler.num_steps - 1)
            if verbose
            else range(self.annealing_scheduler.num_steps - 1)
        )
        xt = x_start
        for step in pbar:
            sigma = self.annealing_scheduler.sigma_steps[step]
            # 1. reverse diffusion
            with torch.no_grad():
                diffusion_scheduler = get_diffusion_scheduler(
                    **self.diffusion_scheduler_config,
                    sigma_max=sigma,
                )
                sampler = DiffusionPFODE(model, diffusion_scheduler, solver="euler")
                x0hat = sampler.sample(xt)

            # 2. MCMC update
            x0y = self.mcmc_sampler.sample(
                xt,
                model,
                x0hat,
                operator,
                measurement,
                sigma,
                step / self.annealing_scheduler.num_steps,
            )

            # 3. forward diffusion
            if step != self.annealing_scheduler.num_steps - 1:
                xt = x0y + torch.randn_like(x0y) * self.annealing_scheduler.sigma_steps[step + 1]
            else:
                xt = x0y

            # 4. evaluation
            x0hat_results, x0y_results = {}, {}
            if evaluator and "gt" in kwargs:
                with torch.no_grad():
                    gt = kwargs["gt"]
                    x0hat_results = evaluator(gt, measurement, x0hat)
                    x0y_results = evaluator(gt, measurement, x0y)

                # record
                if verbose:
                    main_eval_fn_name = evaluator.main_eval_fn_name
                    pbar.set_postfix(
                        {
                            "x0hat" + "_" + main_eval_fn_name: f"{x0hat_results[main_eval_fn_name].item():.2f}",
                            "x0y" + "_" + main_eval_fn_name: f"{x0y_results[main_eval_fn_name].item():.2f}",
                        }
                    )
            if record:
                self._record(xt, x0y, x0hat, sigma, x0hat_results, x0y_results)
        return xt

    def _record(self, xt, x0y, x0hat, sigma, x0hat_results, x0y_results):
        """Records the intermediate states during sampling."""

        self.trajectory.add_tensor("xt", xt)
        self.trajectory.add_tensor("x0y", x0y)
        self.trajectory.add_tensor("x0hat", x0hat)
        self.trajectory.add_value("sigma", sigma)
        for name in x0hat_results.keys():
            self.trajectory.add_value(f"x0hat_{name}", x0hat_results[name])
        for name in x0y_results.keys():
            self.trajectory.add_value(f"x0y_{name}", x0y_results[name])

    def _check(self, annealing_scheduler_config, diffusion_scheduler_config):
        """Checks and updates the configurations for the schedulers."""

        # sigma_max of diffusion scheduler change each step
        if "sigma_max" in diffusion_scheduler_config:
            diffusion_scheduler_config.pop("sigma_max")

        return annealing_scheduler_config, diffusion_scheduler_config

    def get_start(self, batch_size, model):
        """
        Generates initial random state tensors from the Gaussian prior.

        Args:
            batch_size (int): Number of initial states to generate.
            model (nn.Module): Diffusion or latent diffusion model.

        Returns:
            torch.Tensor: Random initial tensor.
        """
        device = next(model.parameters()).device
        in_shape = model.get_in_shape()
        x_start = torch.randn(batch_size, *in_shape, device=device) * self.annealing_scheduler.get_prior_sigma()
        return x_start


class LatentDAPS(DAPS):
    """
    Latent Decoupled Annealing Posterior Sampling (LatentDAPS).

    Implements posterior sampling using a latent diffusion model combined with MCMC updates
    """

    def sample(self, model, z_start, operator, measurement, evaluator=None, record=False, verbose=False, **kwargs):
        """
        Performs sampling using LatentDAPS in latent space, decoding intermediate results.

        Args:
            model (LatentDiffusionModel): Latent diffusion model.
            z_start (torch.Tensor): Initial latent state tensor.
            operator (nn.Module): Measurement operator applied in data space.
            measurement (torch.Tensor): Observed measurement tensor.
            evaluator (Evaluator, optional): Evaluator for monitoring performance.
            record (bool, optional): Whether to record intermediate states and metrics.
            verbose (bool, optional): Enables progress bar and evaluation metrics.
            **kwargs:
                gt (torch.Tensor, optional): Ground truth data for evaluation.

        Returns:
            torch.Tensor: Final sampled data decoded from latent space.
        """
        if record:
            self.trajectory = _make_recorded_trajectory(kwargs)
        pbar = (
            progress_range(self.annealing_scheduler.num_steps - 1)
            if verbose
            else range(self.annealing_scheduler.num_steps - 1)
        )
        warpped_operator = LatentWrapper(operator, model)

        zt = z_start
        for step in pbar:
            sigma = self.annealing_scheduler.sigma_steps[step]
            # 1. reverse diffusion
            with torch.no_grad():
                diffusion_scheduler = get_diffusion_scheduler(
                    **self.diffusion_scheduler_config,
                    sigma_max=sigma,
                )
                sampler = DiffusionPFODE(model, diffusion_scheduler, solver="euler")
                z0hat = sampler.sample(zt)
                x0hat = model.decode(z0hat)

            # 2. MCMC update
            z0y = self.mcmc_sampler.sample(
                zt,
                model,
                z0hat,
                warpped_operator,
                measurement,
                sigma,
                step / self.annealing_scheduler.num_steps,
            )
            with torch.no_grad():
                x0y = model.decode(z0y)

            # 3. forward diffusion
            if step != self.annealing_scheduler.num_steps - 1:
                zt = z0y + torch.randn_like(z0y) * self.annealing_scheduler.sigma_steps[step + 1]
            else:
                zt = z0y
            with torch.no_grad():
                xt = model.decode(zt)

            # 4. evaluation
            x0hat_results = x0y_results = {}
            if evaluator and "gt" in kwargs:
                with torch.no_grad():
                    gt = kwargs["gt"]
                    x0hat_results = evaluator(gt, measurement, x0hat)
                    x0y_results = evaluator(gt, measurement, x0y)

                # record
                if verbose:
                    main_eval_fn_name = evaluator.main_eval_fn_name
                    pbar.set_postfix(
                        {
                            "x0hat" + "_" + main_eval_fn_name: f"{x0hat_results[main_eval_fn_name].item():.2f}",
                            "x0y" + "_" + main_eval_fn_name: f"{x0y_results[main_eval_fn_name].item():.2f}",
                        }
                    )
            if record:
                self._record(xt, x0y, x0hat, sigma, x0hat_results, x0y_results)
        return xt


class _StrongLensingDAPSBase(DAPS):
    def __init__(
        self,
        annealing_scheduler_config,
        diffusion_scheduler_config,
        annealing_scheduler_source_config=None,
        annealing_scheduler_convergence_config=None,
        diffusion_scheduler_source_config=None,
        diffusion_scheduler_convergence_config=None,
        mcmc_sampler_config=None,
        **kwargs,
    ):
        # Global (shared) annealing + diffusion (this defines self.diffusion_scheduler_config)
        super().__init__(
            annealing_scheduler_config=annealing_scheduler_config,
            diffusion_scheduler_config=diffusion_scheduler_config,
            mcmc_sampler_config=mcmc_sampler_config,
            **kwargs,
        )

        # --------------------------------------------------
        # 1) Extract Tweedie thresholds from *_config
        # --------------------------------------------------
        def _cfg_get(cfg, key, default=None):
            if cfg is None:
                return default
            # DictConfig / dict-compatible
            try:
                return cfg.get(key, default)
            except AttributeError:
                try:
                    return dict(cfg).get(key, default)
                except TypeError:
                    return default

        gcfg   = self.diffusion_scheduler_config
        scfg   = diffusion_scheduler_source_config
        ccfg   = diffusion_scheduler_convergence_config

        # Global base threshold (optional)
        global_thr = _cfg_get(gcfg, "tweedie_sigma_threshold", None)

        # Global per-variable fallbacks (optional)
        global_src_thr  = _cfg_get(gcfg, "tweedie_sigma_threshold_source", global_thr)
        global_conv_thr = _cfg_get(gcfg, "tweedie_sigma_threshold_convergence", global_thr)

        # Per-variable overrides from per-variable configs (if provided)
        src_thr = _cfg_get(
            scfg,
            "tweedie_sigma_threshold_source",
            _cfg_get(scfg, "tweedie_sigma_threshold", None),
        )
        conv_thr = _cfg_get(
            ccfg,
            "tweedie_sigma_threshold_convergence",
            _cfg_get(ccfg, "tweedie_sigma_threshold", None),
        )

        if src_thr is None:
            src_thr = global_src_thr
        if conv_thr is None:
            conv_thr = global_conv_thr

        # Store thresholds used by _pf_ode
        self.tweedie_sigma_threshold = global_thr
        self.tweedie_sigma_threshold_source = src_thr
        self.tweedie_sigma_threshold_convergence = conv_thr

        # The ordinary DAPS PF-ODE historically stops at scheduler sigma_min.
        # Terminal clean-data projection is an explicit sampler option rather
        # than an implicit change to every PF-ODE call.
        global_terminal_projection = self._normalize_terminal_projection(
            _cfg_get(gcfg, "terminal_projection", "none"),
            config_name="diffusion_scheduler_config.terminal_projection",
        )
        self.terminal_projection_global = global_terminal_projection
        self.terminal_projection_source = self._normalize_terminal_projection(
            _cfg_get(scfg, "terminal_projection", global_terminal_projection),
            config_name="diffusion_scheduler_source_config.terminal_projection",
        )
        self.terminal_projection_convergence = self._normalize_terminal_projection(
            _cfg_get(ccfg, "terminal_projection", global_terminal_projection),
            config_name="diffusion_scheduler_convergence_config.terminal_projection",
        )

        # --------------------------------------------------
        # 2) Sanitize diffusion configs (remove extra keys)
        # --------------------------------------------------
        def _sanitize_diff_cfg(orig_cfg, fallback_cfg):
            """
            Take either a per-variable diffusion config (orig_cfg) or the global
            fallback (fallback_cfg), convert to a plain dict, and remove keys that
            are not understood by get_diffusion_scheduler.
            """
            # Choose which config to start from
            cfg_src = orig_cfg if orig_cfg is not None else fallback_cfg
            if cfg_src is None:
                return {}

            # Try to convert to a plain dict (handles dict, DictConfig, etc.)
            try:
                cfg_d = dict(cfg_src)
            except TypeError:
                # Fallback for OmegaConf / mapping-like objects
                try:
                    cfg_d = {k: cfg_src[k] for k in cfg_src}
                except Exception:
                    cfg_d = {}

            cfg_d = dict(cfg_d)  # make our own copy

            # Remove keys not understood by the scheduler __init__
            for k in (
                "sigma_max",
                "tweedie_sigma_threshold",
                "tweedie_sigma_threshold_source",
                "tweedie_sigma_threshold_convergence",
                "terminal_projection",
            ):
                cfg_d.pop(k, None)

            return cfg_d

        # Per-variable diffusion configs (sanitized)
        self.diffusion_scheduler_source_config = _sanitize_diff_cfg(
            diffusion_scheduler_source_config,
            self.diffusion_scheduler_config,
        )
        self.diffusion_scheduler_convergence_config = _sanitize_diff_cfg(
            diffusion_scheduler_convergence_config,
            self.diffusion_scheduler_config,
        )
        # Global sanitized config for fallback (single-variable mode)
        self.diffusion_scheduler_global_config = _sanitize_diff_cfg(
            self.diffusion_scheduler_config,
            self.diffusion_scheduler_config,
        )

        # --------------------------------------------------
        # 3) MCMC sampler and annealing schedulers (unchanged)
        # --------------------------------------------------
        self.mcmc_sampler = StrongLensingMCMCSampler(**mcmc_sampler_config)

        # Per-variable annealing schedulers
        self.annealing_scheduler_source = self.annealing_scheduler
        self.annealing_scheduler_convergence = self.annealing_scheduler

        if annealing_scheduler_source_config is not None:
            self.annealing_scheduler_source = get_diffusion_scheduler(
                **annealing_scheduler_source_config
            )
            print("Using custom source annealing scheduler.")
        if annealing_scheduler_convergence_config is not None:
            self.annealing_scheduler_convergence = get_diffusion_scheduler(
                **annealing_scheduler_convergence_config
            )
            print("Using custom convergence annealing scheduler.")

        # Sanity check: we require same num_steps for both variables
        src_steps = self.annealing_scheduler_source.num_steps
        conv_steps = self.annealing_scheduler_convergence.num_steps
        if src_steps != conv_steps:
            raise ValueError(
                f"Source and convergence annealing schedulers must share num_steps, "
                f"got {src_steps} vs {conv_steps}."
            )

        # One canonical num_steps value for the joint loop
        self.joint_num_steps = src_steps

    def set_runtime_profiler(self, profiler):
        """Attach or clear the shared production runtime profiler."""
        self.runtime_profiler = profiler
        if hasattr(self.mcmc_sampler, "set_runtime_profiler"):
            self.mcmc_sampler.set_runtime_profiler(profiler)

    @staticmethod
    def _normalize_terminal_projection(value, *, config_name):
        return normalize_terminal_projection(value, config_name=config_name)

    def _pf_ode_settings(self, which):
        if which == "source":
            return (
                self.tweedie_sigma_threshold_source,
                self.diffusion_scheduler_source_config,
                self.terminal_projection_source,
            )
        if which == "convergence":
            return (
                self.tweedie_sigma_threshold_convergence,
                self.diffusion_scheduler_convergence_config,
                self.terminal_projection_convergence,
            )
        return (
            self.tweedie_sigma_threshold,
            self.diffusion_scheduler_global_config,
            self.terminal_projection_global,
        )

    @staticmethod
    def _apply_pf_ode_terminal_projection(model, x_sigma_min, scheduler, *, mode, which):
        return apply_pf_ode_terminal_projection(
            model,
            x_sigma_min,
            scheduler,
            mode=mode,
            which=which,
        )

    @torch.no_grad()
    def _pf_ode(self, model, x, sigma_max, *, which="source"):
        """Run the configured PF-ODE and optional explicit terminal projection."""
        sigma_max = _tri_pfode_sigma_scalar(
            sigma_max, context=f"StrongLensingDAPS._pf_ode[{which}] sigma_max"
        )
        thr, cfg, terminal_projection = self._pf_ode_settings(which)

        # Tweedie shortcut already returns a clean estimate at sigma_max; do
        # not apply a second terminal projection to that separate code path.
        if (thr is not None) and (float(sigma_max) > float(thr)):
            if not hasattr(model, "tweedie"):
                raise AttributeError(
                    "Model does not implement .tweedie(x, sigma), "
                    "required for Tweedie shortcut in StrongLensingDAPS._pf_ode."
                )
            return profiled_call(self, "prior_denoise", model.tweedie, x, sigma_max)

        diffusion_scheduler = get_diffusion_scheduler(
            **cfg,
            sigma_max=sigma_max,
        )
        pf = DiffusionPFODE(model, diffusion_scheduler, solver="euler")
        x_sigma_min = profiled_call(self, "prior_denoise", pf.sample, x)
        return self._apply_pf_ode_terminal_projection(
            model,
            x_sigma_min,
            diffusion_scheduler,
            mode=terminal_projection,
            which=which,
        )


    @staticmethod
    def _thetaE_from_kappa(
        kappa: torch.Tensor,  # (B,1,H,W)
        *,
        pixel_scale,
    ) -> torch.Tensor:  # (B,)
        # expects single-channel in dim=1
        return einstein_radius_hard(
            kappa[:, 0],
            pixel_scale=pixel_scale,
        )

    @staticmethod
    def _r_half_from_source(
        source: torch.Tensor,  # (B,1,H,W)
        *,
        pixel_scale,
    ) -> torch.Tensor:  # (B,)
        # expects single-channel in dim=1
        return half_light_radius(
            source[:, 0],
            pixel_scale=pixel_scale,
        )

    def _select_model(self, model, var_name):
        """Accept either a single model or a dict {'source': ..., 'convergence': ...}."""
        return model[var_name] if isinstance(model, dict) else model

    @torch.no_grad()
    def _er_guard_redraw_per_item(
        self,
        model,
        xt_convergence: torch.Tensor,  # (B,1,H,W)
        sigma,
        *,
        kappa_pixel_scale,
        er_thresh=0.5,
        max_redraw=10,
        inv_convergence_transform=None,
        verbose: bool = False,
        prev_x0y: torch.Tensor = None,  # (B,1,H,W) from previous step
        **kwargs,
    ):
        conv_model = self._select_model(model, "convergence")
        x0hat = self._pf_ode(conv_model, xt_convergence, sigma, which="convergence")  # model space

        # ER check in physical space (IMPORTANT: transform the full tensor, then slice chan 0)
        x0hat_for_er = inv_convergence_transform(x0hat) if inv_convergence_transform else x0hat
        thetaE = einstein_radius_hard(x0hat_for_er[:, 0], pixel_scale=kappa_pixel_scale)

        passed_mask = torch.isfinite(thetaE) & (thetaE >= er_thresh)
        bad_mask = ~passed_mask
        redraw_counts = torch.zeros_like(thetaE, dtype=torch.long)

        while bool(bad_mask.any()):
            bad_idx = bad_mask.nonzero(as_tuple=False).view(-1)

            # ---- Anchored redraw at σ_t ----
            anchor = (prev_x0y[bad_idx] if prev_x0y is not None else x0hat[bad_idx]).detach()
            xt_bad = anchor + torch.randn_like(anchor) * sigma
            xt_convergence[bad_idx] = xt_bad

            # PF-ODE only for bad items (model space). The model can carry
            # full-minibatch default conditioning (e.g. lens redshift). Slice it
            # to bad_idx for this subset call and restore immediately after.
            with _TemporarilySlicedDefaultConditioning(conv_model, bad_idx):
                x0hat_bad = self._pf_ode(conv_model, xt_bad, sigma, which="convergence")
            x0hat[bad_idx] = x0hat_bad

            # ER in physical space
            x0hat_bad_er = inv_convergence_transform(x0hat_bad) if inv_convergence_transform else x0hat_bad
            thetaE_bad = einstein_radius_hard(x0hat_bad_er[:, 0], pixel_scale=kappa_pixel_scale)
            thetaE[bad_idx] = thetaE_bad
            redraw_counts[bad_idx] += 1

            passed_mask = torch.isfinite(thetaE) & (thetaE >= er_thresh)
            bad_mask = (~passed_mask) & (redraw_counts < max_redraw)

        if verbose:
            print("[ER] Final θ_E and retries for all items:", flush=True)
            for i in range(thetaE.shape[0]):
                print(
                    f"  - item {i}: θ_E={float(thetaE[i]):.3f}″, retries={int(redraw_counts[i])}",
                    flush=True,
                )

        return xt_convergence, x0hat  # both in model space

    def sample(
        self,
        model,
        operator: nn.Module,
        measurement: torch.Tensor,
        *,
        # --- single-variable path ---
        x_start: torch.Tensor = None,
        # --- strong-lensing path ---
        x_source: torch.Tensor = None,
        x_kappa: torch.Tensor = None,
        evaluator=None,
        record: bool = False,
        verbose: bool = False,
        mode="joint",  # "joint", "source_only", "lens_only"
        gt: dict = None,  # {"source": gt_source, "convergence": gt_kappa, "y": gt_y}
        inv_source_transform=None,
        inv_convergence_transform=None,
        skip_first_diffusion: bool = False,
        **kwargs,
    ):
        """
        Run DAPS for either single or strong-lensing mode.

        Args:
            mode (str): Controls which variable(s) to sample.
                - "joint"            : update both source & convergence.
                - "source_only"      : sample source, fix convergence to gt.
                - "lens_only" : sample convergence, fix source to gt.
            gt (dict, optional): {"source": tensor, "convergence": tensor, "y": tensor}.
                Required for conditional modes; "y" required if evaluator expects it.
        """
        # --------------------------------------------------
        # Trajectory & transforms
        # --------------------------------------------------
        if record:
            self.trajectory = _make_recorded_trajectory(kwargs)
            if hasattr(self.mcmc_sampler, "set_trajectory"):
                self.mcmc_sampler.set_trajectory(self.trajectory)

        self.gt = gt
        self._component_diag_measurement = measurement
        # Two-variable base path has no explicit lens-light branch.  The tri-latent
        # subclass below handles lens_light; keep these defaults to avoid stale
        # branch references in conditional base modes.
        has_light = False
        sigma_light = None

        if inv_source_transform is None:
            self.inv_source_transform = lambda z: z
        else:
            self.inv_source_transform = inv_source_transform

        if inv_convergence_transform is None:
            self.inv_convergence_transform = lambda z: z
        else:
            self.inv_convergence_transform = inv_convergence_transform

        # --------------------------------------------------
        # Path A: single variable (original DAPS)
        # --------------------------------------------------
        if x_source is None and x_kappa is None:
            if x_start is None:
                raise ValueError("Provide either x_start OR (x_source AND x_kappa).")
            return super().sample(
                model=model,
                x_start=x_start,
                operator=operator,
                measurement=measurement,
                evaluator=evaluator,
                record=record,
                verbose=verbose,
                **kwargs,
            )

        # --------------------------------------------------
        # Path B: Strong lensing (two variables)
        # --------------------------------------------------
        if mode == "source_only":
            if gt is None or gt.get("convergence") is None:
                raise ValueError("gt['convergence'] must be provided for source_only mode.")
            xt_dict = {
                "source": x_source.clone().detach(),
                "convergence": gt["convergence"].clone().detach(),
            }
        elif mode == "lens_only":
            if gt is None or gt.get("source") is None:
                raise ValueError("gt['source'] must be provided for lens-only mode.")
            xt_dict = {
                "source": gt["source"].clone().detach(),
                "convergence": x_kappa.clone().detach(),
            }
        else:  # joint
            xt_dict = {
                "source": x_source.clone().detach(),
                "convergence": x_kappa.clone().detach(),
            }

        # Native schedule only: run (num_steps - 1) updates
        num_steps = int(self.joint_num_steps)
        n_updates = num_steps - 1
        if n_updates <= 0:
            return xt_dict

        iters = range(n_updates)
        if verbose:
            iters = progress_range(n_updates)

        prev_x0y_conv = None
        self.kappa_pixel_scale = operator.kappa_pixel_scale
        self.source_pixel_scale = operator.source_pixel_scale
        self.lens_light_pixel_scale = operator.lens_light_pixel_scale

        er_guard_steps = kwargs.get("er_guard_steps", -1)  # early steps to enforce ER guard

        sigma_src_steps = self.annealing_scheduler_source.sigma_steps
        sigma_conv_steps = self.annealing_scheduler_convergence.sigma_steps

        for step in iters:
            _tri_set_operator_amp_step(operator, step)
            # --------------------------------------------------
            # (1) σ schedules per variable (native schedule only)
            # --------------------------------------------------
            sigma_src = sigma_src_steps[step]
            sigma_conv = sigma_conv_steps[step]

            # Normalized diffusion index (same convention as before)
            ratio = min(step, n_updates - 1) / float(self.joint_num_steps)
            _sl_update_label_cfg_scales(model, ratio)
            _tri_debug_state_minmax(self, "DAPS/start_xt", xt_dict, step=step)

            # --------------------------------------------------
            # (2) PF-ODE estimates (per-variable σ)
            # --------------------------------------------------
            x0hat_dict = {}
            if skip_first_diffusion and step == 0:
                x0hat_dict = xt_dict.copy()
            else:
                if mode in ("joint", "source_only"):
                    x0hat_dict["source"] = self._pf_ode(
                        self._select_model(model, "source"),
                        xt_dict["source"],
                        sigma_src,
                        which="source",
                    )
                else:
                    x0hat_dict["source"] = xt_dict["source"]

                if mode in ("joint", "lens_only"):
                    x0hat_dict["convergence"] = self._pf_ode(
                        self._select_model(model, "convergence"),
                        xt_dict["convergence"],
                        sigma_conv,
                        which="convergence",
                    )
                else:
                    x0hat_dict["convergence"] = xt_dict["convergence"]

            # ER guard uses convergence σ
            if (
                step < er_guard_steps
                and not skip_first_diffusion
                and mode in ("joint", "lens_only")
                and kwargs.get("er_thresh", -1.0) > 0.0
                and (not isinstance(model, dict) or "convergence" in model)
            ):
                xt_conv, x0hat_conv = self._er_guard_redraw_per_item(
                    model,
                    xt_dict["convergence"],  # (B,1,H,W)
                    sigma=sigma_conv,
                    kappa_pixel_scale=self.kappa_pixel_scale,
                    er_thresh=kwargs.get("er_thresh", 0.5),
                    max_redraw=kwargs.get("er_max_redraw", 10),
                    inv_convergence_transform=self.inv_convergence_transform,
                    prev_x0y=prev_x0y_conv,
                    verbose=verbose,
                )
                xt_dict["convergence"] = xt_conv
                x0hat_dict["convergence"] = x0hat_conv

            # Forward model prediction for eval / trajectory
            y_hat = operator.forward(
                x0hat_dict["source"],
                x0hat_dict["convergence"],
            )

            # --------------------------------------------------
            # (3) MCMC update with per-variable σ
            # --------------------------------------------------
            self.mcmc_sampler.set_outer_iteration_context(step, n_updates)
            if mode == "joint":
                x0y_src, x0y_kap = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_joint,
                    xt_dict=xt_dict,
                    model_dict={
                        "source": self._select_model(model, "source"),
                        "convergence": self._select_model(model, "convergence"),
                    },
                    x0hat_dict=x0hat_dict,
                    operator=operator,
                    measurement=measurement,
                    sigma_dict={
                        "source": sigma_src,
                        "convergence": sigma_conv,
                    },
                    ratio=ratio,
                    record=record,
                    outer_iter=step,
                )
            elif mode == "source_only":
                x0y_src = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_var,
                    var_name="source",
                    state=xt_dict,
                    x0hat=x0hat_dict["source"],
                    xt=xt_dict["source"],
                    model=self._select_model(model, "source"),
                    operator=operator,
                    measurement=measurement,
                    sigma=sigma_src,
                    ratio=ratio,
                    record=record,
                    outer_iter=step,
                )
                x0y_kap = gt["convergence"].clone().detach()
            elif mode in ("lens_only",):
                if has_light:
                    ret = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_joint,
                        xt_dict=xt_dict,
                        model_dict=model if isinstance(model, dict) else {"convergence": model, "lens_light": model},
                        x0hat_dict={"source": x0hat_dict["source"], "convergence": x0hat_dict["convergence"], "lens_light": x0hat_dict["lens_light"]},
                        operator=operator,
                        measurement=measurement,
                        sigma_dict={"convergence": sigma_conv, "lens_light": sigma_light},
                        ratio=ratio,
                        record=record,
                        outer_iter=step,
                    )
                    _, x0y_kap, x0y_light = _tri_unpack_joint_return(ret)
                else:
                    x0y_kap = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_var,
                    var_name="convergence",
                    state=xt_dict,
                    x0hat=x0hat_dict["convergence"],
                    xt=xt_dict["convergence"],
                    model=self._select_model(model, "convergence"),
                    operator=operator,
                    measurement=measurement,
                    sigma=sigma_conv,
                    ratio=ratio,
                    record=record,
                    outer_iter=step,
                )
                x0y_src = gt["source"].clone().detach()
            else:
                raise ValueError(f"Unknown mode={mode!r}")

            x0y_dict = {"source": x0y_src, "convergence": x0y_kap}
            prev_x0y_conv = x0y_kap.detach()

            # --------------------------------------------------
            # (4) Forward diffusion (noise addition)
            # --------------------------------------------------
            is_last_step = (step == n_updates - 1)
            add_noise = not is_last_step  # never add noise on the very last update

            if add_noise:
                next_sigma_src = sigma_src_steps[step + 1]
                next_sigma_conv = sigma_conv_steps[step + 1]

                if mode == "joint":
                    xt_dict = {
                        "source": x0y_dict["source"]
                        + torch.randn_like(x0y_dict["source"]) * next_sigma_src,
                        "convergence": x0y_dict["convergence"]
                        + torch.randn_like(x0y_dict["convergence"]) * next_sigma_conv,
                    }
                elif mode == "source_only":
                    xt_dict = {
                        "source": x0y_dict["source"]
                        + torch.randn_like(x0y_dict["source"]) * next_sigma_src,
                        "convergence": gt["convergence"].clone().detach(),
                    }
                elif mode == "lens_only":
                    xt_dict = {
                        "source": gt["source"].clone().detach(),
                        "convergence": x0y_dict["convergence"]
                        + torch.randn_like(x0y_dict["convergence"]) * next_sigma_conv,
                    }
            else:
                xt_dict = x0y_dict

            # --------------------------------------------------
            # (5) Evaluation & recording
            # --------------------------------------------------
            x0hat_metrics, x0y_metrics, y_metrics = {}, {}, {}
            if (record or verbose) and evaluator is not None and gt is not None:
                if mode in ("joint", "source_only"):
                    source_x0hat_metric = self.inv_source_transform(x0hat_dict["source"])
                    source_x0y_metric = self.inv_source_transform(x0y_dict["source"])
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0hat_source",
                        evaluator,
                        gt["source"],
                        measurement,
                        source_x0hat_metric,
                    )
                    if value is not None:
                        x0hat_metrics["source"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0y_source",
                        evaluator,
                        gt["source"],
                        measurement,
                        source_x0y_metric,
                    )
                    if value is not None:
                        x0y_metrics["source"] = value
                if mode in ("joint", "lens_only"):
                    kappa_x0hat_metric = self.inv_convergence_transform(x0hat_dict["convergence"])
                    kappa_x0y_metric = self.inv_convergence_transform(x0y_dict["convergence"])
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0hat_convergence",
                        evaluator,
                        gt["convergence"],
                        measurement,
                        kappa_x0hat_metric,
                        conv=True,
                    )
                    if value is not None:
                        x0hat_metrics["convergence"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0y_convergence",
                        evaluator,
                        gt["convergence"],
                        measurement,
                        kappa_x0y_metric,
                        conv=True,
                    )
                    if value is not None:
                        x0y_metrics["convergence"] = value
                if "y" in gt:
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.y",
                        evaluator,
                        gt["y"],
                        measurement,
                        y_hat,
                    )
                    if value is not None:
                        y_metrics = value

            if verbose and hasattr(evaluator, "main_eval_fn_name"):
                main = evaluator.main_eval_fn_name

                def _get_metric(mdict, name):
                    if not isinstance(mdict, dict):
                        return None
                    if name in mdict:
                        v = mdict[name]
                    else:
                        lower_map = {k.lower(): k for k in mdict}
                        k = lower_map.get(str(name).lower())
                        v = mdict[k] if k is not None else None
                    if v is None:
                        return None
                    if isinstance(v, torch.Tensor):
                        return float(v.mean().item())
                    try:
                        return float(v)
                    except Exception:
                        return None

                postfix = {}
                for var in ("source", "convergence", "lens_light"):
                    val = _get_metric(x0y_metrics.get(var, {}), main)
                    if val is not None:
                        postfix[f"{var}_x0y_{main}"] = f"{val:.2f}"

                y_val = _get_metric(y_metrics if isinstance(y_metrics, dict) else {}, main)
                if y_val is not None:
                    postfix[f"y_{main}"] = f"{y_val:.2f}"
                if postfix:
                    iters.set_postfix(postfix, refresh=False)

            if record:
                sigma_record = 0.5 * (float(sigma_src) + float(sigma_conv))
                self._record_two_var(
                    xt_dict,
                    x0y_dict,
                    x0hat_dict,
                    y_hat,
                    sigma_record,
                    x0hat_metrics,
                    x0y_metrics,
                    y_metrics,
                    mode=mode,
                    operator=operator,
                )

        return xt_dict

    # ---- recording (two-variable) ----
    def _record_two_var(
        self,
        xt_dict,
        x0y_dict,
        x0hat_dict,
        y_hat,
        sigma,
        x0hat_results,
        x0y_results,
        y_results=None,  # NEW: measurement metrics
        mode="joint",
        operator=None,
    ):
        """
        Record tensors & metrics.
        - Writes var-specific keys: xt_source, xt_kappa, x0y_source, x0y_kappa, ...
        - Also writes aggregate keys xt, x0y, x0hat used by the current plotting pipeline.
        * In conditional modes, the aggregate keys point to the *sampled* variable.
        * In joint mode, aggregate keys point to a concatenation for visualization convenience.
        - Flattens metric dicts: {"psnr_source": ..., "ssim_kappa": ...}
        """
        # 1) tensors (var-specific)
        if mode in ("joint", "source_only"):
            self.trajectory.add_tensor("xt_source", xt_dict["source"])
            self.trajectory.add_tensor("x0y_source", x0y_dict["source"])
            self.trajectory.add_tensor("x0hat_source", x0hat_dict["source"])
        if mode in ("joint", "lens_only"):
            self.trajectory.add_tensor("xt_kappa", xt_dict["convergence"])
            self.trajectory.add_tensor("x0y_kappa", x0y_dict["convergence"])
            self.trajectory.add_tensor("x0hat_kappa", x0hat_dict["convergence"])
        self.trajectory.add_tensor("y_hat", y_hat)

        # 2) tensors (aggregate keys used by the current plotting pipeline)
        if mode == "source_only":
            self.trajectory.add_tensor("xt", xt_dict["source"])
            self.trajectory.add_tensor("x0y", x0y_dict["source"])
            self.trajectory.add_tensor("x0hat", x0hat_dict["source"])
        elif mode == "lens_only":
            self.trajectory.add_tensor("xt", xt_dict["convergence"])
            self.trajectory.add_tensor("x0y", x0y_dict["convergence"])
            self.trajectory.add_tensor("x0hat", x0hat_dict["convergence"])
        else:  # joint: cat along width (assumes matching H,W)
            try:
                def _cat(a, b):
                    return torch.cat([a, b], dim=-1)

                self.trajectory.add_tensor("xt", _cat(xt_dict["source"], xt_dict["convergence"]))
                self.trajectory.add_tensor("x0y", _cat(x0y_dict["source"], x0y_dict["convergence"]))
                self.trajectory.add_tensor("x0hat", _cat(x0hat_dict["source"], x0hat_dict["convergence"]))
            except Exception:
                # Fallback: store source branch
                self.trajectory.add_tensor("xt", xt_dict["source"])
                self.trajectory.add_tensor("x0y", x0y_dict["source"])
                self.trajectory.add_tensor("x0hat", x0hat_dict["source"])

        # 3) Half-light radius from source and Einstein radius from kappa (if available)
        if mode in ("joint", "source_only"):
            source_x0hat = self.inv_source_transform(x0hat_dict["source"])
            source_x0y = self.inv_source_transform(x0y_dict["source"])
            r_half_x0hat = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0hat_source",
                source_x0hat,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            r_half_x0y = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0y_source",
                source_x0y,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            self.trajectory.add_tensor("r_half_x0hat_source", r_half_x0hat)
            self.trajectory.add_tensor("r_half_x0y_source", r_half_x0y)

        if self.gt is not None and self.gt.get("source") is not None:
            r_half_gt = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_gt_source",
                self.gt["source"],
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            self.trajectory.add_tensor("r_half_gt_source", r_half_gt)

        if mode in ("joint", "lens_only"):
            kappa_x0hat = self.inv_convergence_transform(x0hat_dict["convergence"])
            kappa_x0y = self.inv_convergence_transform(x0y_dict["convergence"])
            thetaE_x0hat = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_x0hat_kappa",
                kappa_x0hat,
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            thetaE_x0y = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_x0y_kappa",
                kappa_x0y,
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            self.trajectory.add_tensor("thetaE_x0hat_kappa", thetaE_x0hat)
            self.trajectory.add_tensor("thetaE_x0y_kappa", thetaE_x0y)

        if self.gt is not None and self.gt.get("convergence") is not None:
            thetaE_gt = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_gt_kappa",
                self.gt["convergence"],
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            self.trajectory.add_tensor("thetaE_gt_kappa", thetaE_gt)

        # 4) scalar values
        self.trajectory.add_value("sigma", sigma)

        # 5) metrics: flatten
        def _flatten(prefix_dict):
            flat = {}
            for var, metrics in prefix_dict.items():
                for name, val in metrics.items():
                    flat[f"{name}_{'source' if var == 'source' else 'convergence'}"] = val
            return flat

        flat_x0hat = _flatten(x0hat_results)
        flat_x0y = _flatten(x0y_results)

        for k, v in flat_x0hat.items():
            self.trajectory.add_value(f"x0hat_{k}", v)
        for k, v in flat_x0y.items():
            self.trajectory.add_value(f"x0y_{k}", v)

        # 6) NEW: measurement metrics for y_hat
        if isinstance(y_results, dict):
            for name, val in y_results.items():
                self.trajectory.add_value(f"y_{name}", val)

        # Amplitude is an outer-state quantity. Record it once per DAPS frame;
        # the inner MCMC recorder owns only gradient/loss diagnostics.
        _add_amplitude_state_to_trajectory(self.trajectory, operator)

    def get_start_two_var(self, batch_size, model):
        """
        Draws Gaussian prior starts for (source, convergence) using the scheduler's prior sigma.
        Accepts one shared model or a dict of models; only used to get device/shape.
        """
        if isinstance(model, dict):
            m_s = model["source"]
            m_k = model["convergence"]
            dev = next(m_s.parameters()).device
            in_shape_s = m_s.get_in_shape()
            in_shape_k = m_k.get_in_shape()
        else:
            dev = next(model.parameters()).device
            in_shape_s = in_shape_k = model.get_in_shape()

        prior_sigma = self.annealing_scheduler.get_prior_sigma()
        x_source = torch.randn(batch_size, *in_shape_s, device=dev) * prior_sigma
        x_kappa = torch.randn(batch_size, *in_shape_k, device=dev) * prior_sigma
        return {"source": x_source, "convergence": x_kappa}


class _StrongLensingPnPDMBase(nn.Module):
    """
    PnP-DM sampler for strong lensing.
    """

    def __init__(
        self,
        pnpdm_annealing_scheduler_config,
        pnpdm_diffusion_scheduler_config,
        pnpdm_annealing_scheduler_source_config=None,
        pnpdm_annealing_scheduler_convergence_config=None,
        pnpdm_diffusion_scheduler_source_config=None,
        pnpdm_diffusion_scheduler_convergence_config=None,
        pnpdm_update_config=None,
        mcmc_sampler_config=None,
        **kwargs,
    ):
        super().__init__()

        self.mcmc_sampler = StrongLensingPnPMCMCSampler(**mcmc_sampler_config)
        self.update_policy = PnPDMUpdatePolicy.from_config(pnpdm_update_config)

        # -------------------------------
        # Annealing schedulers (ρ schedules)
        # -------------------------------
        self.annealing_scheduler = pnpdm_annealing_scheduler_config
        self.annealing_scheduler_source = self.annealing_scheduler
        self.annealing_scheduler_convergence = self.annealing_scheduler

        if pnpdm_annealing_scheduler_source_config is not None:
            self.annealing_scheduler_source = pnpdm_annealing_scheduler_source_config
            print("Using custom source annealing scheduler.")

        if pnpdm_annealing_scheduler_convergence_config is not None:
            self.annealing_scheduler_convergence = pnpdm_annealing_scheduler_convergence_config
            print("Using custom convergence annealing scheduler.")

        # Sanity check: we require same num_steps for both variables
        src_steps = self.annealing_scheduler_source.num_steps
        conv_steps = self.annealing_scheduler_convergence.num_steps
        if src_steps != conv_steps:
            raise ValueError(
                f"Source and convergence annealing schedulers must share num_steps, "
                f"got {src_steps} vs {conv_steps}."
            )
        # One canonical num_steps value for the joint loop
        self.num_pnp_iters = int(src_steps)

        # -------------------------------
        # EDM configs (prior) – per variable
        # -------------------------------
        self.edm_global_config = pnpdm_diffusion_scheduler_config
        self.edm_source_config = pnpdm_diffusion_scheduler_source_config or self.edm_global_config
        self.edm_convergence_config = pnpdm_diffusion_scheduler_convergence_config or self.edm_global_config

        # ρ schedules
        self.rho_source_type = self.annealing_scheduler_source.rho_type
        self.rho_source_init = float(self.annealing_scheduler_source.rho)
        self.rho_source_decay_rate = float(self.annealing_scheduler_source.rho_decay_rate)
        self.rho_source_min = float(self.annealing_scheduler_source.rho_min)

        self.rho_conv_type = self.annealing_scheduler_convergence.rho_type
        self.rho_conv_init = float(self.annealing_scheduler_convergence.rho)
        self.rho_conv_decay_rate = float(self.annealing_scheduler_convergence.rho_decay_rate)
        self.rho_conv_min = float(self.annealing_scheduler_convergence.rho_min)

        self.kappa_pixel_scale = None
        self.source_pixel_scale = None
        self.lens_light_pixel_scale = None
        self.trajectory = None
        self.gt = None

    def set_runtime_profiler(self, profiler):
        """Attach or clear the shared production runtime profiler."""
        self.runtime_profiler = profiler
        if hasattr(self.mcmc_sampler, "set_runtime_profiler"):
            self.mcmc_sampler.set_runtime_profiler(profiler)

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    @staticmethod
    def rho_iter(iter_type, initial_rho, decay_rate, min_rho, iteration):
        if iter_type == "constant":
            return initial_rho
        elif iter_type == "exponential":
            rho = initial_rho * (decay_rate ** iteration)
        elif iter_type == "linear":
            rho = initial_rho - decay_rate * iteration
        elif iter_type == "quadratic":
            rho = initial_rho - decay_rate * (iteration ** 2)
        elif iter_type == "logarithmic":
            rho = initial_rho - decay_rate * np.log1p(iteration)
        else:
            rho = initial_rho
        return max(rho, min_rho)

    @staticmethod
    def _thetaE_from_kappa(kappa: torch.Tensor, *, pixel_scale: float) -> torch.Tensor:
        return einstein_radius_hard(kappa[:, 0], pixel_scale=pixel_scale)

    @staticmethod
    def _r_half_from_source(source: torch.Tensor, *, pixel_scale: float) -> torch.Tensor:
        return half_light_radius(source[:, 0], pixel_scale=pixel_scale)

    def _select_model(self, model, var_name):
        return model[var_name] if isinstance(model, dict) else model

    # ------------------------------------------------------------------
    # EDM construction
    # ------------------------------------------------------------------
    @staticmethod
    def _cfg_get(cfg, name, default=None):
        if cfg is None:
            return default
        if hasattr(cfg, name):
            return getattr(cfg, name)
        if isinstance(cfg, dict):
            return cfg.get(name, default)
        return default

    @classmethod
    def _build_edm_from_config(cls, cfg, model, device):
        """
        Build Denoiser_EDM using a PnP-EDM-style config object or dict.
        Expects:
            - cfg.mode
            - cfg.common_kwargs
            - cfg.vp_kwargs / ve_kwargs / iddpm_kwargs / edm_kwargs (depending on mode)
        """
        if cfg is None:
            raise ValueError("edm_*_config is None; cannot build EDM.")
        mode = cls._cfg_get(cfg, "mode")
        common_kwargs = cls._cfg_get(cfg, "common_kwargs", {}) or {}

        if mode == "vp":
            kw = cls._cfg_get(cfg, "vp_kwargs", {}) or {}
            return Denoiser_EDM(model, device, **common_kwargs, **kw, mode="pfode")
        elif mode == "ve":
            kw = cls._cfg_get(cfg, "ve_kwargs", {}) or {}
            return Denoiser_EDM(model, device, **common_kwargs, **kw, mode="pfode")
        elif mode == "iddpm":
            kw = cls._cfg_get(cfg, "iddpm_kwargs", {}) or {}
            return Denoiser_EDM(model, device, **common_kwargs, **kw, mode="pfode")
        elif mode == "edm":
            kw = cls._cfg_get(cfg, "edm_kwargs", {}) or {}
            return Denoiser_EDM(model, device, **common_kwargs, **kw, mode="pfode")
        elif mode == "vp_sde":
            kw = cls._cfg_get(cfg, "vp_kwargs", {}) or {}
            return Denoiser_EDM(model, device, **common_kwargs, **kw, mode="sde")
        elif mode == "ve_sde":
            kw = cls._cfg_get(cfg, "ve_kwargs", {}) or {}
            return Denoiser_EDM(model, device, **common_kwargs, **kw, mode="sde")
        elif mode == "iddpm_sde":
            kw = cls._cfg_get(cfg, "iddpm_kwargs", {}) or {}
            return Denoiser_EDM(model, device, **common_kwargs, **kw, mode="sde")
        elif mode == "edm_sde":
            kw = cls._cfg_get(cfg, "edm_kwargs", {}) or {}
            return Denoiser_EDM(model, device, **common_kwargs, **kw, mode="sde")
        else:
            raise NotImplementedError(f"EDM mode {mode!r} is not implemented.")

    def _get_edm(self, var_name, model):
        """
        Return EDM for 'source' or 'convergence', building it lazily from config
        using the provided diffusion model (from model dict) if needed.
        """
        if var_name == "source":
            if self.edm_source_config is None:
                raise ValueError("edm_source or edm_source_config must be provided.")
            m = self._select_model(model, "source")
            device = next(m.parameters()).device
            edm_source = self._build_edm_from_config(
                self.edm_source_config,
                m,
                device,
            )
            plane_count = model.get("_source_plane_count", None) if isinstance(model, dict) else None
            # Assign only the final semantic EDM view.  For P>1 the wrapper is an
            # nn.Module; assigning an intermediate callable first would register
            # the attribute inconsistently and fail when _get_edm is called again.
            self.edm_source = wrap_independent_source_plane_prior(edm_source, plane_count)
            return self.edm_source

        elif var_name == "convergence":
            if self.edm_convergence_config is None:
                raise ValueError("edm_convergence or edm_convergence_config must be provided.")
            m = self._select_model(model, "convergence")
            device = next(m.parameters()).device
            self.edm_convergence = self._build_edm_from_config(
                self.edm_convergence_config,
                m,
                device,
            )
            return self.edm_convergence

        else:
            raise ValueError(f"Unknown var_name={var_name!r}")

    # ------------------------------------------------------------------
    # Main PnP-DM loop (ρ-iter + PnP-MCMC likelihood + EDM prior)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self,
        model,  # single model or dict {"source":..., "convergence":...}
        operator: nn.Module,
        measurement: torch.Tensor,
        *,
        x_start: torch.Tensor = None,
        x_source: torch.Tensor = None,
        x_kappa: torch.Tensor = None,
        evaluator=None,
        record: bool = False,
        verbose: bool = False,
        mode: str = "joint",  # "joint", "source_only", "lens_only"
        gt: dict = None,  # {"source": gt_source, "convergence": gt_kappa}
        inv_source_transform=None,
        inv_convergence_transform=None,
        **kwargs,
    ):
        # Trajectory + transforms
        if record:
            self.trajectory = _make_recorded_trajectory(kwargs)
            if hasattr(self.mcmc_sampler, "set_trajectory"):
                self.mcmc_sampler.set_trajectory(self.trajectory)

        self.gt = gt
        self._component_diag_measurement = measurement
        self.inv_source_transform = inv_source_transform or (lambda z: z)
        self.inv_convergence_transform = inv_convergence_transform or (lambda z: z)
        # Two-variable base path has no explicit lens-light branch.  The tri-latent
        # subclass below handles lens_light; keep these defaults to avoid stale
        # branch references in conditional base modes.
        has_light = False
        rho_3 = None

        # Strong-lensing path: set initial x_dict
        if mode == "source_only":
            if gt is None or gt.get("convergence") is None:
                raise ValueError("gt['convergence'] must be provided for source_only.")
            x_dict = {
                "source": x_source.clone().detach(),
                "convergence": gt["convergence"].clone().detach(),
            }
            edm_src = self._get_edm("source", model)

        elif mode == "lens_only":
            if gt is None or gt.get("source") is None:
                raise ValueError("gt['source'] must be provided for lens-only mode.")
            x_dict = {
                "source": gt["source"].clone().detach(),
                "convergence": x_kappa.clone().detach(),
            }
            edm_kap = self._get_edm("convergence", model)
        else:  # joint
            x_dict = {
                "source": x_source.clone().detach(),
                "convergence": x_kappa.clone().detach(),
            }
            edm_src = self._get_edm("source", model)
            edm_kap = self._get_edm("convergence", model)

        # Refresh geometry-dependent metric scales on every sampling call.
        # Observation-mode tensors can change image/model resolutions after the
        # sampler is constructed, so stale cached scales would corrupt HLR/ER
        # trajectory diagnostics.
        self.kappa_pixel_scale = operator.kappa_pixel_scale
        self.source_pixel_scale = operator.source_pixel_scale
        self.lens_light_pixel_scale = operator.lens_light_pixel_scale

        iters = range(self.num_pnp_iters)
        if verbose:
            iters = progress_range(self.num_pnp_iters)

        for step in iters:
            _tri_set_operator_amp_step(operator, step)
            # 1) ρ schedules
            rho_1 = self.rho_iter(
                self.rho_source_type,
                self.rho_source_init,
                self.rho_source_decay_rate,
                self.rho_source_min,
                step,
            )
            rho_2 = self.rho_iter(
                self.rho_conv_type,
                self.rho_conv_init,
                self.rho_conv_decay_rate,
                self.rho_conv_min,
                step,
            )
            eta_source, eta_lens = self.update_policy.denoiser_rhos(
                iteration=step,
                coupling_rho_source=rho_1,
                coupling_rho_lens=rho_2,
            )
            self.mcmc_sampler.set_outer_iteration_context(step, self.num_pnp_iters)

            # Normalized iteration index in [0,1]
            ratio = step / float(max(self.num_pnp_iters - 1, 1))
            _sl_update_label_cfg_scales(model, ratio)

            # 3) Likelihood step: PnP-MCMC (z)
            if mode == "joint":
                z_src, z_kap = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_joint,
                    x_dict=x_dict,
                    operator=operator,
                    measurement=measurement,
                    rho_dict={"source": rho_1, "convergence": rho_2},
                    ratio=ratio,
                    which=("source", "convergence"),
                    record=record,
                    verbose=False,
                    outer_iter=step,
                )
                z_dict = {"source": z_src, "convergence": z_kap}

            elif mode == "source_only":
                z_src = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_var,
                    var_name="source",
                    state=x_dict,
                    x=x_dict["source"],
                    operator=operator,
                    measurement=measurement,
                    rho=rho_1,
                    ratio=ratio,
                    record=record,
                    verbose=False,
                    outer_iter=step,
                )
                z_kap = gt["convergence"].clone().detach()
                z_dict = {"source": z_src, "convergence": z_kap}

            elif mode in ("lens_only",):
                if has_light:
                    ret = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_joint,
                        x_dict=x_dict,
                        operator=operator,
                        measurement=measurement,
                        rho_dict={"convergence": rho_2, "lens_light": rho_3},
                        ratio=ratio,
                        which=("convergence", "lens_light"),
                        record=record,
                        verbose=False,
                        outer_iter=step,
                    )
                    _, z_kap, z_light = _tri_unpack_joint_return(ret)
                    z_dict = {"source": gt["source"].clone().detach(), "convergence": z_kap, "lens_light": z_light}
                else:
                    z_kap = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_var,
                    var_name="convergence",
                    state=x_dict,
                    x=x_dict["convergence"],
                    operator=operator,
                    measurement=measurement,
                    rho=rho_2,
                    ratio=ratio,
                    record=record,
                    verbose=False,
                    outer_iter=step,
                )
                z_src = gt["source"].clone().detach()
                z_dict = {"source": z_src, "convergence": z_kap}
            else:
                raise ValueError(f"Unknown mode={mode!r}")

            # 4) Prior step: EDM(z, eta) followed by the configured update policy.
            denoised_dict = {}
            if mode in ("joint", "source_only"):
                denoised_dict["source"] = profiled_call(self, "prior_denoise", edm_src, z_dict["source"], eta_source)
            else:
                denoised_dict["source"] = z_dict["source"]

            if mode in ("joint", "lens_only"):
                denoised_dict["convergence"] = profiled_call(self, "prior_denoise", edm_kap, z_dict["convergence"], eta_lens)
            else:
                denoised_dict["convergence"] = z_dict["convergence"]

            x0hat_dict = self.update_policy.apply_prior_update(z_dict, denoised_dict)
            x_dict = {
                "source": x0hat_dict["source"].clone().detach(),
                "convergence": x0hat_dict["convergence"].clone().detach(),
            }

            # forward model
            y_hat = operator.forward(
                x0hat_dict["source"],
                x0hat_dict["convergence"],
            )

            # 5) metrics + logging (x & z & y)
            x_metrics, z_metrics, y_metrics = {}, {}, {}
            if (record or verbose) and evaluator is not None and gt is not None:
                if mode in ("joint", "source_only"):
                    source_x_metric = self.inv_source_transform(x0hat_dict["source"])
                    source_z_metric = self.inv_source_transform(z_dict["source"])
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.x_source",
                        evaluator,
                        gt["source"],
                        measurement,
                        source_x_metric,
                    )
                    if value is not None:
                        x_metrics["source"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.z_source",
                        evaluator,
                        gt["source"],
                        measurement,
                        source_z_metric,
                    )
                    if value is not None:
                        z_metrics["source"] = value
                if mode in ("joint", "lens_only"):
                    kappa_x_metric = self.inv_convergence_transform(x0hat_dict["convergence"])
                    kappa_z_metric = self.inv_convergence_transform(z_dict["convergence"])
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.x_convergence",
                        evaluator,
                        gt["convergence"],
                        measurement,
                        kappa_x_metric,
                        conv=True,
                    )
                    if value is not None:
                        x_metrics["convergence"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.z_convergence",
                        evaluator,
                        gt["convergence"],
                        measurement,
                        kappa_z_metric,
                        conv=True,
                    )
                    if value is not None:
                        z_metrics["convergence"] = value
                value = _evaluate_nonfatal(
                    self,
                    "pnpdm_evaluator.y",
                    evaluator,
                    gt["y"],
                    measurement,
                    y_hat,
                )
                if value is not None:
                    y_metrics = value

            if verbose and evaluator is not None and hasattr(evaluator, "main_eval_fn_name"):
                main = evaluator.main_eval_fn_name

                def _get_metric(mdict, name):
                    if not isinstance(mdict, dict):
                        return None
                    if name in mdict:
                        v = mdict[name]
                    else:
                        lower_map = {k.lower(): k for k in mdict}
                        k = lower_map.get(str(name).lower())
                        v = mdict[k] if k is not None else None
                    if v is None:
                        return None
                    if isinstance(v, torch.Tensor):
                        return float(v.mean().item())
                    try:
                        return float(v)
                    except Exception:
                        return None

                # Use x_metrics (EDM output) as the main sample metrics,
                # mirroring how DAPS uses x0y_metrics.
                postfix = {}
                for var in ("source", "convergence", "lens_light"):
                    val = _get_metric(x_metrics.get(var, {}), main)
                    if val is not None:
                        postfix[f"{var}_x_{main}"] = f"{val:.2f}"

                y_val = _get_metric(y_metrics if isinstance(y_metrics, dict) else {}, main)
                if y_val is not None:
                    postfix[f"y_{main}"] = f"{y_val:.2f}"
                if postfix:
                    iters.set_postfix(postfix, refresh=False)

            if record:
                self._record_pnp_step(
                    z_dict=z_dict,
                    x_dict=x0hat_dict,
                    y_hat=y_hat,
                    rho_source=rho_1,
                    rho_conv=rho_2,
                    x_metrics=x_metrics,
                    z_metrics=z_metrics,
                    y_metrics=y_metrics,  # NEW
                    mode=mode,
                    operator=operator,
                )

        return x_dict

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def _record_pnp_step(
        self,
        z_dict,
        x_dict,
        y_hat,
        rho_source,
        rho_conv,
        x_metrics,
        z_metrics,
        y_metrics=None,  # NEW
        mode="joint",
        operator=None,
    ):
        z_dict = _tri_validate_semantic_state(z_dict)
        x_dict = _tri_validate_semantic_state(x_dict)
        if self.gt is not None:
            self.gt = _tri_validate_semantic_state(self.gt)
        tr = self.trajectory

        # 1) tensors: z + x0hat (per variable)
        if mode in ("joint", "source_only"):
            z_src = z_dict["source"]
            x_src = x_dict["source"]

            tr.add_tensor("z_source", z_src)
            tr.add_tensor("x0hat_source", x_src)

        if mode in ("joint", "lens_only"):
            z_kap = z_dict["convergence"]
            x_kap = x_dict["convergence"]

            tr.add_tensor("z_kappa", z_kap)
            tr.add_tensor("x0hat_kappa", x_kap)

        # Aggregate keys "z", "x0hat"
        if mode == "source_only":
            tr.add_tensor("z", z_dict["source"])
            tr.add_tensor("x0hat", x_dict["source"])
        elif mode == "lens_only":
            tr.add_tensor("z", z_dict["convergence"])
            tr.add_tensor("x0hat", x_dict["convergence"])
        else:  # joint: cat along width
            try:
                def _cat(a, b):
                    return torch.cat([a, b], dim=-1)

                tr.add_tensor("z", _cat(z_dict["source"], z_dict["convergence"]))
                tr.add_tensor("x0hat", _cat(x_dict["source"], x_dict["convergence"]))
            except Exception:
                tr.add_tensor("z", z_dict["source"])
                tr.add_tensor("x0hat", x_dict["source"])

        tr.add_tensor("y_hat_x0hat", y_hat_x0hat)
        tr.add_tensor("y_hat_x0y", y_hat_x0y)
        tr.add_tensor("y_hat", y_hat_x0y)
        tr.add_tensor("y_hat_source_only_x0hat", y_hat_source_x0hat)
        tr.add_tensor("y_hat_source_only_x0y", y_hat_source_x0y)
        tr.add_tensor("y_hat_source_only", y_hat_source_x0y)

        # 2) HLR / ER for x0hat (match DAPS naming)
        if mode in ("joint", "source_only"):
            source_x0hat = self.inv_source_transform(x_dict["source"])
            r_half_x0hat = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0hat_source",
                source_x0hat,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            tr.add_tensor("r_half_x0hat_source", r_half_x0hat)

        if self.gt is not None and self.gt.get("source") is not None:
            r_half_gt = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_gt_source",
                self.gt["source"],
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            tr.add_tensor("r_half_gt_source", r_half_gt)

        if mode in ("joint", "lens_only"):
            kappa_x0hat = self.inv_convergence_transform(x_dict["convergence"])
            thetaE_x0hat = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_x0hat_kappa",
                kappa_x0hat,
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            tr.add_tensor("thetaE_x0hat_kappa", thetaE_x0hat)

        if self.gt is not None and self.gt.get("convergence") is not None:
            thetaE_gt = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_gt_kappa",
                self.gt["convergence"],
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            tr.add_tensor("thetaE_gt_kappa", thetaE_gt)

        # 3) HLR / ER for z (likelihood sample)
        if mode in ("joint", "source_only") and "source" in z_dict:
            source_z = self.inv_source_transform(z_dict["source"])
            r_half_z = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_z_source",
                source_z,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            tr.add_tensor("r_half_z_source", r_half_z)

        if mode in ("joint", "lens_only") and "convergence" in z_dict:
            kappa_z = self.inv_convergence_transform(z_dict["convergence"])
            thetaE_z = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_z_kappa",
                kappa_z,
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            tr.add_tensor("thetaE_z_kappa", thetaE_z)

        # 4) rho scalars
        tr.add_value("rho_source", float(rho_source))
        tr.add_value("rho_convergence", float(rho_conv))

        # 5) metrics: x0hat_* and z_* (per var)
        def _flatten(prefix_dict, label):
            flat = {}
            for var, metrics in prefix_dict.items():
                for name, val in metrics.items():
                    key = f"{label}_{name}_{'source' if var == 'source' else 'convergence'}"
                    flat[key] = val
            return flat

        flat_x = _flatten(x_metrics, "x0hat") if x_metrics is not None else {}
        flat_z = _flatten(z_metrics, "z") if z_metrics is not None else {}

        for k, v in flat_x.items():
            tr.add_value(k, v)

        for k, v in flat_z.items():
            tr.add_value(k, v)

        # 6) NEW: measurement metrics for y_hat (no per-var split)
        if isinstance(y_metrics, dict):
            for name, val in y_metrics.items():
                tr.add_value(f"y_{name}", val)

        # Keep amplitude ownership at the outer PnP-DM iteration boundary.
        _add_amplitude_state_to_trajectory(tr, operator)

    def get_start_two_var(self, batch_size, model):
        """
        Draws Gaussian prior starts for (source, convergence) using the scheduler's prior domain.
        """
        if isinstance(model, dict):
            m_s = model["source"]
            m_k = model["convergence"]
            dev = next(m_s.parameters()).device
            in_shape_s = m_s.get_in_shape()
            in_shape_k = m_k.get_in_shape()
        else:
            dev = next(model.parameters()).device
            in_shape_s = in_shape_k = model.get_in_shape()

        x_source = torch.randn(batch_size, *in_shape_s, device=dev)
        x_kappa = torch.randn(batch_size, *in_shape_k, device=dev)
        return {"source": x_source, "convergence": x_kappa}

    def get_start(self, batch_size, model):
        device = next(model.parameters()).device
        in_shape = model.get_in_shape()
        x_start = torch.randn(batch_size, *in_shape, device=device)
        return x_start


class _StrongLensingDPSBase(nn.Module):
    """
    DPS sampler for strong lensing (two variables: source & convergence).

    - Prior: DDPM-style diffusion (SpacedDiffusion) for each variable.
    - Data term: DPS-style guidance via operator.dps_gradient(...) at each timestep.
    - Supports modes:
        * "joint"            : infer both source & convergence
        * "source_only"      : infer source, keep convergence at GT
        * "lens_only" : infer convergence, keep source at GT

    Configs
    -------
    dps_diffusion_scheduler_config:
        num_steps: int
        noise_schedule: str           # e.g. "linear"
        model_mean_type: str          # e.g. "epsilon"
        model_var_type: str           # e.g. "learned_range"
        dynamic_threshold: bool
        clip_denoised: bool
        rescale_timesteps: bool
        timestep_respacing: int | str | list[int]   # e.g. 1000 or "ddim50"

    dps_annealing_scheduler_config (global) and/or
    dps_annealing_scheduler_source_config / dps_annealing_scheduler_convergence_config:
        scale_start: float
        scale_end: float
        schedule: str                  # "linear", "exp", "log", "sigmoid", "constant"
        t_bar: float                   # for "sigmoid" schedule
        sigma_t: float                 # for "sigmoid" schedule
    """

    def __init__(
        self,
        *,
        dps_annealing_scheduler_config,
        dps_diffusion_scheduler_config,
        dps_annealing_scheduler_source_config=None,
        dps_annealing_scheduler_convergence_config=None,
        dps_diffusion_scheduler_source_config=None,
        dps_diffusion_scheduler_convergence_config=None,
        **kwargs,
    ):
        super().__init__()

        # ---------------------------
        # Guidance (data-term) schedulers
        # ---------------------------
        self.guidance_global_cfg = dps_annealing_scheduler_config
        self.guidance_source_cfg = dps_annealing_scheduler_source_config or self.guidance_global_cfg
        self.guidance_conv_cfg = dps_annealing_scheduler_convergence_config or self.guidance_global_cfg

        # ---------------------------
        # Diffusion (prior) configs – per variable
        # ---------------------------
        self.diff_source_cfg = dps_diffusion_scheduler_source_config or dps_diffusion_scheduler_config
        self.diff_conv_cfg = dps_diffusion_scheduler_convergence_config or dps_diffusion_scheduler_config

        self.diff_source = self._build_diffusion_from_dps_config(self.diff_source_cfg)
        self.diff_conv = self._build_diffusion_from_dps_config(self.diff_conv_cfg)

        if self.diff_source.num_timesteps != self.diff_conv.num_timesteps:
            raise ValueError(
                f"Source and convergence diffusion must share num_timesteps, "
                f"got {self.diff_source.num_timesteps} vs {self.diff_conv.num_timesteps}."
            )

        # Canonical number of DPS steps
        self.num_steps = int(self.diff_source.num_timesteps)

        # Pixel scales & logging
        self.kappa_pixel_scale = None
        self.source_pixel_scale = None
        self.lens_light_pixel_scale = None
        self.trajectory = None
        self.gt = None
        self.inv_source_transform = None
        self.inv_convergence_transform = None

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _cfg_get(cfg, name, default=None):
        if cfg is None:
            return default
        if hasattr(cfg, name):
            return getattr(cfg, name)
        if isinstance(cfg, dict):
            return cfg.get(name, default)
        return default

    @classmethod
    def _build_diffusion_from_dps_config(cls, cfg):
        """
        Build a SpacedDiffusion instance from a DPS-style config.
        """
        if cfg is None:
            raise ValueError("dps_diffusion_scheduler_config is None; cannot build diffusion.")

        num_steps = int(cls._cfg_get(cfg, "num_steps"))
        noise_schedule = cls._cfg_get(cfg, "noise_schedule", "linear")
        model_mean_type = cls._cfg_get(cfg, "model_mean_type", "epsilon")
        model_var_type = cls._cfg_get(cfg, "model_var_type", "learned_range")
        dynamic_threshold = bool(cls._cfg_get(cfg, "dynamic_threshold", False))
        clip_denoised = bool(cls._cfg_get(cfg, "clip_denoised", False))
        rescale_timesteps = bool(cls._cfg_get(cfg, "rescale_timesteps", False))
        timestep_respacing = cls._cfg_get(cfg, "timestep_respacing", "")

        betas = get_named_beta_schedule(noise_schedule, num_steps)

        timestep_respacing = cls._cfg_get(cfg, "timestep_respacing", "")
        if timestep_respacing in ("", None, []):
            timestep_respacing = [num_steps]

        use_timesteps = space_timesteps(num_steps, timestep_respacing)

        diffusion = SpacedDiffusion(
            use_timesteps=use_timesteps,
            betas=betas,
            model_mean_type=model_mean_type,
            model_var_type=model_var_type,
            dynamic_threshold=dynamic_threshold,
            clip_denoised=clip_denoised,
            rescale_timesteps=rescale_timesteps,
        )
        return diffusion

    @staticmethod
    def _thetaE_from_kappa(kappa: torch.Tensor, *, pixel_scale: float) -> torch.Tensor:
        return einstein_radius_hard(kappa[:, 0], pixel_scale=pixel_scale)

    @staticmethod
    def _r_half_from_source(source: torch.Tensor, *, pixel_scale: float) -> torch.Tensor:
        return half_light_radius(source[:, 0], pixel_scale=pixel_scale)

    @staticmethod
    def _select_model(model, var_name):
        return model[var_name] if isinstance(model, dict) else model

    # ------------------------------------------------------------------
    # Main DPS loop
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self,
        model,  # single model or dict {"source":..., "convergence":...}
        operator: nn.Module,
        measurement: torch.Tensor,
        *,
        x_start: torch.Tensor = None,  # optional single-variable input; not used here
        x_source: torch.Tensor = None,
        x_kappa: torch.Tensor = None,
        evaluator=None,
        record: bool = False,
        verbose: bool = False,
        mode: str = "joint",  # "joint", "source_only", "lens_only"
        gt: dict = None,  # {"source": gt_source, "convergence": gt_kappa}
        inv_source_transform=None,
        inv_convergence_transform=None,
        log_interval: int = 10,  # log every `log_interval` steps (1 = every step)
        **kwargs,
    ):
        """
        Run DPS for strong lensing.
        """
        # Trajectory
        if record:
            self.trajectory = _make_recorded_trajectory(kwargs)

        self.gt = gt
        self._component_diag_measurement = measurement
        self.inv_source_transform = inv_source_transform or (lambda z: z)
        self.inv_convergence_transform = inv_convergence_transform or (lambda z: z)

        # Strong-lensing path: require at least one variable
        if x_source is None and x_kappa is None:
            if x_start is None:
                raise ValueError("StrongLensingDPS: provide x_source/x_kappa (and/or x_start for custom use).")
            if gt is None or gt.get("convergence") is None:
                raise ValueError("x_start-only path requires gt['convergence'] for convergence component.")
            x_source = x_start
            x_kappa = gt["convergence"]

        # Init xt_dict depending on mode: this is x_prev in DPS terminology.
        if mode == "source_only":
            if gt is None or gt.get("convergence") is None:
                raise ValueError("gt['convergence'] must be provided for source_only.")
            xt_dict = {
                "source": x_source.clone().detach(),
                "convergence": gt["convergence"].clone().detach(),  # fixed
            }
        elif mode == "lens_only":
            if gt is None or gt.get("source") is None:
                raise ValueError("gt['source'] must be provided for lens-only mode.")
            xt_dict = {
                "source": gt["source"].clone().detach(),  # fixed
                "convergence": x_kappa.clone().detach(),
            }
        else:  # joint
            xt_dict = {
                "source": x_source.clone().detach(),
                "convergence": x_kappa.clone().detach(),
            }

        # Current denoised estimate x0hat_dict (for metrics / logging).
        x_dict = {
            "source": xt_dict["source"].clone().detach(),
            "convergence": xt_dict["convergence"].clone().detach(),
        }

        diff_src = self.diff_source
        diff_kap = self.diff_conv

        self.kappa_pixel_scale = operator.kappa_pixel_scale
        self.source_pixel_scale = operator.source_pixel_scale
        self.lens_light_pixel_scale = operator.lens_light_pixel_scale

        B = xt_dict["source"].shape[0]
        device = xt_dict["source"].device

        # Pre-extract guidance configs
        def _guidance_params(cfg):
            return dict(
                scale_start=float(self._cfg_get(cfg, "scale_start", 0.0)),
                scale_end=float(self._cfg_get(cfg, "scale_end", 0.0)),
                schedule=self._cfg_get(cfg, "schedule", "linear"),
                t_bar=float(self._cfg_get(cfg, "t_bar", 500.0)),
                sigma_t=float(self._cfg_get(cfg, "sigma_t", 20.0)),
            )

        g_src_cfg = _guidance_params(self.guidance_source_cfg)
        g_kap_cfg = _guidance_params(self.guidance_conv_cfg)

        steps = list(range(self.num_steps))[::-1]
        iters = progress(steps) if verbose else steps
        num_steps = len(steps)

        # Sanitize log_interval
        if log_interval is None or log_interval <= 0:
            log_interval = 1

        for step_idx, step in enumerate(iters):
            t = torch.full((B,), step, device=device, dtype=torch.long)

            # iteration progress in [0,1]
            ratio = step_idx / max(1, num_steps - 1)
            _sl_update_label_cfg_scales(model, ratio)

            # ---------------------------------
            # 1) DPS gradient via operator.dps_gradient
            # ---------------------------------
            with torch.enable_grad():
                dps_out = operator.dps_gradient(
                    model=model,
                    diff_source=diff_src,
                    diff_conv=diff_kap,
                    xt_source=xt_dict["source"],
                    xt_kappa=xt_dict["convergence"],
                    t=t,
                    y=measurement,
                    mode=mode,
                    verbose=False,
                    return_loss=False,
                )

            grad_src_prev = dps_out.get("grad_source", None)
            grad_kap_prev = dps_out.get("grad_convergence", None)
            x0hat_src = dps_out.get("x0hat_source", xt_dict["source"])
            x0hat_kap = dps_out.get("x0hat_convergence", xt_dict["convergence"])
            mean_s = dps_out.get("mean_source", xt_dict["source"])
            log_var_s = dps_out.get("logvar_source", torch.zeros_like(xt_dict["source"]))
            mean_k = dps_out.get("mean_convergence", xt_dict["convergence"])
            log_var_k = dps_out.get("logvar_convergence", torch.zeros_like(xt_dict["convergence"]))

            if grad_src_prev is not None:
                grad_src_prev = grad_src_prev.detach()
            if grad_kap_prev is not None:
                grad_kap_prev = grad_kap_prev.detach()

            mean_s = mean_s.detach()
            log_var_s = log_var_s.detach()
            mean_k = mean_k.detach()
            log_var_k = log_var_k.detach()

            # ---------------------------------
            # 2) Sample new noisy states and apply guidance
            # ---------------------------------
            xt_next = {}

            # Source update
            if mode in ("joint", "source_only"):
                noise_s = torch.randn_like(mean_s)
                if step > 0:
                    x_new_s = mean_s + torch.exp(0.5 * log_var_s) * noise_s
                else:
                    x_new_s = mean_s

                if grad_src_prev is not None:
                    scale_src = diff_src.get_scale(
                        t,
                        g_src_cfg["scale_start"],
                        g_src_cfg["scale_end"],
                        schedule=g_src_cfg["schedule"],
                        t_bar=g_src_cfg["t_bar"],
                        sigma_t=g_src_cfg["sigma_t"],
                    )
                    while scale_src.ndim < grad_src_prev.ndim:
                        scale_src = scale_src.view(-1, *([1] * (grad_src_prev.ndim - 1)))
                    x_new_s = x_new_s - scale_src * grad_src_prev

                xt_next["source"] = x_new_s.detach()
            else:
                xt_next["source"] = xt_dict["source"]

            # Convergence update
            if mode in ("joint", "lens_only"):
                noise_k = torch.randn_like(mean_k)
                if step > 0:
                    x_new_k = mean_k + torch.exp(0.5 * log_var_k) * noise_k
                else:
                    x_new_k = mean_k

                if grad_kap_prev is not None:
                    scale_kap = diff_kap.get_scale(
                        t,
                        g_kap_cfg["scale_start"],
                        g_kap_cfg["scale_end"],
                        schedule=g_kap_cfg["schedule"],
                        t_bar=g_kap_cfg["t_bar"],
                        sigma_t=g_kap_cfg["sigma_t"],
                    )
                    while scale_kap.ndim < grad_kap_prev.ndim:
                        scale_kap = scale_kap.view(-1, *([1] * (grad_kap_prev.ndim - 1)))
                    x_new_k = x_new_k - scale_kap * grad_kap_prev

                xt_next["convergence"] = x_new_k.detach()
            else:
                xt_next["convergence"] = xt_dict["convergence"]

            # Update xt_dict (DPS's "img" = x_t)
            xt_dict = {
                "source": xt_next["source"],
                "convergence": xt_next["convergence"],
            }

            # Update current denoised estimate to x0hat from the model
            x_dict = {
                "source": x0hat_src.detach(),
                "convergence": x0hat_kap.detach(),
            }

            # ---------------------------------
            # 3) Forward model for logging / metrics (on x0hat)
            # ---------------------------------
            y_hat = operator.forward(x0hat_src, x0hat_kap)

            # ---------------------------------
            # 4) Metrics (x0hat + y)
            # ---------------------------------
            should_record_step = bool(record) and (
                (step_idx % log_interval == 0) or (step_idx == num_steps - 1)
            )
            x_metrics, y_metrics = {}, {}
            if (should_record_step or verbose) and evaluator is not None and gt is not None:
                if mode in ("joint", "source_only") and gt.get("source") is not None:
                    source_x_metric = self.inv_source_transform(x_dict["source"])
                    value = _evaluate_nonfatal(
                        self,
                        "dps_evaluator.x_source",
                        evaluator,
                        gt["source"],
                        measurement,
                        source_x_metric,
                    )
                    if value is not None:
                        x_metrics["source"] = value
                if mode in ("joint", "lens_only") and gt.get("convergence") is not None:
                    kappa_x_metric = self.inv_convergence_transform(x_dict["convergence"])
                    value = _evaluate_nonfatal(
                        self,
                        "dps_evaluator.x_convergence",
                        evaluator,
                        gt["convergence"],
                        measurement,
                        kappa_x_metric,
                        conv=True,
                    )
                    if value is not None:
                        x_metrics["convergence"] = value

                value = _evaluate_nonfatal(
                    self,
                    "dps_evaluator.y",
                    evaluator,
                    gt["y"],
                    measurement,
                    y_hat,
                )
                if value is not None:
                    y_metrics = value

            if verbose and evaluator is not None and hasattr(evaluator, "main_eval_fn_name"):
                main = evaluator.main_eval_fn_name

                def _get_metric(mdict, name):
                    if not isinstance(mdict, dict):
                        return None
                    if name in mdict:
                        v = mdict[name]
                    else:
                        lower_map = {k.lower(): k for k in mdict}
                        k = lower_map.get(str(name).lower())
                        v = mdict[k] if k is not None else None
                    if v is None:
                        return None
                    if isinstance(v, torch.Tensor):
                        return float(v.mean().item())
                    try:
                        return float(v)
                    except Exception:
                        return None

                postfix = {}
                for var in ("source", "convergence", "lens_light"):
                    val = _get_metric(x_metrics.get(var, {}), main)
                    if val is not None:
                        postfix[f"{var}_x_{main}"] = f"{val:.2f}"
                yval = _get_metric(y_metrics, main) if isinstance(y_metrics, dict) else None
                if yval is not None:
                    postfix[f"y_{main}"] = f"{yval:.2f}"
                if postfix and hasattr(iters, "set_postfix"):
                    iters.set_postfix(postfix, refresh=False)

            # ---------------------------------
            # 5) Trajectory logging (every `log_interval`, plus always last step)
            # ---------------------------------
            if should_record_step:
                self._record_dps_step(
                    xt_dict=xt_dict,
                    x0hat_dict=x_dict,
                    y_hat=y_hat.detach(),
                    grad_source=grad_src_prev,
                    grad_convergence=grad_kap_prev,
                    x_metrics=x_metrics,
                    y_metrics=y_metrics,
                    mode=mode,
                )

        return xt_dict

    # ------------------------------------------------------------------
    # Recording: xt, x0hat, grads, radii, metrics
    # ------------------------------------------------------------------
    def _record_dps_step(
        self,
        xt_dict,
        x0hat_dict,
        y_hat,
        grad_source,
        grad_convergence,
        x_metrics,
        y_metrics=None,
        mode="joint",
    ):
        tr = self.trajectory

        # 1) tensors: xt + x0hat (per variable) + aggregate keys
        if mode in ("joint", "source_only"):
            tr.add_tensor("xt_source", xt_dict["source"])
            tr.add_tensor("x0hat_source", x0hat_dict["source"])
        if mode in ("joint", "lens_only"):
            tr.add_tensor("xt_kappa", xt_dict["convergence"])
            tr.add_tensor("x0hat_kappa", x0hat_dict["convergence"])

        if mode == "source_only":
            tr.add_tensor("xt", xt_dict["source"])
            tr.add_tensor("x0hat", x0hat_dict["source"])
        elif mode == "lens_only":
            tr.add_tensor("xt", xt_dict["convergence"])
            tr.add_tensor("x0hat", x0hat_dict["convergence"])
        else:
            try:
                def _cat(a, b):
                    return torch.cat([a, b], dim=-1)

                tr.add_tensor("xt", _cat(xt_dict["source"], xt_dict["convergence"]))
                tr.add_tensor("x0hat", _cat(x0hat_dict["source"], x0hat_dict["convergence"]))
            except Exception:
                tr.add_tensor("xt", xt_dict["source"])
                tr.add_tensor("x0hat", x0hat_dict["source"])

        tr.add_tensor("y_hat", y_hat)

        # 2) gradients
        if mode in ("joint", "source_only") and grad_source is not None:
            tr.add_tensor("source_grad", grad_source)
        if mode in ("joint", "lens_only") and grad_convergence is not None:
            tr.add_tensor("convergence_grad", grad_convergence)

        # 3) HLR / ER for x0hat
        if mode in ("joint", "source_only"):
            source_x0hat = self.inv_source_transform(x0hat_dict["source"])
            r_half_x0hat = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0hat_source",
                source_x0hat,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            tr.add_tensor("r_half_x0hat_source", r_half_x0hat)

        if self.gt is not None and self.gt.get("source") is not None:
            r_half_gt = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_gt_source",
                self.gt["source"],
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            tr.add_tensor("r_half_gt_source", r_half_gt)

        if _tri_has_light_state(xt_dict):
            lens_light_x0hat = self.inv_lens_light_transform(x0hat_dict["lens_light"])
            r_half_x0hat_light = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0hat_lens_light",
                lens_light_x0hat,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.lens_light_pixel_scale,
            )
            tr.add_tensor("r_half_x0hat_lens_light", r_half_x0hat_light)
            if self.gt is not None and self.gt.get("lens_light") is not None:
                r_half_gt_lens_light = _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_gt_lens_light",
                    self.gt["lens_light"],
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.lens_light_pixel_scale,
                )
                tr.add_tensor("r_half_gt_lens_light", r_half_gt_lens_light)

        if mode in ("joint", "lens_only"):
            kappa_x0hat = self.inv_convergence_transform(x0hat_dict["convergence"])
            thetaE_x0hat = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_x0hat_kappa",
                kappa_x0hat,
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            tr.add_tensor("thetaE_x0hat_kappa", thetaE_x0hat)

        if self.gt is not None and self.gt.get("convergence") is not None:
            thetaE_gt = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_gt_kappa",
                self.gt["convergence"],
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            tr.add_tensor("thetaE_gt_kappa", thetaE_gt)

        # 4) Metrics: store as x0hat_psnr_source, x0hat_ssim_kappa, ...
        def _flatten_x(prefix_dict):
            flat = {}
            for var, metrics in prefix_dict.items():
                for name, val in metrics.items():
                    key = f"x0hat_{name}_{_tri_metric_name_for_var(var)}"
                    flat[key] = val
            return flat

        flat_x = _flatten_x(x_metrics) if x_metrics is not None else {}
        for k, v in flat_x.items():
            tr.add_value(k, v)

        # 5) Measurement metrics for y_hat: y_<metric_name>
        if isinstance(y_metrics, dict):
            for name, val in y_metrics.items():
                tr.add_value(f"y_{name}", val)

    # ------------------------------------------------------------------
    # Prior start helpers
    # ------------------------------------------------------------------
    def get_start_two_var(self, batch_size, model):
        """
        Draws Gaussian prior starts for (source, convergence) in the sampler domain.
        Uses unit variance unless a 'prior_sigma' field is present in the diffusion config.
        """
        if isinstance(model, dict):
            m_s = model["source"]
            m_k = model["convergence"]
            dev = next(m_s.parameters()).device
            in_shape_s = m_s.get_in_shape()
            in_shape_k = m_k.get_in_shape()
        else:
            dev = next(model.parameters()).device
            in_shape_s = in_shape_k = model.get_in_shape()

        x_source = torch.randn(batch_size, *in_shape_s, device=dev)
        x_kappa = torch.randn(batch_size, *in_shape_k, device=dev)
        return {"source": x_source, "convergence": x_kappa}

    def get_start(self, batch_size, model):
        """
        Generates initial random state tensors from the Gaussian prior.
        """
        device = next(model.parameters()).device
        in_shape = model.get_in_shape()
        x_start = torch.randn(batch_size, *in_shape, device=device)
        return x_start


# =====================================================================
# Semantic strong-lensing implementations (source, convergence, optional lens_light).
# These classes extend the generic two-latent samplers with explicit semantic state handling.
# =====================================================================



def _tri_has_light_state(state):
    return isinstance(state, dict) and (state.get("lens_light", None) is not None)


def _tri_unpack_joint_return(ret):
    if isinstance(ret, dict):
        return ret.get("source"), ret.get("convergence"), ret.get("lens_light")
    if isinstance(ret, (tuple, list)):
        if len(ret) == 3:
            return ret[0], ret[1], ret[2]
        if len(ret) == 2:
            return ret[0], ret[1], None
    raise ValueError(f"Unsupported sample_joint return type: {type(ret)!r}")


def _tri_cat_width(*tensors):
    """Concatenate semantic latents side-by-side for aggregate trajectory keys.

    This is a visualization/trajectory convenience only; it must not change the
    semantic MCMC state.  In multiband runs source/lens_light are [B,C,H,W]
    while convergence is [B,1,H,W].  For side-by-side display, repeat any
    one-channel tensor to the maximum channel count so torch.cat(..., dim=-1)
    is well-defined.  If spatial sizes differ, resize to the first tensor's
    spatial size for the aggregate key; per-latent trajectory keys keep their
    native shapes.
    """
    xs = [t for t in tensors if torch.is_tensor(t)]
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]

    if any(x.ndim != xs[0].ndim for x in xs):
        raise ValueError(f"Cannot concatenate trajectory tensors with different ranks: {[tuple(x.shape) for x in xs]}")
    if xs[0].ndim < 4:
        return torch.cat(xs, dim=-1)

    B = xs[0].shape[0]
    C = max(int(x.shape[1]) for x in xs)
    H, W = int(xs[0].shape[-2]), int(xs[0].shape[-1])

    out = []
    for x in xs:
        if int(x.shape[0]) != B:
            raise ValueError(f"Cannot concatenate trajectory tensors with different batch sizes: {[tuple(t.shape) for t in xs]}")
        if int(x.shape[1]) == C:
            xx = x
        elif int(x.shape[1]) == 1:
            xx = x.expand(-1, C, -1, -1)
        else:
            raise ValueError(
                "Cannot concatenate trajectory tensors with incompatible channel counts. "
                f"Expected 1 or {C}, got {[tuple(t.shape) for t in xs]}"
            )
        if tuple(xx.shape[-2:]) != (H, W):
            xx = F.interpolate(xx, size=(H, W), mode="bilinear", align_corners=False)
        out.append(xx)
    return torch.cat(out, dim=-1)


def _tri_amp_state(operator):
    if operator is None or not hasattr(operator, "get_amplitude_state"):
        return {}
    state = operator.get_amplitude_state() or {}
    return {
        key: value.detach().clone() if torch.is_tensor(value) else value
        for key, value in state.items()
        if value is not None
    }


def _tri_forward_components_with_amp_state(
    operator,
    source,
    convergence,
    lens_light,
    *,
    amp_state,
    **kwargs,
):
    if operator is None or not hasattr(
        operator, "forward_measurement_components_with_amplitudes"
    ):
        raise RuntimeError(
            "Tri-latent trajectory diagnostics require "
            "operator.forward_measurement_components_with_amplitudes"
        )
    if not isinstance(amp_state, dict) or amp_state.get("source") is None:
        raise RuntimeError("Trajectory forward is missing the explicit source amplitude state")
    with runtime_section(operator, "diagnostic_forward_components"):
        return operator.forward_measurement_components_with_amplitudes(
            source,
            convergence,
            lens_light=lens_light,
            source_amplitude=amp_state["source"],
            lens_light_amplitude=(
                None if lens_light is None else amp_state.get("lens_light")
            ),
            **kwargs,
        )


def _tri_forward_source_only(operator, source, convergence, *, amplitude, measurement=None, **kwargs):
    components = _tri_forward_components_with_amp_state(
        operator,
        source,
        convergence,
        None,
        amp_state={"source": amplitude},
        **kwargs,
    )
    return components["source"]


def _tri_measurement_chi2(operator, prediction, measurement):
    if operator is not None and hasattr(operator, "_diagnostic_sigma_map"):
        sigma = operator._diagnostic_sigma_map(prediction, measurement)
    else:
        sigma = 1.0
    mask = None if operator is None else getattr(operator, "valid_pixel_mask", None)
    return measurement_chi2_torch(prediction, measurement, sigma, mask)



def _tri_add_named_amp_state_to_traj(traj, prefix, state):
    if traj is None or not isinstance(state, dict):
        return
    for component, key in (("source", "source"), ("lens_light", "lens_light")):
        value = state.get(key, None)
        if value is None:
            continue
        is_tensor_input = torch.is_tensor(value)
        value_t = value.detach() if is_tensor_input else torch.as_tensor(value)
        name = f"{prefix}_{'a' if component == 'source' else 'b'}"
        # Storage class must not depend on batch size. A batch-1 tensor is still
        # a tensor series, otherwise the final partial batch would disagree with
        # earlier batches during strict trajectory merge.
        if is_tensor_input or value_t.ndim > 0:
            traj.add_tensor(name, value_t)
        else:
            traj.add_value(name, float(value_t.item()))


def _tri_forward_operator(operator, source, convergence, lens_light=None, measurement=None, **kwargs):
    """Forward helper for semantic source/convergence/lens-light states.

    The operator may need the observed measurement to resolve explicit
    amplitude initializers such as ``amp_b_init='auto'``.  Trajectory and
    diagnostic forwards are often called outside the likelihood function, so
    propagate ``measurement`` as ``y_obs`` when the caller provides it.
    """
    if measurement is not None and kwargs.get("y_obs", None) is None:
        kwargs = dict(kwargs)
        kwargs["y_obs"] = measurement
    profile_name = (
        "amplitude_forward"
        if measurement is not None and kwargs.get("update_ab", None) is not False
        else "diagnostic_forward"
    )
    with runtime_section(operator, profile_name):
        if lens_light is None:
            return operator.forward(source, convergence, **kwargs)
        return operator.forward(source, convergence, lens_light=lens_light, **kwargs)


def _tri_set_operator_amp_step(operator, step):
    if operator is None:
        return
    try:
        operator._amp_current_step = int(step)
    except Exception:
        pass

def _tri_apply_source_light_likelihood_policy(mcmc_sampler, operator):
    """Resolve the authoritative source-light endpoint policy for this step."""
    resolver = getattr(mcmc_sampler, "apply_source_light_likelihood_policy", None)
    if not callable(resolver):
        raise RuntimeError(
            "Strong-lensing sampler requires MCMC kernels to expose the authoritative "
            "source-light likelihood endpoint policy"
        )
    return bool(resolver(operator))


def _tri_bind_source_light_likelihood_policy(mcmc_sampler, operator, *, stage_name, total_outer_steps):
    binder = getattr(mcmc_sampler, "bind_source_light_likelihood_policy", None)
    if not callable(binder):
        raise RuntimeError("Strong-lensing sampler requires a bindable source-light likelihood policy")
    return binder(
        stage_name=stage_name,
        total_outer_steps=int(total_outer_steps),
        operator=operator,
    )


def _tri_external_source_endpoint(operator, like_tensor):
    getter = getattr(operator, "external_source_model_target_for", None)
    if not callable(getter):
        raise RuntimeError("External source endpoint ownership requires operator.external_source_model_target_for")
    return getter(like_tensor).clone().detach()


def _tri_set_external_source_amplitude(operator, like_tensor):
    setter = getattr(operator, "set_external_source_amplitude_state", None)
    if not callable(setter):
        raise RuntimeError("External source endpoint ownership requires an authoritative reference amplitude")
    return setter(like_tensor)


def _tri_log_effective_source_likelihood_state(policy, step, variables):
    if policy is None or not getattr(policy, "is_bound", False):
        return
    step = int(step)
    if step not in {0, int(policy.release_step)}:
        return
    print(
        "[source-light-likelihood] stage=%s step=%d/%d endpoint_source=%s effective_mcmc_variables=%s"
        % (
            policy.stage_name, step, int(policy.total_outer_steps),
            policy.endpoint_source(step), list(variables),
        ),
        flush=True,
    )


def _tri_effective_likelihood_variables(source_policy, lens_policy, step, variables):
    names = source_policy.effective_mcmc_variables(step, variables)
    return lens_policy.effective_mcmc_variables(step, names)


def _tri_semantic_mcmc_variables(mode, has_light):
    """Return latent branches whose MCMC diagnostics must stay time-aligned.

    This is intentionally distinct from the effective likelihood-variable list.
    External endpoint ownership can remove a semantically active latent from the
    likelihood MCMC while its prior/semantic trajectory remains present.
    """
    mode = str(mode).strip().lower()
    if mode == "joint":
        return ("source", "convergence", "lens_light") if has_light else ("source", "convergence")
    if mode == "source_only":
        return ("source",)
    if mode == "lens_only":
        return ("convergence", "lens_light") if has_light else ("convergence",)
    raise ValueError(f"Unknown inference mode {mode!r}")


def _tri_record_mcmc_activity_and_inactive_diagnostics(
    trajectory,
    *,
    record,
    mode,
    has_light,
    effective_variables,
    reference_state,
):
    """Record one MCMC diagnostic frame for every semantically active latent.

    The MCMC sampler records gradients only for variables in ``effective_variables``.
    During external source/lens endpoint ownership (or a complete latent freeze),
    a semantic latent can therefore be absent from the likelihood MCMC even though
    its DAPS/PnP trajectory state is still recorded. Explicit zero-update frames
    preserve outer-iteration alignment and prevent the trajectory contract from
    mistaking endpoint ownership for a missing recorder output.

    ``*_mcmc_active`` is recorded alongside the zero placeholder so downstream
    diagnostics can distinguish "not updated" from a numerically zero gradient.
    """
    if not record or trajectory is None:
        return
    semantic_variables = _tri_semantic_mcmc_variables(mode, has_light)
    effective = set(str(v) for v in effective_variables)
    for var_name in semantic_variables:
        is_active = var_name in effective
        trajectory.add_value(f"{var_name}_mcmc_active", 1 if is_active else 0)
        if is_active:
            continue
        reference = reference_state.get(var_name, None)
        if reference is None:
            raise RuntimeError(
                f"Cannot record inactive MCMC diagnostics for {var_name!r}: "
                "semantic reference state is missing"
            )
        trajectory.add_inactive_mcmc_diagnostics(var_name, reference)


def _tri_apply_lens_light_likelihood_policy(mcmc_sampler, operator):
    """Resolve the single authoritative lens-light endpoint policy for this step."""
    resolver = getattr(mcmc_sampler, "apply_lens_light_likelihood_policy", None)
    if not callable(resolver):
        raise RuntimeError(
            "Strong-lensing sampler requires MCMC kernels to expose the authoritative "
            "lens-light likelihood endpoint policy"
        )
    return bool(resolver(operator))

def _tri_bind_lens_light_likelihood_policy(mcmc_sampler, operator, measurement, *, stage_name, total_outer_steps, announce=True):
    binder = getattr(mcmc_sampler, "bind_lens_light_likelihood_policy", None)
    if not callable(binder):
        raise RuntimeError("Strong-lensing sampler requires a bindable lens-light likelihood policy")
    policy = binder(
        stage_name=stage_name,
        total_outer_steps=int(total_outer_steps),
        operator=operator,
    )
    runtime_checkpoint(
        operator,
        "regularizer_preparation.begin",
        stage_name=str(stage_name),
        total_outer_steps=int(total_outer_steps),
    )
    with runtime_wall_section(operator, "regularizer_preparation"):
        prepare_lens_light_regularizer_for_stage(
            operator, measurement, policy=policy, announce=announce
        )
    runtime_checkpoint(
        operator,
        "regularizer_preparation.end",
        stage_name=str(stage_name),
        total_outer_steps=int(total_outer_steps),
    )
    return policy


def _tri_register_regularizer_stage_diagnostic_activity(operator, *, stage_name, source_policy, lens_policy):
    registrar = getattr(operator, "register_regularizer_stage_diagnostic_activity", None)
    if not callable(registrar):
        return
    registrar(
        stage_name=stage_name,
        source_fully_external=bool(getattr(source_policy, "always_external", False)),
        lens_light_fully_external=bool(getattr(lens_policy, "always_external", False)),
    )


def _tri_external_lens_endpoint(operator, like_tensor):
    getter = getattr(operator, "external_lens_light_model_target_for", None)
    if not callable(getter):
        raise RuntimeError("External lens-light endpoint ownership requires operator.external_lens_light_model_target_for")
    return getter(like_tensor).clone().detach()


def _tri_set_external_lens_amplitude(operator, like_tensor):
    setter = getattr(operator, "set_external_lens_light_amplitude_state", None)
    if not callable(setter):
        raise RuntimeError("External lens-light endpoint ownership requires an authoritative reference amplitude")
    return setter(like_tensor)


def _tri_log_effective_lens_likelihood_state(policy, step, variables, *, spatial_freeze_detail=None):
    """Log the effective likelihood state only at stage start/release transitions."""
    if policy is None or not getattr(policy, "is_bound", False):
        return
    step = int(step)
    if step not in {0, int(policy.release_step)}:
        return
    detail = "" if spatial_freeze_detail is None else " spatial_freeze_policy=%s" % spatial_freeze_detail
    print(
        "[lens-light-likelihood] stage=%s step=%d/%d endpoint_source=%s "
        "effective_mcmc_variables=%s%s"
        % (
            policy.stage_name,
            step,
            int(policy.total_outer_steps),
            policy.endpoint_source(step),
            list(variables),
            detail,
        ),
        flush=True,
    )


def _tri_set_runtime_frozen_amplitudes(operator, components=None):
    if operator is None:
        return
    setter = getattr(operator, "set_runtime_frozen_amplitudes", None)
    if not callable(setter):
        if components:
            raise RuntimeError(
                "PnP-DM lens-light freezing requires operator.set_runtime_frozen_amplitudes"
            )
        return
    setter(components)



def _tri_cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    try:
        return cfg.get(key, default)
    except Exception:
        return getattr(cfg, key, default)


def _tri_coupled_input_stage_cfg(cfg, stage):
    stage = str(stage).strip().lower()
    if stage not in {"daps", "pnpdm"}:
        raise ValueError(f"Unknown coupled lens prior input stage={stage!r}.")
    return _tri_cfg_get(cfg, stage, {}) or {}


def _tri_resolve_coupled_input_mode(cfg, stage, *, fraction=None):
    stage = str(stage).strip().lower()
    stage_cfg = _tri_coupled_input_stage_cfg(cfg, stage)
    raw_mode = str(_tri_cfg_get(stage_cfg, "mode", "joint") or "joint").strip().lower().replace("-", "_")
    if stage == "daps" and raw_mode == "joint_then_convergence_only":
        switch = float(_tri_cfg_get(stage_cfg, "switch_fraction", 0.5))
        if not np.isfinite(switch) or not (0.0 < switch < 1.0):
            raise ValueError(
                "coupled_lens_input_config.daps.switch_fraction must be finite and strictly between 0 and 1."
            )
        if fraction is None:
            raise ValueError("DAPS joint_then_convergence_only policy requires the current outer fraction.")
        return "joint" if float(fraction) < switch else "convergence_only"
    if raw_mode == "joint_then_convergence_only":
        raise ValueError("PnPDM coupled lens input mode cannot be joint_then_convergence_only; use joint or convergence_only.")
    return normalize_coupled_lens_input_mode(raw_mode)


def _tri_coupled_input_active_value(mode):
    return 1.0 if normalize_coupled_lens_input_mode(mode) == "joint" else 0.0

def _tri_validate_semantic_tensor(name, x, *, expected_channels=None):
    if x is None or not torch.is_tensor(x):
        return x
    if x.ndim < 4:
        return x
    if expected_channels is not None and int(x.shape[1]) != int(expected_channels):
        raise ValueError(
            f"{name} must have semantic shape [B,{expected_channels},H,W], got {tuple(x.shape)}. "
            "Do not store or pass packed [convergence,lens_light] tensors outside SemanticLensPriorAdapter."
        )
    return x


def _tri_validate_semantic_state(state):
    if not isinstance(state, dict):
        return state
    if state.get("source", None) is not None:
        _tri_validate_semantic_tensor("state['source']", state["source"])
    if state.get("convergence", None) is not None:
        _tri_validate_semantic_tensor("state['convergence']", state["convergence"], expected_channels=1)
    if state.get("lens_light", None) is not None:
        _tri_validate_semantic_tensor("state['lens_light']", state["lens_light"])
        # Source and lens-light are distinct semantic variables.  Their channel
        # counts are validated by the prior adapter/operator, which know whether
        # source channels mean physical bands or independent source planes.
        # Keeping a generic source.C == lens_light.C assertion here would
        # incorrectly reject P-source-plane + one-band states.
    return state


def _tri_pfode_sigma_scalar(sigma, *, context="PF-ODE sigma_max"):
    """Normalize a shared PF-ODE noise level to a host Python scalar.

    Annealing schedulers own one sigma per outer step, but semantic wrappers may
    move that scalar tensor onto CUDA while matching the latent device.  The
    diffusion-scheduler constructors use NumPy to build their fixed grids and
    therefore must never receive a CUDA tensor.  A non-scalar/non-uniform batch
    is rejected because one PF-ODE solve cannot represent different sigma_max
    values per sample.
    """
    if torch.is_tensor(sigma):
        value = sigma.detach().reshape(-1)
        if value.numel() < 1:
            raise ValueError(f"{context} is empty")
        first = value[0]
        if value.numel() > 1:
            first_like = first.expand_as(value)
            if not torch.allclose(value, first_like, rtol=0.0, atol=0.0):
                raise ValueError(
                    f"{context} must be one shared scalar for a PF-ODE solve; "
                    f"got shape {tuple(sigma.shape)} with non-identical values"
                )
        result = float(first.detach().cpu().item())
    else:
        result = float(sigma)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{context} must be finite and positive, got {result}")
    return result


def _tri_copy_semantic_prior_metadata(target, prior_adapter):
    """Copy source-plane semantic metadata into a temporary prior-model dict.

    Several sampler paths replace real prior modules with PF-ODE/EDM callables
    before constructing a fresh ``SemanticLensPriorAdapter``.  Those temporary
    dictionaries must retain the distinction between semantic source planes and
    physical photometric bands; otherwise ``source.C`` is incorrectly treated
    as the physical-band count.
    """
    if prior_adapter.source_plane_count is not None:
        target["_source_plane_count"] = int(prior_adapter.source_plane_count)
        target["_physical_band_count"] = int(prior_adapter.physical_band_count)
    return target


def _tri_build_pfode_prior_models(owner, model, prior_adapter):
    """Build callable denoisers for SemanticLensPriorAdapter.

    Coupled-prior packing remains inside the adapter; these callables only
    specify how to denoise the semantic or coupled latent once the adapter has
    chosen and prepared the tensor for the appropriate prior.
    """

    def _model_for(key):
        if key == "coupled_lens":
            return prior_adapter._get_model("coupled_lens")
        return owner._select_model(model, key)

    def _pf_callable(key, which):
        base_model = _model_for(key)
        return lambda x, sigma, base_model=base_model, which=which: owner._pf_ode(
            base_model, x, sigma, which=which
        )

    # This helper is used only for the lens-side DAPS denoise.  Source has
    # already been denoised independently above, so do not invoke the source
    # prior a second time through the temporary coupled-lens adapter.
    out = {}
    _tri_copy_semantic_prior_metadata(out, prior_adapter)
    if prior_adapter.has_coupled_prior:
        out["coupled_lens"] = _pf_callable("coupled_lens", "convergence")
    if prior_adapter.mode in {"none", "separate", "hybrid"}:
        out["convergence"] = _pf_callable("convergence", "convergence")
    if prior_adapter.mode in {"separate", "hybrid"}:
        out["lens_light"] = _pf_callable("lens_light", "lens_light")
    return out



def _tri_scale_branch_for_metrics(operator, branch, x):
    if x is None:
        return None
    if operator is None:
        return x
    amp = None
    if branch == "source":
        amp = getattr(operator, "last_amp_a", None)
    elif branch == "lens_light":
        amp = getattr(operator, "last_amp_b", None)
    if amp is None:
        return x
    try:
        if torch.is_tensor(amp):
            a = amp.detach().to(device=x.device, dtype=x.dtype)
        else:
            a = torch.as_tensor(amp, device=x.device, dtype=x.dtype)
        while a.ndim < x.ndim:
            a = a.unsqueeze(-1)
        return x * a
    except Exception:
        return x

def _sl_normalize_mode(mode: str) -> str:
    m = str(mode).strip().lower()
    if m not in {"joint", "source_only", "lens_only"}:
        raise ValueError(f"Unknown inference mode={mode!r}")
    return m


def _sl_is_lens_mode(mode: str) -> bool:
    return _sl_normalize_mode(mode) == "lens_only"



def _tri_metric_name_for_var(var):
    return "convergence" if var in ("convergence", "kappa") else var


def _tri_metric_to_float(metric_dict, metric_name):
    """Return a scalar mean metric value from an evaluator result dict."""
    if not isinstance(metric_dict, dict) or metric_name is None:
        return None
    if metric_name in metric_dict:
        value = metric_dict[metric_name]
    else:
        lower_map = {str(k).lower(): k for k in metric_dict}
        key = lower_map.get(str(metric_name).lower())
        if key is None:
            return None
        value = metric_dict[key]
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        return float(value.detach().float().mean().item())
    try:
        return float(value)
    except Exception:
        return None


def _tri_amp_to_float(amp):
    """Return the first sample amplitude for compact runtime logging.

    Runtime tqdm postfix is a quick-look diagnostic.  For consistency with the
    range logger, report sample 0 in the current minibatch rather than a batch
    mean.  Per-sample trajectory plots still use the real per-sample series.
    """
    if amp is None:
        return None
    try:
        if torch.is_tensor(amp):
            if amp.numel() == 0:
                return None
            a = amp.detach().float()
            if a.ndim >= 1:
                a = a.reshape(a.shape[0], -1)[0, 0]
            return float(a.item())
        return float(amp)
    except Exception:
        return None


def _tri_add_runtime_diagnostics_to_postfix(
    postfix,
    metrics_by_var=None,
    *,
    main_metric=None,
    metric_prefix="x",
    operator=None,
    y_metrics=None,
    state_for_range=None,
):
    """Populate tqdm postfix with metrics, amplitudes, and compact ranges.

    ``state_for_range`` supports both the old flat keys
    (``source_model``, ``source_phys``, ``lens_light_model``,
    ``lens_light_phys``) and explicit state keys such as
    ``source_x0hat_model``, ``source_x0y_phys``, ``source_x_model``,
    ``source_z_phys``, and the corresponding ``lens_light_*`` keys.

    Ranges are printed compactly as ``[min,max]`` so x0hat/x0y or x/z can
    be tracked separately without consuming as much tqdm width as separate
    *_min and *_max fields.
    """
    if postfix is None:
        postfix = {}
    metrics_by_var = metrics_by_var or {}

    if main_metric is not None:
        for var in ("source", "convergence", "lens_light"):
            val = _tri_metric_to_float(metrics_by_var.get(var, {}), main_metric)
            if val is not None:
                postfix[f"{var}_{metric_prefix}_{main_metric}"] = f"{val:.2f}"

    lens_psnr = _tri_metric_to_float(metrics_by_var.get("lens_light", {}), "psnr")
    if lens_psnr is not None:
        postfix[f"lens_light_{metric_prefix}_psnr"] = f"{lens_psnr:.2f}"

    y_val = _tri_metric_to_float(y_metrics, main_metric) if main_metric is not None else None
    if y_val is not None:
        postfix[f"y_{main_metric}"] = f"{y_val:.2f}"

    if operator is not None:
        amp_source = _tri_amp_to_float(getattr(operator, "last_amp_a", None))
        amp_light = _tri_amp_to_float(getattr(operator, "last_amp_b", None))
        amp_light_unclipped = _tri_amp_to_float(getattr(operator, "last_amp_b_unclipped", None))
        if amp_source is not None:
            postfix["amp_source"] = f"{amp_source:.4g}"
        if amp_light is not None:
            postfix["amp_light"] = f"{amp_light:.4g}"
        if amp_light_unclipped is not None:
            postfix["amp_light_unc"] = f"{amp_light_unclipped:.4g}"

    def _first_sample_view(x):
        """Return sample 0 from a batched tensor-like object when possible."""
        if x is None:
            return None
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        xf = x.detach().float()
        if xf.numel() == 0:
            return xf
        # Runtime light/source states are normally [B,C,H,W].  Amplitudes are
        # [B,1,1,1] or [B].  Restrict 3D handling to explicit singleton-channel
        # cases to avoid mistaking an unbatched [C,H,W] image for [B,H,W].
        if xf.ndim >= 4:
            xf = xf[0]
        elif xf.ndim == 1 and xf.shape[0] > 1:
            xf = xf[:1]
        return xf

    def _range_string(x):
        if x is None:
            return None
        try:
            xf = _first_sample_view(x)
            if xf is None or xf.numel() == 0:
                return None
            finite = torch.isfinite(xf)
            if not bool(finite.any().item()):
                return None
            vals = xf[finite]
            return f"[{float(vals.min().item()):.3g},{float(vals.max().item()):.3g}]"
        except Exception:
            return None

    def _add_range_postfix(label, x):
        s = _range_string(x)
        if s is not None:
            postfix[label] = s

    if operator is not None and isinstance(state_for_range, dict):
        # Explicit state-specific keys.  Keep labels short for tqdm:
        # src_x0hat_m, src_x0hat_p, src_x0y_m, src_x0y_p, src_x_m, src_z_p, etc.
        components = [
            ("source", "src", "source"),
            ("lens_light", "light", "lens_light"),
        ]
        states = ["x0hat", "x0y", "x", "z", "xt"]
        spaces = [("model", "m"), ("phys", "p")]
        try:
            for comp_key, comp_label, branch in components:
                for state in states:
                    for space, space_label in spaces:
                        key = f"{comp_key}_{state}_{space}"
                        if key not in state_for_range:
                            continue
                        x = state_for_range.get(key, None)
                        if space == "phys":
                            x = _tri_scale_branch_for_metrics(operator, branch, x)
                        _add_range_postfix(f"{comp_label}_{state}_{space_label}", x)
        except Exception:
            pass


    return postfix

def _tri_record_external_endpoint_convergence_metrics(traj, *, prior_state, endpoint_state, external_target, prefix):
    if traj is None or prior_state is None or endpoint_state is None or external_target is None:
        return
    target = external_target.to(device=prior_state.device, dtype=prior_state.dtype)
    eps = torch.finfo(prior_state.dtype).eps if prior_state.is_floating_point() else 1.0e-12

    def _metrics(state):
        delta = state - target
        mae = delta.abs().mean()
        rms = torch.sqrt(torch.mean(delta * delta))
        denom = torch.linalg.vector_norm(target.reshape(-1)).clamp_min(float(eps))
        rel = torch.linalg.vector_norm(delta.reshape(-1)) / denom
        return mae, rms, rel

    for label, state in (("prior", prior_state), ("endpoint", endpoint_state)):
        mae, rms, rel = _metrics(state)
        traj.add_value(f"{prefix}_{label}_external_mae", float(mae.detach().cpu()))
        traj.add_value(f"{prefix}_{label}_external_rms", float(rms.detach().cpu()))
        traj.add_value(f"{prefix}_{label}_external_relative_norm", float(rel.detach().cpu()))


def _add_amplitude_state_to_trajectory(traj, operator):
    """Record the authoritative amplitude state once per outer sampler frame."""
    if traj is None or operator is None:
        return

    def _add_amp(name, amp):
        if amp is None:
            return
        is_tensor_input = torch.is_tensor(amp)
        try:
            amp_t = amp.detach() if is_tensor_input else torch.as_tensor(amp)
        except Exception as exc:
            raise TypeError(f"trajectory amplitude {name!r} is not tensor-convertible") from exc
        if amp_t.numel() == 0:
            raise ValueError(f"trajectory amplitude {name!r} is empty")
        # Preserve one storage class across batch-size changes. In particular,
        # torch tensors remain tensor_data even when batch==1/numel()==1.
        if is_tensor_input or amp_t.ndim > 0:
            traj.add_tensor(name, amp_t)
        else:
            traj.add_value(name, float(amp_t.item()))

    _add_amp("amp_a", getattr(operator, "last_amp_a", None))
    _add_amp("amp_b", getattr(operator, "last_amp_b", None))
    _add_amp("amp_a_unclipped", getattr(operator, "last_amp_a_unclipped", None))
    _add_amp("amp_b_unclipped", getattr(operator, "last_amp_b_unclipped", None))
    _add_amp("amp_a_lower", getattr(operator, "last_amp_a_lower", None))
    _add_amp("amp_a_upper", getattr(operator, "last_amp_a_upper", None))
    _add_amp("amp_b_lower", getattr(operator, "last_amp_b_lower", None))
    _add_amp("amp_b_upper", getattr(operator, "last_amp_b_upper", None))

def _tri_add_component_diagnostics_to_traj(traj, operator, state_dict, measurement):
    if traj is None or operator is None:
        return
    if not bool(getattr(operator, "save_component_diagnostics", False)):
        return
    if measurement is None or state_dict is None:
        return

    def _lens_prior_mode_for_operator():
        try:
            mode = getattr(operator, "lens_prior_mode", "separate")
        except Exception:
            mode = "separate"
        return str(mode).strip().lower()

    def _prepare_lens_inputs_for_component_diagnostics(state):
        """Return semantic inputs for operator.component_diagnostics().

        The physical operator never receives packed coupled-prior tensors;
        convergence and lens_light remain one-channel semantic variables.
        """
        if not isinstance(state, dict):
            return None, None, None
        source = state.get("source", None)
        conv = state.get("convergence", None)
        light = state.get("lens_light", None)
        if source is None or conv is None:
            return None, None, None

        _tri_validate_semantic_tensor("state['convergence']", conv, expected_channels=1)
        _tri_validate_semantic_tensor("state['lens_light']", light)
        return source, conv, light

    try:
        source, convergence, lens_light = _prepare_lens_inputs_for_component_diagnostics(state_dict)
        if source is None or convergence is None:
            return
        with torch.no_grad():
            diag = operator.component_diagnostics(
                source,
                convergence,
                measurement,
                lens_light=lens_light,
            )
        for name, val in (diag or {}).items():
            # amp_a/amp_b are already handled by _tri_add_amp_to_traj using the
            # operator's cached amplitudes; avoid duplicate tensor/value keys.
            if name in {"amp_a", "amp_b"}:
                continue
            traj.add_value(name, val)
    except Exception as exc:
        # Diagnostics must never change sampling behavior. Emit one lightweight
        # warning per process rather than failing a long run.
        if not getattr(operator, "_component_diag_warned", False):
            print(f"[component_diagnostics] skipped: {exc}", flush=True)
            operator._component_diag_warned = True


def _tri_cfg_get_any(cfg, key, default=None):
    if cfg is None:
        return default
    try:
        return cfg.get(key, default)
    except Exception:
        pass
    try:
        return dict(cfg).get(key, default)
    except Exception:
        return getattr(cfg, key, default)


def _tri_configure_minmax_debug(
    owner,
    config=None,
    *,
    debug_minmax_ranges=None,
    debug_minmax_every=None,
    debug_minmax_physical=None,
):
    """Attach lightweight min/max range-debug settings to a sampler.

    Config can be supplied either as sampler-level kwargs
    (`sampler.debug_minmax_ranges=true`) or inside mcmc_sampler_config.
    The sampler-level value wins when it is not None.
    """
    if debug_minmax_ranges is None:
        debug_minmax_ranges = _tri_cfg_get_any(
            config,
            "debug_minmax_ranges",
            _tri_cfg_get_any(config, "debug_ranges", False),
        )
    if debug_minmax_every is None:
        debug_minmax_every = _tri_cfg_get_any(
            config,
            "debug_minmax_every",
            _tri_cfg_get_any(config, "debug_range_every", 1),
        )
    if debug_minmax_physical is None:
        debug_minmax_physical = _tri_cfg_get_any(config, "debug_minmax_physical", True)

    owner.debug_minmax_ranges = bool(debug_minmax_ranges)
    try:
        owner.debug_minmax_every = max(1, int(debug_minmax_every))
    except Exception:
        owner.debug_minmax_every = 1
    owner.debug_minmax_physical = bool(debug_minmax_physical)


def _tri_should_debug_minmax(owner, step=None):
    if not bool(getattr(owner, "debug_minmax_ranges", False)):
        return False
    if step is None:
        return True
    every = max(1, int(getattr(owner, "debug_minmax_every", 1)))
    return int(step) % every == 0


def _tri_minmax_pair(x):
    if x is None or not torch.is_tensor(x):
        return None
    with torch.no_grad():
        t = x.detach()
        finite = torch.isfinite(t)
        if not bool(finite.any()):
            return (float("nan"), float("nan"))
        tf = t[finite].float()
        return (float(tf.min().item()), float(tf.max().item()))


def _tri_format_minmax(name, x):
    mm = _tri_minmax_pair(x)
    if mm is None:
        return f"{name}=None"
    return f"{name}=({mm[0]:.6g},{mm[1]:.6g})"


def _tri_debug_print_minmax(stage, tensors, *, step=None):
    if not tensors:
        return
    prefix = f"[MINMAX][{stage}]"
    if step is not None:
        prefix += f" step={int(step)}"
    parts = [_tri_format_minmax(name, tensor) for name, tensor in tensors.items()]
    print(prefix + " | " + " | ".join(parts), flush=True)


def _tri_collect_state_minmax_tensors(owner, state, *, include_phys=True):
    state = _tri_validate_semantic_state(state)
    if not isinstance(state, dict):
        return {}

    out = {}
    source = state.get("source", None)
    kappa = state.get("convergence", None)
    lens_light = state.get("lens_light", None)

    if source is not None:
        out["source_model"] = source
    if kappa is not None:
        out["kappa_model"] = kappa
    if lens_light is not None:
        out["lens_light_model"] = lens_light

    if include_phys and bool(getattr(owner, "debug_minmax_physical", True)):
        try:
            if source is not None:
                out["source_phys"] = owner.inv_source_transform(source)
        except Exception as exc:
            print(f"[MINMAX] source inverse transform failed: {exc}", flush=True)
        try:
            if kappa is not None:
                out["kappa_phys"] = owner.inv_convergence_transform(kappa)
        except Exception as exc:
            print(f"[MINMAX] kappa inverse transform failed: {exc}", flush=True)
        try:
            if lens_light is not None:
                out["lens_light_phys"] = owner.inv_lens_light_transform(lens_light)
        except Exception as exc:
            print(f"[MINMAX] lens-light inverse transform failed: {exc}", flush=True)

    return out


def _tri_debug_state_minmax(owner, stage, state, *, step=None, include_phys=True):
    if not _tri_should_debug_minmax(owner, step):
        return
    _tri_debug_print_minmax(
        stage,
        _tri_collect_state_minmax_tensors(owner, state, include_phys=include_phys),
        step=step,
    )



class StrongLensingDAPS(_StrongLensingDAPSBase):
    def __init__(
        self,
        annealing_scheduler_config,
        diffusion_scheduler_config,
        annealing_scheduler_source_config=None,
        annealing_scheduler_convergence_config=None,
        annealing_scheduler_lens_light_config=None,
        diffusion_scheduler_source_config=None,
        diffusion_scheduler_convergence_config=None,
        diffusion_scheduler_lens_light_config=None,
        mcmc_sampler_config=None,
        debug_minmax_ranges=None,
        debug_minmax_every=None,
        debug_minmax_physical=None,
        prior_polish_config=None,
        coupled_lens_input_config=None,
        **kwargs,
    ):
        super().__init__(
            annealing_scheduler_config=annealing_scheduler_config,
            diffusion_scheduler_config=diffusion_scheduler_config,
            annealing_scheduler_source_config=annealing_scheduler_source_config,
            annealing_scheduler_convergence_config=annealing_scheduler_convergence_config,
            diffusion_scheduler_source_config=diffusion_scheduler_source_config,
            diffusion_scheduler_convergence_config=diffusion_scheduler_convergence_config,
            mcmc_sampler_config=mcmc_sampler_config,
            **kwargs,
        )

        _tri_configure_minmax_debug(
            self,
            mcmc_sampler_config,
            debug_minmax_ranges=debug_minmax_ranges,
            debug_minmax_every=debug_minmax_every,
            debug_minmax_physical=debug_minmax_physical,
        )

        def _cfg_get(cfg, key, default=None):
            if cfg is None:
                return default
            try:
                return cfg.get(key, default)
            except AttributeError:
                try:
                    return dict(cfg).get(key, default)
                except TypeError:
                    return default

        def _sanitize_diff_cfg(orig_cfg, fallback_cfg):
            cfg_src = orig_cfg if orig_cfg is not None else fallback_cfg
            if cfg_src is None:
                return {}
            try:
                cfg_d = dict(cfg_src)
            except TypeError:
                try:
                    cfg_d = {k: cfg_src[k] for k in cfg_src}
                except Exception:
                    cfg_d = {}
            cfg_d = dict(cfg_d)
            for k in (
                "sigma_max",
                "tweedie_sigma_threshold",
                "tweedie_sigma_threshold_source",
                "tweedie_sigma_threshold_convergence",
                "tweedie_sigma_threshold_lens_light",
                "terminal_projection",
            ):
                cfg_d.pop(k, None)
            return cfg_d

        gcfg = self.diffusion_scheduler_config
        lcfg = diffusion_scheduler_lens_light_config
        global_thr = _cfg_get(gcfg, "tweedie_sigma_threshold", None)
        global_light_thr = _cfg_get(gcfg, "tweedie_sigma_threshold_lens_light", global_thr)
        light_thr = _cfg_get(
            lcfg,
            "tweedie_sigma_threshold_lens_light",
            _cfg_get(lcfg, "tweedie_sigma_threshold", None),
        )
        if light_thr is None:
            light_thr = global_light_thr
        self.tweedie_sigma_threshold_lens_light = light_thr
        self.terminal_projection_lens_light = self._normalize_terminal_projection(
            _cfg_get(lcfg, "terminal_projection", self.terminal_projection_global),
            config_name="diffusion_scheduler_lens_light_config.terminal_projection",
        )
        self.diffusion_scheduler_lens_light_config = _sanitize_diff_cfg(
            diffusion_scheduler_lens_light_config,
            self.diffusion_scheduler_convergence_config,
        )

        self.annealing_scheduler_lens_light = self.annealing_scheduler_convergence
        if annealing_scheduler_lens_light_config is not None:
            self.annealing_scheduler_lens_light = get_diffusion_scheduler(
                **annealing_scheduler_lens_light_config
            )
            print("Using custom lens-light annealing scheduler.")

        light_steps = self.annealing_scheduler_lens_light.num_steps
        if light_steps != self.joint_num_steps:
            raise ValueError(
                f"Lens-light annealing scheduler must share num_steps={self.joint_num_steps}, got {light_steps}."
            )


        self.coupled_lens_input_config = coupled_lens_input_config
        self._coupled_prior_input_mode_current = "joint"
        self._coupled_prior_input_mode_last_logged = None
        self._configure_prior_polish(prior_polish_config)

    @staticmethod
    def _pp_cfg_get(cfg, key, default=None):
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        try:
            return cfg.get(key, default)
        except Exception:
            return getattr(cfg, key, default)

    @staticmethod
    def _pp_float(value, default=None):
        if value is None:
            return default
        text = str(value).strip().lower()
        if text in {"", "none", "null"}:
            return default
        return float(value)

    @staticmethod
    def _pp_int(value, default=None):
        if value is None:
            return default
        text = str(value).strip().lower()
        if text in {"", "none", "null"}:
            return default
        return int(value)

    @staticmethod
    def _pp_bool(value, default=False):
        if value is None:
            return bool(default)
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}

    @classmethod
    def _pp_fraction(cls, value, key, default):
        out = cls._pp_float(value, default=default)
        if out is None:
            out = default
        out = float(out)
        if not np.isfinite(out) or out < 0.0 or out > 1.0:
            raise ValueError(f"prior_polish_config.{key} must be a finite fraction in [0, 1], got {value!r}.")
        return out

    @staticmethod
    def _pp_normalize_latent_name(name):
        key = str(name).strip().lower().replace("-", "_")
        valid = {"source", "convergence", "lens_light", "all"}
        if key not in valid:
            raise ValueError(
                "prior_polish_config.latents entries must be source, convergence, lens_light, or all; "
                f"got {name!r}"
            )
        return key

    @classmethod
    def _pp_parse_latents(cls, value):
        if value is None:
            return {"source", "lens_light"}
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"", "none", "null", "false", "off"}:
                return set()
            if text in {"all", "true", "on"}:
                return {"all"}
            raw = text.replace(";", ",").replace("+", ",").split(",")
        else:
            raw = list(value)
        out = set()
        for item in raw:
            key = cls._pp_normalize_latent_name(item)
            if key in {"source", "convergence", "lens_light", "all"}:
                out.add(key)
            elif key not in {"", "none", "null"}:
                raise ValueError(f"Unknown prior_polish latent {item!r}; use all/source/convergence/lens_light.")
        return out

    def _configure_prior_polish(self, cfg):
        mode = str(self._pp_cfg_get(cfg, "mode", "none")).strip().lower().replace("-", "_")
        if mode in {"", "none", "null", "false", "off"}:
            mode = "none"
        if mode not in {"none", "denoiser", "pfode"}:
            raise ValueError(f"Unknown prior_polish_config.mode={mode!r}; expected none/denoiser/pfode.")

        self.prior_polish_mode = mode
        self.prior_polish_latents = self._pp_parse_latents(
            self._pp_cfg_get(cfg, "latents", self._pp_cfg_get(cfg, "apply_to", None))
        )
        self.prior_polish_apply_sigma_max = self._pp_float(
            self._pp_cfg_get(cfg, "apply_sigma_max", self._pp_cfg_get(cfg, "sigma_max", None)),
            default=None,
        )
        self.prior_polish_apply_start_fraction = self._pp_fraction(
            self._pp_cfg_get(cfg, "apply_start_fraction", self._pp_cfg_get(cfg, "start_fraction", 0.0)),
            "apply_start_fraction",
            0.0,
        )
        self.prior_polish_apply_end_fraction = self._pp_fraction(
            self._pp_cfg_get(cfg, "apply_end_fraction", self._pp_cfg_get(cfg, "end_fraction", 1.0)),
            "apply_end_fraction",
            1.0,
        )
        if self.prior_polish_apply_start_fraction > self.prior_polish_apply_end_fraction:
            raise ValueError(
                "prior_polish_config.apply_start_fraction must be <= apply_end_fraction; "
                f"got {self.prior_polish_apply_start_fraction} > {self.prior_polish_apply_end_fraction}."
            )
        self.prior_polish_noise_scale = self._pp_float(
            self._pp_cfg_get(cfg, "noise_scale", 0.0),
            default=0.0,
        )
        self.prior_polish_pfode_steps = self._pp_int(
            self._pp_cfg_get(cfg, "pfode_steps", self._pp_cfg_get(cfg, "prior_polish_pfode_steps", None)),
            default=None,
        )
        self.prior_polish_verbose = self._pp_bool(self._pp_cfg_get(cfg, "verbose", False), default=False)

        rho_default = self._pp_float(self._pp_cfg_get(cfg, "rho", 0.03), default=0.03)
        blend_default = self._pp_float(self._pp_cfg_get(cfg, "blend", 0.0), default=0.0)
        self.prior_polish_rho = {
            "source": self._pp_float(self._pp_cfg_get(cfg, "rho_source", rho_default), default=rho_default),
            "convergence": self._pp_float(self._pp_cfg_get(cfg, "rho_convergence", rho_default), default=rho_default),
            "lens_light": self._pp_float(self._pp_cfg_get(cfg, "rho_lens_light", rho_default), default=rho_default),
        }
        self.prior_polish_rho_lens = self._pp_float(
            self._pp_cfg_get(cfg, "rho_lens", self.prior_polish_rho["convergence"]),
            default=self.prior_polish_rho["convergence"],
        )
        self.prior_polish_blend = {
            "source": self._pp_float(self._pp_cfg_get(cfg, "blend_source", blend_default), default=blend_default),
            "convergence": self._pp_float(self._pp_cfg_get(cfg, "blend_convergence", blend_default), default=blend_default),
            "lens_light": self._pp_float(self._pp_cfg_get(cfg, "blend_lens_light", blend_default), default=blend_default),
        }
        if self.prior_polish_mode != "none" and self.prior_polish_verbose:
            print(
                "[prior_polish] "
                f"mode={self.prior_polish_mode} latents={sorted(self.prior_polish_latents)} "
                f"apply_sigma_max={self.prior_polish_apply_sigma_max} "
                f"apply_fraction=[{self.prior_polish_apply_start_fraction},{self.prior_polish_apply_end_fraction}] "
                f"rho={self.prior_polish_rho} rho_lens={self.prior_polish_rho_lens} "
                f"blend={self.prior_polish_blend} pfode_steps={self.prior_polish_pfode_steps} "
                f"noise_scale={self.prior_polish_noise_scale}",
                flush=True,
            )

    def _prior_polish_selected_latents(self, state):
        if self.prior_polish_mode == "none":
            return set()
        keys = {k for k, v in state.items() if v is not None and k in {"source", "convergence", "lens_light"}}
        if "all" in self.prior_polish_latents:
            selected = set(keys)
        else:
            selected = keys.intersection(self.prior_polish_latents)
        return {k for k in selected if float(self.prior_polish_blend.get(k, 0.0)) != 0.0}

    @staticmethod
    def _prior_polish_sigma_as_float(sigma):
        if sigma is None:
            return None
        if torch.is_tensor(sigma):
            return float(sigma.detach().float().max().item())
        return float(sigma)

    def _prior_polish_should_apply(self, var_name, sigmas, step_fraction=None):
        if step_fraction is not None:
            frac = float(step_fraction)
            if not np.isfinite(frac):
                return False
            if frac < self.prior_polish_apply_start_fraction or frac > self.prior_polish_apply_end_fraction:
                return False
        limit = self.prior_polish_apply_sigma_max
        if limit is None:
            return True
        sigma = sigmas.get(var_name, None)
        if sigma is None and var_name == "lens_light":
            sigma = sigmas.get("lens", None)
        sigma_f = self._prior_polish_sigma_as_float(sigma)
        return sigma_f is not None and sigma_f <= float(limit)

    def _prior_polish_sigmas(self):
        return {
            "source": self.prior_polish_rho["source"],
            "convergence": self.prior_polish_rho["convergence"],
            "lens_light": self.prior_polish_rho["lens_light"],
            "lens": self.prior_polish_rho_lens,
        }

    def _copy_diffusion_cfg_for_polish(self, which, num_steps=None):
        if which == "source":
            cfg_src = self.diffusion_scheduler_source_config
        elif which == "convergence":
            cfg_src = self.diffusion_scheduler_convergence_config
        elif which == "lens_light":
            cfg_src = self.diffusion_scheduler_lens_light_config
        else:
            cfg_src = self.diffusion_scheduler_global_config
        cfg = dict(cfg_src or {})
        if num_steps is not None:
            cfg["num_steps"] = int(num_steps)
        return cfg

    @torch.no_grad()
    def _pf_ode_polish(self, model, x, sigma_max, *, which="source"):
        sigma_max = _tri_pfode_sigma_scalar(
            sigma_max, context=f"StrongLensingDAPS._pf_ode_polish[{which}] sigma_max"
        )
        num_steps = self.prior_polish_pfode_steps
        if num_steps is None:
            return self._pf_ode(model, x, sigma_max, which=which)
        if which == "lens_light":
            thr = self.tweedie_sigma_threshold_lens_light
        elif which == "source":
            thr = self.tweedie_sigma_threshold_source
        elif which == "convergence":
            thr = self.tweedie_sigma_threshold_convergence
        else:
            thr = self.tweedie_sigma_threshold
        if (thr is not None) and (float(sigma_max) > float(thr)):
            if not hasattr(model, "tweedie"):
                raise AttributeError("Model does not implement .tweedie(x, sigma).")
            return model.tweedie(x, sigma_max)
        cfg = self._copy_diffusion_cfg_for_polish(which, num_steps=num_steps)
        diffusion_scheduler = get_diffusion_scheduler(**cfg, sigma_max=sigma_max)
        pf = DiffusionPFODE(model, diffusion_scheduler, solver="euler")
        return pf.sample(x)

    def _prior_polish_adapter(self, model, prior_adapter, *, mode):
        if mode == "denoiser":
            model_dict = model if isinstance(model, dict) else {
                "source": model,
                "convergence": model,
                "lens_light": model,
                "coupled_lens": model,
            }
            return SemanticLensPriorAdapter(
                prior_adapter.mode,
                model_dict,
                hybrid_weights=prior_adapter.hybrid_weights,
                coupled_input_mode=prior_adapter.coupled_input_mode,
            )

        if mode != "pfode":
            raise ValueError(f"Unsupported prior polish adapter mode={mode!r}.")

        def _model_for(key):
            if key == "coupled_lens":
                return prior_adapter._get_model("coupled_lens")
            return self._select_model(model, key)

        def _pf_callable(key, which):
            base_model = _model_for(key)
            return lambda x, sigma, base_model=base_model, which=which: self._pf_ode_polish(
                base_model, x, sigma, which=which
            )

        models = {"source": _pf_callable("source", "source")}
        _tri_copy_semantic_prior_metadata(models, prior_adapter)
        if prior_adapter.has_coupled_prior:
            models["coupled_lens"] = _pf_callable("coupled_lens", "convergence")
        if prior_adapter.mode in {"none", "separate", "hybrid"}:
            models["convergence"] = _pf_callable("convergence", "convergence")
        if prior_adapter.mode in {"separate", "hybrid"}:
            models["lens_light"] = _pf_callable("lens_light", "lens_light")
        return SemanticLensPriorAdapter(
            prior_adapter.mode,
            models,
            hybrid_weights=prior_adapter.hybrid_weights,
            coupled_input_mode=prior_adapter.coupled_input_mode,
        )

    @torch.no_grad()
    def _apply_prior_polish(self, *, x0hat_dict, model, prior_adapter, sigmas, step=None, step_fraction=None):
        active = self._prior_polish_selected_latents(x0hat_dict)
        active = {k for k in active if self._prior_polish_should_apply(k, sigmas, step_fraction=step_fraction)}
        if not active:
            return x0hat_dict

        state = {k: v for k, v in x0hat_dict.items() if v is not None}
        noise_scale = float(self.prior_polish_noise_scale)
        if noise_scale != 0.0:
            noise_keys = set(active)
            if prior_adapter.mode in {"coupled", "hybrid"} and noise_keys.intersection({"convergence", "lens_light"}):
                noise_keys.update(k for k in ("convergence", "lens_light") if k in state)
            state = dict(state)
            for key in noise_keys:
                if key in state and state[key] is not None:
                    state[key] = state[key] + noise_scale * float(self.prior_polish_rho[key]) * torch.randn_like(state[key])

        adapter = self._prior_polish_adapter(model, prior_adapter, mode=self.prior_polish_mode)
        polished = adapter.denoise(state, self._prior_polish_sigmas())
        out = dict(x0hat_dict)
        for key in sorted(active):
            if key not in polished or polished[key] is None:
                continue
            alpha = float(self.prior_polish_blend.get(key, 0.0))
            out[key] = (1.0 - alpha) * x0hat_dict[key] + alpha * polished[key]
        if self.prior_polish_verbose:
            print(
                f"[prior_polish] step={step} fraction={step_fraction} mode={self.prior_polish_mode} active={sorted(active)}",
                flush=True,
            )
        return out

    def _pf_ode_settings(self, which):
        if which == "lens_light":
            return (
                self.tweedie_sigma_threshold_lens_light,
                self.diffusion_scheduler_lens_light_config,
                self.terminal_projection_lens_light,
            )
        return super()._pf_ode_settings(which)


    def _select_model(self, model, var_name):
        return _tri_select_model_for_lens_prior(self, model, var_name)

    def get_start_two_var(self, batch_size, model):
        return _tri_get_start_two_var_for_lens_prior(self, batch_size, model)

    @torch.no_grad()
    def _sample_impl(
        self,
        model,
        operator: nn.Module,
        measurement: torch.Tensor,
        *,
        x_start: torch.Tensor = None,
        x_source: torch.Tensor = None,
        x_kappa: torch.Tensor = None,
        x_lens_light: torch.Tensor = None,
        evaluator=None,
        record: bool = False,
        verbose: bool = False,
        mode="joint",
        gt: dict = None,
        inv_source_transform=None,
        inv_convergence_transform=None,
        inv_lens_light_transform=None,
        skip_first_diffusion: bool = False,
        **kwargs,
    ):
        # ``record=False`` is the maintained lightweight production path used by
        # large mock bundles.  Keep the trajectory attribute explicit so helper
        # calls that accept an optional trajectory never depend on a previous
        # recorded invocation having created it.
        self.trajectory = None
        if record:
            self.trajectory = _make_recorded_trajectory(kwargs)
            if hasattr(self.mcmc_sampler, "set_trajectory"):
                self.mcmc_sampler.set_trajectory(self.trajectory)
        elif hasattr(self.mcmc_sampler, "set_trajectory"):
            self.mcmc_sampler.set_trajectory(None)

        self.gt = gt
        self._component_diag_measurement = measurement
        self.inv_source_transform = inv_source_transform or (lambda z: z)
        self.inv_convergence_transform = inv_convergence_transform or (lambda z: z)
        self.inv_lens_light_transform = inv_lens_light_transform or (lambda z: z)
        initial_amplitude_state = kwargs.pop("initial_amplitude_state", None)
        reset_amp_cache = bool(kwargs.pop("reset_amp_cache", True))
        if hasattr(operator, "set_amplitude_stage"):
            operator.set_amplitude_stage("daps", total_steps=getattr(self, "joint_num_steps", None))
        if hasattr(operator, "set_amp_observation"):
            operator.set_amp_observation(measurement, reset_cached=reset_amp_cache)
        if initial_amplitude_state is not None:
            if not hasattr(operator, "set_amplitude_state"):
                raise RuntimeError("Operator does not support explicit amplitude-state initialization")
            operator.set_amplitude_state(initial_amplitude_state, strict=True)
        if x_source is None and x_kappa is None and x_lens_light is None:
            if x_start is None:
                raise ValueError("Provide either x_start OR explicit strong-lensing starts.")
            return super().sample(
                model=model,
                x_start=x_start,
                operator=operator,
                measurement=measurement,
                evaluator=evaluator,
                record=record,
                verbose=verbose,
                **kwargs,
            )

        lens_prior_mode = normalize_lens_prior_mode(
            kwargs.get("lens_prior_mode", None)
            or (model.get("_lens_prior_mode", "separate") if isinstance(model, dict) else "separate")
        )
        has_light = lens_light_present(lens_prior_mode)
        if has_light and x_lens_light is None and x_kappa is not None:
            x_lens_light = torch.zeros_like(x_kappa[:, 0:1] if x_kappa.ndim >= 4 else x_kappa)
        if not has_light:
            x_lens_light = None
        mode = _sl_normalize_mode(mode)
        if mode == "source_only":
            if gt is None or gt.get("convergence") is None:
                raise ValueError("gt['convergence'] must be provided for source_only mode.")
            xt_dict = {
                "source": x_source.clone().detach(),
                "convergence": gt["convergence"].clone().detach(),
            }
            if has_light:
                fixed_light = gt.get("lens_light", x_lens_light)
                if fixed_light is None:
                    raise ValueError("Need gt['lens_light'] or x_lens_light when source_only uses lens light.")
                xt_dict["lens_light"] = fixed_light.clone().detach()
        elif _sl_is_lens_mode(mode):
            if gt is None or gt.get("source") is None:
                raise ValueError("gt['source'] must be provided for lens-only mode.")
            xt_dict = {
                "source": gt["source"].clone().detach(),
                "convergence": x_kappa.clone().detach(),
            }
            if has_light:
                if x_lens_light is None:
                    fixed_light = gt.get("lens_light", None)
                    if fixed_light is None:
                        raise ValueError("Need x_lens_light or gt['lens_light'] when lens-only uses lens light.")
                    x_lens_light = fixed_light
                xt_dict["lens_light"] = x_lens_light.clone().detach()
        else:
            xt_dict = {
                "source": x_source.clone().detach(),
                "convergence": x_kappa.clone().detach(),
            }
            if has_light:
                xt_dict["lens_light"] = x_lens_light.clone().detach()

        num_steps = int(self.joint_num_steps)
        n_updates = num_steps - 1
        if n_updates <= 0:
            return xt_dict

        source_light_likelihood_policy = _tri_bind_source_light_likelihood_policy(
            self.mcmc_sampler, operator, stage_name="daps", total_outer_steps=n_updates,
        )
        lens_light_likelihood_policy = _tri_bind_lens_light_likelihood_policy(
            self.mcmc_sampler, operator, measurement,
            stage_name="daps", total_outer_steps=n_updates, announce=True,
        )
        _tri_register_regularizer_stage_diagnostic_activity(
            operator, stage_name="daps",
            source_policy=source_light_likelihood_policy, lens_policy=lens_light_likelihood_policy,
        )
        runtime_checkpoint(operator, "daps.setup.complete", outer_updates=int(n_updates))
        iters = progress_range(n_updates) if verbose else range(n_updates)
        prev_x0y_conv = None
        self.kappa_pixel_scale = operator.kappa_pixel_scale
        self.source_pixel_scale = operator.source_pixel_scale
        self.lens_light_pixel_scale = operator.lens_light_pixel_scale
        er_guard_steps = kwargs.get("er_guard_steps", -1)

        sigma_src_steps = self.annealing_scheduler_source.sigma_steps
        sigma_conv_steps = self.annealing_scheduler_convergence.sigma_steps
        if has_light and lens_prior_mode in {"coupled", "hybrid"}:
            sigma_light_steps = sigma_conv_steps
        else:
            sigma_light_steps = self.annealing_scheduler_lens_light.sigma_steps if has_light else None
        initial_coupled_input_mode = _tri_resolve_coupled_input_mode(
            self.coupled_lens_input_config, "daps", fraction=0.0
        )
        if lens_prior_mode != "coupled" and initial_coupled_input_mode != "joint":
            raise ValueError(
                f"DAPS coupled lens input mode={initial_coupled_input_mode!r} requires prior.mode='coupled', "
                f"got {lens_prior_mode!r}."
            )
        prior_adapter = SemanticLensPriorAdapter(
            lens_prior_mode,
            model if isinstance(model, dict) else {},
            coupled_input_mode=initial_coupled_input_mode if lens_prior_mode == "coupled" else "joint",
        )
        fixed_prior_reference_adapter = SemanticLensPriorAdapter(
            lens_prior_mode,
            model if isinstance(model, dict) else {},
            coupled_input_mode="joint",
        )
        # A fixed-sigma regularizer reference must be causal likelihood -> prior.
        # There is no completed likelihood endpoint before outer iteration 0, so
        # the explicit first-step policy handles that iteration without using the
        # annealed/noisy DAPS start as a false likelihood reference.
        fixed_prior_reference_state = None
        fixed_prior_reference_outer_iter = None
        auxiliary_reference_base_seed = int(torch.initial_seed() % (2**32))
        if not hasattr(self, "_semantic_mode_logged"):
            init_state_for_log = {k: v for k, v in xt_dict.items() if v is not None}
            init_sigmas_for_log = {"source": sigma_src_steps[0], "convergence": sigma_conv_steps[0]}
            if has_light:
                init_sigmas_for_log["lens_light"] = sigma_light_steps[0]
                init_sigmas_for_log["lens"] = sigma_conv_steps[0]
            print(prior_adapter.describe(init_state_for_log, init_sigmas_for_log), flush=True)
            self._semantic_mode_logged = True

        for step in iters:
            if step == 0:
                runtime_checkpoint(operator, "daps.outer0.begin")
            _tri_set_operator_amp_step(operator, step)
            self.mcmc_sampler.set_outer_iteration_context(step, n_updates)
            if hasattr(operator, "set_regularizer_outer_iteration_context"):
                operator.set_regularizer_outer_iteration_context(
                    stage="daps", outer_iter=step, total_outer_steps=n_updates
                )
            external_source_likelihood = _tri_apply_source_light_likelihood_policy(self.mcmc_sampler, operator)
            external_lens_light_likelihood = _tri_apply_lens_light_likelihood_policy(self.mcmc_sampler, operator)
            if external_source_likelihood:
                _tri_set_external_source_amplitude(operator, xt_dict["source"])
            if external_lens_light_likelihood and has_light:
                _tri_set_external_lens_amplitude(operator, xt_dict["lens_light"])
            sigma_src = sigma_src_steps[step]
            sigma_conv = sigma_conv_steps[step]
            sigma_light = sigma_light_steps[step] if has_light else None
            ratio = min(step, n_updates - 1) / float(self.joint_num_steps)
            outer_fraction = step / float(max(1, n_updates - 1))
            coupled_input_mode = _tri_resolve_coupled_input_mode(
                self.coupled_lens_input_config, "daps", fraction=outer_fraction
            )
            if lens_prior_mode == "coupled":
                prior_adapter.set_coupled_input_mode(coupled_input_mode)
            elif coupled_input_mode != "joint":
                raise ValueError(
                    f"DAPS coupled lens input mode={coupled_input_mode!r} requires prior.mode='coupled', got {lens_prior_mode!r}."
                )
            self._coupled_prior_input_mode_current = coupled_input_mode
            if coupled_input_mode != self._coupled_prior_input_mode_last_logged:
                print(
                    f"[coupled-prior-input] stage=daps outer={step} fraction={outer_fraction:.6f} mode={coupled_input_mode}",
                    flush=True,
                )
                self._coupled_prior_input_mode_last_logged = coupled_input_mode
            _sl_update_label_cfg_scales(model, ratio)
            if has_light and fixed_prior_reference_state is not None:
                prepare_fixed_sigma_prior_lens_reference(
                    self,
                    operator=operator,
                    prior_adapter=fixed_prior_reference_adapter,
                    reference_state=fixed_prior_reference_state,
                    outer_iter=step,
                    regularizer_ratio=ratio,
                    base_seed=auxiliary_reference_base_seed,
                    reference_outer_iter=fixed_prior_reference_outer_iter,
                )
            _tri_debug_state_minmax(self, "DAPS/start_xt", xt_dict, step=step)

            x0hat_dict = {}
            if skip_first_diffusion and step == 0:
                x0hat_dict = {k: v.clone().detach() for k, v in xt_dict.items()}
            else:
                if mode in ("joint", "source_only"):
                    x0hat_dict["source"] = self._pf_ode(
                        _tri_direct_source_prior_view(self, model),
                        xt_dict["source"],
                        sigma_src,
                        which="source",
                    )
                else:
                    x0hat_dict["source"] = xt_dict["source"]

                if mode in ("joint", "lens_only"):
                    if lens_prior_mode in {"coupled", "hybrid"}:
                        denoise_models = _tri_build_pfode_prior_models(self, model, prior_adapter)
                        denoise_adapter = SemanticLensPriorAdapter(
                            lens_prior_mode,
                            denoise_models,
                            hybrid_weights=prior_adapter.hybrid_weights,
                            coupled_input_mode=prior_adapter.coupled_input_mode,
                        )
                        den = profiled_call(
                            self,
                            "prior_denoise",
                            denoise_adapter.denoise_lens,
                            {
                                "convergence": xt_dict["convergence"],
                                "lens_light": xt_dict["lens_light"],
                            },
                            sigma_conv,
                        )
                        x0hat_dict["convergence"] = den["convergence"]
                        x0hat_dict["lens_light"] = den["lens_light"]
                    else:
                        x0hat_dict["convergence"] = self._pf_ode(
                            self._select_model(model, "convergence"), xt_dict["convergence"], sigma_conv, which="convergence"
                        )
                        if has_light:
                            x0hat_dict["lens_light"] = self._pf_ode(
                                self._select_model(model, "lens_light"), xt_dict["lens_light"], sigma_light, which="lens_light"
                            )
                else:
                    x0hat_dict["convergence"] = xt_dict["convergence"]
                    if has_light:
                        x0hat_dict["lens_light"] = xt_dict["lens_light"]

            if (
                step < er_guard_steps
                and not skip_first_diffusion
                and mode in ("joint", "lens_only")
                and kwargs.get("er_thresh", -1.0) > 0.0
                and (not isinstance(model, dict) or "convergence" in model)
            ):
                xt_conv, x0hat_conv = self._er_guard_redraw_per_item(
                    model,
                    xt_dict["convergence"],
                    sigma=sigma_conv,
                    kappa_pixel_scale=self.kappa_pixel_scale,
                    er_thresh=kwargs.get("er_thresh", 0.5),
                    max_redraw=kwargs.get("er_max_redraw", 10),
                    inv_convergence_transform=self.inv_convergence_transform,
                    prev_x0y=prev_x0y_conv,
                    verbose=verbose,
                )
                xt_dict["convergence"] = xt_conv
                x0hat_dict["convergence"] = x0hat_conv
            prior_polish_step_fraction = outer_fraction
            x0hat_dict = profiled_call(
                self,
                "prior_polish",
                self._apply_prior_polish,
                x0hat_dict=x0hat_dict,
                model=model,
                prior_adapter=prior_adapter,
                sigmas={
                    "source": sigma_src,
                    "convergence": sigma_conv,
                    "lens_light": sigma_light,
                    "lens": sigma_conv,
                },
                step=step,
                step_fraction=prior_polish_step_fraction,
            )
            _tri_debug_state_minmax(self, "DAPS/after_prior", x0hat_dict, step=step)
            if step == 0:
                runtime_checkpoint(operator, "daps.outer0.prior.complete")
                runtime_checkpoint(operator, "daps.outer0.forward_diagnostic.begin")
            # Resolve configured/automatic amplitudes through the normal full
            # forward once, then freeze the exact state into non-mutating
            # diagnostic forwards.  This keeps every saved y_hat paired with the
            # amplitudes stored for the same trajectory frame.
            _tri_forward_operator(
                operator,
                x0hat_dict["source"],
                x0hat_dict["convergence"],
                x0hat_dict.get("lens_light", None),
                measurement=measurement,
                update_ab=False,
                **kwargs,
                amp_step=step,
            )
            if step == 0:
                runtime_checkpoint(operator, "daps.outer0.forward_diagnostic.end")
            amp_state_pre = _tri_amp_state(operator)
            prior_components = _tri_forward_components_with_amp_state(
                operator,
                x0hat_dict["source"],
                x0hat_dict["convergence"],
                x0hat_dict.get("lens_light", None),
                amp_state=amp_state_pre,
                amp_step=step,
            )
            y_hat_x0hat = prior_components["total"]
            y_hat_source_x0hat = prior_components["source"]
            # Preserve the historical inference behavior: fit/update scalar
            # amplitudes on the prior state before entering the likelihood MCMC
            # update.  The pre-update forward above is retained only as a
            # diagnostic view of the state entering this iteration.
            if step == 0:
                runtime_checkpoint(operator, "daps.outer0.amplitude_forward.begin")
            _tri_forward_operator(
                operator,
                x0hat_dict["source"],
                x0hat_dict["convergence"],
                x0hat_dict.get("lens_light", None),
                measurement=measurement,
                **kwargs,
                amp_step=step,
            )
            if step == 0:
                runtime_checkpoint(operator, "daps.outer0.amplitude_forward.end")

            if hasattr(operator, "prepare_central_exclusion_profile_state"):
                operator.prepare_central_exclusion_profile_state(
                    x0hat_dict["convergence"],
                    stage="daps",
                    regularizer_ratio=ratio,
                    outer_iter=step,
                )

            effective_mcmc_variables = ()
            if mode == "joint":
                effective_mcmc_variables = _tri_effective_likelihood_variables(
                    source_light_likelihood_policy, lens_light_likelihood_policy, step,
                    ("source", "convergence", "lens_light") if has_light else ("source", "convergence"),
                )
                _tri_log_effective_source_likelihood_state(
                    source_light_likelihood_policy, step, effective_mcmc_variables
                )
                _tri_log_effective_lens_likelihood_state(
                    lens_light_likelihood_policy, step, effective_mcmc_variables
                )
                if step == 0:
                    runtime_checkpoint(operator, "daps.outer0.mcmc.begin", variables=list(effective_mcmc_variables))
                ret = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_joint,
                    xt_dict=xt_dict,
                    model_dict=model if isinstance(model, dict) else {"source": model, "convergence": model},
                    x0hat_dict=x0hat_dict,
                    operator=operator,
                    measurement=measurement,
                    sigma_dict={
                        "source": sigma_src,
                        "convergence": sigma_conv,
                        **({"lens_light": sigma_light} if has_light else {}),
                    },
                    ratio=ratio,
                    which=effective_mcmc_variables,
                    record=record,
                    prior_adapter=prior_adapter,
                    outer_iter=step,
                )
                x0y_src, x0y_kap, x0y_light = _tri_unpack_joint_return(ret)
                if step == 0:
                    runtime_checkpoint(operator, "daps.outer0.mcmc.end")
            elif mode == "source_only":
                if external_source_likelihood:
                    x0y_src = _tri_external_source_endpoint(operator, x0hat_dict["source"])
                    effective_mcmc_variables = ()
                else:
                    effective_mcmc_variables = ("source",)
                    x0y_src = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_var,
                        var_name="source",
                        state=xt_dict,
                        x0hat=x0hat_dict["source"],
                        xt=xt_dict["source"],
                        model=_tri_direct_source_prior_view(self, model),
                        operator=operator,
                        measurement=measurement,
                        sigma=sigma_src,
                        ratio=ratio,
                        record=record,
                        outer_iter=step,
                    )
                x0y_kap = gt["convergence"].clone().detach()
                x0y_light = xt_dict.get("lens_light", None)
            elif mode in ("lens_only",):
                x0y_src = gt["source"].clone().detach()
                if has_light:
                    effective_mcmc_variables = _tri_effective_likelihood_variables(
                        source_light_likelihood_policy, lens_light_likelihood_policy, step,
                        ("convergence", "lens_light"),
                    )
                    _tri_log_effective_lens_likelihood_state(
                        lens_light_likelihood_policy, step, effective_mcmc_variables
                    )
                    ret = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_joint,
                        xt_dict=xt_dict,
                        model_dict=model if isinstance(model, dict) else {"convergence": model, "lens_light": model},
                        x0hat_dict={"source": x0hat_dict["source"], "convergence": x0hat_dict["convergence"], "lens_light": x0hat_dict["lens_light"]},
                        operator=operator,
                        measurement=measurement,
                        sigma_dict={"convergence": sigma_conv, "lens_light": sigma_light, "lens": sigma_conv},
                        ratio=ratio,
                        which=effective_mcmc_variables,
                        record=record,
                        prior_adapter=prior_adapter,
                        outer_iter=step,
                    )
                    _, x0y_kap, x0y_light = _tri_unpack_joint_return(ret)
                else:
                    effective_mcmc_variables = ("convergence",)
                    x0y_kap = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_var,
                        var_name="convergence",
                        state=xt_dict,
                        x0hat=x0hat_dict["convergence"],
                        xt=xt_dict["convergence"],
                        model=self._select_model(model, "convergence"),
                        operator=operator,
                        measurement=measurement,
                        sigma=sigma_conv,
                        ratio=ratio,
                        record=record,
                        outer_iter=step,
                    )
                    x0y_light = None
            else:
                raise ValueError(f"Unknown mode={mode!r}")

            _tri_record_mcmc_activity_and_inactive_diagnostics(
                self.trajectory,
                record=record,
                mode=mode,
                has_light=has_light,
                effective_variables=effective_mcmc_variables,
                reference_state=x0hat_dict,
            )

            if external_source_likelihood:
                x0y_src = _tri_external_source_endpoint(operator, x0hat_dict["source"])
                _tri_set_external_source_amplitude(operator, x0hat_dict["source"])
            if has_light and external_lens_light_likelihood:
                x0y_light = _tri_external_lens_endpoint(operator, x0hat_dict["lens_light"])
                _tri_set_external_lens_amplitude(operator, x0hat_dict["lens_light"])

            x0y_dict = {"source": x0y_src, "convergence": x0y_kap}
            if has_light:
                x0y_dict["lens_light"] = x0y_light if x0y_light is not None else xt_dict["lens_light"]
                fixed_prior_reference_state = {
                    "convergence": x0y_dict["convergence"].detach().clone(),
                    "lens_light": x0y_dict["lens_light"].detach().clone(),
                }
                fixed_prior_reference_outer_iter = int(step)
            prev_x0y_conv = x0y_kap.detach()
            _tri_debug_state_minmax(self, "DAPS/after_mcmc", x0y_dict, step=step)
            amp_state_post = _tri_amp_state(operator)
            corrected_components = _tri_forward_components_with_amp_state(
                operator,
                x0y_dict["source"],
                x0y_dict["convergence"],
                x0y_dict.get("lens_light", None),
                amp_state=amp_state_post,
                amp_step=step,
            )
            y_hat_x0y = corrected_components["total"]
            y_hat_source_x0y = corrected_components["source"]
            if has_light and hasattr(operator, "commit_regularizer_outer_state"):
                operator.commit_regularizer_outer_state(
                    stage="daps",
                    outer_iter=step,
                    source_image=corrected_components["source"],
                    lens_light_image=corrected_components["lens_light"],
                )
            chi2_x0hat = nvalid_x0hat = chi2pv_x0hat = None
            chi2_x0y = nvalid_x0y = chi2pv_x0y = None
            if record:
                chi2_x0hat, nvalid_x0hat, chi2pv_x0hat = _tri_measurement_chi2(
                    operator, y_hat_x0hat, measurement
                )
                chi2_x0y, nvalid_x0y, chi2pv_x0y = _tri_measurement_chi2(
                    operator, y_hat_x0y, measurement
                )

            is_last_step = (step == n_updates - 1)
            if not is_last_step:
                next_sigma_src = sigma_src_steps[step + 1]
                next_sigma_conv = sigma_conv_steps[step + 1]
                if mode == "joint":
                    xt_dict = {
                        "source": x0y_dict["source"] + torch.randn_like(x0y_dict["source"]) * next_sigma_src,
                        "convergence": x0y_dict["convergence"] + torch.randn_like(x0y_dict["convergence"]) * next_sigma_conv,
                    }
                    if has_light:
                        next_sigma_light = sigma_light_steps[step + 1]
                        xt_dict["lens_light"] = x0y_dict["lens_light"] + torch.randn_like(x0y_dict["lens_light"]) * next_sigma_light
                elif mode == "source_only":
                    xt_dict = {
                        "source": x0y_dict["source"] + torch.randn_like(x0y_dict["source"]) * next_sigma_src,
                        "convergence": gt["convergence"].clone().detach(),
                    }
                    if has_light:
                        xt_dict["lens_light"] = x0y_dict["lens_light"].clone().detach()
                elif mode in ("lens_only",):
                    xt_dict = {
                        "source": gt["source"].clone().detach(),
                        "convergence": x0y_dict["convergence"] + torch.randn_like(x0y_dict["convergence"]) * next_sigma_conv,
                    }
                    if has_light:
                        next_sigma_light = sigma_light_steps[step + 1]
                        xt_dict["lens_light"] = x0y_dict["lens_light"] + torch.randn_like(x0y_dict["lens_light"]) * next_sigma_light
            else:
                xt_dict = x0y_dict

            _tri_debug_state_minmax(self, "DAPS/after_forward_diffusion", xt_dict, step=step, include_phys=False)
            x0hat_metric_dict = _tri_validate_semantic_state(x0hat_dict)
            x0y_metric_dict = _tri_validate_semantic_state(x0y_dict)
            gt_metric = _tri_validate_semantic_state(gt)

            x0hat_metrics, x0y_metrics, y_metrics = {}, {}, {}
            if (record or verbose) and evaluator is not None and gt_metric is not None:
                if mode in ("joint", "source_only"):
                    source_x0hat_metric = _tri_scale_branch_for_metrics(
                        operator,
                        "source",
                        self.inv_source_transform(x0hat_metric_dict["source"]),
                    )
                    source_x0y_metric = _tri_scale_branch_for_metrics(
                        operator,
                        "source",
                        self.inv_source_transform(x0y_metric_dict["source"]),
                    )
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0hat_source",
                        evaluator,
                        gt_metric["source"],
                        measurement,
                        source_x0hat_metric,
                    )
                    if value is not None:
                        x0hat_metrics["source"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0y_source",
                        evaluator,
                        gt_metric["source"],
                        measurement,
                        source_x0y_metric,
                    )
                    if value is not None:
                        x0y_metrics["source"] = value
                if mode in ("joint", "lens_only"):
                    kappa_x0hat_metric = self.inv_convergence_transform(
                        x0hat_metric_dict["convergence"]
                    )
                    kappa_x0y_metric = self.inv_convergence_transform(
                        x0y_metric_dict["convergence"]
                    )
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0hat_convergence",
                        evaluator,
                        gt_metric["convergence"],
                        measurement,
                        kappa_x0hat_metric,
                        conv=True,
                    )
                    if value is not None:
                        x0hat_metrics["convergence"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0y_convergence",
                        evaluator,
                        gt_metric["convergence"],
                        measurement,
                        kappa_x0y_metric,
                        conv=True,
                    )
                    if value is not None:
                        x0y_metrics["convergence"] = value
                if ("lens_light" in x0hat_metric_dict) and (gt_metric.get("lens_light") is not None):
                    light_x0hat_metric = _tri_scale_branch_for_metrics(
                        operator,
                        "lens_light",
                        self.inv_lens_light_transform(x0hat_metric_dict["lens_light"]),
                    )
                    light_x0y_metric = _tri_scale_branch_for_metrics(
                        operator,
                        "lens_light",
                        self.inv_lens_light_transform(x0y_metric_dict["lens_light"]),
                    )
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0hat_lens_light",
                        evaluator,
                        gt_metric["lens_light"],
                        measurement,
                        light_x0hat_metric,
                    )
                    if value is not None:
                        x0hat_metrics["lens_light"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.x0y_lens_light",
                        evaluator,
                        gt_metric["lens_light"],
                        measurement,
                        light_x0y_metric,
                    )
                    if value is not None:
                        x0y_metrics["lens_light"] = value
                if "y" in gt_metric:
                    value = _evaluate_nonfatal(
                        self,
                        "daps_evaluator.y",
                        evaluator,
                        gt_metric["y"],
                        measurement,
                        y_hat_x0y,
                    )
                    if value is not None:
                        y_metrics = value

            if verbose and hasattr(iters, "set_postfix"):
                main = getattr(evaluator, "main_eval_fn_name", "psnr") if evaluator is not None else None
                range_state = {
                    "source_x0hat_model": x0hat_metric_dict.get("source", None),
                    "source_x0hat_phys": self.inv_source_transform(x0hat_metric_dict["source"]) if (mode in ("joint", "source_only") and "source" in x0hat_metric_dict) else None,
                    "source_x0y_model": x0y_metric_dict.get("source", None),
                    "source_x0y_phys": self.inv_source_transform(x0y_metric_dict["source"]) if (mode in ("joint", "source_only") and "source" in x0y_metric_dict) else None,
                    "lens_light_x0hat_model": x0hat_metric_dict.get("lens_light", None),
                    "lens_light_x0hat_phys": self.inv_lens_light_transform(x0hat_metric_dict["lens_light"]) if "lens_light" in x0hat_metric_dict else None,
                    "lens_light_x0y_model": x0y_metric_dict.get("lens_light", None),
                    "lens_light_x0y_phys": self.inv_lens_light_transform(x0y_metric_dict["lens_light"]) if "lens_light" in x0y_metric_dict else None,
                }
                postfix = _tri_add_runtime_diagnostics_to_postfix(
                    {},
                    x0y_metrics,
                    main_metric=main,
                    metric_prefix="x0y",
                    operator=operator,
                    y_metrics=y_metrics,
                    state_for_range=range_state,
                )
                if postfix:
                    iters.set_postfix(postfix, refresh=False)

            if record:
                sigma_vals = [float(sigma_src), float(sigma_conv)] + ([float(sigma_light)] if has_light and sigma_light is not None else [])
                sigma_record = sum(sigma_vals) / float(len(sigma_vals))
                self._record_tri_var(
                    _tri_validate_semantic_state(xt_dict),
                    _tri_validate_semantic_state(x0y_dict),
                    _tri_validate_semantic_state(x0hat_dict),
                    y_hat_x0hat,
                    y_hat_x0y,
                    y_hat_source_x0hat,
                    y_hat_source_x0y,
                    sigma_record,
                    x0hat_metrics,
                    x0y_metrics,
                    y_metrics,
                    chi2_x0hat=chi2_x0hat,
                    nvalid_x0hat=nvalid_x0hat,
                    chi2_per_valid_x0hat=chi2pv_x0hat,
                    chi2_x0y=chi2_x0y,
                    nvalid_x0y=nvalid_x0y,
                    chi2_per_valid_x0y=chi2pv_x0y,
                    amp_state_pre=amp_state_pre,
                    amp_state_post=amp_state_post,
                    sigma_source=sigma_src,
                    sigma_convergence=sigma_conv,
                    sigma_lens_light=(sigma_light if has_light else None),
                    outer_iter=step,
                    outer_fraction=prior_polish_step_fraction,
                    coupled_prior_lens_input_active=_tri_coupled_input_active_value(coupled_input_mode),
                    source_likelihood_external=external_source_likelihood,
                    lens_light_likelihood_external=external_lens_light_likelihood,
                    mode=mode,
                    operator=operator,
                )
        return xt_dict

    def _record_tri_var(
        self,
        xt_dict,
        x0y_dict,
        x0hat_dict,
        y_hat_x0hat,
        y_hat_x0y,
        y_hat_source_x0hat,
        y_hat_source_x0y,
        sigma,
        x0hat_results,
        x0y_results,
        y_results=None,
        *,
        chi2_x0hat=None,
        nvalid_x0hat=None,
        chi2_per_valid_x0hat=None,
        chi2_x0y=None,
        nvalid_x0y=None,
        chi2_per_valid_x0y=None,
        amp_state_pre=None,
        amp_state_post=None,
        sigma_source=None,
        sigma_convergence=None,
        sigma_lens_light=None,
        outer_iter=None,
        outer_fraction=None,
        coupled_prior_lens_input_active=None,
        source_likelihood_external=False,
        lens_light_likelihood_external=False,
        mode="joint",
        operator=None,
    ):
        tr = self.trajectory
        if mode in ("joint", "source_only"):
            tr.add_tensor("xt_source", xt_dict["source"])
            tr.add_tensor("x0y_source", x0y_dict["source"])
            tr.add_tensor("x0hat_source", x0hat_dict["source"])
        if mode in ("joint", "lens_only"):
            tr.add_tensor("xt_kappa", xt_dict["convergence"])
            tr.add_tensor("x0y_kappa", x0y_dict["convergence"])
            tr.add_tensor("x0hat_kappa", x0hat_dict["convergence"])
        if _tri_has_light_state(xt_dict):
            tr.add_tensor("xt_lens_light", xt_dict["lens_light"])
            tr.add_tensor("x0y_lens_light", x0y_dict["lens_light"])
            tr.add_tensor("x0hat_lens_light", x0hat_dict["lens_light"])
        tr.add_tensor("y_hat_x0hat", y_hat_x0hat)
        tr.add_tensor("y_hat_x0y", y_hat_x0y)
        tr.add_tensor("y_hat", y_hat_x0y)
        tr.add_tensor("y_hat_source_only_x0hat", y_hat_source_x0hat)
        tr.add_tensor("y_hat_source_only_x0y", y_hat_source_x0y)
        tr.add_tensor("y_hat_source_only", y_hat_source_x0y)

        if mode == "source_only":
            tr.add_tensor("xt", xt_dict["source"])
            tr.add_tensor("x0y", x0y_dict["source"])
            tr.add_tensor("x0hat", x0hat_dict["source"])
        elif mode == "lens_only":
            tr.add_tensor("xt", xt_dict["convergence"])
            tr.add_tensor("x0y", x0y_dict["convergence"])
            tr.add_tensor("x0hat", x0hat_dict["convergence"])
        else:
            cat_xt = _tri_cat_width(xt_dict.get("source"), xt_dict.get("convergence"), xt_dict.get("lens_light"))
            cat_x0y = _tri_cat_width(x0y_dict.get("source"), x0y_dict.get("convergence"), x0y_dict.get("lens_light"))
            cat_x0hat = _tri_cat_width(x0hat_dict.get("source"), x0hat_dict.get("convergence"), x0hat_dict.get("lens_light"))
            tr.add_tensor("xt", cat_xt)
            tr.add_tensor("x0y", cat_x0y)
            tr.add_tensor("x0hat", cat_x0hat)

        if mode in ("joint", "source_only"):
            source_x0hat = self.inv_source_transform(x0hat_dict["source"])
            source_x0y = self.inv_source_transform(x0y_dict["source"])
            r_half_x0hat = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0hat_source",
                source_x0hat,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            r_half_x0y = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0y_source",
                source_x0y,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            tr.add_tensor("r_half_x0hat_source", r_half_x0hat)
            tr.add_tensor("r_half_x0y_source", r_half_x0y)
        if self.gt is not None and self.gt.get("source") is not None:
            r_half_gt_source = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_gt_source",
                self.gt["source"],
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            tr.add_tensor("r_half_gt_source", r_half_gt_source)
        if _tri_has_light_state(x0hat_dict):
            lens_light_x0hat = self.inv_lens_light_transform(x0hat_dict["lens_light"])
            lens_light_x0y = self.inv_lens_light_transform(x0y_dict["lens_light"])
            r_half_x0hat_lens_light = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0hat_lens_light",
                lens_light_x0hat,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.lens_light_pixel_scale,
            )
            r_half_x0y_lens_light = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0y_lens_light",
                lens_light_x0y,
                metric_fn=self._r_half_from_source,
                pixel_scale=self.lens_light_pixel_scale,
            )
            tr.add_tensor("r_half_x0hat_lens_light", r_half_x0hat_lens_light)
            tr.add_tensor("r_half_x0y_lens_light", r_half_x0y_lens_light)
        if self.gt is not None and self.gt.get("lens_light") is not None:
            r_half_gt_lens_light = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_gt_lens_light",
                self.gt["lens_light"],
                metric_fn=self._r_half_from_source,
                pixel_scale=self.lens_light_pixel_scale,
            )
            tr.add_tensor("r_half_gt_lens_light", r_half_gt_lens_light)
        if mode in ("joint", "lens_only"):
            kappa_x0hat = self.inv_convergence_transform(x0hat_dict["convergence"])
            kappa_x0y = self.inv_convergence_transform(x0y_dict["convergence"])
            thetaE_x0hat = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_x0hat_kappa",
                kappa_x0hat,
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            thetaE_x0y = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_x0y_kappa",
                kappa_x0y,
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            tr.add_tensor("thetaE_x0hat_kappa", thetaE_x0hat)
            tr.add_tensor("thetaE_x0y_kappa", thetaE_x0y)
        if self.gt is not None and self.gt.get("convergence") is not None:
            thetaE_gt = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_gt_kappa",
                self.gt["convergence"],
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            tr.add_tensor("thetaE_gt_kappa", thetaE_gt)

        tr.add_value("sigma", sigma)
        tr.add_daps_outer_context(
            sigma_source=sigma_source,
            sigma_convergence=sigma_convergence,
            sigma_lens_light=sigma_lens_light,
            outer_iter=outer_iter,
            outer_fraction=outer_fraction,
        )
        if coupled_prior_lens_input_active is not None:
            tr.add_value("coupled_prior_lens_input_active", float(coupled_prior_lens_input_active))
        tr.add_value(
            "source_likelihood_external",
            1 if source_likelihood_external else 0,
        )
        if source_likelihood_external:
            external_target = _tri_external_source_endpoint(operator, x0hat_dict["source"])
            _tri_record_external_endpoint_convergence_metrics(
                tr,
                prior_state=x0hat_dict["source"],
                endpoint_state=x0y_dict["source"],
                external_target=external_target,
                prefix="source",
            )
        tr.add_value(
            "lens_light_likelihood_external",
            1 if lens_light_likelihood_external else 0,
        )
        if lens_light_likelihood_external and _tri_has_light_state(x0hat_dict):
            external_target = _tri_external_lens_endpoint(operator, x0hat_dict["lens_light"])
            _tri_record_external_endpoint_convergence_metrics(
                tr,
                prior_state=x0hat_dict["lens_light"],
                endpoint_state=x0y_dict["lens_light"],
                external_target=external_target,
                prefix="lens_light",
            )
        def _flatten(prefix_dict):
            flat = {}
            for var, metrics in prefix_dict.items():
                for name, val in metrics.items():
                    flat[f"{name}_{_tri_metric_name_for_var(var)}"] = val
            return flat
        for k, v in _flatten(x0hat_results).items():
            tr.add_value(f"x0hat_{k}", v)
        for k, v in _flatten(x0y_results).items():
            tr.add_value(f"x0y_{k}", v)
        if isinstance(y_results, dict):
            for name, val in y_results.items():
                tr.add_value(f"y_{name}", val)
        for name, value in (
            ("chi2_x0hat", chi2_x0hat),
            ("nvalid_x0hat", nvalid_x0hat),
            ("chi2_per_valid_x0hat", chi2_per_valid_x0hat),
            ("chi2_x0y", chi2_x0y),
            ("nvalid_x0y", nvalid_x0y),
            ("chi2_per_valid_x0y", chi2_per_valid_x0y),
        ):
            if value is None:
                continue
            value_t = value.detach() if torch.is_tensor(value) else torch.as_tensor(value)
            if value_t.ndim > 0 and value_t.numel() > 1:
                tr.add_tensor(name, value_t)
            else:
                tr.add_value(name, float(value_t.reshape(-1)[0].item()))
        _tri_add_named_amp_state_to_traj(tr, "amp_pre", amp_state_pre)
        _tri_add_named_amp_state_to_traj(tr, "amp_post", amp_state_post)
        _add_amplitude_state_to_trajectory(tr, operator)
        _tri_add_component_diagnostics_to_traj(tr, operator, x0y_dict, getattr(self, "_component_diag_measurement", None))
        required = [
            "y_hat_x0hat",
            "y_hat_x0y",
            "y_hat_source_only_x0hat",
            "y_hat_source_only_x0y",
            "chi2_x0hat",
            "nvalid_x0hat",
            "chi2_x0y",
            "nvalid_x0y",
            "amp_pre_a",
            "amp_post_a",
        ]
        if _tri_has_light_state(x0y_dict):
            required.extend(["amp_pre_b", "amp_post_b"])
        tr.validate_time_alignment(required, group_name="DAPS trajectory")

    def get_start_two_var(self, batch_size, model):
        return _tri_get_start_two_var_for_lens_prior(self, batch_size, model)

    def sample(self, model, *args, **kwargs):
        if args:
            if len(args) >= 1:
                kwargs.setdefault("operator", args[0])
            if len(args) >= 2:
                kwargs.setdefault("measurement", args[1])
            if len(args) > 2:
                raise TypeError("StrongLensingDAPS.sample accepts at most model, operator, measurement as positional arguments")
        return _sl_sample_with_mode_and_conditioning(self, model, **kwargs)


class StrongLensingPnPDM(_StrongLensingPnPDMBase):
    def __init__(
        self,
        pnpdm_annealing_scheduler_config,
        pnpdm_diffusion_scheduler_config,
        pnpdm_annealing_scheduler_source_config=None,
        pnpdm_annealing_scheduler_convergence_config=None,
        pnpdm_annealing_scheduler_lens_light_config=None,
        pnpdm_diffusion_scheduler_source_config=None,
        pnpdm_diffusion_scheduler_convergence_config=None,
        pnpdm_diffusion_scheduler_lens_light_config=None,
        pnpdm_update_config=None,
        mcmc_sampler_config=None,
        debug_minmax_ranges=None,
        debug_minmax_every=None,
        debug_minmax_physical=None,
        coupled_lens_input_config=None,
        **kwargs,
    ):
        super().__init__(
            pnpdm_annealing_scheduler_config=pnpdm_annealing_scheduler_config,
            pnpdm_diffusion_scheduler_config=pnpdm_diffusion_scheduler_config,
            pnpdm_annealing_scheduler_source_config=pnpdm_annealing_scheduler_source_config,
            pnpdm_annealing_scheduler_convergence_config=pnpdm_annealing_scheduler_convergence_config,
            pnpdm_diffusion_scheduler_source_config=pnpdm_diffusion_scheduler_source_config,
            pnpdm_diffusion_scheduler_convergence_config=pnpdm_diffusion_scheduler_convergence_config,
            pnpdm_update_config=pnpdm_update_config,
            mcmc_sampler_config=mcmc_sampler_config,
            **kwargs,
        )
        _tri_configure_minmax_debug(
            self,
            mcmc_sampler_config,
            debug_minmax_ranges=debug_minmax_ranges,
            debug_minmax_every=debug_minmax_every,
            debug_minmax_physical=debug_minmax_physical,
        )
        if pnpdm_annealing_scheduler_lens_light_config is not None:
            self.annealing_scheduler_lens_light = get_diffusion_scheduler(**pnpdm_annealing_scheduler_lens_light_config)
            print("Using custom PnP-DM lens-light annealing scheduler.")
        else:
            self.annealing_scheduler_lens_light = self.annealing_scheduler_convergence
        self.edm_lens_light_config = pnpdm_diffusion_scheduler_lens_light_config or self.edm_convergence_config
        self.edm_lens_light = None
        self.edm_coupled_lens = None
        self.coupled_lens_input_config = coupled_lens_input_config
        self._coupled_prior_input_mode_current = "joint"

        light_steps = self.annealing_scheduler_lens_light.num_steps
        if light_steps != self.num_pnp_iters:
            raise ValueError(f"Lens-light annealing scheduler must share num_steps={self.num_pnp_iters}, got {light_steps}.")
        self.rho_light_type = self.annealing_scheduler_lens_light.rho_type
        self.rho_light_init = float(self.annealing_scheduler_lens_light.rho)
        self.rho_light_decay_rate = float(self.annealing_scheduler_lens_light.rho_decay_rate)
        self.rho_light_min = float(self.annealing_scheduler_lens_light.rho_min)

    def _get_edm(self, var_name, model):
        if var_name == "lens_light":
            if self.edm_lens_light_config is None:
                raise ValueError("edm_lens_light or edm_lens_light_config must be provided.")
            m = self._select_model(model, "lens_light")
            device = next(m.parameters()).device
            self.edm_lens_light = self._build_edm_from_config(self.edm_lens_light_config, m, device)
            return self.edm_lens_light
        return super()._get_edm(var_name, model)


    def _select_model(self, model, var_name):
        return _tri_select_model_for_lens_prior(self, model, var_name)

    def get_start_two_var(self, batch_size, model):
        return _tri_get_start_two_var_for_lens_prior(self, batch_size, model)

    @torch.no_grad()
    def _sample_impl(
        self,
        model,
        operator: nn.Module,
        measurement: torch.Tensor,
        *,
        x_start: torch.Tensor = None,
        x_source: torch.Tensor = None,
        x_kappa: torch.Tensor = None,
        x_lens_light: torch.Tensor = None,
        evaluator=None,
        record: bool = False,
        verbose: bool = False,
        mode: str = "joint",
        gt: dict = None,
        inv_source_transform=None,
        inv_convergence_transform=None,
        inv_lens_light_transform=None,
        **kwargs,
    ):
        if record:
            self.trajectory = _make_recorded_trajectory(kwargs)
            if hasattr(self.mcmc_sampler, "set_trajectory"):
                self.mcmc_sampler.set_trajectory(self.trajectory)
        self.gt = gt
        self._component_diag_measurement = measurement
        self.inv_source_transform = inv_source_transform or (lambda z: z)
        self.inv_convergence_transform = inv_convergence_transform or (lambda z: z)
        self.inv_lens_light_transform = inv_lens_light_transform or (lambda z: z)
        initial_amplitude_state = kwargs.pop("initial_amplitude_state", None)
        reset_amp_cache = bool(kwargs.pop("reset_amp_cache", True))
        if hasattr(operator, "set_amplitude_stage"):
            operator.set_amplitude_stage("pnpdm", total_steps=getattr(self, "num_pnp_iters", None))
        if hasattr(operator, "set_amp_observation"):
            operator.set_amp_observation(measurement, reset_cached=reset_amp_cache)
        if initial_amplitude_state is not None:
            if not hasattr(operator, "set_amplitude_state"):
                raise RuntimeError("Operator does not support explicit amplitude-state initialization")
            operator.set_amplitude_state(initial_amplitude_state, strict=True)

        lens_prior_mode = normalize_lens_prior_mode(
            kwargs.get("lens_prior_mode", None)
            or (model.get("_lens_prior_mode", "separate") if isinstance(model, dict) else "separate")
        )
        has_light = lens_light_present(lens_prior_mode)
        if has_light and x_lens_light is None and x_kappa is not None:
            x_lens_light = torch.zeros_like(x_kappa[:, 0:1] if x_kappa.ndim >= 4 else x_kappa)
        if not has_light:
            x_lens_light = None
        pnp_coupled_input_mode = _tri_resolve_coupled_input_mode(
            self.coupled_lens_input_config, "pnpdm"
        )
        prior_adapter = SemanticLensPriorAdapter(
            lens_prior_mode,
            model if isinstance(model, dict) else {},
            coupled_input_mode=pnp_coupled_input_mode if lens_prior_mode == "coupled" else "joint",
        )
        if lens_prior_mode != "coupled" and pnp_coupled_input_mode != "joint":
            raise ValueError(
                f"PnPDM coupled lens input mode={pnp_coupled_input_mode!r} requires prior.mode='coupled', got {lens_prior_mode!r}."
            )
        self._coupled_prior_input_mode_current = pnp_coupled_input_mode
        print(f"[coupled-prior-input] stage=pnpdm mode={pnp_coupled_input_mode}", flush=True)
        edm_src = self._get_edm("source", model)
        mode = _sl_normalize_mode(mode)
        freeze_mode = self.update_policy.lens_light_freeze_mode
        if freeze_mode != "none" and not has_light:
            raise ValueError(
                "pnpdm_update_config.lens_light_freeze_mode requires a lens-light latent"
            )
        if freeze_mode != "none" and mode == "source_only":
            raise ValueError(
                "PnP-DM lens-light freeze controls are redundant in source_only mode"
            )
        _tri_set_runtime_frozen_amplitudes(operator, None)
        if mode == "source_only":
            if gt is None or gt.get("convergence") is None:
                raise ValueError("gt['convergence'] must be provided for source_only.")
            x_dict = {"source": x_source.clone().detach(), "convergence": gt["convergence"].clone().detach()}
            edm_src = self._get_edm("source", model)
            if has_light:
                fixed_light = gt.get("lens_light", x_lens_light)
                if fixed_light is None:
                    raise ValueError("Need gt['lens_light'] or x_lens_light when source_only uses lens light.")
                x_dict["lens_light"] = fixed_light.clone().detach()
        elif _sl_is_lens_mode(mode):
            if gt is None or gt.get("source") is None:
                raise ValueError("gt['source'] must be provided for lens-only mode.")
            x_dict = {"source": gt["source"].clone().detach(), "convergence": x_kappa.clone().detach()}
            if lens_prior_mode in {"coupled", "hybrid"}:
                coupled_model = prior_adapter._get_model("coupled_lens")
                self.edm_coupled_lens = self._build_edm_from_config(self.edm_convergence_config, coupled_model, next(coupled_model.parameters()).device)
                edm_kap = self._get_edm("convergence", model) if lens_prior_mode == "hybrid" else None
                edm_light = self._get_edm("lens_light", model) if lens_prior_mode == "hybrid" else None
            else:
                edm_kap = self._get_edm("convergence", model)
                edm_light = None
            if has_light:
                if lens_prior_mode == "separate":
                    edm_light = self._get_edm("lens_light", model)
                if x_lens_light is None:
                    fixed_light = gt.get("lens_light", None)
                    if fixed_light is None:
                        raise ValueError("Need x_lens_light or gt['lens_light'] when lens-only uses lens light.")
                    x_lens_light = fixed_light
                x_dict["lens_light"] = x_lens_light.clone().detach()
        else:
            x_dict = {"source": x_source.clone().detach(), "convergence": x_kappa.clone().detach()}
            edm_src = self._get_edm("source", model)
            if lens_prior_mode in {"coupled", "hybrid"}:
                coupled_model = prior_adapter._get_model("coupled_lens")
                self.edm_coupled_lens = self._build_edm_from_config(self.edm_convergence_config, coupled_model, next(coupled_model.parameters()).device)
                edm_kap = self._get_edm("convergence", model) if lens_prior_mode == "hybrid" else None
                edm_light = self._get_edm("lens_light", model) if lens_prior_mode == "hybrid" else None
            else:
                edm_kap = self._get_edm("convergence", model)
                edm_light = None
            if has_light:
                x_dict["lens_light"] = x_lens_light.clone().detach()
                if lens_prior_mode == "separate":
                    edm_light = self._get_edm("lens_light", model)

        self.kappa_pixel_scale = operator.kappa_pixel_scale
        self.source_pixel_scale = operator.source_pixel_scale
        self.lens_light_pixel_scale = operator.lens_light_pixel_scale

        if not hasattr(self, "_semantic_mode_logged"):
            init_sigmas_for_log = {"source": self.rho_source_init, "convergence": self.rho_conv_init}
            if has_light:
                init_sigmas_for_log["lens_light"] = self.rho_conv_init if lens_prior_mode in {"coupled", "hybrid"} else self.rho_light_init
                init_sigmas_for_log["lens"] = self.rho_conv_init
            print(prior_adapter.describe({k: v for k, v in x_dict.items() if v is not None}, init_sigmas_for_log), flush=True)
            self._semantic_mode_logged = True

        source_light_likelihood_policy = _tri_bind_source_light_likelihood_policy(
            self.mcmc_sampler, operator, stage_name="pnpdm", total_outer_steps=self.num_pnp_iters,
        )
        lens_light_likelihood_policy = _tri_bind_lens_light_likelihood_policy(
            self.mcmc_sampler, operator, measurement,
            stage_name="pnpdm", total_outer_steps=self.num_pnp_iters, announce=True,
        )
        _tri_register_regularizer_stage_diagnostic_activity(
            operator, stage_name="pnpdm",
            source_policy=source_light_likelihood_policy, lens_policy=lens_light_likelihood_policy,
        )
        runtime_checkpoint(operator, "pnpdm.setup.complete", outer_updates=int(self.num_pnp_iters))

        frozen_lens_light_state = None
        frozen_lens_light_amplitude = None
        frozen_lens_light_center_mask = None
        last_likelihood_lens_light_state = None
        last_likelihood_lens_light_amplitude = None
        freeze_announced = False

        iters = progress_range(self.num_pnp_iters) if verbose else range(self.num_pnp_iters)
        for step in iters:
            if step == 0:
                runtime_checkpoint(operator, "pnpdm.outer0.begin")
            _tri_set_operator_amp_step(operator, step)
            rho_1 = self.rho_iter(self.rho_source_type, self.rho_source_init, self.rho_source_decay_rate, self.rho_source_min, step)
            rho_2 = self.rho_iter(self.rho_conv_type, self.rho_conv_init, self.rho_conv_decay_rate, self.rho_conv_min, step)
            rho_3 = (rho_2 if (has_light and lens_prior_mode in {"coupled", "hybrid"}) else self.rho_iter(self.rho_light_type, self.rho_light_init, self.rho_light_decay_rate, self.rho_light_min, step) if has_light else None)
            self.mcmc_sampler.set_outer_iteration_context(step, self.num_pnp_iters)
            if hasattr(operator, "set_regularizer_outer_iteration_context"):
                operator.set_regularizer_outer_iteration_context(
                    stage="pnpdm", outer_iter=step, total_outer_steps=self.num_pnp_iters
                )
            external_source_likelihood = _tri_apply_source_light_likelihood_policy(self.mcmc_sampler, operator)
            external_lens_light_likelihood = _tri_apply_lens_light_likelihood_policy(self.mcmc_sampler, operator)
            if external_source_likelihood:
                _tri_set_external_source_amplitude(operator, x_dict["source"])
            if external_lens_light_likelihood and has_light:
                _tri_set_external_lens_amplitude(operator, x_dict["lens_light"])
            eta_source, eta_lens = self.update_policy.denoiser_rhos(
                iteration=step,
                coupling_rho_source=rho_1,
                coupling_rho_lens=rho_2,
            )
            eta_light = eta_lens if has_light else None
            rho_lens_min_for_freeze = (
                self.rho_conv_min
                if lens_prior_mode in {"coupled", "hybrid"}
                else self.rho_light_min
            )
            lens_light_frozen = bool(
                has_light
                and not external_lens_light_likelihood
                and self.update_policy.lens_light_is_frozen(
                    iteration=step,
                    coupling_rho_lens=rho_3,
                    coupling_rho_lens_min=rho_lens_min_for_freeze,
                )
            )
            if lens_light_frozen and frozen_lens_light_state is None:
                amp_state = (
                    operator.get_amplitude_state()
                    if hasattr(operator, "get_amplitude_state")
                    else None
                )
                prior_amplitude = (
                    None
                    if not isinstance(amp_state, dict)
                    else amp_state.get("lens_light", None)
                )
                if prior_amplitude is None:
                    raise RuntimeError(
                        "PnP-DM lens-light freezing requires an initialized lens-light amplitude"
                    )
                try:
                    (
                        frozen_lens_light_state,
                        frozen_lens_light_amplitude,
                    ) = self.update_policy.select_lens_light_freeze_snapshot(
                        prior_state=x_dict["lens_light"],
                        prior_amplitude=prior_amplitude,
                        likelihood_state=last_likelihood_lens_light_state,
                        likelihood_amplitude=last_likelihood_lens_light_amplitude,
                    )
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"{exc}; freeze triggered at outer step {step}"
                    ) from exc
                if self.update_policy.lens_light_center_updates_enabled:
                    frozen_lens_light_center_mask = (
                        self.update_policy.lens_light_center_update_mask(
                            frozen_lens_light_state
                        )
                    )
                operator.set_amplitude_state(
                    {"lens_light": frozen_lens_light_amplitude},
                    strict=True,
                )
            lens_light_center_update_active = bool(
                lens_light_frozen
                and self.update_policy.lens_light_center_updates_enabled
            )
            # A frozen lens-light state is only completely frozen when no
            # spatial center-update region remains active.  Keep this runtime
            # state explicit because it controls MCMC variable selection,
            # denoising, trajectory diagnostics, and final state projection.
            lens_light_completely_frozen = bool(
                lens_light_frozen and not lens_light_center_update_active
            )
            amplitude_runtime_lock = (
                self.update_policy.lens_light_amplitude_runtime_lock_required(
                    lens_light_frozen=lens_light_frozen
                )
            )
            if amplitude_runtime_lock != lens_light_completely_frozen:
                raise RuntimeError(
                    "PnP-DM lens-light freeze policy is inconsistent: scalar-amplitude "
                    "runtime locking must match a complete latent freeze"
                )
            if lens_light_frozen:
                if lens_light_center_update_active:
                    x_dict["lens_light"] = self.update_policy.merge_lens_light_center(
                        x_dict["lens_light"],
                        frozen_lens_light_state,
                        frozen_lens_light_center_mask,
                    ).clone().detach()
                else:
                    x_dict["lens_light"] = frozen_lens_light_state.clone().detach()

                if amplitude_runtime_lock:
                    # A completely frozen latent must retain the scalar amplitude
                    # from the selected freeze snapshot on every outer iteration.
                    operator.set_amplitude_state(
                        {"lens_light": frozen_lens_light_amplitude},
                        strict=True,
                    )
                    _tri_set_runtime_frozen_amplitudes(operator, ("lens_light",))
                else:
                    # The central latent remains active.  Initialize from the
                    # selected snapshot once, then let the explicit PnP-DM
                    # amplitude stage policy decide whether to refit or freeze.
                    _tri_set_runtime_frozen_amplitudes(operator, None)

                if not freeze_announced:
                    center_detail = ""
                    amplitude_detail = ", scalar_amplitude=runtime_locked"
                    if lens_light_center_update_active:
                        center_detail = (
                            ", center_update="
                            f"{self.update_policy.lens_light_freeze_center_update_mode}"
                            ", center_radius_pixels="
                            f"{self.update_policy.lens_light_freeze_center_radius_pixels:g}"
                        )
                        amplitude_detail = ", scalar_amplitude=follows_pnpdm_stage_policy"
                    latent_detail = (
                        "lens-light outer latent region"
                        if lens_light_center_update_active
                        else "complete lens-light latent"
                    )
                    print(
                        f"[PnP-DM] freezing {latent_detail} "
                        f"from snapshot="
                        f"{self.update_policy.lens_light_freeze_snapshot} at outer step {step} "
                        f"(mode={freeze_mode}, rho_lens={float(rho_3):.6g}"
                        f"{center_detail}{amplitude_detail}).",
                        flush=True,
                    )
                    freeze_announced = True
            else:
                _tri_set_runtime_frozen_amplitudes(operator, None)
            ratio = step / float(max(self.num_pnp_iters - 1, 1))
            _sl_update_label_cfg_scales(model, ratio)
            _tri_debug_state_minmax(self, "PnPDM/start_x", x_dict, step=step)
            lens_light_update_masks = (
                {"lens_light": frozen_lens_light_center_mask}
                if lens_light_center_update_active
                else None
            )
            lens_light_frozen_values = (
                {"lens_light": frozen_lens_light_state}
                if lens_light_center_update_active
                else None
            )
            if hasattr(operator, "prepare_central_exclusion_profile_state"):
                operator.prepare_central_exclusion_profile_state(
                    x_dict["convergence"],
                    stage="pnpdm",
                    regularizer_ratio=ratio,
                    outer_iter=step,
                )

            source_prior_state_for_record = x_dict["source"].clone().detach()
            lens_light_prior_state_for_record = (
                x_dict["lens_light"].clone().detach() if has_light else None
            )

            effective_mcmc_variables = ()
            if mode == "joint":
                effective_mcmc_variables = tuple(
                    name for name in _tri_effective_likelihood_variables(
                        source_light_likelihood_policy, lens_light_likelihood_policy, step,
                        ("source", "convergence", "lens_light") if has_light else ("source", "convergence"),
                    ) if not (lens_light_completely_frozen and name == "lens_light")
                )
                spatial_detail = None
                if not external_lens_light_likelihood and has_light:
                    spatial_detail = (
                        "center_likelihood_only_r%g" % self.update_policy.lens_light_freeze_center_radius_pixels
                        if lens_light_center_update_active
                        else ("complete_latent_freeze" if lens_light_completely_frozen else "inactive")
                    )
                _tri_log_effective_source_likelihood_state(
                    source_light_likelihood_policy, step, effective_mcmc_variables
                )
                _tri_log_effective_lens_likelihood_state(
                    lens_light_likelihood_policy, step, effective_mcmc_variables,
                    spatial_freeze_detail=spatial_detail,
                )
                if step == 0:
                    runtime_checkpoint(operator, "pnpdm.outer0.mcmc.begin", variables=list(effective_mcmc_variables))
                ret = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_joint,
                    x_dict=x_dict,
                    operator=operator,
                    measurement=measurement,
                    rho_dict={"source": rho_1, "convergence": rho_2, **({"lens_light": rho_3} if has_light else {})},
                    ratio=ratio,
                    which=effective_mcmc_variables,
                    record=record,
                    verbose=False,
                    outer_iter=step,
                    update_masks=lens_light_update_masks,
                    frozen_values=lens_light_frozen_values,
                )
                z_src, z_kap, z_light = _tri_unpack_joint_return(ret)
                if step == 0:
                    runtime_checkpoint(operator, "pnpdm.outer0.mcmc.end")
                z_dict = {"source": z_src, "convergence": z_kap}
                if has_light:
                    z_dict["lens_light"] = (
                        frozen_lens_light_state.clone().detach()
                        if lens_light_completely_frozen
                        else z_light
                    )
            elif mode == "source_only":
                if external_source_likelihood:
                    z_src = _tri_external_source_endpoint(operator, x_dict["source"])
                    effective_mcmc_variables = ()
                else:
                    effective_mcmc_variables = ("source",)
                    z_src = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_var,
                        var_name="source", state=x_dict, x=x_dict["source"], operator=operator,
                        measurement=measurement, rho=rho_1, ratio=ratio, record=record, verbose=False, outer_iter=step,
                    )
                z_dict = {"source": z_src, "convergence": gt["convergence"].clone().detach()}
                if has_light:
                    z_dict["lens_light"] = x_dict["lens_light"].clone().detach()
            elif mode in ("lens_only",):
                if has_light:
                    effective_mcmc_variables = tuple(
                        name for name in _tri_effective_likelihood_variables(
                            source_light_likelihood_policy, lens_light_likelihood_policy, step,
                            ("convergence", "lens_light"),
                        ) if not (lens_light_completely_frozen and name == "lens_light")
                    )
                    _tri_log_effective_lens_likelihood_state(
                        lens_light_likelihood_policy, step, effective_mcmc_variables,
                        spatial_freeze_detail=(
                            None if external_lens_light_likelihood else
                            ("center_likelihood_only_r%g" % self.update_policy.lens_light_freeze_center_radius_pixels
                             if lens_light_center_update_active else
                             ("complete_latent_freeze" if lens_light_completely_frozen else "inactive"))
                        ),
                    )
                    ret = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_joint,
                        x_dict=x_dict,
                        operator=operator,
                        measurement=measurement,
                        rho_dict={"convergence": rho_2, "lens_light": rho_3},
                        ratio=ratio,
                        which=effective_mcmc_variables,
                        record=record,
                        verbose=False,
                        outer_iter=step,
                        update_masks=lens_light_update_masks,
                        frozen_values=lens_light_frozen_values,
                    )
                    _, z_kap, z_light = _tri_unpack_joint_return(ret)
                    z_dict = {
                        "source": gt["source"].clone().detach(),
                        "convergence": z_kap,
                        "lens_light": (
                            frozen_lens_light_state.clone().detach()
                            if lens_light_completely_frozen
                            else z_light
                        ),
                    }
                else:
                    effective_mcmc_variables = ("convergence",)
                    z_kap = profiled_call(self, "mcmc_total", self.mcmc_sampler.sample_var,
                        var_name="convergence",
                        state=x_dict,
                        x=x_dict["convergence"],
                        operator=operator,
                        measurement=measurement,
                        rho=rho_2,
                        ratio=ratio,
                        record=record,
                        verbose=False,
                        outer_iter=step,
                    )
                    z_dict = {"source": gt["source"].clone().detach(), "convergence": z_kap}
            else:
                raise ValueError(f"Unknown mode={mode!r}")

            _tri_record_mcmc_activity_and_inactive_diagnostics(
                self.trajectory,
                record=record,
                mode=mode,
                has_light=has_light,
                effective_variables=effective_mcmc_variables,
                reference_state=x_dict,
            )

            if external_source_likelihood:
                z_dict["source"] = _tri_external_source_endpoint(operator, x_dict["source"])
                _tri_set_external_source_amplitude(operator, x_dict["source"])
            if has_light and external_lens_light_likelihood:
                z_dict["lens_light"] = _tri_external_lens_endpoint(operator, x_dict["lens_light"])
                _tri_set_external_lens_amplitude(operator, x_dict["lens_light"])

            _tri_debug_state_minmax(self, "PnPDM/after_mcmc", z_dict, step=step)
            _tri_forward_operator(
                operator,
                z_dict["source"],
                z_dict["convergence"],
                z_dict.get("lens_light", None),
                measurement=measurement,
                update_ab=False,
            )
            amp_state_pre = _tri_amp_state(operator)
            if has_light and not lens_light_frozen and not external_lens_light_likelihood:
                likelihood_amp = amp_state_pre.get("lens_light", None)
                if likelihood_amp is None:
                    raise RuntimeError(
                        "PnP-DM likelihood-side lens-light state is missing its paired amplitude"
                    )
                last_likelihood_lens_light_state = (
                    z_dict["lens_light"].clone().detach()
                )
                last_likelihood_lens_light_amplitude = (
                    likelihood_amp.clone().detach()
                )
            z_components = _tri_forward_components_with_amp_state(
                operator,
                z_dict["source"],
                z_dict["convergence"],
                z_dict.get("lens_light", None),
                amp_state=amp_state_pre,
            )
            y_hat_z = z_components["total"]
            y_hat_source_z = z_components["source"]
            denoised_dict = {}
            denoised_dict["source"] = profiled_call(self, "prior_denoise", edm_src, z_dict["source"], eta_source) if mode in ("joint", "source_only") else z_dict["source"]
            if mode in ("joint", "lens_only"):
                if lens_prior_mode in {"coupled", "hybrid"}:
                    denoise_models = {
                        "coupled_lens": self.edm_coupled_lens,
                    }
                    _tri_copy_semantic_prior_metadata(denoise_models, prior_adapter)
                    if lens_prior_mode == "hybrid":
                        denoise_models["convergence"] = edm_kap
                        denoise_models["lens_light"] = edm_light
                    denoise_adapter = SemanticLensPriorAdapter(
                        lens_prior_mode,
                        denoise_models,
                        hybrid_weights=prior_adapter.hybrid_weights,
                        coupled_input_mode=prior_adapter.coupled_input_mode,
                    )
                    den = profiled_call(
                        self,
                        "prior_denoise",
                        denoise_adapter.denoise_lens,
                        {
                            "convergence": z_dict["convergence"],
                            "lens_light": z_dict["lens_light"],
                        },
                        eta_lens,
                    )
                    denoised_dict["convergence"] = den["convergence"]
                    denoised_dict["lens_light"] = den["lens_light"]
                else:
                    denoised_dict["convergence"] = profiled_call(self, "prior_denoise", edm_kap, z_dict["convergence"], eta_lens)
                    if has_light:
                        denoised_dict["lens_light"] = (
                            frozen_lens_light_state.clone().detach()
                            if lens_light_completely_frozen
                            else profiled_call(self, "prior_denoise", edm_light, z_dict["lens_light"], eta_light)
                        )
            else:
                denoised_dict["convergence"] = z_dict["convergence"]
                if has_light:
                    denoised_dict["lens_light"] = z_dict["lens_light"]
            if lens_light_completely_frozen:
                denoised_dict["lens_light"] = frozen_lens_light_state.clone().detach()
            elif lens_light_center_update_active:
                if self.update_policy.lens_light_center_prior_updates_enabled:
                    denoised_dict["lens_light"] = (
                        self.update_policy.merge_lens_light_center(
                            denoised_dict["lens_light"],
                            frozen_lens_light_state,
                            frozen_lens_light_center_mask,
                        )
                    )
                else:
                    # Likelihood-only center relaxation: bypass the lens-light
                    # denoiser in the active core while retaining the fixed
                    # outer snapshot. This keeps the canonical x state aligned
                    # with the MCMC-refined center rather than hiding the update
                    # only in z.
                    denoised_dict["lens_light"] = z_dict["lens_light"]
            x0hat_dict = self.update_policy.apply_prior_update(z_dict, denoised_dict)
            if lens_light_completely_frozen:
                x0hat_dict["lens_light"] = frozen_lens_light_state.clone().detach()
            elif lens_light_center_update_active:
                x0hat_dict["lens_light"] = self.update_policy.merge_lens_light_center(
                    x0hat_dict["lens_light"],
                    frozen_lens_light_state,
                    frozen_lens_light_center_mask,
                )
            x_dict = {"source": x0hat_dict["source"].clone().detach(), "convergence": x0hat_dict["convergence"].clone().detach()}
            if has_light:
                x_dict["lens_light"] = x0hat_dict["lens_light"].clone().detach()

            _tri_debug_state_minmax(self, "PnPDM/after_prior", x0hat_dict, step=step)
            if step == 0:
                runtime_checkpoint(operator, "pnpdm.outer0.prior.complete")
            # Preserve the existing PnP-DM behavior: the denoised state is
            # forwarded with amplitude fitting enabled, and that fitted state is
            # carried to the next iteration.
            y_hat_x = _tri_forward_operator(
                operator,
                x0hat_dict["source"],
                x0hat_dict["convergence"],
                x0hat_dict.get("lens_light", None),
                measurement=measurement,
                **kwargs,
            )
            if step == 0:
                runtime_checkpoint(operator, "pnpdm.outer0.forward.complete")
            amp_state_post = _tri_amp_state(operator)
            x_components = _tri_forward_components_with_amp_state(
                operator,
                x0hat_dict["source"],
                x0hat_dict["convergence"],
                x0hat_dict.get("lens_light", None),
                amp_state=amp_state_post,
            )
            y_hat_x = x_components["total"]
            y_hat_source_x = x_components["source"]
            chi2_z = nvalid_z = chi2pv_z = None
            chi2_x = nvalid_x = chi2pv_x = None
            if record:
                chi2_z, nvalid_z, chi2pv_z = _tri_measurement_chi2(
                    operator, y_hat_z, measurement
                )
                chi2_x, nvalid_x, chi2pv_x = _tri_measurement_chi2(
                    operator, y_hat_x, measurement
                )

            x0hat_metric_dict = _tri_validate_semantic_state(x0hat_dict)
            z_metric_dict = _tri_validate_semantic_state(z_dict)
            gt_metric = _tri_validate_semantic_state(gt)

            x_metrics, z_metrics, y_metrics = {}, {}, {}
            if (record or verbose) and evaluator is not None and gt_metric is not None:
                if mode in ("joint", "source_only"):
                    source_x_metric = self.inv_source_transform(x0hat_metric_dict["source"])
                    source_z_metric = self.inv_source_transform(z_metric_dict["source"])
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.x_source",
                        evaluator,
                        gt_metric["source"],
                        measurement,
                        source_x_metric,
                    )
                    if value is not None:
                        x_metrics["source"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.z_source",
                        evaluator,
                        gt_metric["source"],
                        measurement,
                        source_z_metric,
                    )
                    if value is not None:
                        z_metrics["source"] = value
                if mode in ("joint", "lens_only"):
                    kappa_x_metric = self.inv_convergence_transform(
                        x0hat_metric_dict["convergence"]
                    )
                    kappa_z_metric = self.inv_convergence_transform(
                        z_metric_dict["convergence"]
                    )
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.x_convergence",
                        evaluator,
                        gt_metric["convergence"],
                        measurement,
                        kappa_x_metric,
                        conv=True,
                    )
                    if value is not None:
                        x_metrics["convergence"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.z_convergence",
                        evaluator,
                        gt_metric["convergence"],
                        measurement,
                        kappa_z_metric,
                        conv=True,
                    )
                    if value is not None:
                        z_metrics["convergence"] = value
                if ("lens_light" in x0hat_metric_dict) and (gt_metric.get("lens_light") is not None):
                    light_x_metric = _tri_scale_branch_for_metrics(
                        operator,
                        "lens_light",
                        self.inv_lens_light_transform(x0hat_metric_dict["lens_light"]),
                    )
                    light_z_metric = _tri_scale_branch_for_metrics(
                        operator,
                        "lens_light",
                        self.inv_lens_light_transform(z_metric_dict["lens_light"]),
                    )
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.x_lens_light",
                        evaluator,
                        gt_metric["lens_light"],
                        measurement,
                        light_x_metric,
                    )
                    if value is not None:
                        x_metrics["lens_light"] = value
                    value = _evaluate_nonfatal(
                        self,
                        "pnpdm_evaluator.z_lens_light",
                        evaluator,
                        gt_metric["lens_light"],
                        measurement,
                        light_z_metric,
                    )
                    if value is not None:
                        z_metrics["lens_light"] = value
                value = _evaluate_nonfatal(
                    self,
                    "pnpdm_evaluator.y",
                    evaluator,
                    gt_metric["y"],
                    measurement,
                    y_hat_x,
                )
                if value is not None:
                    y_metrics = value

            if verbose and hasattr(iters, "set_postfix"):
                main = getattr(evaluator, "main_eval_fn_name", "psnr") if evaluator is not None else None
                range_state = {
                    "source_x_model": x0hat_metric_dict.get("source", None),
                    "source_x_phys": self.inv_source_transform(x0hat_metric_dict["source"]) if (mode in ("joint", "source_only") and "source" in x0hat_metric_dict) else None,
                    "source_z_model": z_metric_dict.get("source", None),
                    "source_z_phys": self.inv_source_transform(z_metric_dict["source"]) if (mode in ("joint", "source_only") and "source" in z_metric_dict) else None,
                    "lens_light_x_model": x0hat_metric_dict.get("lens_light", None),
                    "lens_light_x_phys": self.inv_lens_light_transform(x0hat_metric_dict["lens_light"]) if "lens_light" in x0hat_metric_dict else None,
                    "lens_light_z_model": z_metric_dict.get("lens_light", None),
                    "lens_light_z_phys": self.inv_lens_light_transform(z_metric_dict["lens_light"]) if "lens_light" in z_metric_dict else None,
                }
                postfix = _tri_add_runtime_diagnostics_to_postfix(
                    {},
                    x_metrics,
                    main_metric=main,
                    metric_prefix="x",
                    operator=operator,
                    y_metrics=y_metrics,
                    state_for_range=range_state,
                )
                if postfix:
                    iters.set_postfix(postfix, refresh=False)

            if record:
                self._record_pnp_tri_step(
                    z_dict=_tri_validate_semantic_state(z_dict),
                    x_dict=_tri_validate_semantic_state(x0hat_dict),
                    y_hat_z=y_hat_z,
                    y_hat_x=y_hat_x,
                    y_hat_source_z=y_hat_source_z,
                    y_hat_source_x=y_hat_source_x,
                    rho_source=rho_1,
                    rho_conv=rho_2,
                    rho_light=rho_3,
                    x_metrics=x_metrics,
                    z_metrics=z_metrics,
                    y_metrics=y_metrics,
                    chi2_z=chi2_z,
                    nvalid_z=nvalid_z,
                    chi2_per_valid_z=chi2pv_z,
                    chi2_x=chi2_x,
                    nvalid_x=nvalid_x,
                    chi2_per_valid_x=chi2pv_x,
                    amp_state_pre=amp_state_pre,
                    amp_state_post=amp_state_post,
                    mode=mode,
                    operator=operator,
                    lens_light_frozen=lens_light_frozen,
                    lens_light_center_update_active=lens_light_center_update_active,
                    source_likelihood_external=external_source_likelihood,
                    source_prior_state=source_prior_state_for_record,
                    lens_light_likelihood_external=external_lens_light_likelihood,
                    lens_light_prior_state=lens_light_prior_state_for_record,
                    coupled_prior_lens_input_active=_tri_coupled_input_active_value(pnp_coupled_input_mode),
                )
        _tri_set_runtime_frozen_amplitudes(operator, None)
        return x_dict

    def _record_pnp_tri_step(
        self,
        z_dict,
        x_dict,
        y_hat_z,
        y_hat_x,
        y_hat_source_z,
        y_hat_source_x,
        rho_source,
        rho_conv,
        rho_light,
        x_metrics,
        z_metrics,
        y_metrics=None,
        *,
        chi2_z=None,
        nvalid_z=None,
        chi2_per_valid_z=None,
        chi2_x=None,
        nvalid_x=None,
        chi2_per_valid_x=None,
        amp_state_pre=None,
        amp_state_post=None,
        mode="joint",
        operator=None,
        lens_light_frozen=False,
        lens_light_center_update_active=False,
        source_likelihood_external=None,
        source_prior_state=None,
        lens_light_likelihood_external=None,
        lens_light_prior_state=None,
        coupled_prior_lens_input_active=None,
    ):
        z_dict = _tri_validate_semantic_state(z_dict)
        x_dict = _tri_validate_semantic_state(x_dict)
        if self.gt is not None:
            self.gt = _tri_validate_semantic_state(self.gt)
        tr = self.trajectory
        if mode in ("joint", "source_only"):
            tr.add_tensor("z_source", z_dict["source"])
            tr.add_tensor("x0hat_source", x_dict["source"])
            if source_prior_state is None:
                raise RuntimeError("PnP-DM source trajectory requires the entering prior-side x state")
            tr.add_tensor("x_source", source_prior_state)
        if mode in ("joint", "lens_only"):
            tr.add_tensor("z_kappa", z_dict["convergence"])
            tr.add_tensor("x0hat_kappa", x_dict["convergence"])
        if _tri_has_light_state(z_dict):
            tr.add_tensor("z_lens_light", z_dict["lens_light"])
            tr.add_tensor("x0hat_lens_light", x_dict["lens_light"])
            if lens_light_prior_state is None:
                raise RuntimeError("PnP-DM lens-light trajectory requires the entering prior-side x state")
            tr.add_tensor("x_lens_light", lens_light_prior_state)
        tr.add_tensor("z", _tri_cat_width(z_dict.get("source"), z_dict.get("convergence"), z_dict.get("lens_light")))
        tr.add_tensor("x0hat", _tri_cat_width(x_dict.get("source"), x_dict.get("convergence"), x_dict.get("lens_light")))
        tr.add_tensor("y_hat_z", y_hat_z)
        tr.add_tensor("y_hat_x", y_hat_x)
        tr.add_tensor("y_hat", y_hat_x)
        tr.add_tensor("y_hat_source_only_z", y_hat_source_z)
        tr.add_tensor("y_hat_source_only_x", y_hat_source_x)
        tr.add_tensor("y_hat_source_only", y_hat_source_x)

        if mode in ("joint", "source_only"):
            source_x0hat = self.inv_source_transform(x_dict["source"])
            source_z = self.inv_source_transform(z_dict["source"])
            tr.add_tensor(
                "r_half_x0hat_source",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_x0hat_source",
                    source_x0hat,
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.source_pixel_scale,
                ),
            )
            tr.add_tensor(
                "r_half_z_source",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_z_source",
                    source_z,
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.source_pixel_scale,
                ),
            )
        if self.gt is not None and self.gt.get("source") is not None:
            tr.add_tensor(
                "r_half_gt_source",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_gt_source",
                    self.gt["source"],
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.source_pixel_scale,
                ),
            )
        if _tri_has_light_state(z_dict):
            lens_light_x0hat = self.inv_lens_light_transform(x_dict["lens_light"])
            lens_light_z = self.inv_lens_light_transform(z_dict["lens_light"])
            tr.add_tensor(
                "r_half_x0hat_lens_light",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_x0hat_lens_light",
                    lens_light_x0hat,
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.lens_light_pixel_scale,
                ),
            )
            tr.add_tensor(
                "r_half_z_lens_light",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_z_lens_light",
                    lens_light_z,
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.lens_light_pixel_scale,
                ),
            )
        if self.gt is not None and self.gt.get("lens_light") is not None:
            tr.add_tensor(
                "r_half_gt_lens_light",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_gt_lens_light",
                    self.gt["lens_light"],
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.lens_light_pixel_scale,
                ),
            )
        if mode in ("joint", "lens_only"):
            kappa_x0hat = self.inv_convergence_transform(x_dict["convergence"])
            kappa_z = self.inv_convergence_transform(z_dict["convergence"])
            tr.add_tensor(
                "thetaE_x0hat_kappa",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "thetaE_x0hat_kappa",
                    kappa_x0hat,
                    metric_fn=self._thetaE_from_kappa,
                    pixel_scale=self.kappa_pixel_scale,
                ),
            )
            tr.add_tensor(
                "thetaE_z_kappa",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "thetaE_z_kappa",
                    kappa_z,
                    metric_fn=self._thetaE_from_kappa,
                    pixel_scale=self.kappa_pixel_scale,
                ),
            )
        if self.gt is not None and self.gt.get("convergence") is not None:
            tr.add_tensor(
                "thetaE_gt_kappa",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "thetaE_gt_kappa",
                    self.gt["convergence"],
                    metric_fn=self._thetaE_from_kappa,
                    pixel_scale=self.kappa_pixel_scale,
                ),
            )

        tr.add_value("rho_source", float(rho_source))
        tr.add_value("rho_convergence", float(rho_conv))
        if rho_light is not None:
            tr.add_value("rho_lens_light", float(rho_light))
        if coupled_prior_lens_input_active is not None:
            tr.add_value("coupled_prior_lens_input_active", float(coupled_prior_lens_input_active))
        tr.add_value("lens_light_frozen", 1.0 if lens_light_frozen else 0.0)
        tr.add_value(
            "lens_light_center_update_active",
            1.0 if lens_light_center_update_active else 0.0,
        )
        if source_likelihood_external is None:
            raise RuntimeError(
                "PnP-DM trajectory recording requires explicit source_likelihood_external state"
            )
        tr.add_value(
            "source_likelihood_external",
            1.0 if source_likelihood_external else 0.0,
        )
        if source_likelihood_external:
            external_target = _tri_external_source_endpoint(operator, z_dict["source"])
            _tri_record_external_endpoint_convergence_metrics(
                tr,
                prior_state=source_prior_state,
                endpoint_state=z_dict["source"],
                external_target=external_target,
                prefix="source",
            )

        if lens_light_likelihood_external is None:
            raise RuntimeError(
                "PnP-DM trajectory recording requires explicit "
                "lens_light_likelihood_external state"
            )
        tr.add_value(
            "lens_light_likelihood_external",
            1.0 if lens_light_likelihood_external else 0.0,
        )
        if lens_light_likelihood_external and _tri_has_light_state(z_dict):
            external_target = _tri_external_lens_endpoint(operator, z_dict["lens_light"])
            _tri_record_external_endpoint_convergence_metrics(
                tr,
                prior_state=lens_light_prior_state,
                endpoint_state=z_dict["lens_light"],
                external_target=external_target,
                prefix="lens_light",
            )

        def _flatten(prefix_dict, label):
            flat = {}
            for var, metrics in prefix_dict.items():
                for name, val in metrics.items():
                    key = f"{label}_{name}_{_tri_metric_name_for_var(var)}"
                    flat[key] = val
            return flat
        for k, v in _flatten(x_metrics, "x0hat").items():
            tr.add_value(k, v)
        for k, v in _flatten(z_metrics, "z").items():
            tr.add_value(k, v)
        if isinstance(y_metrics, dict):
            for name, val in y_metrics.items():
                tr.add_value(f"y_{name}", val)
        for name, value in (
            ("chi2_z", chi2_z),
            ("nvalid_z", nvalid_z),
            ("chi2_per_valid_z", chi2_per_valid_z),
            ("chi2_x", chi2_x),
            ("nvalid_x", nvalid_x),
            ("chi2_per_valid_x", chi2_per_valid_x),
        ):
            if value is None:
                continue
            value_t = value.detach() if torch.is_tensor(value) else torch.as_tensor(value)
            if value_t.ndim > 0 and value_t.numel() > 1:
                tr.add_tensor(name, value_t)
            else:
                tr.add_value(name, float(value_t.reshape(-1)[0].item()))
        _tri_add_named_amp_state_to_traj(tr, "amp_pre", amp_state_pre)
        _tri_add_named_amp_state_to_traj(tr, "amp_post", amp_state_post)
        _add_amplitude_state_to_trajectory(tr, operator)
        _tri_add_component_diagnostics_to_traj(tr, operator, x_dict, getattr(self, "_component_diag_measurement", None))
        required = [
            "y_hat_z",
            "y_hat_x",
            "y_hat_source_only_z",
            "y_hat_source_only_x",
            "chi2_z",
            "nvalid_z",
            "chi2_x",
            "nvalid_x",
            "amp_pre_a",
            "amp_post_a",
        ]
        if _tri_has_light_state(x_dict):
            required.extend(["amp_pre_b", "amp_post_b"])
        tr.validate_time_alignment(required, group_name="PnP-DM trajectory")

    def get_start_two_var(self, batch_size, model):
        return _tri_get_start_two_var_for_lens_prior(self, batch_size, model)

    def sample(self, model, *args, **kwargs):
        if args:
            if len(args) >= 1:
                kwargs.setdefault("operator", args[0])
            if len(args) >= 2:
                kwargs.setdefault("measurement", args[1])
            if len(args) > 2:
                raise TypeError("StrongLensingPnPDM.sample accepts at most model, operator, measurement as positional arguments")
        return _sl_sample_with_mode_and_conditioning(self, model, **kwargs)


class StrongLensingDPS(_StrongLensingDPSBase):
    def __init__(
        self,
        *,
        dps_annealing_scheduler_config,
        dps_diffusion_scheduler_config,
        dps_annealing_scheduler_source_config=None,
        dps_annealing_scheduler_convergence_config=None,
        dps_annealing_scheduler_lens_light_config=None,
        dps_diffusion_scheduler_source_config=None,
        dps_diffusion_scheduler_convergence_config=None,
        dps_diffusion_scheduler_lens_light_config=None,
        debug_minmax_ranges=None,
        debug_minmax_every=None,
        debug_minmax_physical=None,
        **kwargs,
    ):
        super().__init__(
            dps_annealing_scheduler_config=dps_annealing_scheduler_config,
            dps_diffusion_scheduler_config=dps_diffusion_scheduler_config,
            dps_annealing_scheduler_source_config=dps_annealing_scheduler_source_config,
            dps_annealing_scheduler_convergence_config=dps_annealing_scheduler_convergence_config,
            dps_diffusion_scheduler_source_config=dps_diffusion_scheduler_source_config,
            dps_diffusion_scheduler_convergence_config=dps_diffusion_scheduler_convergence_config,
            **kwargs,
        )
        _tri_configure_minmax_debug(
            self,
            None,
            debug_minmax_ranges=debug_minmax_ranges,
            debug_minmax_every=debug_minmax_every,
            debug_minmax_physical=debug_minmax_physical,
        )
        self.guidance_light_cfg = dps_annealing_scheduler_lens_light_config or self.guidance_conv_cfg
        self.diff_light_cfg = dps_diffusion_scheduler_lens_light_config or self.diff_conv_cfg
        self.diff_light = self._build_diffusion_from_dps_config(self.diff_light_cfg)
        if self.diff_light.num_timesteps != self.num_steps:
            raise ValueError(f"Lens-light diffusion must share num_timesteps={self.num_steps}, got {self.diff_light.num_timesteps}.")
        self.inv_lens_light_transform = None


    def _select_model(self, model, var_name):
        return _tri_select_model_for_lens_prior(self, model, var_name)

    def get_start_two_var(self, batch_size, model):
        return _tri_get_start_two_var_for_lens_prior(self, batch_size, model)

    @torch.no_grad()
    def _sample_impl(
        self,
        model,
        operator: nn.Module,
        measurement: torch.Tensor,
        *,
        x_start: torch.Tensor = None,
        x_source: torch.Tensor = None,
        x_kappa: torch.Tensor = None,
        x_lens_light: torch.Tensor = None,
        evaluator=None,
        record: bool = False,
        verbose: bool = False,
        mode: str = "joint",
        gt: dict = None,
        inv_source_transform=None,
        inv_convergence_transform=None,
        inv_lens_light_transform=None,
        log_interval: int = 10,
        **kwargs,
    ):
        if record:
            self.trajectory = _make_recorded_trajectory(kwargs)
        self.gt = gt
        self._component_diag_measurement = measurement
        self.inv_source_transform = inv_source_transform or (lambda z: z)
        self.inv_convergence_transform = inv_convergence_transform or (lambda z: z)
        self.inv_lens_light_transform = inv_lens_light_transform or (lambda z: z)
        initial_amplitude_state = kwargs.pop("initial_amplitude_state", None)
        reset_amp_cache = bool(kwargs.pop("reset_amp_cache", True))
        if hasattr(operator, "set_amplitude_stage"):
            operator.set_amplitude_stage("dps", total_steps=getattr(self, "num_steps", None))
        if hasattr(operator, "set_amp_observation"):
            operator.set_amp_observation(measurement, reset_cached=reset_amp_cache)
        if initial_amplitude_state is not None:
            if not hasattr(operator, "set_amplitude_state"):
                raise RuntimeError("Operator does not support explicit amplitude-state initialization")
            operator.set_amplitude_state(initial_amplitude_state, strict=True)

        if x_source is None and x_kappa is None and x_lens_light is None:
            if x_start is None:
                raise ValueError("StrongLensingDPS: provide x_source/x_kappa/x_lens_light (or x_start).")
            if gt is None or gt.get("convergence") is None:
                raise ValueError("x_start-only path requires gt['convergence'].")
            x_source = x_start
            x_kappa = gt["convergence"]

        lens_prior_mode = normalize_lens_prior_mode(
            kwargs.get("lens_prior_mode", None)
            or (model.get("_lens_prior_mode", "separate") if isinstance(model, dict) else "separate")
        )
        has_light = lens_light_present(lens_prior_mode)
        if has_light and x_lens_light is None and x_kappa is not None:
            x_lens_light = torch.zeros_like(x_kappa[:, 0:1] if x_kappa.ndim >= 4 else x_kappa)
        if not has_light:
            x_lens_light = None
        prior_adapter = SemanticLensPriorAdapter(lens_prior_mode, model if isinstance(model, dict) else {})
        mode = _sl_normalize_mode(mode)
        if mode == "source_only":
            if gt is None or gt.get("convergence") is None:
                raise ValueError("gt['convergence'] must be provided for source_only.")
            xt_dict = {"source": x_source.clone().detach(), "convergence": gt["convergence"].clone().detach()}
            if has_light:
                fixed_light = gt.get("lens_light", x_lens_light)
                if fixed_light is None:
                    raise ValueError("Need gt['lens_light'] or x_lens_light when source_only uses lens light.")
                xt_dict["lens_light"] = fixed_light.clone().detach()
        elif _sl_is_lens_mode(mode):
            if gt is None or gt.get("source") is None:
                raise ValueError("gt['source'] must be provided for lens-only mode.")
            xt_dict = {"source": gt["source"].clone().detach(), "convergence": x_kappa.clone().detach()}
            if has_light:
                if x_lens_light is None:
                    fixed_light = gt.get("lens_light", None)
                    if fixed_light is None:
                        raise ValueError("Need x_lens_light or gt['lens_light'] when lens-only uses lens light.")
                    x_lens_light = fixed_light
                xt_dict["lens_light"] = x_lens_light.clone().detach()
        else:
            xt_dict = {"source": x_source.clone().detach(), "convergence": x_kappa.clone().detach()}
            if has_light:
                xt_dict["lens_light"] = x_lens_light.clone().detach()

        x_dict = {"source": xt_dict["source"].clone().detach(), "convergence": xt_dict["convergence"].clone().detach()}
        if has_light:
            x_dict["lens_light"] = xt_dict["lens_light"].clone().detach()

        diff_src, diff_kap = self.diff_source, self.diff_conv
        diff_light = self.diff_light if has_light else None
        self.kappa_pixel_scale = operator.kappa_pixel_scale
        self.source_pixel_scale = operator.source_pixel_scale
        self.lens_light_pixel_scale = operator.lens_light_pixel_scale

        B = xt_dict["source"].shape[0]
        device = xt_dict["source"].device
        def _guidance_params(cfg):
            return dict(
                scale_start=float(self._cfg_get(cfg, "scale_start", 0.0)),
                scale_end=float(self._cfg_get(cfg, "scale_end", 0.0)),
                schedule=self._cfg_get(cfg, "schedule", "linear"),
                t_bar=float(self._cfg_get(cfg, "t_bar", 500.0)),
                sigma_t=float(self._cfg_get(cfg, "sigma_t", 20.0)),
            )
        g_src_cfg = _guidance_params(self.guidance_source_cfg)
        g_kap_cfg = _guidance_params(self.guidance_conv_cfg)
        g_light_cfg = _guidance_params(self.guidance_light_cfg) if has_light else None

        steps = list(range(self.num_steps))[::-1]
        iters = progress(steps) if verbose else steps
        num_steps = len(steps)
        if log_interval is None or log_interval <= 0:
            log_interval = 1

        for step_idx, step in enumerate(iters):
            _tri_debug_state_minmax(self, "DPS/start_xt", xt_dict, step=step_idx)
            t = torch.full((B,), step, device=device, dtype=torch.long)
            with torch.enable_grad():
                dps_out = operator.dps_gradient(
                    model=model,
                    diff_source=diff_src,
                    diff_conv=diff_kap,
                    diff_light=diff_light,
                    xt_source=xt_dict["source"],
                    xt_kappa=xt_dict["convergence"],
                    xt_lens_light=xt_dict.get("lens_light", None),
                    t=t,
                    y=measurement,
                    mode=mode,
                    verbose=False,
                    return_loss=False,
                )
            grad_src_prev = dps_out.get("grad_source", None)
            grad_kap_prev = dps_out.get("grad_convergence", None)
            grad_light_prev = dps_out.get("grad_lens_light", None)
            x0hat_src = dps_out.get("x0hat_source", xt_dict["source"])
            x0hat_kap = dps_out.get("x0hat_convergence", xt_dict["convergence"])
            x0hat_light = dps_out.get("x0hat_lens_light", xt_dict.get("lens_light", None))
            mean_s = dps_out.get("mean_source", xt_dict["source"]).detach()
            log_var_s = dps_out.get("logvar_source", torch.zeros_like(xt_dict["source"])).detach()
            mean_k = dps_out.get("mean_convergence", xt_dict["convergence"]).detach()
            log_var_k = dps_out.get("logvar_convergence", torch.zeros_like(xt_dict["convergence"])).detach()
            if has_light:
                mean_l = dps_out.get("mean_lens_light", xt_dict["lens_light"]).detach()
                log_var_l = dps_out.get("logvar_lens_light", torch.zeros_like(xt_dict["lens_light"])).detach()
            if grad_src_prev is not None: grad_src_prev = grad_src_prev.detach()
            if grad_kap_prev is not None: grad_kap_prev = grad_kap_prev.detach()
            if grad_light_prev is not None: grad_light_prev = grad_light_prev.detach()

            xt_next = {}
            if mode in ("joint", "source_only"):
                noise_s = torch.randn_like(mean_s)
                x_new_s = mean_s + torch.exp(0.5 * log_var_s) * noise_s if step > 0 else mean_s
                if grad_src_prev is not None:
                    scale_src = diff_src.get_scale(t, g_src_cfg["scale_start"], g_src_cfg["scale_end"], schedule=g_src_cfg["schedule"], t_bar=g_src_cfg["t_bar"], sigma_t=g_src_cfg["sigma_t"])
                    while scale_src.ndim < grad_src_prev.ndim:
                        scale_src = scale_src.view(-1, *([1] * (grad_src_prev.ndim - 1)))
                    x_new_s = x_new_s - scale_src * grad_src_prev
                xt_next["source"] = x_new_s.detach()
            else:
                xt_next["source"] = xt_dict["source"]

            if mode in ("joint", "lens_only"):
                noise_k = torch.randn_like(mean_k)
                x_new_k = mean_k + torch.exp(0.5 * log_var_k) * noise_k if step > 0 else mean_k
                if grad_kap_prev is not None:
                    scale_kap = diff_kap.get_scale(t, g_kap_cfg["scale_start"], g_kap_cfg["scale_end"], schedule=g_kap_cfg["schedule"], t_bar=g_kap_cfg["t_bar"], sigma_t=g_kap_cfg["sigma_t"])
                    while scale_kap.ndim < grad_kap_prev.ndim:
                        scale_kap = scale_kap.view(-1, *([1] * (grad_kap_prev.ndim - 1)))
                    x_new_k = x_new_k - scale_kap * grad_kap_prev
                xt_next["convergence"] = x_new_k.detach()
            else:
                xt_next["convergence"] = xt_dict["convergence"]

            if has_light:
                if mode in ("joint", "lens_only"):

                    noise_l = torch.randn_like(mean_l)
                    x_new_l = mean_l + torch.exp(0.5 * log_var_l) * noise_l if step > 0 else mean_l
                    if grad_light_prev is not None:
                        scale_light = diff_light.get_scale(t, g_light_cfg["scale_start"], g_light_cfg["scale_end"], schedule=g_light_cfg["schedule"], t_bar=g_light_cfg["t_bar"], sigma_t=g_light_cfg["sigma_t"])
                        while scale_light.ndim < grad_light_prev.ndim:
                            scale_light = scale_light.view(-1, *([1] * (grad_light_prev.ndim - 1)))
                        x_new_l = x_new_l - scale_light * grad_light_prev
                    xt_next["lens_light"] = x_new_l.detach()
                else:
                    xt_next["lens_light"] = xt_dict["lens_light"]

            xt_dict = {"source": xt_next["source"], "convergence": xt_next["convergence"]}
            if has_light:
                xt_dict["lens_light"] = xt_next["lens_light"]
            _tri_debug_state_minmax(self, "DPS/after_guidance_update", xt_dict, step=step_idx, include_phys=False)
            x_dict = {"source": x0hat_src.detach(), "convergence": x0hat_kap.detach()}
            if has_light and x0hat_light is not None:
                x_dict["lens_light"] = x0hat_light.detach()

            _tri_debug_state_minmax(self, "DPS/after_prior_x0hat", x_dict, step=step_idx)
            y_hat = _tri_forward_operator(operator, x0hat_src, x0hat_kap, x_dict.get("lens_light", None), measurement=measurement, **kwargs)

            x_metric_dict = _tri_validate_semantic_state(x_dict)
            gt_metric = _tri_validate_semantic_state(gt)
            should_record_step = bool(record) and (
                (step_idx % log_interval == 0) or (step_idx == num_steps - 1)
            )

            x_metrics, y_metrics = {}, {}
            if (should_record_step or verbose) and evaluator is not None and gt_metric is not None:
                if mode in ("joint", "source_only") and gt_metric.get("source") is not None:
                    source_x_metric = self.inv_source_transform(x_metric_dict["source"])
                    value = _evaluate_nonfatal(
                        self,
                        "dps_evaluator.x_source",
                        evaluator,
                        gt_metric["source"],
                        measurement,
                        source_x_metric,
                    )
                    if value is not None:
                        x_metrics["source"] = value
                if mode in ("joint", "lens_only") and gt_metric.get("convergence") is not None:
                    kappa_x_metric = self.inv_convergence_transform(
                        x_metric_dict["convergence"]
                    )
                    value = _evaluate_nonfatal(
                        self,
                        "dps_evaluator.x_convergence",
                        evaluator,
                        gt_metric["convergence"],
                        measurement,
                        kappa_x_metric,
                        conv=True,
                    )
                    if value is not None:
                        x_metrics["convergence"] = value
                if ("lens_light" in x_metric_dict) and (gt_metric.get("lens_light") is not None):
                    light_x_metric = _tri_scale_branch_for_metrics(
                        operator,
                        "lens_light",
                        self.inv_lens_light_transform(x_metric_dict["lens_light"]),
                    )
                    value = _evaluate_nonfatal(
                        self,
                        "dps_evaluator.x_lens_light",
                        evaluator,
                        gt_metric["lens_light"],
                        measurement,
                        light_x_metric,
                    )
                    if value is not None:
                        x_metrics["lens_light"] = value
                value = _evaluate_nonfatal(
                    self,
                    "dps_evaluator.y",
                    evaluator,
                    gt_metric["y"],
                    measurement,
                    y_hat,
                )
                if value is not None:
                    y_metrics = value

            if verbose and hasattr(iters, "set_postfix"):
                main = getattr(evaluator, "main_eval_fn_name", "psnr") if evaluator is not None else None
                range_state = {
                    "source_x_model": x_metric_dict.get("source", None),
                    "source_x_phys": self.inv_source_transform(x_metric_dict["source"]) if (mode in ("joint", "source_only") and "source" in x_metric_dict) else None,
                    "lens_light_x_model": x_metric_dict.get("lens_light", None),
                    "lens_light_x_phys": self.inv_lens_light_transform(x_metric_dict["lens_light"]) if "lens_light" in x_metric_dict else None,
                }
                postfix = _tri_add_runtime_diagnostics_to_postfix(
                    {},
                    x_metrics,
                    main_metric=main,
                    metric_prefix="x",
                    operator=operator,
                    y_metrics=y_metrics,
                    state_for_range=range_state,
                )
                if postfix:
                    iters.set_postfix(postfix, refresh=False)

            if should_record_step:
                self._record_dps_tri_step(
                    xt_dict=_tri_validate_semantic_state(xt_dict), x0hat_dict=_tri_validate_semantic_state(x_dict), y_hat=y_hat.detach(),
                    grad_source=grad_src_prev, grad_convergence=grad_kap_prev, grad_lens_light=grad_light_prev,
                    x_metrics=x_metrics, y_metrics=y_metrics, mode=mode, operator=operator,
                )
        return xt_dict

    def _record_dps_tri_step(self, xt_dict, x0hat_dict, y_hat, grad_source, grad_convergence, grad_lens_light, x_metrics, y_metrics=None, mode="joint", operator=None):
        xt_dict = _tri_validate_semantic_state(xt_dict)
        x0hat_dict = _tri_validate_semantic_state(x0hat_dict)
        if self.gt is not None:
            self.gt = _tri_validate_semantic_state(self.gt)
        tr = self.trajectory
        if mode in ("joint", "source_only"):
            tr.add_tensor("xt_source", xt_dict["source"])
            tr.add_tensor("x0hat_source", x0hat_dict["source"])
        if mode in ("joint", "lens_only"):
            tr.add_tensor("xt_kappa", xt_dict["convergence"])
            tr.add_tensor("x0hat_kappa", x0hat_dict["convergence"])
        if _tri_has_light_state(xt_dict):
            tr.add_tensor("xt_lens_light", xt_dict["lens_light"])
            tr.add_tensor("x0hat_lens_light", x0hat_dict["lens_light"])
        tr.add_tensor("xt", _tri_cat_width(xt_dict.get("source"), xt_dict.get("convergence"), xt_dict.get("lens_light")))
        tr.add_tensor("x0hat", _tri_cat_width(x0hat_dict.get("source"), x0hat_dict.get("convergence"), x0hat_dict.get("lens_light")))
        tr.add_tensor("y_hat", y_hat)
        if mode in ("joint", "source_only") and grad_source is not None:
            tr.add_tensor("source_grad", grad_source)
        if mode in ("joint", "lens_only") and grad_convergence is not None:
            tr.add_tensor("convergence_grad", grad_convergence)
        if _tri_has_light_state(xt_dict) and grad_lens_light is not None:
            tr.add_tensor("lens_light_grad", grad_lens_light)
        if mode in ("joint", "source_only"):
            val = _derive_lensing_scalar_nonfatal(
                self,
                "r_half_x0hat_source",
                self.inv_source_transform(x0hat_dict["source"]),
                metric_fn=self._r_half_from_source,
                pixel_scale=self.source_pixel_scale,
            )
            tr.add_tensor("r_half_x0hat_source", val)
        if self.gt is not None and self.gt.get("source") is not None:
            tr.add_tensor(
                "r_half_gt_source",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_gt_source",
                    self.gt["source"],
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.source_pixel_scale,
                ),
            )
        if _tri_has_light_state(x0hat_dict):
            tr.add_tensor(
                "r_half_x0hat_lens_light",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_x0hat_lens_light",
                    self.inv_lens_light_transform(x0hat_dict["lens_light"]),
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.lens_light_pixel_scale,
                ),
            )
        if self.gt is not None and self.gt.get("lens_light") is not None:
            tr.add_tensor(
                "r_half_gt_lens_light",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "r_half_gt_lens_light",
                    self.gt["lens_light"],
                    metric_fn=self._r_half_from_source,
                    pixel_scale=self.lens_light_pixel_scale,
                ),
            )
        if mode in ("joint", "lens_only"):
            val = _derive_lensing_scalar_nonfatal(
                self,
                "thetaE_x0hat_kappa",
                self.inv_convergence_transform(x0hat_dict["convergence"]),
                metric_fn=self._thetaE_from_kappa,
                pixel_scale=self.kappa_pixel_scale,
            )
            tr.add_tensor("thetaE_x0hat_kappa", val)
        if self.gt is not None and self.gt.get("convergence") is not None:
            tr.add_tensor(
                "thetaE_gt_kappa",
                _derive_lensing_scalar_nonfatal(
                    self,
                    "thetaE_gt_kappa",
                    self.gt["convergence"],
                    metric_fn=self._thetaE_from_kappa,
                    pixel_scale=self.kappa_pixel_scale,
                ),
            )
        def _flatten_x(prefix_dict):
            flat = {}
            for var, metrics in prefix_dict.items():
                for name, val in metrics.items():
                    key = f"x0hat_{name}_{'source' if var == 'source' else ('lens_light' if var == 'lens_light' else 'convergence')}"
                    flat[key] = val
            return flat
        for k, v in _flatten_x(x_metrics).items():
            tr.add_value(k, v)
        if isinstance(y_metrics, dict):
            for name, val in y_metrics.items():
                tr.add_value(f"y_{name}", val)
        _add_amplitude_state_to_trajectory(tr, operator)
        _tri_add_component_diagnostics_to_traj(tr, operator, x0hat_dict, getattr(self, "_component_diag_measurement", None))

    def get_start_two_var(self, batch_size, model):
        return _tri_get_start_two_var_for_lens_prior(self, batch_size, model)

    def sample(self, model, *args, **kwargs):
        if args:
            if len(args) >= 1:
                kwargs.setdefault("operator", args[0])
            if len(args) >= 2:
                kwargs.setdefault("measurement", args[1])
            if len(args) > 2:
                raise TypeError("StrongLensingDPS.sample accepts at most model, operator, measurement as positional arguments")
        return _sl_sample_with_mode_and_conditioning(self, model, **kwargs)



def _tri_select_model_for_lens_prior(self_or_model, model_or_var_name=None, var_name=None):
    """Select a semantic branch model.

    Coupled-prior models are exposed under ``coupled_lens`` and are intentionally
    not returned for semantic ``convergence`` or
    ``lens_light``.  The sampler uses ``SemanticLensPriorAdapter`` for coupled
    and hybrid prior calls.
    """
    if var_name is None:
        model = self_or_model
        var_name = model_or_var_name
    else:
        model = model_or_var_name

    if var_name is None:
        raise TypeError("_select_model requires a variable name, e.g. 'source'.")
    if not isinstance(model, dict):
        return model
    if var_name in model:
        return model[var_name]
    if var_name == "coupled_lens" and "coupled_lens" in model:
        return model["coupled_lens"]
    raise KeyError(
        f"Model dict has no semantic branch {var_name!r}. Available: {list(model.keys())}. "
        "Coupled lens priors must be called through SemanticLensPriorAdapter."
    )


def _tri_direct_source_prior_view(owner, model):
    """Return the source prior view for direct semantic-source sampler calls.

    Most coupled/hybrid prior operations go through ``SemanticLensPriorAdapter``,
    which already owns source-plane flatten/restore semantics.  A few production
    sampler branches (notably the outer DAPS PF-ODE and source-only MCMC path)
    call the source model directly.  Those branches must use the same independent
    one-channel prior on every semantic source plane without changing the raw
    model stored in ``model['source']``; keeping the raw model is important for
    adapter-built PF-ODE/PnP callables, which apply their own source-plane view.
    """
    base = owner._select_model(model, "source")
    plane_count = model.get("_source_plane_count", None) if isinstance(model, dict) else None
    return wrap_independent_source_plane_prior(base, plane_count)


def _tri_get_start_two_var_for_lens_prior(self, batch_size, model):
    """Draw semantic starts for all lens-prior modes.

    Coupled/hybrid modes create independent one-channel starts for convergence
    and lens_light.  No packed [kappa,lens_light] tensor is stored in the MCMC
    state.
    """
    if isinstance(model, dict):
        m_s = model["source"]
        dev = next(m_s.parameters()).device
        in_shape_s = tuple(m_s.get_in_shape())
        source_plane_count = model.get("_source_plane_count", None)
        if source_plane_count is not None:
            if len(in_shape_s) < 3 or int(in_shape_s[0]) != 1:
                raise ValueError(
                    f"source-plane inference requires a one-channel source prior shape, got {in_shape_s}"
                )
            in_shape_s = (int(source_plane_count), *in_shape_s[1:])
        lens_prior_mode = normalize_lens_prior_mode(model.get("_lens_prior_mode", "separate"))

        if lens_prior_mode == "coupled":
            m_lens = model.get("coupled_lens", None)
            if m_lens is None:
                raise KeyError("coupled mode requires model['coupled_lens'].")
            in_shape_lens = tuple(m_lens.get_in_shape())
            if len(in_shape_lens) < 3 or int(in_shape_lens[0]) < 2:
                raise ValueError(f"Coupled lens prior input shape must be [1+C,H,W], got {in_shape_lens}.")
            in_shape_k = (1, *in_shape_lens[1:])
            in_shape_l = (int(in_shape_lens[0]) - 1, *in_shape_lens[1:])
        else:
            m_k = model.get("convergence", None)
            if m_k is None:
                raise KeyError("Semantic start generation requires a convergence model outside pure coupled mode.")
            in_shape_k = m_k.get_in_shape()
            if lens_light_present(lens_prior_mode):
                if "lens_light" in model:
                    in_shape_l = model["lens_light"].get_in_shape()
                elif "coupled_lens" in model:
                    in_shape_lens = tuple(model["coupled_lens"].get_in_shape())
                    if len(in_shape_lens) < 3 or int(in_shape_lens[0]) < 2:
                        raise ValueError(f"Coupled lens prior input shape must be [1+C,H,W], got {in_shape_lens}.")
                    in_shape_l = (int(in_shape_lens[0]) - 1, *in_shape_lens[1:])
                else:
                    in_shape_l = None
            else:
                in_shape_l = None
    else:
        dev = next(model.parameters()).device
        in_shape_s = in_shape_k = model.get_in_shape()
        in_shape_l = None

    prior_sigma = 1.0
    sched = getattr(self, "annealing_scheduler", None)
    if sched is not None and hasattr(sched, "get_prior_sigma"):
        prior_sigma = float(sched.get_prior_sigma())

    out = {
        "source": torch.randn(batch_size, *in_shape_s, device=dev) * prior_sigma,
        "convergence": torch.randn(batch_size, *in_shape_k, device=dev) * prior_sigma,
    }
    if in_shape_l is not None:
        out["lens_light"] = torch.randn(batch_size, *in_shape_l, device=dev) * prior_sigma
    return out



def get_sampler(**kwargs):
    def _cfg_get(cfg, key, default=None):
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        try:
            return cfg.get(key, default)
        except Exception:
            return getattr(cfg, key, default)

    def _build_pnpdm_per_var_diff_cfg(global_cfg, per_cfg):
        if global_cfg is None or per_cfg is None:
            return per_cfg
        mode = _cfg_get(per_cfg, "mode", None)
        common_override = _cfg_get(per_cfg, "common_kwargs", None)
        num_steps = _cfg_get(common_override, "num_steps", None)
        if mode is None and num_steps is None:
            return None
        cfg = copy.deepcopy(global_cfg)
        if mode is not None:
            if isinstance(cfg, dict):
                cfg["mode"] = mode
            else:
                try:
                    cfg["mode"] = mode
                except Exception:
                    setattr(cfg, "mode", mode)
        if num_steps is not None:
            common_cfg = _cfg_get(cfg, "common_kwargs", None)
            if common_cfg is None:
                common_cfg = {}
                if isinstance(cfg, dict):
                    cfg["common_kwargs"] = common_cfg
                else:
                    try:
                        cfg["common_kwargs"] = common_cfg
                    except Exception:
                        setattr(cfg, "common_kwargs", common_cfg)
            if isinstance(common_cfg, dict):
                common_cfg["num_steps"] = num_steps
            else:
                try:
                    common_cfg["num_steps"] = num_steps
                except Exception:
                    setattr(common_cfg, "num_steps", num_steps)
        return cfg

    latent = kwargs.pop("latent")
    sampling_mode = str(kwargs.pop("sampling_mode")).lower()

    annealing_cfg = kwargs.pop("annealing_scheduler_config", None)
    diff_cfg = kwargs.pop("diffusion_scheduler_config", None)
    anneal_src_cfg = kwargs.pop("annealing_scheduler_source_config", None)
    anneal_conv_cfg = kwargs.pop("annealing_scheduler_convergence_config", None)
    anneal_light_cfg = kwargs.pop("annealing_scheduler_lens_light_config", None)
    diff_src_cfg = kwargs.pop("diffusion_scheduler_source_config", None)
    diff_conv_cfg = kwargs.pop("diffusion_scheduler_convergence_config", None)
    diff_light_cfg = kwargs.pop("diffusion_scheduler_lens_light_config", None)

    pnp_anneal_cfg = kwargs.pop("pnpdm_annealing_scheduler_config", None)
    pnp_diff_cfg = kwargs.pop("pnpdm_diffusion_scheduler_config", None)
    pnp_anneal_src = kwargs.pop("pnpdm_annealing_scheduler_source_config", None)
    pnp_anneal_conv = kwargs.pop("pnpdm_annealing_scheduler_convergence_config", None)
    pnp_anneal_light = kwargs.pop("pnpdm_annealing_scheduler_lens_light_config", None)
    pnp_diff_src = kwargs.pop("pnpdm_diffusion_scheduler_source_config", None)
    pnp_diff_conv = kwargs.pop("pnpdm_diffusion_scheduler_convergence_config", None)
    pnp_diff_light = kwargs.pop("pnpdm_diffusion_scheduler_lens_light_config", None)
    pnp_update_cfg = kwargs.pop("pnpdm_update_config", None)
    pnp_diff_src = _build_pnpdm_per_var_diff_cfg(pnp_diff_cfg, pnp_diff_src)
    pnp_diff_conv = _build_pnpdm_per_var_diff_cfg(pnp_diff_cfg, pnp_diff_conv)
    pnp_diff_light = _build_pnpdm_per_var_diff_cfg(pnp_diff_cfg, pnp_diff_light)

    dps_anneal_cfg = kwargs.pop("dps_annealing_scheduler_config", None)
    dps_diff_cfg = kwargs.pop("dps_diffusion_scheduler_config", None)
    dps_anneal_src = kwargs.pop("dps_annealing_scheduler_source_config", None)
    dps_anneal_conv = kwargs.pop("dps_annealing_scheduler_convergence_config", None)
    dps_anneal_light = kwargs.pop("dps_annealing_scheduler_lens_light_config", None)
    dps_diff_src = kwargs.pop("dps_diffusion_scheduler_source_config", None)
    dps_diff_conv = kwargs.pop("dps_diffusion_scheduler_convergence_config", None)
    dps_diff_light = kwargs.pop("dps_diffusion_scheduler_lens_light_config", None)

    mcmc_cfg = kwargs.pop("mcmc_sampler_config", None)
    prior_polish_config = kwargs.pop("prior_polish_config", None)
    coupled_lens_input_config = kwargs.pop("coupled_lens_input_config", None)
    debug_minmax_ranges = kwargs.pop("debug_minmax_ranges", None)
    debug_minmax_every = kwargs.pop("debug_minmax_every", None)
    debug_minmax_physical = kwargs.pop("debug_minmax_physical", None)
    debug_minmax_kwargs = {}
    if debug_minmax_ranges is not None:
        debug_minmax_kwargs["debug_minmax_ranges"] = debug_minmax_ranges
    if debug_minmax_every is not None:
        debug_minmax_kwargs["debug_minmax_every"] = debug_minmax_every
    if debug_minmax_physical is not None:
        debug_minmax_kwargs["debug_minmax_physical"] = debug_minmax_physical

    if latent:
        return LatentDAPS(
            annealing_scheduler_config=annealing_cfg,
            diffusion_scheduler_config=diff_cfg,
            mcmc_sampler_config=mcmc_cfg,
        )

    if sampling_mode == "daps":
        if annealing_cfg is None or diff_cfg is None:
            raise ValueError("StrongLensingDAPS requires annealing_scheduler_config and diffusion_scheduler_config.")
        return StrongLensingDAPS(
            annealing_scheduler_config=annealing_cfg,
            diffusion_scheduler_config=diff_cfg,
            annealing_scheduler_source_config=anneal_src_cfg,
            annealing_scheduler_convergence_config=anneal_conv_cfg,
            annealing_scheduler_lens_light_config=anneal_light_cfg,
            diffusion_scheduler_source_config=diff_src_cfg,
            diffusion_scheduler_convergence_config=diff_conv_cfg,
            diffusion_scheduler_lens_light_config=diff_light_cfg,
            mcmc_sampler_config=mcmc_cfg,
            prior_polish_config=prior_polish_config,
            coupled_lens_input_config=coupled_lens_input_config,
            **debug_minmax_kwargs,
        )

    if sampling_mode == "pnpdm":
        if pnp_anneal_cfg is None or pnp_diff_cfg is None:
            raise ValueError("StrongLensingPnPDM requires pnpdm_annealing_scheduler_config and pnpdm_diffusion_scheduler_config.")
        return StrongLensingPnPDM(
            pnpdm_annealing_scheduler_config=pnp_anneal_cfg,
            pnpdm_diffusion_scheduler_config=pnp_diff_cfg,
            pnpdm_annealing_scheduler_source_config=pnp_anneal_src,
            pnpdm_annealing_scheduler_convergence_config=pnp_anneal_conv,
            pnpdm_annealing_scheduler_lens_light_config=pnp_anneal_light,
            pnpdm_diffusion_scheduler_source_config=pnp_diff_src,
            pnpdm_diffusion_scheduler_convergence_config=pnp_diff_conv,
            pnpdm_diffusion_scheduler_lens_light_config=pnp_diff_light,
            pnpdm_update_config=pnp_update_cfg,
            mcmc_sampler_config=mcmc_cfg,
            coupled_lens_input_config=coupled_lens_input_config,
            **debug_minmax_kwargs,
        )

    if sampling_mode == "dps":
        if dps_anneal_cfg is None or dps_diff_cfg is None:
            raise ValueError("StrongLensingDPS requires dps_annealing_scheduler_config and dps_diffusion_scheduler_config.")
        return StrongLensingDPS(
            dps_annealing_scheduler_config=dps_anneal_cfg,
            dps_diffusion_scheduler_config=dps_diff_cfg,
            dps_annealing_scheduler_source_config=dps_anneal_src,
            dps_annealing_scheduler_convergence_config=dps_anneal_conv,
            dps_annealing_scheduler_lens_light_config=dps_anneal_light,
            dps_diffusion_scheduler_source_config=dps_diff_src,
            dps_diffusion_scheduler_convergence_config=dps_diff_conv,
            dps_diffusion_scheduler_lens_light_config=dps_diff_light,
            **debug_minmax_kwargs,
        )

    if sampling_mode == "both":
        if not isinstance(mcmc_cfg, (list, tuple)) or len(mcmc_cfg) != 2:
            raise ValueError("When sampling_mode='both', mcmc_sampler_config must be a 2-tuple/list.")
        cfg_daps, cfg_pnpdm = mcmc_cfg
        if annealing_cfg is None or diff_cfg is None:
            raise ValueError("When sampling_mode='both', the DAPS part needs annealing_scheduler_config and diffusion_scheduler_config.")
        if pnp_anneal_cfg is None or pnp_diff_cfg is None:
            raise ValueError("When sampling_mode='both', the PnPDM part needs pnpdm_annealing_scheduler_config and pnpdm_diffusion_scheduler_config.")
        daps_sampler = StrongLensingDAPS(
            annealing_scheduler_config=annealing_cfg,
            diffusion_scheduler_config=diff_cfg,
            annealing_scheduler_source_config=anneal_src_cfg,
            annealing_scheduler_convergence_config=anneal_conv_cfg,
            annealing_scheduler_lens_light_config=anneal_light_cfg,
            diffusion_scheduler_source_config=diff_src_cfg,
            diffusion_scheduler_convergence_config=diff_conv_cfg,
            diffusion_scheduler_lens_light_config=diff_light_cfg,
            mcmc_sampler_config=cfg_daps,
            prior_polish_config=prior_polish_config,
            coupled_lens_input_config=coupled_lens_input_config,
            **debug_minmax_kwargs,
        )
        pnp_sampler = StrongLensingPnPDM(
            pnpdm_annealing_scheduler_config=pnp_anneal_cfg,
            pnpdm_diffusion_scheduler_config=pnp_diff_cfg,
            pnpdm_annealing_scheduler_source_config=pnp_anneal_src,
            pnpdm_annealing_scheduler_convergence_config=pnp_anneal_conv,
            pnpdm_annealing_scheduler_lens_light_config=pnp_anneal_light,
            pnpdm_diffusion_scheduler_source_config=pnp_diff_src,
            pnpdm_diffusion_scheduler_convergence_config=pnp_diff_conv,
            pnpdm_diffusion_scheduler_lens_light_config=pnp_diff_light,
            pnpdm_update_config=pnp_update_cfg,
            mcmc_sampler_config=cfg_pnpdm,
            coupled_lens_input_config=coupled_lens_input_config,
            **debug_minmax_kwargs,
        )
        return daps_sampler, pnp_sampler

    raise ValueError(f"Unknown sampling_mode mode: {sampling_mode!r}")


# ============================================================================
# Semantic prior-mode support
# ============================================================================

def _sl_apply_model_conditioning(model, model_conditioning):
    if model_conditioning is None or not isinstance(model, dict):
        return
    for key, submodel in model.items():
        if str(key).startswith("_"):
            continue
        if hasattr(submodel, 'clear_default_conditioning'):
            submodel.clear_default_conditioning()
        cond = model_conditioning.get(key, None) if isinstance(model_conditioning, dict) else None
        if cond and hasattr(submodel, 'set_default_conditioning'):
            submodel.set_default_conditioning(**cond)


def _sl_clear_model_conditioning(model):
    if not isinstance(model, dict):
        return
    for key, submodel in model.items():
        if str(key).startswith("_"):
            continue
        if hasattr(submodel, 'clear_default_conditioning'):
            submodel.clear_default_conditioning()


def _sl_sample_with_mode_and_conditioning(self, model, *, x_start=None, x_source=None, x_kappa=None, x_lens_light=None, gt=None, _orig=None, **kwargs):
    if _orig is None:
        _orig = type(self)._sample_impl
    model_conditioning = kwargs.pop('model_conditioning', None)
    lens_prior_mode = normalize_lens_prior_mode(kwargs.get('lens_prior_mode', None) or (model.get('_lens_prior_mode', 'separate') if isinstance(model, dict) else 'separate'))
    kwargs['lens_prior_mode'] = lens_prior_mode
    operator = kwargs.get('operator', None)
    old_operator_mode = getattr(operator, 'lens_prior_mode', None) if operator is not None else None
    had_operator_mode = operator is not None and hasattr(operator, 'lens_prior_mode')

    if operator is not None:
        operator.lens_prior_mode = lens_prior_mode
    _sl_apply_model_conditioning(model, model_conditioning)
    try:
        return _orig(
            self,
            model=model,
            x_start=x_start,
            x_source=x_source,
            x_kappa=x_kappa,
            x_lens_light=x_lens_light,
            gt=gt,
            **kwargs,
        )
    finally:
        _sl_clear_model_conditioning(model)
        if operator is not None:
            if had_operator_mode:
                operator.lens_prior_mode = old_operator_mode
            else:
                try:
                    delattr(operator, 'lens_prior_mode')
                except AttributeError:
                    pass
