import torch
import warnings
import numpy as np
import torch.nn as nn
from .trajectory import Trajectory
from .prior_adapter import SemanticLensPriorAdapter
from utils.progress import progress_range
from utils.runtime_profiler import runtime_section
from .lens_light_likelihood import LensLightLikelihoodPolicy
from .source_light_likelihood import SourceLightLikelihoodPolicy


def _slm_normalize_langevin_noise_mode(value) -> str:
    mode = str(value).strip().lower()
    allowed = {"stochastic", "final_outer_deterministic", "deterministic"}
    if mode not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(
            f"langevin_noise_mode must be one of {{{choices}}}; got {value!r}"
        )
    return mode


def _slm_langevin_noise_scale(instance) -> float:
    mode = getattr(instance, "langevin_noise_mode", "stochastic")
    if mode == "stochastic":
        return 1.0
    if mode == "deterministic":
        return 0.0
    outer_iter = getattr(instance, "_outer_iter", None)
    outer_total = getattr(instance, "_outer_total", None)
    if outer_iter is None or outer_total is None:
        raise RuntimeError(
            "final_outer_deterministic requires the parent sampler to set the "
            "outer-iteration context before the MCMC call"
        )
    return 0.0 if int(outer_iter) == int(outer_total) - 1 else 1.0


def _slm_bind_source_light_likelihood_policy(instance, *, stage_name, total_outer_steps, operator):
    reference = getattr(operator, "external_source_light_reference", None)
    instance.source_light_likelihood_policy = instance.source_light_likelihood_policy.bind(
        stage_name=stage_name, total_outer_steps=int(total_outer_steps), external_reference=reference
    )
    instance._source_light_likelihood_last_external = None
    policy = instance.source_light_likelihood_policy
    amp_source = None
    amp_value = None
    if policy.requires_external_reference:
        amp_source = getattr(reference, "reference_amplitude_source", None)
        amplitude = getattr(reference, "reference_amplitude", None)
        if torch.is_tensor(amplitude):
            flat = amplitude.detach().cpu().reshape(-1)
            amp_value = float(flat[0]) if flat.numel() == 1 else [float(v) for v in flat.tolist()]
    print(
        "[source-light-likelihood] stage=%s freeze_fraction=%g release_step=%d endpoint=%s "
        "reference_amplitude=%s reference_amplitude_source=%s"
        % (policy.stage_name, policy.freeze_until_fraction, policy.release_step,
           "external" if policy.always_external else ("latent" if policy.always_latent else "external->latent"),
           amp_value, amp_source),
        flush=True,
    )
    return policy


def _slm_source_light_likelihood_uses_external(instance):
    if instance._outer_iter is None:
        raise RuntimeError("Outer iteration context must be set before resolving source-light likelihood policy")
    return instance.source_light_likelihood_policy.is_external(instance._outer_iter)


def _slm_apply_source_light_likelihood_policy(instance, operator):
    use_external = _slm_source_light_likelihood_uses_external(instance)
    setter = getattr(operator, "set_source_likelihood_source", None)
    if not callable(setter):
        if use_external:
            raise RuntimeError("Operator does not support external source-light likelihood references")
        return False
    setter("external" if use_external else "latent")
    previous = instance._source_light_likelihood_last_external
    if previous is None or bool(previous) != bool(use_external):
        policy = instance.source_light_likelihood_policy
        if use_external:
            print(
                "[source-light-likelihood] stage=%s step=%d/%d endpoint_source=external"
                % (policy.stage_name, instance._outer_iter, int(policy.total_outer_steps)), flush=True
            )
        elif previous is True:
            print(
                "[source-light-likelihood] stage=%s step=%d/%d endpoint_source=external -> latent"
                % (policy.stage_name, instance._outer_iter, int(policy.total_outer_steps)), flush=True
            )
    instance._source_light_likelihood_last_external = bool(use_external)
    return bool(use_external)


def _slm_bind_lens_light_likelihood_policy(instance, *, stage_name, total_outer_steps, operator):
    reference = getattr(operator, "external_lens_light_reference", None)
    instance.lens_light_likelihood_policy = instance.lens_light_likelihood_policy.bind(
        stage_name=stage_name, total_outer_steps=int(total_outer_steps), external_reference=reference
    )
    instance._lens_light_likelihood_last_external = None
    policy = instance.lens_light_likelihood_policy
    amp_source = None
    amp_value = None
    if policy.requires_external_reference:
        amp_source = getattr(reference, "reference_amplitude_source", None)
        amplitude = getattr(reference, "reference_amplitude", None)
        if torch.is_tensor(amplitude):
            flat = amplitude.detach().cpu().reshape(-1)
            amp_value = float(flat[0]) if flat.numel() == 1 else [float(v) for v in flat.tolist()]
    print(
        "[lens-light-likelihood] stage=%s freeze_fraction=%g release_step=%d endpoint=%s "
        "reference_amplitude=%s reference_amplitude_source=%s"
        % (policy.stage_name, policy.freeze_until_fraction, policy.release_step,
           "external" if policy.always_external else ("latent" if policy.always_latent else "external->latent"),
           amp_value, amp_source),
        flush=True,
    )
    return policy


def _slm_set_lens_light_outer_context(instance, outer_iter, outer_total):
    outer_iter, outer_total = int(outer_iter), int(outer_total)
    if outer_total <= 0 or not (0 <= outer_iter < outer_total):
        raise ValueError(f"Invalid outer iteration context: iter={outer_iter}, total={outer_total}")
    policy = instance.lens_light_likelihood_policy
    if not policy.is_bound:
        raise RuntimeError("Lens-light likelihood policy must be bound before setting outer iteration context")
    if int(policy.total_outer_steps) != outer_total:
        raise RuntimeError(
            "Lens-light likelihood policy total_outer_steps=%d does not match sampler outer_total=%d"
            % (int(policy.total_outer_steps), outer_total)
        )
    instance._outer_iter = outer_iter
    instance._outer_total = outer_total


def _slm_lens_light_likelihood_uses_external(instance):
    if instance._outer_iter is None:
        raise RuntimeError("Outer iteration context must be set before resolving lens-light likelihood policy")
    return instance.lens_light_likelihood_policy.is_external(instance._outer_iter)


def _slm_apply_lens_light_likelihood_policy(instance, operator):
    use_external = _slm_lens_light_likelihood_uses_external(instance)
    setter = getattr(operator, "set_lens_light_likelihood_source", None)
    if not callable(setter):
        if use_external:
            raise RuntimeError("Operator does not support external lens-light likelihood references")
        return False
    previous = instance._lens_light_likelihood_last_external
    setter("external" if use_external else "latent")
    if previous is True and not use_external:
        handoff_amplitude = getattr(
            operator, "handoff_external_lens_light_amplitude_to_latent", None
        )
        if not callable(handoff_amplitude):
            raise RuntimeError(
                "External -> latent lens-light release requires an explicit amplitude handoff implementation"
            )
        handoff_amplitude()
    if previous is None or bool(previous) != bool(use_external):
        policy = instance.lens_light_likelihood_policy
        if use_external:
            print(
                "[lens-light-likelihood] stage=%s step=%d/%d endpoint_source=external"
                % (policy.stage_name, instance._outer_iter, int(policy.total_outer_steps)), flush=True
            )
        elif previous is True:
            print(
                "[lens-light-likelihood] stage=%s step=%d/%d endpoint_source=external -> latent"
                % (policy.stage_name, instance._outer_iter, int(policy.total_outer_steps)), flush=True
            )
    instance._lens_light_likelihood_last_external = bool(use_external)
    return bool(use_external)


def _slm_langevin_epsilon(instance, like_x):
    if getattr(instance, "mc_algo", "langevin") != "langevin":
        return torch.randn_like(like_x)
    scale = _slm_langevin_noise_scale(instance)
    if scale == 0.0:
        return torch.zeros_like(like_x)
    return torch.randn_like(like_x) * scale

def _slm_interp_fraction(u: float, scheme: str, params=None) -> float:
    """Interpolation fraction for scalar schedules."""
    params = params or {}
    u = float(np.clip(u, 0.0, 1.0))
    scheme = str(scheme)
    if scheme == "linear":
        return u
    if scheme == "cosine":
        return 0.5 * (1.0 - np.cos(np.pi * u))
    if scheme == "power":
        p = float(params.get("power", 2.0))
        return u ** p
    if scheme == "exp":
        k = float(params.get("k", 4.0))
        return 1.0 - np.exp(-k * u)
    if scheme == "log":
        return np.log(1.0 + u * (np.e - 1.0)) / np.log(np.e)
    if scheme == "log_flip":
        u_flip = 1.0 - u
        return np.log(1.0 + u_flip * (np.e - 1.0)) / np.log(np.e)
    if scheme == "constant":
        return 0.0
    return 0.0


def _slm_reg_hold_fraction(hold_fraction, delay_fraction: float) -> float:
    """Resolve the transition hold fraction.

    Existing configs use reg_*_delay_fraction to hold the start value before
    transitioning.  New configs may set reg_*_hold_fraction explicitly; when it
    is omitted, the old delay_fraction value is used as the hold duration.
    """
    if hold_fraction is None:
        hold_fraction = delay_fraction
    return float(hold_fraction)


def _slm_windowed_schedule_value(
    ratio: float,
    start: float,
    final: float,
    scheme: str,
    params=None,
    warmup_fraction: float = 0.0,
    hold_fraction: float = 0.0,
) -> float:
    """Regularization schedule with optional warmup, hold, then transition.

    The schedule is generic over the interpolation scheme:
      [0, warmup):                  0 -> start, linearly
      [warmup, warmup + hold):      start
      [warmup + hold, 1]:           start -> final using `scheme`

    Setting warmup=0 and hold=old delay_fraction reproduces the previous
    delayed transition behavior.
    """
    r = float(np.clip(ratio, 0.0, 1.0))
    start = float(start)
    final = float(final)
    warmup = float(np.clip(0.0 if warmup_fraction is None else warmup_fraction, 0.0, 1.0))
    hold = float(np.clip(0.0 if hold_fraction is None else hold_fraction, 0.0, 1.0))
    if warmup + hold >= 1.0:
        scale = (1.0 - 1.0e-8) / max(warmup + hold, 1.0e-12)
        warmup *= scale
        hold *= scale
    if warmup > 0.0 and r < warmup:
        return float(start * (r / warmup))
    if r < warmup + hold:
        return float(start)
    denom = max(1.0 - warmup - hold, 1.0e-8)
    u = (r - warmup - hold) / denom
    f = _slm_interp_fraction(u, scheme, params=params)
    return float(start + (final - start) * float(f))


def _slm_prior_latent(prior_latents, key: str):
    """Return a sampler-supplied prior latent for a semantic variable.

    Prior-consistency regularizers must receive an explicit prior-side
    reference. Do not substitute the current likelihood-side state here; that
    would silently turn the regularizer into a near-zero no-op.
    """
    if isinstance(prior_latents, dict):
        return prior_latents.get(key, None)
    return None

class MCMCSampler(nn.Module):
    """
    Monte Carlo sampler class for diffusion processes.

    Supports Langevin dynamics, Hamiltonian Monte Carlo (HMC) and Metropolis-Hastings (MH) methods.

    Attributes:
        num_steps (int): Number of sampling steps.
        lr (float): Initial learning rate.
        tau (float): Standard deviation for data-fitting term.
        lr_min_ratio (float): Minimum learning rate ratio.
        prior_solver (str): Method to compute prior score ('gaussian', 'exact', 'score-t', 'score-min').
        prior_sigma_min (float): Minimum sigma for prior computation.
        mc_algo (str): Monte Carlo algorithm ('langevin', 'mh', or 'hmc').
        momentum (float): Momentum coefficient for HMC.
    """

    def __init__(self, num_steps, lr, tau=0.01, lr_min_ratio=0.01, prior_solver='gaussian', prior_sigma_min=1e-2,
                 mc_algo='langevin', momentum=0.9,**kwargs):
        super().__init__()
        self.num_steps = num_steps
        self.lr = lr
        self.tau = tau
        self.lr_min_ratio = lr_min_ratio
        self.prior_solver = prior_solver
        self.prior_sigma_min = prior_sigma_min
        self.mc_algo = mc_algo
        self.momentum = momentum

    def score_fn(self, x, x0hat, model, xt, operator, measurement, sigma):
        """
        Computes the conditional score function \nabla_x \log p(x_0 = x | x_t, y).

        Returns:
            Tuple containing:
                - Current score estimate.
                - Data-fitting loss.
        """
        data_fitting_grad, data_fitting_loss = operator.gradient(x, measurement, return_loss=True)
        data_term = -data_fitting_grad / self.tau ** 2
        xt_term = (xt - x) / sigma ** 2
        prior_term = self.get_prior_score(x, x0hat, xt, model, sigma)
        return data_term + xt_term + prior_term, data_fitting_loss

    def get_prior_score(self, x, x0hat, xt, model, sigma):
        if self.prior_solver == 'score-min' or self.prior_solver == 'score-t' or self.prior_solver == 'gaussian':
            prior_score = self.prior_score
        elif self.prior_solver == 'exact':
            prior_score = model.score(x, torch.tensor(self.prior_sigma_min).to(x.device)).detach()
        else:
            raise NotImplementedError
        return prior_score

    def prepare_prior_score(self, x0hat, xt, model, sigma):
        """
        Precomputes the prior score based on the specified solver method.
        """
        if self.prior_solver == 'score-min':
            self.prior_score = model.score(x0hat, self.prior_sigma_min).detach()

        elif self.prior_solver == 'score-t':
            self.prior_score = model.score(xt, sigma).detach()

        elif self.prior_solver == 'gaussian':
            self.prior_score = (x0hat - xt).detach() / sigma ** 2

        elif self.prior_solver == 'exact':
            pass

        else:
            raise NotImplementedError

    def mc_prepare(self, x0hat, xt, model, operator, measurement, sigma):
        """Prepares the sampler state before starting Monte Carlo sampling."""
        if self.mc_algo == 'hmc':
            self.velocity = torch.randn_like(x0hat)

    def mc_update(self, x, cur_score, lr, epsilon):
        """ Performs a single Monte Carlo update step (Langevin or HMC)."""
        if self.mc_algo == 'langevin':
            x_new = x + lr * cur_score + np.sqrt(2 * lr) * epsilon
        elif self.mc_algo == 'hmc':  # (damping) hamiltonian monte carlo
            step_size = np.sqrt(lr)
            self.velocity = self.momentum * self.velocity + step_size * cur_score + np.sqrt(2 * (1 - self.momentum)) * epsilon
            x_new = x + self.velocity * step_size
        else:
            raise NotImplementedError
        return x_new

    def sample_mh(self, xt, model, x0hat, operator, measurement, sigma, ratio, record=False, verbose=False):
        if record:
            self.trajectory = Trajectory()
        
        lr = self.get_lr(ratio)
        x = x0hat.clone().detach()
        pbar = progress_range(self.num_steps) if verbose else range(self.num_steps)
        for _ in pbar:
            # Gaussain proposal
            x_new = x + torch.randn_like(x) * np.sqrt(lr)
            # compute acceptance ratio
            loss_new = operator.loss(x_new, measurement)
            loss_old = operator.loss(x, measurement)
            log_data_ratio = (loss_old - loss_new) / (2 * self.tau ** 2)
            # compute prior p(x_0 | x_t)
            prior_loss_new = (x_new - x0hat).pow(2).flatten(1).sum(-1) 
            prior_loss_old = (x - x0hat).pow(2).flatten(1).sum(-1)
            log_prior_ratio = (prior_loss_old - prior_loss_new) / (2 * sigma ** 2)
            # compute acceptance probability
            log_accept_prob= log_data_ratio + log_prior_ratio
            accept = torch.rand_like(log_accept_prob).log() < log_accept_prob
            accept = accept.view(-1, *[1] * len(x.shape[1:]))
            # update: accept new sample
            x = torch.where(accept, x_new, x)
        return x.detach()

    def sample(self, xt, model, x0hat, operator, measurement, sigma, ratio, record=False, verbose=False):
        """
        Main method for performing MCMC sampling.

        Args:
            xt (torch.Tensor): Current noisy latent tensor.
            model (nn.Module): Diffusion model providing the score function.
            x0hat (torch.Tensor): Initial estimate of x0 from PF-ODE.
            operator (Operator): Measurement operator.
            measurement (torch.Tensor): Measurement data.
            sigma (float): Noise scale at current timestep.
            ratio (float): Ratio to adjust learning rate scheduling.
            record (bool): Whether to record trajectory.
            verbose (bool): Verbosity flag.

        Returns:
            torch.Tensor: Sampled latent tensor.
        """
        if self.mc_algo == 'mh':
            return self.sample_mh(xt, model, x0hat, operator, measurement, sigma, ratio, record, verbose)
        if record:
            self.trajectory = Trajectory()
        lr = self.get_lr(ratio)
        self.mc_prepare(x0hat, xt, model, operator, measurement, sigma)
        self.prepare_prior_score(x0hat, xt, model, sigma)

        x = x0hat.clone().detach()
        pbar = progress_range(self.num_steps) if verbose else range(self.num_steps)
        for _ in pbar:
            cur_score, fitting_loss = self.score_fn(x, x0hat, model, xt, operator, measurement, sigma)
            epsilon = torch.randn_like(x)

            x = self.mc_update(x, cur_score, lr, epsilon)

            # early stopping with NaN
            if torch.isnan(x).any():
                return torch.zeros_like(x) 

            # record
            if record:
                self._record(x, epsilon, fitting_loss.sqrt())
        return x.detach()

    def _record(self, x, epsilon, loss):
        """
            Records the intermediate states during sampling.
        """
        self.trajectory.add_tensor(f'xi', x)
        self.trajectory.add_tensor(f'epsilon', epsilon)
        self.trajectory.add_value(f'loss', loss)

    def get_lr(self, ratio):
        """
            Computes the learning rate based on the given ratio.
        """
        p = 1
        multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
        return multiplier * self.lr

    def summary(self):
        print('+' * 50)
        print('MCMC Sampler Summary')
        print('+' * 50)
        print(f"Prior Solver    : {self.prior_solver}")
        print(f"MCMC Algorithm  : {self.mc_algo}")
        print(f"Num Steps       : {self.num_steps}")
        print(f"Learning Rate   : {self.lr}")
        print(f"Tau             : {self.tau}")
        print(f"LR Min Ratio    : {self.lr_min_ratio}")
        print('+' * 50)

def _as_tuple_source_conv(state):
    """Pack state dict to (source, convergence) tuple expected by StrongLensingOperator."""
    return state["source"], state["convergence"]

def _slm_float_nonzero(v, eps: float = 0.0) -> bool:
    try:
        return abs(float(v)) > eps
    except Exception:
        return False


def _slm_zero_reg_scales(reg_scales):
    """Return a reg_scales dict that disables all regularizer/coupling losses."""
    keys = {"source", "convergence", "lens_light", "light", "coupling", "image_plane"}
    out = {str(k): 0.0 for k in keys}
    if isinstance(reg_scales, dict):
        for key, value in reg_scales.items():
            key_str = str(key)
            if key_str in {"regularizer_ratio", "ratio", "regularizer_stage"}:
                out[key_str] = value
            else:
                out[key_str] = 0.0
    return out




def _slm_rms_per_sample(x, eps: float = 0.0):
    """Return RMS over non-batch dimensions as a detached per-sample tensor.

    ``eps`` defaults to zero deliberately.  Inactive regularizers should yield an
    exact zero RMS/ratio, not an artificial 1e-15 line on log-like diagnostic
    plots.  Add/clamp epsilon only where it is mathematically needed, e.g. the
    denominator of a ratio.
    """
    if x is None or not torch.is_tensor(x):
        return None
    xx = x.detach().float()
    if xx.ndim == 0:
        xx = xx.view(1, 1)
    elif xx.ndim == 1:
        xx = xx.view(xx.shape[0], 1)
    else:
        xx = xx.flatten(1)
    val = xx.pow(2).mean(dim=1)
    if eps and eps > 0:
        val = val.add(float(eps))
    return val.sqrt()


def _slm_broadcast_diag_mask(mask, like):
    """Broadcast a diagnostic mask to the shape of a gradient tensor.

    The mask is only used for statistics; it is never multiplied into MCMC
    updates here.  Accept [B,1,H,W], [1,1,H,W], or already-broadcast masks.
    """
    if mask is None or not torch.is_tensor(mask) or like is None or not torch.is_tensor(like):
        return None
    m = mask.detach().to(dtype=torch.bool, device=like.device)
    while m.ndim < like.ndim:
        m = m.unsqueeze(1)
    if m.shape[-2:] != like.shape[-2:]:
        return None
    if m.shape[0] == 1 and like.shape[0] > 1:
        m = m.expand(like.shape[0], *m.shape[1:])
    elif m.shape[0] != like.shape[0]:
        return None
    if like.ndim >= 4:
        if m.shape[1] == 1 and like.shape[1] > 1:
            m = m.expand(-1, like.shape[1], *m.shape[2:])
        elif m.shape[1] != like.shape[1]:
            return None
    try:
        return m.expand_as(like)
    except Exception:
        return None


def _slm_selected_fraction_per_sample(mask, like):
    m = _slm_broadcast_diag_mask(mask, like)
    if m is None:
        return None
    mf = m.flatten(1).float()
    return mf.mean(dim=1)


def _slm_quantiles_per_sample(values, mask=None, qs=(0.5, 0.9, 0.99)):
    """Return {p50,p90,p99: [B]} for finite values, optionally under mask."""
    if values is None or not torch.is_tensor(values):
        return {}
    v = values.detach().float()
    if v.ndim == 0:
        v = v.view(1, 1)
    if mask is not None:
        m = _slm_broadcast_diag_mask(mask, v)
    else:
        m = None
    flat = v.flatten(1)
    if m is not None:
        mflat = m.flatten(1)
    else:
        mflat = torch.ones_like(flat, dtype=torch.bool)

    B = flat.shape[0]
    out = {"p50": [], "p90": [], "p99": []}
    qvals = [float(q) for q in qs]
    qnames = ["p50", "p90", "p99"]
    for b in range(B):
        sel = flat[b][mflat[b] & torch.isfinite(flat[b])]
        if sel.numel() == 0:
            vals = torch.zeros(len(qvals), dtype=flat.dtype, device=flat.device)
        else:
            vals = torch.quantile(sel, torch.as_tensor(qvals, dtype=flat.dtype, device=flat.device))
        for name, val in zip(qnames, vals):
            out[name].append(val)
    return {k: torch.stack(vs) for k, vs in out.items()}



def _slm_data_energy_scale(tau_eff):
    """Return the common strong-lensing data-energy scale ``1 / (2 tau^2)``.

    Strong-lensing operator data losses are differentiated as data energies.
    DAPS and PnP-DM must therefore apply the same statistical normalization.
    ``tau_eff=None`` preserves the historical PnP-DM unscaled sentinel.
    """
    if tau_eff is None:
        return 1.0
    tau = float(tau_eff)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"Strong-lensing tau must be finite and positive, got {tau_eff!r}")
    return 1.0 / (2.0 * tau * tau)


def _slm_data_active_mask(data_abs, *, relative_to_p90: float = 1.0e-3, min_abs: float = 1.0e-12):
    """Return pixels where the tau-scaled data gradient is numerically active.

    Pixelwise reg/data diagnostics are unstable where ``|grad_data|`` is
    essentially zero.  The sampler update is unchanged; this mask is used only
    to summarize diagnostic ratios on pixels where the likelihood supplies a
    meaningful local gradient.  Thresholds are computed per sample from the
    p90 of ``|grad_data|`` with an absolute floor.
    """
    if data_abs is None or not torch.is_tensor(data_abs):
        return None
    d = data_abs.detach().float().abs()
    if d.ndim == 0:
        d = d.view(1, 1)
    flat = d.flatten(1)
    B = flat.shape[0]
    rel = max(float(relative_to_p90), 0.0)
    floor = max(float(min_abs), 0.0)
    thresholds = []
    for b in range(B):
        sel = flat[b][torch.isfinite(flat[b])]
        if sel.numel() == 0:
            p90 = torch.zeros((), dtype=flat.dtype, device=flat.device)
        else:
            p90 = torch.quantile(sel, torch.as_tensor(0.90, dtype=flat.dtype, device=flat.device))
        thresholds.append(torch.maximum(p90 * rel, torch.as_tensor(floor, dtype=flat.dtype, device=flat.device)))
    thresh = torch.stack(thresholds).view(B, *([1] * (d.ndim - 1)))
    return torch.isfinite(d) & (d > thresh)

def _slm_cosine_per_sample(a, b, mask=None, eps=1e-30):
    """Cosine between two per-sample gradient fields, optionally under a mask."""
    if a is None or b is None or not torch.is_tensor(a) or not torch.is_tensor(b):
        return None
    aa = a.detach().float()
    bb = b.detach().float()
    if aa.shape != bb.shape:
        return None
    m = _slm_broadcast_diag_mask(mask, aa) if mask is not None else None
    af = aa.flatten(1)
    bf = bb.flatten(1)
    finite = torch.isfinite(af) & torch.isfinite(bf)
    if m is not None:
        finite = finite & m.flatten(1)
    af = torch.where(finite, af, torch.zeros_like(af))
    bf = torch.where(finite, bf, torch.zeros_like(bf))
    dot = (af * bf).sum(dim=1)
    na = af.pow(2).sum(dim=1).sqrt()
    nb = bf.pow(2).sum(dim=1).sqrt()
    valid = (finite.sum(dim=1) > 0) & (na > eps) & (nb > eps)
    cos = dot / (na * nb).clamp_min(eps)
    return torch.where(valid, cos, torch.zeros_like(cos))



def _slm_parse_individual_regularizer_gradient_diagnostics(config):
    """Validate the sparse individual-regularizer gradient diagnostic policy."""
    if config is None:
        config = {}
    if not hasattr(config, "get"):
        raise TypeError(
            "individual_regularizer_gradient_diagnostics must be a mapping with "
            "enabled and inner_step_sampling fields"
        )
    allowed = {"enabled", "inner_step_sampling"}
    try:
        keys = set(str(k) for k in config.keys())
    except Exception:
        keys = set()
    unknown = sorted(keys - allowed)
    if unknown:
        raise ValueError(
            "Unknown individual_regularizer_gradient_diagnostics fields: "
            + ", ".join(unknown)
        )
    enabled = _slm_bool_config(config.get("enabled", False))
    sampling = str(config.get("inner_step_sampling", "five_point")).strip().lower()
    if sampling != "five_point":
        raise ValueError(
            "individual_regularizer_gradient_diagnostics.inner_step_sampling "
            f"must be 'five_point', got {sampling!r}"
        )
    return enabled, sampling


def _slm_parse_gradient_balance_diagnostics(config):
    """Validate the generic gradient-balance diagnostic computation policy."""
    if config is None:
        config = {}
    if not hasattr(config, "get"):
        raise TypeError(
            "gradient_balance_diagnostics must be a mapping with a mode field"
        )
    allowed = {"mode"}
    try:
        keys = set(str(k) for k in config.keys())
    except Exception:
        keys = set()
    unknown = sorted(keys - allowed)
    if unknown:
        raise ValueError(
            "Unknown gradient_balance_diagnostics fields: " + ", ".join(unknown)
        )
    mode = str(config.get("mode", "full")).strip().lower()
    if mode not in {"full", "off"}:
        raise ValueError(
            "gradient_balance_diagnostics.mode must be one of {'full', 'off'}, "
            f"got {mode!r}"
        )
    return mode


def _slm_individual_regularizer_gradient_checkpoint_steps(num_steps, enabled, sampling):
    """Return the unique 0/25/50/75/100% inner-MCMC diagnostic checkpoints."""
    if not enabled:
        return frozenset()
    if sampling != "five_point":
        raise ValueError(f"Unsupported sparse regularizer diagnostic sampling mode {sampling!r}")
    n = int(num_steps)
    if n <= 0:
        return frozenset()
    last = n - 1
    return frozenset(
        int(round(last * fraction))
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)
    )


def _slm_add_individual_grad_balance_components(
    components,
    var_name: str,
    grad_data,
    tau_eff,
    *,
    diag_mask=None,
    support_eps: float = 0.0,
):
    """Build sparse gradient diagnostics for each configured regularizer.

    This is intentionally called only at the configured five inner-MCMC
    checkpoints.  It reproduces the historical per-regularizer gradient
    quantities without restoring an individual VJP on every MCMC step.
    """
    if not isinstance(components, dict):
        return {}
    detail_grads = components.get("_reg_grad_detail_tensors", None)
    if not isinstance(detail_grads, dict):
        detail_grads = {}

    out = {}
    for detail_key, detail_grad in sorted(detail_grads.items()):
        if not torch.is_tensor(detail_grad):
            continue
        schedule = components.get(f"reg_loss_detail_{detail_key}_schedule_vec", None)
        inactive = False
        if torch.is_tensor(schedule):
            try:
                inactive = bool((schedule.detach() <= 0.0).all().item())
            except Exception:
                inactive = False
        detail_var = f"{var_name}__{detail_key}"
        out = _slm_add_grad_balance_components(
            out,
            detail_var,
            grad_data,
            detail_grad,
            tau_eff,
            regularizer_active=not inactive,
            diag_mask=diag_mask,
            support_eps=support_eps,
        )

    # Preserve outer-iteration alignment for configured regularizers whose
    # schedule is exactly off at a checkpoint.  The active vector is zero, so
    # plotting can render a gap rather than interpreting zero as a measurement.
    for key, sched in sorted(components.items()):
        if not (str(key).startswith("reg_loss_detail_") and str(key).endswith("_schedule_vec")):
            continue
        detail_key = str(key)[len("reg_loss_detail_"):-len("_schedule_vec")]
        if detail_key in detail_grads or not torch.is_tensor(sched):
            continue
        try:
            inactive = bool((sched.detach() <= 0.0).all().item())
        except Exception:
            inactive = False
        if not inactive:
            continue
        detail_var = f"{var_name}__{detail_key}"
        out = _slm_add_grad_balance_components(
            out,
            detail_var,
            grad_data,
            torch.zeros_like(grad_data),
            tau_eff,
            regularizer_active=False,
            diag_mask=diag_mask,
            support_eps=support_eps,
        )
    return out


def _slm_add_grad_balance_components(
    components,
    var_name: str,
    grad_data,
    grad_reg,
    tau_eff,
    *,
    regularizer_active: bool = True,
    diag_mask=None,
    support_eps: float = 0.0,
):
    """Attach per-sample gradient-balance diagnostics to loss_components.

    DAPS and PnP-DM both compare ``grad_reg`` to the common statistically
    normalized data-energy gradient ``grad_data / (2 tau^2)``.

    In addition to the historical RMS ratio, this records pixel-level
    diagnostics useful for tuning local regularizers:
      - p50/p90/p99 of |grad_reg| / |tau-scaled grad_data| over all pixels,
      - the same percentiles on the active regularizer support
        (``|grad_reg| > support_eps``),
      - the same percentiles inside an optional diagnostic mask, e.g. the
        lens-light arc annulus,
      - cosine signs between data and regularizer gradients.

    Negative cosine means the regularizer is opposing the local data pull.
    """
    if components is None or not isinstance(components, dict):
        components = {}
    scale = _slm_data_energy_scale(tau_eff)
    data_scaled = grad_data * scale
    data_rms = _slm_rms_per_sample(data_scaled)
    reg_rms = _slm_rms_per_sample(grad_reg)
    if data_rms is not None and reg_rms is not None:
        prefix = f"grad_balance_{str(var_name)}"
        active = bool(regularizer_active)
        if active:
            ratio = reg_rms / data_rms.clamp_min(1e-30)
            active_vec = torch.ones_like(ratio)
        else:
            # Exact zeros for inactive variables.  This avoids misleading
            # source/kappa traces when only a lens-light regularizer is enabled.
            reg_rms = torch.zeros_like(data_rms)
            ratio = torch.zeros_like(data_rms)
            active_vec = torch.zeros_like(data_rms)
        components[f"{prefix}_data_scaled_rms_vec"] = data_rms
        components[f"{prefix}_reg_rms_vec"] = reg_rms
        components[f"{prefix}_reg_over_data_vec"] = ratio
        components[f"{prefix}_active_vec"] = active_vec

        # Pixel-level statistics.  These are diagnostic-only and detached; they
        # do not change the sampler update.  Raw pixel ratios are kept for
        # backward-compatible interpretation of unconstrained regions.  The
        # data-active variants exclude pixels where the tau-scaled data gradient
        # is numerically tiny, avoiding p90/support-p90 blow-ups from dividing
        # by a near-zero likelihood gradient in faint source regions.
        data_abs = data_scaled.detach().float().abs()
        reg_abs = grad_reg.detach().float().abs() if torch.is_tensor(grad_reg) else None
        data_active = _slm_data_active_mask(data_abs)
        pix_ratio = reg_abs / data_abs.clamp_min(1e-30) if reg_abs is not None else None
        if not active and pix_ratio is not None:
            pix_ratio = torch.zeros_like(pix_ratio)
            reg_abs = torch.zeros_like(reg_abs)
            data_active = torch.zeros_like(data_active, dtype=torch.bool) if data_active is not None else None

        for stat_name, stat_val in _slm_quantiles_per_sample(data_abs).items():
            components[f"{prefix}_data_scaled_abs_{stat_name}_vec"] = stat_val
        if data_active is not None:
            components[f"{prefix}_data_active_frac_vec"] = _slm_selected_fraction_per_sample(data_active, data_abs)
        if reg_abs is not None:
            for stat_name, stat_val in _slm_quantiles_per_sample(reg_abs).items():
                components[f"{prefix}_reg_abs_{stat_name}_vec"] = stat_val
        if pix_ratio is not None:
            for stat_name, stat_val in _slm_quantiles_per_sample(pix_ratio).items():
                components[f"{prefix}_reg_over_data_{stat_name}_vec"] = stat_val
            if data_active is not None:
                for stat_name, stat_val in _slm_quantiles_per_sample(pix_ratio, mask=data_active).items():
                    components[f"{prefix}_data_active_reg_over_data_{stat_name}_vec"] = stat_val if active else torch.zeros_like(stat_val)

        cos_all = _slm_cosine_per_sample(data_scaled, grad_reg)
        if cos_all is not None:
            components[f"{prefix}_cosine_vec"] = cos_all if active else torch.zeros_like(cos_all)
        if data_active is not None:
            cos_active = _slm_cosine_per_sample(data_scaled, grad_reg, mask=data_active)
            if cos_active is not None:
                components[f"{prefix}_data_active_cosine_vec"] = cos_active if active else torch.zeros_like(cos_active)

        support = None
        if reg_abs is not None:
            eps = float(support_eps or 0.0)
            support = reg_abs > eps
            components[f"{prefix}_support_frac_vec"] = _slm_selected_fraction_per_sample(support, reg_abs)
            for stat_name, stat_val in _slm_quantiles_per_sample(pix_ratio, mask=support).items():
                components[f"{prefix}_support_reg_over_data_{stat_name}_vec"] = stat_val if active else torch.zeros_like(stat_val)
            cos_support = _slm_cosine_per_sample(data_scaled, grad_reg, mask=support)
            if cos_support is not None:
                components[f"{prefix}_support_cosine_vec"] = cos_support if active else torch.zeros_like(cos_support)
            if data_active is not None:
                support_data_active = support & data_active
                components[f"{prefix}_support_data_active_frac_vec"] = _slm_selected_fraction_per_sample(support_data_active, reg_abs)
                for stat_name, stat_val in _slm_quantiles_per_sample(pix_ratio, mask=support_data_active).items():
                    components[f"{prefix}_support_data_active_reg_over_data_{stat_name}_vec"] = stat_val if active else torch.zeros_like(stat_val)
                cos_support_active = _slm_cosine_per_sample(data_scaled, grad_reg, mask=support_data_active)
                if cos_support_active is not None:
                    components[f"{prefix}_support_data_active_cosine_vec"] = cos_support_active if active else torch.zeros_like(cos_support_active)

        diag_mask_b = _slm_broadcast_diag_mask(diag_mask, grad_reg) if diag_mask is not None else None
        if diag_mask_b is not None and pix_ratio is not None:
            components[f"{prefix}_mask_frac_vec"] = _slm_selected_fraction_per_sample(diag_mask_b, grad_reg)
            for stat_name, stat_val in _slm_quantiles_per_sample(pix_ratio, mask=diag_mask_b).items():
                components[f"{prefix}_mask_reg_over_data_{stat_name}_vec"] = stat_val if active else torch.zeros_like(stat_val)
            cos_mask = _slm_cosine_per_sample(data_scaled, grad_reg, mask=diag_mask_b)
            if cos_mask is not None:
                components[f"{prefix}_mask_cosine_vec"] = cos_mask if active else torch.zeros_like(cos_mask)
            if data_active is not None:
                mask_data_active = diag_mask_b & data_active
                components[f"{prefix}_mask_data_active_frac_vec"] = _slm_selected_fraction_per_sample(mask_data_active, grad_reg)
                for stat_name, stat_val in _slm_quantiles_per_sample(pix_ratio, mask=mask_data_active).items():
                    components[f"{prefix}_mask_data_active_reg_over_data_{stat_name}_vec"] = stat_val if active else torch.zeros_like(stat_val)
                cos_mask_active = _slm_cosine_per_sample(data_scaled, grad_reg, mask=mask_data_active)
                if cos_mask_active is not None:
                    components[f"{prefix}_mask_data_active_cosine_vec"] = cos_mask_active if active else torch.zeros_like(cos_mask_active)
    return components


def _slm_add_measurement_likelihood_diagnostics(mean_components, add):
    """Record raw measurement-likelihood diagnostics without tau rescaling.

    The fixed-HST and model-variance quantities are scientific comparison
    metrics produced by the operator.  They intentionally remain in their raw
    measurement-energy convention even when PnP-DM stores a tau-scaled
    ``loss_data_vec`` for its update bookkeeping.
    """
    if not isinstance(mean_components, dict):
        return
    for component_key, trajectory_key in (
        ("measurement_chi2_fixed_varmap_vec", "mcmc_measurement_chi2_fixed_varmap_mean"),
        ("measurement_chi2_model_var_vec", "mcmc_measurement_chi2_model_var_mean"),
        ("measurement_log_variance_ratio_vec", "mcmc_measurement_log_variance_ratio_mean"),
        ("measurement_data_energy_2nll_vec", "mcmc_measurement_data_energy_2nll_mean"),
        (
            "measurement_effective_variance_mean_vec",
            "mcmc_measurement_effective_variance_mean",
        ),
        (
            "measurement_sigma_ratio_mean_vec",
            "mcmc_measurement_sigma_ratio_mean",
        ),
        (
            "measurement_valid_count_vec",
            "mcmc_measurement_valid_count",
        ),
    ):
        add(trajectory_key, mean_components.get(component_key))


def _slm_extract_data_and_regularizer_gradients(components, total_gradient, *, regularizer_active):
    if not isinstance(components, dict):
        raise TypeError("operator.gradient must return component gradients when decomposition is requested")
    grad_data = components.get("_data_grad_tensor", None)
    grad_reg = components.get("_regularizer_grad_tensor", None)
    if not torch.is_tensor(grad_data) or not torch.is_tensor(grad_reg):
        raise RuntimeError(
            "operator.gradient did not return the required one-graph data/regularizer gradient decomposition"
        )
    if grad_data.shape != total_gradient.shape or grad_reg.shape != total_gradient.shape:
        raise RuntimeError(
            f"gradient decomposition shapes do not match total gradient {tuple(total_gradient.shape)}: "
            f"data={tuple(grad_data.shape)}, regularizer={tuple(grad_reg.shape)}"
        )
    batch_size = int(total_gradient.shape[0])
    finite_samples = (
        torch.isfinite(grad_data).reshape(batch_size, -1).all(dim=1)
        & torch.isfinite(grad_reg).reshape(batch_size, -1).all(dim=1)
        & torch.isfinite(total_gradient).reshape(batch_size, -1).all(dim=1)
    )
    if bool(finite_samples.any()):
        reconstructed = grad_data[finite_samples] + grad_reg[finite_samples]
        if not torch.allclose(
            reconstructed,
            total_gradient[finite_samples],
            rtol=1.0e-5,
            atol=1.0e-7,
        ):
            raise RuntimeError("data and regularizer gradients do not reconstruct the total gradient")
    if not regularizer_active:
        if not bool(torch.isfinite(grad_reg).all()):
            raise RuntimeError("inactive regularizers produced a non-finite gradient")
        if not torch.allclose(grad_reg, torch.zeros_like(grad_reg), rtol=0.0, atol=1.0e-12):
            raise RuntimeError("inactive regularizers produced a nonzero gradient")
    return grad_data, grad_reg


def _slm_operator_has_target_regularizers(operator, target_key: str) -> bool:
    regs = getattr(operator, "regularizers", None) or {}
    try:
        return bool(regs.get(target_key, []))
    except Exception:
        return False


def _slm_operator_has_coupling_regularizers(operator) -> bool:
    """True when any conditional/cross-component lens-light regularizer has non-zero weight."""
    return _slm_operator_has_coupling_regularizers_for_var(operator, "any")


def _slm_operator_has_coupling_regularizers_for_var(operator, var_name: str) -> bool:
    """Whether coupling regularizers can affect a specific semantic MCMC variable.

    This must be more precise than "any coupling exists".  Some coupling
    terms are intentionally one-sided.  For example, source_arc_suppression
    with detach_source=True uses the lensed-source image only as a detached
    mask, so it should update lens_light but not source or convergence.
    Returning True for source/convergence in that case would incorrectly mark
    a non-target variable as regularized.
    """
    v = str(var_name or "").lower()

    def nonzero(name: str) -> bool:
        return _slm_float_nonzero(getattr(operator, name, 0.0))

    # Terms that always act on the lens-light variable when enabled.
    light_attrs = (
        "lens_light_coupling_masked_l2_weight",
        "lens_light_coupling_source_arc_weight",
        "lens_light_smooth_weight",
        "lens_light_center_weight",
        "lens_light_mass_light_support_weight",
        "lens_light_mass_light_radial_weight",
        "lens_light_mass_light_quadrupole_weight",
    )
    if v in {"any", "lens_light", "light"}:
        if any(nonzero(name) for name in light_attrs):
            return True

    # Source-arc suppression can affect source and convergence only when the
    # source arc mask/geometry is not detached.  If detach_source=True, the
    # regularizer is a lens-light-only attribution term.
    if nonzero("lens_light_coupling_source_arc_weight"):
        detach_source = bool(getattr(operator, "lens_light_coupling_source_arc_detach", True))
        if not detach_source and v in {"any", "source", "convergence", "kappa"}:
            return True

    # Mass-light terms can affect convergence only when the kappa geometry is
    # not detached.  They always affect lens_light, handled above.
    if v in {"any", "convergence", "kappa"}:
        has_mass_light = any(
            nonzero(name)
            for name in (
                "lens_light_mass_light_support_weight",
                "lens_light_mass_light_radial_weight",
                "lens_light_mass_light_quadrupole_weight",
            )
        )
        detach_kappa = bool(getattr(operator, "lens_light_mass_light_detach_kappa", True))
        if has_mass_light and not detach_kappa:
            return True

    return False



def _slm_regularization_configured_for_wrt(operator, var_name: str, reg_scales=None, x=None) -> bool:
    """Whether any configured regularizer can emit diagnostics for this MCMC variable.

    This intentionally ignores per-regularizer schedule values.  Scheduled-off
    regularizers still need zero-valued loss/gradient placeholders so trajectory
    plots align with the global outer-iteration axis instead of starting at the
    first active point.
    """
    reg_scales = reg_scales or {}

    def scale_on(*names):
        return any(_slm_float_nonzero(reg_scales.get(n, 1.0)) for n in names)

    if var_name == "source":
        if scale_on("source") and _slm_operator_has_target_regularizers(operator, "source"):
            return True
    elif var_name == "convergence":
        if scale_on("convergence") and _slm_operator_has_target_regularizers(operator, "kappa"):
            return True
    elif var_name == "lens_light":
        if scale_on("lens_light", "light") and _slm_operator_has_target_regularizers(operator, "lens_light"):
            return True

    if scale_on("coupling") and _slm_operator_has_coupling_regularizers_for_var(operator, var_name):
        return True

    # Image-plane regularizers declare semantic target_variables and are stored
    # under the image_plane target.  Check the entry target list explicitly.
    regs = getattr(operator, "regularizers", None) or {}
    try:
        for reg in regs.get("image_plane", []):
            if hasattr(operator, "_entry_targets_variable") and operator._entry_targets_variable(reg, var_name):
                return True
            if str(var_name).lower() in set(str(v).lower() for v in reg.get("target_variables", [])):
                return True
    except Exception:
        pass
    return False


def _slm_regularization_active_for_wrt(operator, var_name: str, reg_scales, x=None) -> bool:
    """Whether grad(data+reg) differs from grad(data) for this MCMC variable."""
    reg_scales = reg_scales or {}
    ratio = float(reg_scales.get("regularizer_ratio", reg_scales.get("ratio", 1.0)))
    stage = reg_scales.get("regularizer_stage", None)
    if hasattr(operator, "has_active_regularizers_for_variable"):
        return bool(operator.has_active_regularizers_for_variable(var_name, ratio, stage=stage))

    def scale_on(*names):
        return any(_slm_float_nonzero(reg_scales.get(n, 0.0)) for n in names)

    if var_name == "source":
        if scale_on("source") and _slm_operator_has_target_regularizers(operator, "source"):
            return True

    elif var_name == "convergence":
        if scale_on("convergence") and _slm_operator_has_target_regularizers(operator, "kappa"):
            return True

    elif var_name == "lens_light":
        if scale_on("lens_light", "light") and _slm_operator_has_target_regularizers(operator, "lens_light"):
            return True

    if scale_on("coupling") and _slm_operator_has_coupling_regularizers_for_var(operator, var_name):
        return True

    return False

class _StrongLensingMCMCSamplerBase(MCMCSampler):
    """
    Subclass of MCMCSampler with variable-aware (source / convergence) updates
    for strong lensing inverse problems. Supports Langevin, HMC and joint
    sampling (Jacobi or Gauss–Seidel). MH not implemented.

    New:
      - use_lr_scheduler: if True, use scheduled LR (like PnP sampler).
                          if False, keep LR constant per variable.
      - include_xt_term:   if True, include (xt - x)/sigma^2 term in score.
      - include_prior_term: if True, include diffusion prior term in score.
      - per-sample NaN/Inf handling:
            * freeze-at-zero for DAPS sampler: once a batch entry is bad, it is
              set to 0 and will NOT be updated for the rest of this call.
            * prints one warning per variable per call.
            * if HMC: zero the cached velocity for frozen entries.
    """

    def __init__(
        self,
        *args,
        use_lr_scheduler: bool = True,
        include_xt_term: bool = True,
        include_prior_term: bool = True,
        lr_source=None,
        lr_conv=None,
        tau_source_start=None,
        tau_source_final=None,
        tau_source_scheme="linear",
        tau_conv_start=None,
        tau_conv_final=None,
        tau_conv_scheme="linear",
        tau_params=None,
        momentum=0.9,
        momentum_source=None,
        momentum_conv=None,
        update_mode: str = "jacobi",  # "jacobi" | "gauss_seidel"
        # Regularization weight scheduling (per variable)
        reg_source_start: float = 1.0,
        reg_source_final: float = 1.0,
        reg_source_scheme: str = "linear",
        reg_source_delay_fraction: float = 0.0,
        reg_source_warmup_fraction: float = 0.0,
        reg_source_hold_fraction=None,
        reg_conv_start: float = 1.0,
        reg_conv_final: float = 1.0,
        reg_conv_scheme: str = "linear",
        reg_conv_delay_fraction: float = 0.0,
        reg_conv_warmup_fraction: float = 0.0,
        reg_conv_hold_fraction=None,
        reg_coupling_start: float = 1.0,
        reg_coupling_final: float = 1.0,
        reg_coupling_scheme: str = "linear",
        reg_coupling_delay_fraction: float = 0.0,
        reg_coupling_warmup_fraction: float = 0.0,
        reg_coupling_hold_fraction=None,
        reg_params=None,
        amp_lr_precondition: bool = False,
        amp_lr_power: float = 2.0,
        amp_lr_reference: float = 1.0,
        amp_lr_min_factor: float = 1.0e-4,
        amp_lr_max_factor: float = 1.0,
        amp_lr_apply_source: bool = True,
        amp_lr_apply_lens_light: bool = True,
        amp_lr_apply_convergence: bool = False,
        prior_anchor_scale_source: float = 1.0,
        prior_anchor_scale_convergence: float = 1.0,
        langevin_noise_mode: str = "stochastic",
        source_likelihood_freeze_until_fraction: float = 0.0,
        lens_light_likelihood_freeze_until_fraction: float = 0.0,
        gradient_balance_diagnostics=None,
        individual_regularizer_gradient_diagnostics=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.amp_lr_precondition = bool(amp_lr_precondition)
        self.amp_lr_power = float(amp_lr_power)
        self.amp_lr_reference = float(amp_lr_reference)
        self.amp_lr_min_factor = float(amp_lr_min_factor)
        self.amp_lr_max_factor = float(amp_lr_max_factor)
        self.amp_lr_apply_source = bool(amp_lr_apply_source)
        self.amp_lr_apply_lens_light = bool(amp_lr_apply_lens_light)
        self.amp_lr_apply_convergence = bool(amp_lr_apply_convergence)
        self._amp_lr_last_amp_a = None
        self._amp_lr_last_amp_b = None

        self.use_lr_scheduler = bool(use_lr_scheduler)
        self.langevin_noise_mode = _slm_normalize_langevin_noise_mode(langevin_noise_mode)
        self._outer_iter = None
        self._outer_total = None
        self.source_light_likelihood_policy = SourceLightLikelihoodPolicy(
            source_likelihood_freeze_until_fraction
        )
        self._source_light_likelihood_last_external = None
        self.lens_light_likelihood_policy = LensLightLikelihoodPolicy(
            lens_light_likelihood_freeze_until_fraction
        )
        self._lens_light_likelihood_last_external = None
        self.gradient_balance_diagnostics_mode = _slm_parse_gradient_balance_diagnostics(
            gradient_balance_diagnostics
        )
        (
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        ) = _slm_parse_individual_regularizer_gradient_diagnostics(
            individual_regularizer_gradient_diagnostics
        )
        if (
            self.gradient_balance_diagnostics_mode == "off"
            and self.individual_regularizer_gradient_diagnostics_enabled
        ):
            warnings.warn(
                "gradient_balance_diagnostics.mode='off' disables "
                "individual_regularizer_gradient_diagnostics; continuing with "
                "individual diagnostics disabled because this policy is diagnostic-only",
                RuntimeWarning,
            )
            self.individual_regularizer_gradient_diagnostics_enabled = False
        self.include_xt_term = bool(include_xt_term)
        self.include_prior_term = bool(include_prior_term)
        self.prior_anchor_scale = {
            "source": _slm_positive_finite_float(prior_anchor_scale_source, "prior_anchor_scale_source"),
            "convergence": _slm_positive_finite_float(prior_anchor_scale_convergence, "prior_anchor_scale_convergence"),
        }

        self.update_mode = str(update_mode)

        base_tau = self.tau
        base_lr = self.lr
        self.base_lr = base_lr

        # LR per variable
        self.lr = {}
        self.lr["source"] = lr_source if lr_source is not None else base_lr
        self.lr["convergence"] = lr_conv if lr_conv is not None else base_lr

        # τ schedules
        self.tau_source_start = base_tau if tau_source_start is None else float(tau_source_start)
        self.tau_source_final = base_tau if tau_source_final is None else float(tau_source_final)
        self.tau_source_scheme = str(tau_source_scheme)

        self.tau_conv_start = base_tau if tau_conv_start is None else float(tau_conv_start)
        self.tau_conv_final = base_tau if tau_conv_final is None else float(tau_conv_final)
        self.tau_conv_scheme = str(tau_conv_scheme)

        self.tau_params = tau_params if tau_params else {}

        # momentum for HMC (per variable)
        default_m = 0.9 if self.mc_algo == "hmc" else 0.0  # unused for langevin

        self.momentum = {
            "source": float(default_m if (momentum_source is None and momentum is None)
                            else (momentum_source if momentum_source is not None else momentum)),
            "convergence": float(default_m if (momentum_conv is None and momentum is None)
                                else (momentum_conv if momentum_conv is not None else momentum)),
        }

        if self.mc_algo == "hmc":
            for k, v in self.momentum.items():
                if not (0.0 <= v < 1.0):
                    raise ValueError(f"momentum[{k}] must be in [0, 1). Got {v}.")

        # caches
        self._prior_score_cache = {"source": None, "convergence": None}
        self._velocity_cache = {"source": None, "convergence": None}

        # regularization schedules
        self.reg_source_start = float(reg_source_start)
        self.reg_source_final = float(reg_source_final)
        self.reg_source_scheme = str(reg_source_scheme)

        self.reg_conv_start = float(reg_conv_start)
        self.reg_conv_final = float(reg_conv_final)
        self.reg_conv_scheme = str(reg_conv_scheme)
        self.reg_coupling_start = float(reg_coupling_start)
        self.reg_coupling_final = float(reg_coupling_final)
        self.reg_coupling_scheme = str(reg_coupling_scheme)

        self.reg_delay_fraction = {
            "source": float(reg_source_delay_fraction),
            "convergence": float(reg_conv_delay_fraction),
            "coupling": float(reg_coupling_delay_fraction),
        }
        self.reg_warmup_fraction = {
            "source": float(reg_source_warmup_fraction),
            "convergence": float(reg_conv_warmup_fraction),
            "coupling": float(reg_coupling_warmup_fraction),
        }
        self.reg_hold_fraction = {
            "source": _slm_reg_hold_fraction(reg_source_hold_fraction, reg_source_delay_fraction),
            "convergence": _slm_reg_hold_fraction(reg_conv_hold_fraction, reg_conv_delay_fraction),
            "coupling": _slm_reg_hold_fraction(reg_coupling_hold_fraction, reg_coupling_delay_fraction),
        }
        self.reg_params = reg_params if reg_params else {}

        self.trajectory = None
        self.summary()

    def bind_source_light_likelihood_policy(self, *, stage_name, total_outer_steps, operator):
        return _slm_bind_source_light_likelihood_policy(
            self, stage_name=stage_name, total_outer_steps=total_outer_steps, operator=operator
        )

    def source_light_likelihood_uses_external(self):
        return _slm_source_light_likelihood_uses_external(self)

    def apply_source_light_likelihood_policy(self, operator):
        return _slm_apply_source_light_likelihood_policy(self, operator)

    def bind_lens_light_likelihood_policy(self, *, stage_name, total_outer_steps, operator):
        return _slm_bind_lens_light_likelihood_policy(
            self, stage_name=stage_name, total_outer_steps=total_outer_steps, operator=operator
        )

    def set_outer_iteration_context(self, outer_iter, outer_total):
        _slm_set_lens_light_outer_context(self, outer_iter, outer_total)

    def lens_light_likelihood_uses_external(self):
        return _slm_lens_light_likelihood_uses_external(self)

    def apply_lens_light_likelihood_policy(self, operator):
        return _slm_apply_lens_light_likelihood_policy(self, operator)


    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def summary(self):
        print("+" * 50)
        print("MCMC Sampler Summary")
        print("+" * 50)
        print(f"Prior Solver            : {self.prior_solver}")
        print(f"MCMC Algorithm          : {self.mc_algo}")
        print(f"Num Steps               : {self.num_steps}")
        print(f"Base Tau (parent)       : {self.tau}")
        print(f"Base LR  (parent)       : {getattr(self, 'base_lr', 'n/a')}")
        print(f"Use LR Scheduler        : {self.use_lr_scheduler}")
        print(f"Langevin noise mode     : {self.langevin_noise_mode}")
        print(f"Include xt term         : {self.include_xt_term}")
        print(f"Include prior term      : {self.include_prior_term}")
        print(f"Prior anchor scales     : {getattr(self, 'prior_anchor_scale', {})}")
        print(f"LR Min Ratio            : {self.lr_min_ratio}")
        print(f"Prior Sigma Min         : {self.prior_sigma_min}")
        print(f"Source endpoint freeze : {self.source_light_likelihood_policy.freeze_until_fraction}")
        print(f"Lens endpoint freeze   : {self.lens_light_likelihood_policy.freeze_until_fraction}")
        print(f"Gradient diagnostics    : {self.gradient_balance_diagnostics_mode}")
        print(
            "Individual reg diagnostics: %s (%s)"
            % (
                self.individual_regularizer_gradient_diagnostics_enabled,
                self.individual_regularizer_gradient_diagnostics_sampling,
            )
        )

        print("-" * 50)
        print("StrongLensingMCMCSampler variable-aware settings")
        print("-" * 50)
        print(f"Update mode             : {self.update_mode}")
        print(f"LR (source)             : {self.lr['source']}")
        print(f"LR (convergence)        : {self.lr['convergence']}")
        print(f"Amp-aware LR precond    : {getattr(self, 'amp_lr_precondition', False)}")
        print(f"  amp LR power/ref      : {getattr(self, 'amp_lr_power', 2.0)} / {getattr(self, 'amp_lr_reference', 1.0)}")
        print(f"  amp LR apply s/l/k    : {getattr(self, 'amp_lr_apply_source', True)} / {getattr(self, 'amp_lr_apply_lens_light', True)} / {getattr(self, 'amp_lr_apply_convergence', False)}")

        print("  Tau schedules")
        print(f"    Tau source start    : {self.tau_source_start}")
        print(f"    Tau source final    : {self.tau_source_final}")
        print(f"    Tau source scheme   : {self.tau_source_scheme}")
        print(f"    Tau conv start      : {self.tau_conv_start}")
        print(f"    Tau conv final      : {self.tau_conv_final}")
        print(f"    Tau conv scheme     : {self.tau_conv_scheme}")
        print(f"    Tau params          : {self.tau_params}")

        print("  Momentum (HMC)")
        print(f"    Momentum (source)   : {self.momentum['source']}")
        print(f"    Momentum (conv)     : {self.momentum['convergence']}")

        print("-" * 50)
        print("Regularization schedules (λ(ratio))")
        print("-" * 50)
        print("Regularizer schedules  : per-regularizer config")
        print(f"Reg warmup fractions    : {getattr(self, 'reg_warmup_fraction', {})}")
        print(f"Reg hold fractions      : {getattr(self, 'reg_hold_fraction', {})}")
        print(f"Reg params              : {self.reg_params}")
        print("Reg gradients tau-scaled: False")
        print("+" * 50, flush=True)

    # ------------------------------------------------------------------
    # Trajectory
    # ------------------------------------------------------------------
    def set_trajectory(self, traj):
        self.trajectory = traj

    def set_runtime_profiler(self, profiler):
        self.runtime_profiler = profiler

    # ------------------------------------------------------------------
    # Per-sample finite helpers (FIXED: class scope)
    # ------------------------------------------------------------------
    @staticmethod
    def _bad_mask_per_sample(t: torch.Tensor) -> torch.Tensor:
        flat = t.flatten(1)  # [B, -1]
        return ~torch.isfinite(flat).all(dim=1)  # [B]

    @staticmethod
    def _broadcast_mask(mask_b: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return mask_b.view(-1, *([1] * (like.ndim - 1)))

    def _zero_velocity_where_(self, var_name: str, mask_b: torch.Tensor) -> None:
        if self.mc_algo != "hmc":
            return
        v = self._velocity_cache.get(var_name, None)
        if v is None:
            return
        if mask_b.any():
            v = v.clone()
            v[mask_b] = 0.0
            self._velocity_cache[var_name] = v

    # ------------------------------------------------------------------
    # LR scheduling
    # ------------------------------------------------------------------
    def get_lr(self, var_name, ratio):
        p = 1
        multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
        return multiplier * self.lr[var_name]

    def _effective_lr(self, var_name, ratio, like_x=None):
        """Return the actual LR used by this MCMC variable.

        The effective LR combines, in order:
          1. the per-variable base LR (and optional global lr_min_ratio scheduler),
          2. the per-variable LR annealing factor, and
          3. optional amplitude-aware LR preconditioning.

        Without amplitude preconditioning this is a scalar float. With
        amplitude-aware LR preconditioning enabled, source/lens-light variables
        receive a tensor LR factor broadcastable to [B,C,H,W], so different
        photometric bands can use different effective step sizes.
        """
        base = float(self.get_lr(var_name, ratio)) if self.use_lr_scheduler else float(self.lr[var_name])
        base *= _slm_lr_anneal_factor(self, var_name, ratio)
        return _slm_precondition_lr(self, var_name, base, like_x=like_x)

    # ------------------------------------------------------------------
    # λ scheduling
    # ------------------------------------------------------------------
    def _compute_reg_scale_for_var(self, var_name: str, ratio: float, delay_fraction: float = 0.0) -> float:
        if var_name == "source":
            r0, r1 = self.reg_source_start, self.reg_source_final
            scheme = self.reg_source_scheme
        elif var_name == "coupling":
            r0, r1 = self.reg_coupling_start, self.reg_coupling_final
            scheme = self.reg_coupling_scheme
        else:
            r0, r1 = self.reg_conv_start, self.reg_conv_final
            scheme = self.reg_conv_scheme

        delay_value = self.reg_delay_fraction.get(var_name, delay_fraction)
        warmup_value = self.reg_warmup_fraction.get(var_name, 0.0)
        hold_value = self.reg_hold_fraction.get(var_name, delay_value)
        return _slm_windowed_schedule_value(
            ratio,
            r0,
            r1,
            scheme,
            params=self.reg_params,
            warmup_fraction=warmup_value,
            hold_fraction=hold_value,
        )

    # ------------------------------------------------------------------
    # τ scheduling
    # ------------------------------------------------------------------
    def _compute_tau_for_var(self, var_name, ratio):
        if var_name == "source":
            t0, t1 = self.tau_source_start, self.tau_source_final
            scheme = self.tau_source_scheme
        else:
            t0, t1 = self.tau_conv_start, self.tau_conv_final
            scheme = self.tau_conv_scheme

        r = float(np.clip(ratio, 0.0, 1.0))

        if scheme == "linear":
            f = r
        elif scheme == "cosine":
            f = 0.5 * (1.0 - np.cos(np.pi * r))
        elif scheme == "power":
            p = float(self.tau_params.get("power", 2.0))
            f = r ** p
        elif scheme == "exp":
            k = float(self.tau_params.get("k", 4.0))
            f = 1.0 - np.exp(-k * r)
        elif scheme == "log":
            f = np.log(1.0 + r * (np.e - 1.0)) / np.log(np.e)
        else:
            raise ValueError(f"Unknown tau scheme: {scheme}")

        return float(t0 + (t1 - t0) * float(f))

    # ------------------------------------------------------------------
    # Quasar helpers (unchanged)
    # ------------------------------------------------------------------
    def _has_quasar_regularizer(self, operator):
        regs_dict = getattr(operator, "regularizers", None)
        if regs_dict is None:
            return False
        for regs in regs_dict.values():
            for r in regs:
                func = r.get("func")
                cls_name = getattr(getattr(func, "__class__", type(func)), "__name__")
                if cls_name == "QuasarPairwiseOverlapRegularizer":
                    return True
        return False

    def _get_quasar_peaks(self, operator):
        return getattr(operator, "quasar_theta_ij", None)

    def _compute_qso_beta(self, kappa, operator):
        if not self._has_quasar_regularizer(operator):
            return None
        theta = self._get_quasar_peaks(operator)
        if theta is None:
            return None
        try:
            beta = operator.phys.backproject_peaks_to_source_pixels(theta.to(kappa.device), kappa)
            return beta.detach()
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Prior score (per variable)
    # ------------------------------------------------------------------
    def prepare_prior_score_var(self, var_name, x0hat, xt, model, sigma):
        if not self.include_prior_term:
            self._prior_score_cache[var_name] = None
            return

        solver = self.prior_solver
        if solver == "score-min":
            self._prior_score_cache[var_name] = model.score(x0hat, self.prior_sigma_min).detach()
        elif solver == "score-t":
            self._prior_score_cache[var_name] = model.score(xt, sigma).detach()
        elif solver == "gaussian":
            self._prior_score_cache[var_name] = (x0hat - xt).detach() / (sigma ** 2)
        elif solver == "exact":
            self._prior_score_cache[var_name] = None
        else:
            raise NotImplementedError(f"Unknown prior_solver={solver}")

    def get_prior_score_var(self, var_name, x, x0hat, xt, model, sigma):
        if not self.include_prior_term:
            return torch.zeros_like(x)

        cached = self._prior_score_cache.get(var_name, None)
        if cached is not None:
            return cached

        if self.prior_solver in ("score-min", "score-t", "gaussian"):
            raise KeyError(
                f"Missing cached prior score for {var_name!r} with prior_solver={self.prior_solver}. "
                "Semantic coupled/hybrid modes must populate this through the prior adapter."
            )

        if self.prior_solver == "exact":
            if model is None:
                raise KeyError(
                    f"No marginal prior model for {var_name!r}; expected a cached semantic prior score "
                    "from the prior adapter in coupled/hybrid mode."
                )
            return model.score(x, torch.tensor(self.prior_sigma_min, device=x.device)).detach()

        raise NotImplementedError(f"Unknown prior_solver={self.prior_solver}")

    def _prior_anchor_term(self, var_name, xt_term, prior_term):
        scale = self.prior_anchor_scale.get(var_name, 1.0)
        return float(scale) * (xt_term + prior_term)

    # ------------------------------------------------------------------
    # Score (per variable)
    # ------------------------------------------------------------------
    def score_fn_var(
        self,
        var_name,
        state,
        x,
        x0hat,
        model,
        xt,
        operator,
        measurement,
        sigma,
        ratio,
        *,
        detail=False,
        verbose=False,
        prior_latents=None,
        collect_individual_reg_grad_diagnostics=False,
    ):
        collect_individual_reg_grad_diagnostics = bool(
            collect_individual_reg_grad_diagnostics
            and self.gradient_balance_diagnostics_mode == "full"
        )
        if var_name == "source":
            s_src, s_kap, wrt_idx = x, state["convergence"], 0
        else:
            s_src, s_kap, wrt_idx = state["source"], x, 1

        reg_scales = {
            "source": 1.0,
            "convergence": 1.0,
            "lens_light": 1.0,
            "image_plane": 1.0,
            "regularizer_ratio": float(np.clip(ratio, 0.0, 1.0)),
            "regularizer_stage": "daps",
        }

        regularizer_configured = _slm_regularization_configured_for_wrt(operator, var_name, reg_scales, x=x)
        regularizer_active = _slm_regularization_active_for_wrt(operator, var_name, reg_scales, x=x)
        active_reg_scales = reg_scales if regularizer_configured else _slm_zero_reg_scales(reg_scales)

        with runtime_section(self, "mcmc/operator_gradient", detail=True):
            grad_active, loss_components = operator.gradient(
                s_src,
                s_kap,
                y=measurement,
                wrt=wrt_idx,
                return_loss=True,
                return_components=True,
                return_gradient_decomposition=True,
                return_reg_grad_details=bool(collect_individual_reg_grad_diagnostics),
                verbose=verbose,
                reg_scales=active_reg_scales,
                source_prior_latent=_slm_prior_latent(prior_latents, "source"),
                kappa_prior_latent=_slm_prior_latent(prior_latents, "convergence"),
            )
        data_loss = loss_components.get("loss_vec", torch.as_tensor(0.0, device=grad_active.device))

        grad_data, grad_reg = _slm_extract_data_and_regularizer_gradients(
            loss_components,
            grad_active,
            regularizer_active=regularizer_active,
        )

        tau_eff = self._compute_tau_for_var(var_name, ratio)
        if self.gradient_balance_diagnostics_mode == "full":
            loss_components = _slm_add_grad_balance_components(
                loss_components,
                var_name,
                grad_data,
                grad_reg,
                tau_eff,
                regularizer_active=regularizer_active,
            )
            if collect_individual_reg_grad_diagnostics:
                loss_components["_individual_reg_grad_diagnostics"] = _slm_add_individual_grad_balance_components(
                    loss_components, var_name, grad_data, tau_eff
                )

        # DAPS and PnP-DM share one statistically normalized data-energy scale.
        # Regularizer scores stay controlled by their own weights and schedules.
        data_term = -grad_data * _slm_data_energy_scale(tau_eff)
        reg_term = -grad_reg

        xt_term = (xt - x) / (sigma ** 2) if self.include_xt_term else torch.zeros_like(x)
        prior_term = self.get_prior_score_var(var_name, x, x0hat, xt, model, sigma)

        prior_anchor_term = self._prior_anchor_term(var_name, xt_term, prior_term)
        cur_score = data_term + reg_term + prior_anchor_term

        if detail:
            return cur_score, data_loss, data_term, xt_term, prior_term, loss_components

        return cur_score, data_loss

    # ------------------------------------------------------------------
    # Prepare / update (per variable)
    # ------------------------------------------------------------------
    def mc_prepare_var(self, var_name, like_x):
        if self.mc_algo == "hmc":
            self._velocity_cache[var_name] = torch.randn_like(like_x)

    def mc_update_var(self, var_name, x, cur_score, lr, epsilon):
        lr_t = _slm_lr_like(lr, x)
        if self.mc_algo == "langevin":
            return x + lr_t * cur_score + torch.sqrt(2.0 * lr_t) * epsilon

        if self.mc_algo == "hmc":
            step_size = torch.sqrt(lr_t)
            v = self._velocity_cache[var_name]
            v = (
                self.momentum[var_name] * v
                + step_size * cur_score
                + np.sqrt(2.0 * (1.0 - self.momentum[var_name])) * epsilon
            )
            x_new = x + v * step_size
            self._velocity_cache[var_name] = v
            return x_new

        raise NotImplementedError(f"mc_algo={self.mc_algo}")

    # ------------------------------------------------------------------
    # Single-variable sampler (freeze-at-zero)
    # ------------------------------------------------------------------
    def sample_var(
        self,
        var_name,
        state,
        x0hat,
        xt,
        model,
        operator,
        measurement,
        sigma,
        ratio,
        record: bool = False,
        verbose: bool = False,
        outer_iter=None,
    ):
        _slm_refresh_amp_lr_values(self, operator, state, measurement)
        lr = self._effective_lr(var_name, ratio, like_x=x0hat)

        self.mc_prepare_var(var_name, x0hat)
        self.prepare_prior_score_var(var_name, x0hat, xt, model, sigma)

        x = x0hat.clone().detach()
        B = x.shape[0]
        alive = torch.ones(B, device=x.device, dtype=torch.bool)  # True = still updating
        warned = False

        grad_f = None
        epsilon = torch.zeros_like(x)
        last_score = None
        last_loss = None
        loss_buf = self._new_loss_component_buffer()
        individual_grad_buf = self._new_loss_component_buffer()
        individual_grad_checkpoint_steps = _slm_individual_regularizer_gradient_checkpoint_steps(
            self.num_steps,
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        )

        pbar = progress_range(self.num_steps) if verbose else range(self.num_steps)
        for inner_step in pbar:
            collect_individual_reg_grad_diagnostics = bool(
                record and int(inner_step) in individual_grad_checkpoint_steps
            )
            # keep dead pinned to zero
            dead = ~alive
            if dead.any():
                x = x.clone()
                x[dead] = 0.0

            cur_score, fitting_loss, *detail_rest = self.score_fn_var(
                var_name=var_name,
                state=state,
                x=x,
                x0hat=x0hat,
                model=model,
                xt=xt,
                operator=operator,
                measurement=measurement,
                sigma=sigma,
                ratio=ratio,
                detail=True,
                verbose=False,
                prior_latents=x0hat,
                collect_individual_reg_grad_diagnostics=collect_individual_reg_grad_diagnostics,
            )
            loss_components = detail_rest[-1] if detail_rest and isinstance(detail_rest[-1], dict) else None
            if record:
                self._update_loss_component_buffer(loss_buf, loss_components)
                if isinstance(loss_components, dict):
                    self._update_loss_component_buffer(
                        individual_grad_buf,
                        loss_components.get("_individual_reg_grad_diagnostics", None),
                    )
            last_score = cur_score
            last_loss = fitting_loss

            if record and grad_f is None:
                grad_f = cur_score.detach()

            # freeze newly bad scores (before update)
            bad_score = self._bad_mask_per_sample(cur_score)
            new_dead = alive & bad_score
            if new_dead.any():
                if not warned:
                    print(
                        f"[StrongLensingMCMCSampler] NaN/Inf score in {var_name}: "
                        f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at 0",
                        flush=True,
                    )
                    warned = True
                alive[new_dead] = False
                x = x.clone()
                x[new_dead] = 0.0
                self._zero_velocity_where_(var_name, new_dead)

            epsilon = _slm_langevin_epsilon(self, x)
            epsilon = _slm_apply_lens_light_footprint_noise_for_sampler(self, operator, var_name, epsilon)

            # block dead entries from affecting update/HMC velocity
            dead = ~alive
            if dead.any():
                cur_score = cur_score.clone()
                epsilon = epsilon.clone()
                cur_score[dead] = 0.0
                epsilon[dead] = 0.0
                self._zero_velocity_where_(var_name, dead)

            x_new = self.mc_update_var(var_name, x, cur_score, lr, epsilon)

            # apply update only to alive entries
            if dead.any():
                alive_view = self._broadcast_mask(alive, x)
                x = torch.where(alive_view, x_new, x)
            else:
                x = x_new

            # freeze if x becomes bad (after update)
            bad_x = self._bad_mask_per_sample(x)
            new_dead = alive & bad_x
            if new_dead.any():
                if not warned:
                    print(
                        f"[StrongLensingMCMCSampler] NaN/Inf state in {var_name}: "
                        f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at 0",
                        flush=True,
                    )
                    warned = True
                alive[new_dead] = False
                x = x.clone()
                x[new_dead] = 0.0
                self._zero_velocity_where_(var_name, new_dead)

        if record:
            qso_beta = None
            if var_name == "convergence":
                qso_beta = self._compute_qso_beta(x, operator)

            self._record(
                x,
                epsilon,
                (last_loss.sqrt() if last_loss is not None else torch.tensor(float("nan"), device=x.device)),
                grad_f if grad_f is not None else torch.zeros_like(x),
                (last_score if last_score is not None else torch.zeros_like(x)),
                var_name,
                qso_beta=qso_beta,
            )
            self._record_loss_component_summary(
                loss_buf,
                grad_balance_bufs=[loss_buf, individual_grad_buf],
                outer_iter=outer_iter,
                outer_ratio=ratio,
            )

        return x.detach()

    def _record(self, x, epsilon, loss, grad_f, grad_l, var_name, qso_beta=None):
        if self.trajectory is None:
            return
        self.trajectory.add_mcmc_gradient_pair(var_name, grad_f, grad_l)
        self.trajectory.add_value(f"{var_name}_loss", loss)
        if qso_beta is not None:
            self.trajectory.add_tensor(f"{var_name}_qso_beta", qso_beta)

    def _new_loss_component_buffer(self):
        return {"first": None, "last": None, "sum": {}, "n": 0}

    @staticmethod
    def _detach_component_values(components):
        if not isinstance(components, dict):
            return None
        out = {}
        for k, v in components.items():
            if str(k).startswith("_"):
                continue
            if torch.is_tensor(v):
                vv = v.detach().cpu().float()
                if vv.ndim == 0:
                    vv = vv.view(1)
                if vv.ndim > 1:
                    continue
                out[str(k)] = vv
        return out

    def _update_loss_component_buffer(self, buf, components):
        vals = self._detach_component_values(components)
        if not vals:
            return
        if buf["first"] is None:
            buf["first"] = {k: v.clone() for k, v in vals.items()}
        buf["last"] = {k: v.clone() for k, v in vals.items()}
        for k, v in vals.items():
            if k not in buf["sum"]:
                buf["sum"][k] = v.clone()
            else:
                try:
                    buf["sum"][k] = buf["sum"][k] + v
                except Exception:
                    pass
        buf["n"] += 1

    def _record_loss_component_summary(self, buf, grad_balance_bufs=None, *, outer_iter=None, outer_ratio=None):
        if self.trajectory is None or not isinstance(buf, dict) or buf.get("n", 0) <= 0:
            return

        def mean_from_buffer(one_buf):
            if not isinstance(one_buf, dict) or one_buf.get("n", 0) <= 0:
                return {}
            n = max(int(one_buf.get("n", 0)), 1)
            return {k: v / float(n) for k, v in (one_buf.get("sum") or {}).items()}

        def first_last_from_buffer(one_buf):
            if not isinstance(one_buf, dict):
                return {}, {}
            return one_buf.get("first") or {}, one_buf.get("last") or {}

        first, last = first_last_from_buffer(buf)
        mean = mean_from_buffer(buf)
        all_bufs = grad_balance_bufs if grad_balance_bufs is not None else [buf]

        emitted = set()

        def add(name, val):
            if name in emitted:
                return
            if val is not None and torch.is_tensor(val):
                self.trajectory.add_value(name, val)
                emitted.add(name)

        if outer_iter is not None:
            try:
                self.trajectory.add_value("mcmc_outer_iter", float(outer_iter))
            except Exception:
                pass
        if outer_ratio is not None:
            try:
                self.trajectory.add_value("mcmc_outer_ratio", float(outer_ratio))
            except Exception:
                pass

        def add_grad_balance_from_buffer(gbuf):
            for k, v in sorted(mean_from_buffer(gbuf).items()):
                if k.startswith("grad_balance_") and k.endswith("_vec"):
                    short = k[len("grad_balance_"):-len("_vec")]
                    add(f"mcmc_grad_{short}_mean", v)

        def add_detail_losses_from_buffer(lbuf):
            """Record per-regularizer detail losses from each variable buffer.

            Joint samplers keep one loss buffer per updated variable. A
            per-regularizer loss is only present in the buffer for variables
            listed in that regularizer's ``target_variables``. Recording only
            the representative/primary buffer silently drops source- and
            lens-light-only regularizers when the primary buffer is convergence.
            """
            for k, v in sorted(mean_from_buffer(lbuf).items()):
                if k.startswith("reg_loss_detail_") and k.endswith("_scaled_vec"):
                    short = k[len("reg_loss_"):-len("_scaled_vec")]
                    add(f"mcmc_loss_reg_{short}_mean", v)
                elif k.startswith("reg_loss_detail_") and k.endswith("_schedule_vec"):
                    short = k[len("reg_loss_"):-len("_schedule_vec")]
                    add(f"mcmc_loss_reg_{short}_schedule_mean", v)
                elif k.startswith("reg_loss_detail_") and k.endswith("_vec") and not k.endswith("_schedule_vec"):
                    short = k[len("reg_loss_"):-len("_vec")]
                    add(f"mcmc_loss_reg_{short}_raw_mean", v)
                elif k.startswith("reg_diag_detail_") and k.endswith("_vec"):
                    short = k[len("reg_diag_detail_"):-len("_vec")]
                    add(f"mcmc_reg_diag_{short}_mean", v)

        add("mcmc_loss_total_first", first.get("loss_vec"))
        add("mcmc_loss_total_last", last.get("loss_vec"))
        add("mcmc_loss_total_mean", mean.get("loss_vec"))
        add("mcmc_loss_data_mean", mean.get("loss_data_vec"))
        _slm_add_measurement_likelihood_diagnostics(mean, add)

        # Aggregate target losses are variable-specific in joint sampling. Use
        # the first buffer that actually contains each key instead of assuming
        # the representative buffer saw every source/kappa/light regularizer.
        for src_key, out_key in (
            ("reg_loss_source_scaled_vec", "mcmc_loss_reg_source_mean"),
            ("reg_loss_kappa_scaled_vec", "mcmc_loss_reg_kappa_mean"),
            ("reg_loss_lens_light_scaled_vec", "mcmc_loss_reg_lens_light_mean"),
            ("reg_loss_coupling_scaled_vec", "mcmc_loss_reg_coupling_mean"),
            ("reg_loss_coupling_vec", "mcmc_loss_reg_coupling_raw_mean"),
        ):
            if src_key in mean:
                add(out_key, mean.get(src_key))
            for b in all_bufs:
                bm = mean_from_buffer(b)
                if src_key in bm:
                    add(out_key, bm.get(src_key))
                    break

        # Coupling sub-terms remain representative-buffer diagnostics, because
        # their names already identify the physical coupling component rather
        # than a single scheduled regularizer entry.
        for k, v in sorted(mean.items()):
            if k.startswith("reg_loss_coupling_") and k.endswith("_scaled_vec"):
                short = k[len("reg_loss_"):-len("_scaled_vec")]
                add(f"mcmc_loss_{short}_mean", v)
            elif k.startswith("reg_loss_coupling_") and k.endswith("_vec"):
                short = k[len("reg_loss_"):-len("_vec")]
                add(f"mcmc_loss_{short}_raw_mean", v)

        # Per-regularizer details and gradient-balance terms must be merged from
        # every variable buffer. Otherwise target_variables=[source] or
        # target_variables=[lens_light] entries are absent when convergence is
        # used as the primary buffer.
        for lbuf in all_bufs:
            add_detail_losses_from_buffer(lbuf)
        for gbuf in all_bufs:
            add_grad_balance_from_buffer(gbuf)

    # ------------------------------------------------------------------
    # Joint sampler (freeze-at-zero per variable)
    # ------------------------------------------------------------------
    def sample_joint(
        self,
        xt_dict,
        model_dict,
        x0hat_dict,
        operator,
        measurement,
        sigma_dict,
        *,
        ratio=1.0,
        which=("source", "convergence"),
        record: bool = False,
        verbose: bool = False,
        prior_adapter=None,
        outer_iter=None,
    ):
        VARS = tuple(k for k in ("source", "convergence") if k in which)

        state = {
            "source": x0hat_dict["source"].clone().detach(),
            "convergence": x0hat_dict["convergence"].clone().detach(),
        }

        x0hat = {"source": x0hat_dict["source"], "convergence": x0hat_dict["convergence"]}
        xt = {"source": xt_dict["source"], "convergence": xt_dict["convergence"]}
        model = {"source": model_dict["source"], "convergence": model_dict["convergence"]}
        sig = {"source": sigma_dict["source"], "convergence": sigma_dict["convergence"]}

        lr = {
            "source": self._effective_lr("source", ratio, like_x=state["source"]),
            "convergence": self._effective_lr("convergence", ratio, like_x=state["convergence"]),
        }

        for v in VARS:
            self.mc_prepare_var(v, x0hat[v])
            self.prepare_prior_score_var(v, x0hat[v], xt[v], model[v], sig[v])

        frozen_state = {
            "source": state["source"].clone().detach(),
            "convergence": state["convergence"].clone().detach(),
        }

        B = state["source"].shape[0]
        alive = {v: torch.ones(B, device=state[v].device, dtype=torch.bool) for v in VARS}
        warned = {v: False for v in VARS}

        buf = {
            v: {
                "grad_first": None,
                "grad_last": None,
                "last_loss": None,
                "last_eps": None,
                "loss_buf": self._new_loss_component_buffer(),
                "individual_grad_buf": self._new_loss_component_buffer(),
            }
            for v in VARS
        }
        individual_grad_checkpoint_steps = _slm_individual_regularizer_gradient_checkpoint_steps(
            self.num_steps,
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        )
        collect_individual_reg_grad_diagnostics = False

        def _view_state_for_grad(var_name):
            if self.update_mode not in ("jacobi", "gauss_seidel"):
                raise ValueError(f"Unknown update_mode={self.update_mode}")
            return frozen_state if self.update_mode == "jacobi" else state

        def _freeze(var_name: str, new_dead: torch.Tensor, reason: str):
            if not new_dead.any():
                return
            if not warned[var_name]:
                print(
                    f"[StrongLensingMCMCSampler] {reason} in {var_name}: "
                    f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at 0",
                    flush=True,
                )
                warned[var_name] = True
            alive[var_name][new_dead] = False
            state[var_name] = state[var_name].clone()
            state[var_name][new_dead] = 0.0
            self._zero_velocity_where_(var_name, new_dead)

        def _update_var(var_name: str):
            # pin dead to zero
            dead = ~alive[var_name]
            if dead.any():
                state[var_name] = state[var_name].clone()
                state[var_name][dead] = 0.0

            vs = _view_state_for_grad(var_name)

            cur_score, data_loss, *detail_rest = self.score_fn_var(
                var_name=var_name,
                state={"source": vs["source"], "convergence": vs["convergence"]},
                x=state[var_name],
                x0hat=x0hat[var_name],
                model=model.get(var_name, None),
                xt=xt[var_name],
                operator=operator,
                measurement=measurement,
                sigma=sig[var_name],
                ratio=ratio,
                detail=True,
                verbose=False,
                prior_latents=x0hat,
                collect_individual_reg_grad_diagnostics=collect_individual_reg_grad_diagnostics,
            )

            loss_components = detail_rest[-1] if detail_rest and isinstance(detail_rest[-1], dict) else None
            if record:
                self._update_loss_component_buffer(buf[var_name]["loss_buf"], loss_components)
                if isinstance(loss_components, dict):
                    self._update_loss_component_buffer(
                        buf[var_name]["individual_grad_buf"],
                        loss_components.get("_individual_reg_grad_diagnostics", None),
                    )

            # freeze bad score before update

            _freeze(var_name, alive[var_name] & self._bad_mask_per_sample(cur_score), "NaN/Inf score")

            eps = _slm_langevin_epsilon(self, state[var_name])

            # block dead entries from update / HMC velocity
            dead = ~alive[var_name]
            if dead.any():
                cur_score = cur_score.clone()
                eps = eps.clone()
                cur_score[dead] = 0.0
                eps[dead] = 0.0
                self._zero_velocity_where_(var_name, dead)

            x_new = self.mc_update_var(var_name, state[var_name], cur_score, lr[var_name], eps)

            if dead.any():
                alive_view = self._broadcast_mask(alive[var_name], state[var_name])
                state[var_name] = torch.where(alive_view, x_new, state[var_name])
            else:
                state[var_name] = x_new

            # freeze bad state after update
            _freeze(var_name, alive[var_name] & self._bad_mask_per_sample(state[var_name]), "NaN/Inf state")

            if record:
                if buf[var_name]["grad_first"] is None:
                    buf[var_name]["grad_first"] = cur_score.detach()
                buf[var_name]["grad_last"] = cur_score.detach()
                buf[var_name]["last_loss"] = data_loss
                buf[var_name]["last_eps"] = eps

            # ensure dead stay zero
            dead = ~alive[var_name]
            if dead.any():
                state[var_name] = state[var_name].clone()
                state[var_name][dead] = 0.0

        steps = self.num_steps
        pbar = progress_range(steps) if verbose else range(steps)
        for inner_step in pbar:
            collect_individual_reg_grad_diagnostics = bool(
                record and int(inner_step) in individual_grad_checkpoint_steps
            )
            if "source" in VARS:
                _update_var("source")
            if "convergence" in VARS:
                _update_var("convergence")

            if self.update_mode == "jacobi":
                frozen_state["source"] = state["source"].clone().detach()
                frozen_state["convergence"] = state["convergence"].clone().detach()

        if record and (self.trajectory is not None):
            for v in VARS:
                last_loss = buf[v]["last_loss"]
                if last_loss is None:
                    self._record(
                        state[v],
                        torch.zeros_like(state[v]),
                        torch.tensor(float("nan"), device=state[v].device),
                        torch.zeros_like(state[v]),
                        torch.zeros_like(state[v]),
                        v,
                        qso_beta=None,
                    )
                    continue

                qso_beta = None
                if v == "convergence":
                    qso_beta = self._compute_qso_beta(state["convergence"], operator)

                self._record(
                    state[v],
                    buf[v]["last_eps"],
                    last_loss.sqrt(),
                    buf[v]["grad_first"],
                    buf[v]["grad_last"],
                    v,
                    qso_beta=qso_beta,
                )
            primary = "convergence" if "convergence" in buf else VARS[0]
            self._record_loss_component_summary(
                buf[primary]["loss_buf"],
                grad_balance_bufs=(
                    [buf[v]["loss_buf"] for v in VARS if v in buf]
                    + [buf[v]["individual_grad_buf"] for v in VARS if v in buf]
                ),
                outer_iter=outer_iter,
                outer_ratio=ratio,
            )

        return state["source"].detach(), state["convergence"].detach()


class _StrongLensingPnPMCMCSamplerBase(nn.Module):
    """
    PnP-DM-style sampler for strong lensing.

    Modified here:
      - per-sample NaN/Inf handling with freeze-at-x_ref (NOT zeros):
            * once a batch entry becomes bad, pin it to x_ref and stop updating it
              for the rest of this call.
            * prints one warning per variable per call.
      - FIXED: helper methods are defined at class scope (not inside another method).
    """

    def __init__(
        self,
        *,
        num_steps,
        use_lr_scheduler=False,
        lr=1e-5,
        lr_source=None,
        lr_conv=None,
        lr_min_ratio=0.01,
        tau=0.01,
        tau_source_start=None,
        tau_source_final=None,
        tau_source_scheme="linear",
        tau_conv_start=None,
        tau_conv_final=None,
        tau_conv_scheme="linear",
        tau_params=None,
        update_mode="jacobi",  # "gauss_seidel" | "jacobi"
        reg_source_start: float = 1.0,
        reg_source_final: float = 1.0,
        reg_source_scheme: str = "linear",
        reg_source_delay_fraction: float = 0.0,
        reg_source_warmup_fraction: float = 0.0,
        reg_source_hold_fraction=None,
        reg_conv_start: float = 1.0,
        reg_conv_final: float = 1.0,
        reg_conv_scheme: str = "linear",
        reg_conv_delay_fraction: float = 0.0,
        reg_conv_warmup_fraction: float = 0.0,
        reg_conv_hold_fraction=None,
        reg_coupling_start: float = 1.0,
        reg_coupling_final: float = 1.0,
        reg_coupling_scheme: str = "linear",
        reg_coupling_delay_fraction: float = 0.0,
        reg_coupling_warmup_fraction: float = 0.0,
        reg_coupling_hold_fraction=None,
        reg_params=None,
        amp_lr_precondition: bool = False,
        amp_lr_power: float = 2.0,
        amp_lr_reference: float = 1.0,
        amp_lr_min_factor: float = 1.0e-4,
        amp_lr_max_factor: float = 1.0,
        amp_lr_apply_source: bool = True,
        amp_lr_apply_lens_light: bool = True,
        amp_lr_apply_convergence: bool = False,
        langevin_noise_mode: str = "stochastic",
        source_likelihood_freeze_until_fraction: float = 0.0,
        lens_light_likelihood_freeze_until_fraction: float = 0.0,
        gradient_balance_diagnostics=None,
        individual_regularizer_gradient_diagnostics=None,
        **kwargs,
    ):
        super().__init__()
        self.amp_lr_precondition = bool(amp_lr_precondition)
        self.amp_lr_power = float(amp_lr_power)
        self.amp_lr_reference = float(amp_lr_reference)
        self.amp_lr_min_factor = float(amp_lr_min_factor)
        self.amp_lr_max_factor = float(amp_lr_max_factor)
        self.amp_lr_apply_source = bool(amp_lr_apply_source)
        self.amp_lr_apply_lens_light = bool(amp_lr_apply_lens_light)
        self.amp_lr_apply_convergence = bool(amp_lr_apply_convergence)
        self._amp_lr_last_amp_a = None
        self._amp_lr_last_amp_b = None
        self.update_mode = str(update_mode)
        self.langevin_noise_mode = _slm_normalize_langevin_noise_mode(langevin_noise_mode)
        self._outer_iter = None
        self._outer_total = None
        self.source_light_likelihood_policy = SourceLightLikelihoodPolicy(
            source_likelihood_freeze_until_fraction
        )
        self._source_light_likelihood_last_external = None
        self.lens_light_likelihood_policy = LensLightLikelihoodPolicy(
            lens_light_likelihood_freeze_until_fraction
        )
        self._lens_light_likelihood_last_external = None
        self.gradient_balance_diagnostics_mode = _slm_parse_gradient_balance_diagnostics(
            gradient_balance_diagnostics
        )
        (
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        ) = _slm_parse_individual_regularizer_gradient_diagnostics(
            individual_regularizer_gradient_diagnostics
        )
        if (
            self.gradient_balance_diagnostics_mode == "off"
            and self.individual_regularizer_gradient_diagnostics_enabled
        ):
            warnings.warn(
                "gradient_balance_diagnostics.mode='off' disables "
                "individual_regularizer_gradient_diagnostics; continuing with "
                "individual diagnostics disabled because this policy is diagnostic-only",
                RuntimeWarning,
            )
            self.individual_regularizer_gradient_diagnostics_enabled = False

        self.num_steps = int(num_steps)
        self.use_lr_scheduler = bool(use_lr_scheduler)

        self.base_lr = lr
        self.base_tau = tau

        self.lr = {}
        self.lr["source"] = lr_source if lr_source is not None else lr
        self.lr["convergence"] = lr_conv if lr_conv is not None else lr
        self.lr_min_ratio = lr_min_ratio

        tau_source = kwargs.pop("tau_source", None)
        tau_conv   = kwargs.pop("tau_conv", None)

        if tau_source is not None:
            if tau_source_start is None:
                tau_source_start = tau_source
            if tau_source_final is None:
                tau_source_final = tau_source

        if tau_conv is not None:
            if tau_conv_start is None:
                tau_conv_start = tau_conv
            if tau_conv_final is None:
                tau_conv_final = tau_conv
                
        base_tau = tau
        self.tau_source_start = base_tau if tau_source_start is None else float(tau_source_start)
        self.tau_source_final = base_tau if tau_source_final is None else float(tau_source_final)
        self.tau_source_scheme = str(tau_source_scheme)

        self.tau_conv_start = base_tau if tau_conv_start is None else float(tau_conv_start)
        self.tau_conv_final = base_tau if tau_conv_final is None else float(tau_conv_final)
        self.tau_conv_scheme = str(tau_conv_scheme)

        self.tau_params = tau_params if tau_params is not None else {}

        self.tau = {"source": self.tau_source_start, "convergence": self.tau_conv_start}

        self.reg_source_start = float(reg_source_start)
        self.reg_source_final = float(reg_source_final)
        self.reg_source_scheme = str(reg_source_scheme)

        self.reg_conv_start = float(reg_conv_start)
        self.reg_conv_final = float(reg_conv_final)
        self.reg_conv_scheme = str(reg_conv_scheme)
        self.reg_coupling_start = float(reg_coupling_start)
        self.reg_coupling_final = float(reg_coupling_final)
        self.reg_coupling_scheme = str(reg_coupling_scheme)

        self.reg_delay_fraction = {
            "source": float(reg_source_delay_fraction),
            "convergence": float(reg_conv_delay_fraction),
            "coupling": float(reg_coupling_delay_fraction),
        }
        self.reg_warmup_fraction = {
            "source": float(reg_source_warmup_fraction),
            "convergence": float(reg_conv_warmup_fraction),
            "coupling": float(reg_coupling_warmup_fraction),
        }
        self.reg_hold_fraction = {
            "source": _slm_reg_hold_fraction(reg_source_hold_fraction, reg_source_delay_fraction),
            "convergence": _slm_reg_hold_fraction(reg_conv_hold_fraction, reg_conv_delay_fraction),
            "coupling": _slm_reg_hold_fraction(reg_coupling_hold_fraction, reg_coupling_delay_fraction),
        }
        self.reg_params = reg_params if reg_params is not None else {}

        self._x_ref = {"source": None, "convergence": None}

        self.trajectory = None
        self.summary()

    def bind_source_light_likelihood_policy(self, *, stage_name, total_outer_steps, operator):
        return _slm_bind_source_light_likelihood_policy(
            self, stage_name=stage_name, total_outer_steps=total_outer_steps, operator=operator
        )

    def source_light_likelihood_uses_external(self):
        return _slm_source_light_likelihood_uses_external(self)

    def apply_source_light_likelihood_policy(self, operator):
        return _slm_apply_source_light_likelihood_policy(self, operator)

    def bind_lens_light_likelihood_policy(self, *, stage_name, total_outer_steps, operator):
        return _slm_bind_lens_light_likelihood_policy(
            self, stage_name=stage_name, total_outer_steps=total_outer_steps, operator=operator
        )

    def set_outer_iteration_context(self, outer_iter, outer_total):
        _slm_set_lens_light_outer_context(self, outer_iter, outer_total)

    def lens_light_likelihood_uses_external(self):
        return _slm_lens_light_likelihood_uses_external(self)

    def apply_lens_light_likelihood_policy(self, operator):
        return _slm_apply_lens_light_likelihood_policy(self, operator)


    def summary(self):
        print("+" * 50)
        print("PnP-DM StrongLensing Sampler Summary")
        print("+" * 50)
        print(f"Num Steps              : {self.num_steps}")
        print(f"Update mode            : {self.update_mode}")
        print(f"Use LR Scheduler       : {self.use_lr_scheduler}")
        print(f"Langevin noise mode    : {self.langevin_noise_mode}")
        print(f"Base LR                : {self.base_lr}")
        print(f"LR Min Ratio           : {self.lr_min_ratio}")
        print(f"LR (source)            : {self.lr['source']}")
        print(f"LR (convergence)       : {self.lr['convergence']}")
        print(f"Amp-aware LR precond   : {getattr(self, 'amp_lr_precondition', False)}")
        print(f"  amp LR power/ref     : {getattr(self, 'amp_lr_power', 2.0)} / {getattr(self, 'amp_lr_reference', 1.0)}")
        print(f"  amp LR apply s/l/k   : {getattr(self, 'amp_lr_apply_source', True)} / {getattr(self, 'amp_lr_apply_lens_light', True)} / {getattr(self, 'amp_lr_apply_convergence', False)}")
        print(f"Base Tau               : {self.base_tau}")
        print(f"Source endpoint freeze : {self.source_light_likelihood_policy.freeze_until_fraction}")
        print(f"Lens endpoint freeze   : {self.lens_light_likelihood_policy.freeze_until_fraction}")
        print(f"Gradient diagnostics   : {self.gradient_balance_diagnostics_mode}")
        print(
            "Individual reg diagnostics: %s (%s)"
            % (
                self.individual_regularizer_gradient_diagnostics_enabled,
                self.individual_regularizer_gradient_diagnostics_sampling,
            )
        )

        print("-" * 50)
        print("Tau schedules")
        print("-" * 50)
        print(f"Tau source start       : {self.tau_source_start}")
        print(f"Tau source final       : {self.tau_source_final}")
        print(f"Tau source scheme      : {self.tau_source_scheme}")
        print(f"Tau conv start         : {self.tau_conv_start}")
        print(f"Tau conv final         : {self.tau_conv_final}")
        print(f"Tau conv scheme        : {self.tau_conv_scheme}")
        print(f"Tau params             : {self.tau_params}")

        print("-" * 50)
        print("Regularization schedules")
        print("-" * 50)
        print("Regularizer schedules : per-regularizer config")
        print(f"Reg warmup fractions    : {getattr(self, 'reg_warmup_fraction', {})}")
        print(f"Reg hold fractions      : {getattr(self, 'reg_hold_fraction', {})}")
        print(f"Reg params             : {self.reg_params}")

        print("+" * 50, flush=True)

    # ------------------------------
    # per-sample finite helpers (FIXED: class scope)
    # ------------------------------
    @staticmethod
    def _bad_mask_per_sample(t: torch.Tensor) -> torch.Tensor:
        flat = t.flatten(1)  # [B, -1]
        return ~torch.isfinite(flat).all(dim=1)

    @staticmethod
    def _broadcast_mask(mask_b: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return mask_b.view(-1, *([1] * (like.ndim - 1)))

    # ------------------------------------------------------------------
    # LR handling
    # ------------------------------------------------------------------
    def get_lr(self, var_name, ratio):
        p = 1
        multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
        return multiplier * self.lr[var_name]

    def _effective_lr(self, var_name, ratio, like_x=None):
        """Return the actual LR used by this MCMC variable.

        The effective LR combines, in order:
          1. the per-variable base LR (and optional global lr_min_ratio scheduler),
          2. the per-variable LR annealing factor, and
          3. optional amplitude-aware LR preconditioning.

        Without amplitude preconditioning this is a scalar float. With
        amplitude-aware LR preconditioning enabled, source/lens-light variables
        receive a tensor LR factor broadcastable to [B,C,H,W], so different
        photometric bands can use different effective step sizes.
        """
        base = float(self.get_lr(var_name, ratio)) if self.use_lr_scheduler else float(self.lr[var_name])
        base *= _slm_lr_anneal_factor(self, var_name, ratio)
        return _slm_precondition_lr(self, var_name, base, like_x=like_x)

    # ------------------------------------------------------------------
    # τ scheduling
    # ------------------------------------------------------------------
    def _compute_tau_for_var(self, var_name: str, ratio: float) -> float:
        if var_name == "source":
            t0, t1 = self.tau_source_start, self.tau_source_final
            scheme = self.tau_source_scheme
        else:
            t0, t1 = self.tau_conv_start, self.tau_conv_final
            scheme = self.tau_conv_scheme

        r = float(np.clip(ratio, 0.0, 1.0))

        if scheme == "linear":
            f = r
        elif scheme == "cosine":
            f = 0.5 * (1.0 - np.cos(np.pi * r))
        elif scheme == "power":
            p = float(self.tau_params.get("power", 2.0))
            f = r ** p
        elif scheme == "exp":
            k = float(self.tau_params.get("k", 4.0))
            f = 1.0 - np.exp(-k * r)
        elif scheme == "log":
            f = np.log(1.0 + r * (np.e - 1.0)) / np.log(np.e)
        else:
            raise ValueError(f"Unknown tau scheme: {scheme}")

        return float(t0 + (t1 - t0) * float(f))

    # ------------------------------------------------------------------
    # λ scheduling
    # ------------------------------------------------------------------
    def _compute_reg_scale_for_var(self, var_name: str, ratio: float, delay_fraction: float = 0.0) -> float:
        if var_name == "source":
            r0, r1 = self.reg_source_start, self.reg_source_final
            scheme = self.reg_source_scheme
        elif var_name == "coupling":
            r0, r1 = self.reg_coupling_start, self.reg_coupling_final
            scheme = self.reg_coupling_scheme
        else:
            r0, r1 = self.reg_conv_start, self.reg_conv_final
            scheme = self.reg_conv_scheme

        delay_value = self.reg_delay_fraction.get(var_name, delay_fraction)
        warmup_value = self.reg_warmup_fraction.get(var_name, 0.0)
        hold_value = self.reg_hold_fraction.get(var_name, delay_value)
        return _slm_windowed_schedule_value(
            ratio,
            r0,
            r1,
            scheme,
            params=self.reg_params,
            warmup_fraction=warmup_value,
            hold_fraction=hold_value,
        )

    # ------------------------------------------------------------------
    # Quasar helpers / trajectory
    # ------------------------------------------------------------------
    def set_trajectory(self, traj):
        self.trajectory = traj

    def set_runtime_profiler(self, profiler):
        self.runtime_profiler = profiler

    def _has_quasar_regularizer(self, operator):
        regs_dict = getattr(operator, "regularizers", {}) or {}
        for regs in regs_dict.values():
            for r in regs:
                func = r.get("func")
                cls_name = getattr(getattr(func, "__class__", type(func)), "__name__")
                if cls_name == "QuasarPairwiseOverlapRegularizer":
                    return True
        return False

    def _get_quasar_peaks(self, operator):
        return getattr(operator, "quasar_theta_ij", None)

    def _compute_qso_beta(self, kappa, operator):
        if not self._has_quasar_regularizer(operator):
            return None
        theta = self._get_quasar_peaks(operator)
        if theta is None:
            return None
        try:
            beta = operator.phys.backproject_peaks_to_source_pixels(theta.to(kappa.device), kappa)
            return beta.detach()
        except Exception:
            return None

    def _record(self, x, epsilon, loss, grad_f, grad_l, var_name, qso_beta=None):
        if self.trajectory is None:
            return
        self.trajectory.add_mcmc_gradient_pair(var_name, grad_f, grad_l)
        self.trajectory.add_value(f"{var_name}_loss", loss)
        if qso_beta is not None:
            self.trajectory.add_tensor(f"{var_name}_qso_beta", qso_beta)

    def _new_loss_component_buffer(self):
        return {"first": None, "last": None, "sum": {}, "n": 0}

    @staticmethod
    def _detach_component_values(components):
        if not isinstance(components, dict):
            return None
        out = {}
        for k, v in components.items():
            if str(k).startswith("_"):
                continue
            if torch.is_tensor(v):
                vv = v.detach().cpu().float()
                if vv.ndim == 0:
                    vv = vv.view(1)
                if vv.ndim > 1:
                    continue
                out[str(k)] = vv
        return out

    def _update_loss_component_buffer(self, buf, components):
        vals = self._detach_component_values(components)
        if not vals:
            return
        if buf["first"] is None:
            buf["first"] = {k: v.clone() for k, v in vals.items()}
        buf["last"] = {k: v.clone() for k, v in vals.items()}
        for k, v in vals.items():
            if k not in buf["sum"]:
                buf["sum"][k] = v.clone()
            else:
                try:
                    buf["sum"][k] = buf["sum"][k] + v
                except Exception:
                    pass
        buf["n"] += 1

    def _record_loss_component_summary(self, buf, grad_balance_bufs=None, *, outer_iter=None, outer_ratio=None):
        if self.trajectory is None or not isinstance(buf, dict) or buf.get("n", 0) <= 0:
            return

        def mean_from_buffer(one_buf):
            if not isinstance(one_buf, dict) or one_buf.get("n", 0) <= 0:
                return {}
            n = max(int(one_buf.get("n", 0)), 1)
            return {k: v / float(n) for k, v in (one_buf.get("sum") or {}).items()}

        def first_last_from_buffer(one_buf):
            if not isinstance(one_buf, dict):
                return {}, {}
            return one_buf.get("first") or {}, one_buf.get("last") or {}

        first, last = first_last_from_buffer(buf)
        mean = mean_from_buffer(buf)
        all_bufs = grad_balance_bufs if grad_balance_bufs is not None else [buf]

        emitted = set()

        def add(name, val):
            if name in emitted:
                return
            if val is not None and torch.is_tensor(val):
                self.trajectory.add_value(name, val)
                emitted.add(name)

        if outer_iter is not None:
            try:
                self.trajectory.add_value("mcmc_outer_iter", float(outer_iter))
            except Exception:
                pass
        if outer_ratio is not None:
            try:
                self.trajectory.add_value("mcmc_outer_ratio", float(outer_ratio))
            except Exception:
                pass

        def add_grad_balance_from_buffer(gbuf):
            for k, v in sorted(mean_from_buffer(gbuf).items()):
                if k.startswith("grad_balance_") and k.endswith("_vec"):
                    short = k[len("grad_balance_"):-len("_vec")]
                    add(f"mcmc_grad_{short}_mean", v)

        def add_detail_losses_from_buffer(lbuf):
            """Record per-regularizer detail losses from each variable buffer.

            Joint samplers keep one loss buffer per updated variable. A
            per-regularizer loss is only present in the buffer for variables
            listed in that regularizer's ``target_variables``. Recording only
            the representative/primary buffer silently drops source- and
            lens-light-only regularizers when the primary buffer is convergence.
            """
            for k, v in sorted(mean_from_buffer(lbuf).items()):
                if k.startswith("reg_loss_detail_") and k.endswith("_scaled_vec"):
                    short = k[len("reg_loss_"):-len("_scaled_vec")]
                    add(f"mcmc_loss_reg_{short}_mean", v)
                elif k.startswith("reg_loss_detail_") and k.endswith("_schedule_vec"):
                    short = k[len("reg_loss_"):-len("_schedule_vec")]
                    add(f"mcmc_loss_reg_{short}_schedule_mean", v)
                elif k.startswith("reg_loss_detail_") and k.endswith("_vec") and not k.endswith("_schedule_vec"):
                    short = k[len("reg_loss_"):-len("_vec")]
                    add(f"mcmc_loss_reg_{short}_raw_mean", v)
                elif k.startswith("reg_diag_detail_") and k.endswith("_vec"):
                    short = k[len("reg_diag_detail_"):-len("_vec")]
                    add(f"mcmc_reg_diag_{short}_mean", v)

        add("mcmc_loss_total_first", first.get("loss_vec"))
        add("mcmc_loss_total_last", last.get("loss_vec"))
        add("mcmc_loss_total_mean", mean.get("loss_vec"))
        add("mcmc_loss_data_mean", mean.get("loss_data_vec"))
        _slm_add_measurement_likelihood_diagnostics(mean, add)

        # Aggregate target losses are variable-specific in joint sampling. Use
        # the first buffer that actually contains each key instead of assuming
        # the representative buffer saw every source/kappa/light regularizer.
        for src_key, out_key in (
            ("reg_loss_source_scaled_vec", "mcmc_loss_reg_source_mean"),
            ("reg_loss_kappa_scaled_vec", "mcmc_loss_reg_kappa_mean"),
            ("reg_loss_lens_light_scaled_vec", "mcmc_loss_reg_lens_light_mean"),
            ("reg_loss_coupling_scaled_vec", "mcmc_loss_reg_coupling_mean"),
            ("reg_loss_coupling_vec", "mcmc_loss_reg_coupling_raw_mean"),
        ):
            if src_key in mean:
                add(out_key, mean.get(src_key))
            for b in all_bufs:
                bm = mean_from_buffer(b)
                if src_key in bm:
                    add(out_key, bm.get(src_key))
                    break

        # Coupling sub-terms remain representative-buffer diagnostics, because
        # their names already identify the physical coupling component rather
        # than a single scheduled regularizer entry.
        for k, v in sorted(mean.items()):
            if k.startswith("reg_loss_coupling_") and k.endswith("_scaled_vec"):
                short = k[len("reg_loss_"):-len("_scaled_vec")]
                add(f"mcmc_loss_{short}_mean", v)
            elif k.startswith("reg_loss_coupling_") and k.endswith("_vec"):
                short = k[len("reg_loss_"):-len("_vec")]
                add(f"mcmc_loss_{short}_raw_mean", v)

        # Per-regularizer details and gradient-balance terms must be merged from
        # every variable buffer. Otherwise target_variables=[source] or
        # target_variables=[lens_light] entries are absent when convergence is
        # used as the primary buffer.
        for lbuf in all_bufs:
            add_detail_losses_from_buffer(lbuf)
        for gbuf in all_bufs:
            add_grad_balance_from_buffer(gbuf)

    # ------------------------------------------------------------------
    # Gradients and PnP update
    # ------------------------------------------------------------------
    def _grad_for_var(
        self,
        var_name: str,
        z_source: torch.Tensor,
        z_conv: torch.Tensor,
        operator,
        measurement: torch.Tensor,
        *,
        ratio: float,
        verbose: bool = False,
        prior_latents=None,
        collect_individual_reg_grad_diagnostics=False,
    ):
        collect_individual_reg_grad_diagnostics = bool(
            collect_individual_reg_grad_diagnostics
            and self.gradient_balance_diagnostics_mode == "full"
        )
        wrt_idx = 0 if var_name == "source" else 1

        reg_scales = {
            "source": 1.0,
            "convergence": 1.0,
            "lens_light": 1.0,
            "image_plane": 1.0,
            "regularizer_ratio": float(np.clip(ratio, 0.0, 1.0)),
            "regularizer_stage": "pnpdm",
        }

        tau_eff = self._compute_tau_for_var(var_name, ratio)

        with torch.enable_grad():
            z_source = z_source.detach().clone().requires_grad_(True)
            z_conv = z_conv.detach().clone().requires_grad_(True)

            regularizer_configured = _slm_regularization_configured_for_wrt(
                operator,
                var_name,
                reg_scales,
                x=(z_conv if var_name == "convergence" else z_source),
            )
            regularizer_active = _slm_regularization_active_for_wrt(
                operator,
                var_name,
                reg_scales,
                x=(z_conv if var_name == "convergence" else z_source),
            )
            active_reg_scales = reg_scales if regularizer_configured else _slm_zero_reg_scales(reg_scales)

            with runtime_section(self, "mcmc/operator_gradient", detail=True):
                grad_active, loss_raw = operator.gradient(
                    z_source,
                    z_conv,
                    y=measurement,
                    wrt=wrt_idx,
                    return_loss=True,
                    return_components=True,
                    return_gradient_decomposition=True,
                    return_reg_grad_details=bool(collect_individual_reg_grad_diagnostics),
                    verbose=verbose,
                    reg_scales=active_reg_scales,
                    source_prior_latent=_slm_prior_latent(prior_latents, "source"),
                    kappa_prior_latent=_slm_prior_latent(prior_latents, "convergence"),
                    lens_light_prior_latent=_slm_prior_latent(prior_latents, "lens_light"),
                )

            grad_data, grad_reg = _slm_extract_data_and_regularizer_gradients(
                loss_raw,
                grad_active,
                regularizer_active=regularizer_active,
            )

            # PnP-DM uses the same data-energy normalization as DAPS.
            # Regularizer gradients stay controlled by their own weights and schedules.
            scale = _slm_data_energy_scale(tau_eff)
            grad = grad_data * scale + grad_reg

            if not isinstance(loss_raw, dict):
                raise RuntimeError("Strong-lensing PnP-DM requires component loss outputs")
            loss_components = dict(loss_raw)
            data_vec = loss_components.get("loss_data_vec", None)
            regularizer_vec = loss_components.get("loss_regularizer_vec", None)
            if not torch.is_tensor(data_vec) or not torch.is_tensor(regularizer_vec):
                raise RuntimeError(
                    "Strong-lensing PnP-DM requires loss_data_vec and loss_regularizer_vec"
                )
            # Logged/recorded loss mirrors the gradient convention: only the
            # data term is tau-scaled; regularization retains its configured scale.
            scaled_data_vec = data_vec * scale
            loss_components["loss_data_vec"] = scaled_data_vec
            loss_components["loss_vec"] = scaled_data_vec + regularizer_vec
            loss = loss_components["loss_vec"]
            if self.gradient_balance_diagnostics_mode == "full":
                loss_components = _slm_add_grad_balance_components(
                    loss_components,
                    var_name,
                    grad_data,
                    grad_reg,
                    tau_eff,
                    regularizer_active=regularizer_active,
                )
                if collect_individual_reg_grad_diagnostics:
                    loss_components["_individual_reg_grad_diagnostics"] = _slm_add_individual_grad_balance_components(
                        loss_components, var_name, grad_data, tau_eff
                    )

        return grad.detach(), loss.detach(), loss_components

    def mc_update_var(self, var_name, x, rho, grad, lr, epsilon):
        lr_t = _slm_lr_like(lr, x)
        x_ref = self._x_ref[var_name]
        return (
            x
            - lr_t * grad
            - (lr_t / (rho ** 2)) * (x - x_ref)
            + torch.sqrt(2.0 * lr_t) * epsilon
        )

    # ------------------------------------------------------------------
    # Single-variable PnP chain (freeze-at-x_ref)
    # ------------------------------------------------------------------
    def sample_var(
        self,
        var_name,
        state,
        x,
        operator,
        measurement,
        rho,
        ratio,
        record: bool = False,
        verbose: bool = False,
        outer_iter=None,
    ):
        other = "convergence" if var_name == "source" else "source"

        self._x_ref[var_name] = x.detach()
        x_ref = self._x_ref[var_name]

        _slm_refresh_amp_lr_values(self, operator, state, measurement)
        lr = self._effective_lr(var_name, ratio, like_x=x)

        z = x.clone().detach()
        B = z.shape[0]
        alive = torch.ones(B, device=z.device, dtype=torch.bool)
        warned = False

        grad_first = None
        epsilon = torch.zeros_like(z)
        last_grad = None
        last_loss = None
        loss_buf = self._new_loss_component_buffer()
        individual_grad_buf = self._new_loss_component_buffer()
        individual_grad_checkpoint_steps = _slm_individual_regularizer_gradient_checkpoint_steps(
            self.num_steps,
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        )

        pbar = progress_range(self.num_steps) if verbose else range(self.num_steps)
        for inner_step in pbar:
            collect_individual_reg_grad_diagnostics = bool(
                record and int(inner_step) in individual_grad_checkpoint_steps
            )
            dead = ~alive
            if dead.any():
                z = z.clone()
                z[dead] = x_ref[dead]

            if var_name == "source":
                z_source, z_conv = z, state[other]
            else:
                z_source, z_conv = state[other], z

            grad_result = self._grad_for_var(
                var_name,
                z_source,
                z_conv,
                operator,
                measurement,
                ratio=ratio,
                verbose=False,
                prior_latents=x_ref,
                collect_individual_reg_grad_diagnostics=collect_individual_reg_grad_diagnostics,
            )
            grad, loss, loss_components = grad_result
            if record:
                self._update_loss_component_buffer(loss_buf, loss_components)
                if isinstance(loss_components, dict):
                    self._update_loss_component_buffer(
                        individual_grad_buf,
                        loss_components.get("_individual_reg_grad_diagnostics", None),
                    )
            last_grad = grad
            last_loss = loss

            if record and grad_first is None:
                grad_first = grad.detach()

            # freeze bad gradients before update
            bad_grad = self._bad_mask_per_sample(grad)
            new_dead = alive & bad_grad
            if new_dead.any():
                if not warned:
                    print(
                        f"[StrongLensingPnPMCMCSampler] NaN/Inf grad in {var_name}: "
                        f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at x_ref",
                        flush=True,
                    )
                    warned = True
                alive[new_dead] = False
                z = z.clone()
                z[new_dead] = x_ref[new_dead]

            epsilon = _slm_langevin_epsilon(self, z)

            dead = ~alive
            if dead.any():
                grad = grad.clone()
                epsilon = epsilon.clone()
                grad[dead] = 0.0
                epsilon[dead] = 0.0

            z_new = self.mc_update_var(var_name, z, rho, grad, lr, epsilon)

            if dead.any():
                alive_view = self._broadcast_mask(alive, z)
                z = torch.where(alive_view, z_new, z)
            else:
                z = z_new

            # freeze if z becomes bad after update
            bad_z = self._bad_mask_per_sample(z)
            new_dead = alive & bad_z
            if new_dead.any():
                if not warned:
                    print(
                        f"[StrongLensingPnPMCMCSampler] NaN/Inf state in {var_name}: "
                        f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at x_ref",
                        flush=True,
                    )
                    warned = True
                alive[new_dead] = False
                z = z.clone()
                z[new_dead] = x_ref[new_dead]

            # keep dead pinned
            dead = ~alive
            if dead.any():
                z = z.clone()
                z[dead] = x_ref[dead]

        if record:
            qso_beta = None
            if var_name == "convergence":
                qso_beta = self._compute_qso_beta(z, operator)
            self._record(
                z,
                epsilon,
                (last_loss.sqrt() if last_loss is not None else torch.tensor(float("nan"), device=z.device)),
                grad_first if grad_first is not None else torch.zeros_like(z),
                last_grad if last_grad is not None else torch.zeros_like(z),
                var_name,
                qso_beta=qso_beta,
            )
            self._record_loss_component_summary(
                loss_buf,
                grad_balance_bufs=[loss_buf, individual_grad_buf],
                outer_iter=outer_iter,
                outer_ratio=ratio,
            )

        return z.detach()

    # ------------------------------------------------------------------
    # Joint PnP chain (freeze-at-x_ref per variable)
    # ------------------------------------------------------------------
    def sample_joint(
        self,
        x_dict,
        operator,
        measurement,
        rho_dict,
        *,
        ratio=1.0,
        which=("source", "convergence"),
        record: bool = False,
        verbose: bool = False,
        outer_iter=None,
    ):
        VARS = tuple(k for k in ("source", "convergence") if k in which)

        self._x_ref["source"] = x_dict["source"].detach()
        self._x_ref["convergence"] = x_dict["convergence"].detach()
        x_ref = {"source": self._x_ref["source"], "convergence": self._x_ref["convergence"]}

        state = {
            "source": x_dict["source"].clone().detach(),
            "convergence": x_dict["convergence"].clone().detach(),
        }

        lr = {
            "source": self._effective_lr("source", ratio, like_x=state["source"]),
            "convergence": self._effective_lr("convergence", ratio, like_x=state["convergence"]),
        }

        frozen_state = {
            "source": state["source"].clone().detach(),
            "convergence": state["convergence"].clone().detach(),
        }

        B = state["source"].shape[0]
        alive = {v: torch.ones(B, device=state[v].device, dtype=torch.bool) for v in VARS}
        warned = {v: False for v in VARS}

        buf = {
            v: {
                "grad_first": None,
                "grad_last": None,
                "last_loss": None,
                "last_eps": None,
                "loss_buf": self._new_loss_component_buffer(),
                "individual_grad_buf": self._new_loss_component_buffer(),
            }
            for v in VARS
        }
        individual_grad_checkpoint_steps = _slm_individual_regularizer_gradient_checkpoint_steps(
            self.num_steps,
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        )
        collect_individual_reg_grad_diagnostics = False

        def _view_state_for_grad(var_name: str):
            if self.update_mode not in ("jacobi", "gauss_seidel"):
                raise ValueError(f"Unknown update_mode={self.update_mode}")
            return frozen_state if self.update_mode == "jacobi" else state

        def _freeze(var_name: str, new_dead: torch.Tensor, reason: str):
            if not new_dead.any():
                return
            if not warned[var_name]:
                print(
                    f"[StrongLensingPnPMCMCSampler] {reason} in {var_name}: "
                    f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at x_ref",
                    flush=True,
                )
                warned[var_name] = True
            alive[var_name][new_dead] = False
            state[var_name] = state[var_name].clone()
            state[var_name][new_dead] = x_ref[var_name][new_dead]

        def _update_var(var_name: str):
            # pin dead
            dead = ~alive[var_name]
            if dead.any():
                state[var_name] = state[var_name].clone()
                state[var_name][dead] = x_ref[var_name][dead]

            vs = _view_state_for_grad(var_name)
            z_source = vs["source"]
            z_conv = vs["convergence"]

            grad_result = self._grad_for_var(
                var_name,
                z_source,
                z_conv,
                operator,
                measurement,
                ratio=ratio,
                verbose=False,
                prior_latents=x_ref,
                collect_individual_reg_grad_diagnostics=collect_individual_reg_grad_diagnostics,
            )
            grad, loss, loss_components = grad_result
            if record:
                self._update_loss_component_buffer(buf[var_name]["loss_buf"], loss_components)
                if isinstance(loss_components, dict):
                    self._update_loss_component_buffer(
                        buf[var_name]["individual_grad_buf"],
                        loss_components.get("_individual_reg_grad_diagnostics", None),
                    )

            _freeze(var_name, alive[var_name] & self._bad_mask_per_sample(grad), "NaN/Inf grad")

            eps = _slm_langevin_epsilon(self, state[var_name])

            dead = ~alive[var_name]
            if dead.any():
                grad = grad.clone()
                eps = eps.clone()
                grad[dead] = 0.0
                eps[dead] = 0.0

            x_new = self.mc_update_var(var_name, state[var_name], rho_dict[var_name], grad, lr[var_name], eps)

            if dead.any():
                alive_view = self._broadcast_mask(alive[var_name], state[var_name])
                state[var_name] = torch.where(alive_view, x_new, state[var_name])
            else:
                state[var_name] = x_new

            _freeze(var_name, alive[var_name] & self._bad_mask_per_sample(state[var_name]), "NaN/Inf state")

            if record:
                if buf[var_name]["grad_first"] is None:
                    buf[var_name]["grad_first"] = grad.detach()
                buf[var_name]["grad_last"] = grad.detach()
                buf[var_name]["last_loss"] = loss
                buf[var_name]["last_eps"] = eps

            # pin dead again
            dead = ~alive[var_name]
            if dead.any():
                state[var_name] = state[var_name].clone()
                state[var_name][dead] = x_ref[var_name][dead]

        steps = self.num_steps
        pbar = progress_range(steps) if verbose else range(steps)
        for inner_step in pbar:
            collect_individual_reg_grad_diagnostics = bool(
                record and int(inner_step) in individual_grad_checkpoint_steps
            )
            if "source" in VARS:
                _update_var("source")
            if "convergence" in VARS:
                _update_var("convergence")

            if self.update_mode == "jacobi":
                frozen_state["source"] = state["source"].clone().detach()
                frozen_state["convergence"] = state["convergence"].clone().detach()

        if record and (self.trajectory is not None):
            for v in VARS:
                last_loss = buf[v]["last_loss"]
                if last_loss is None:
                    self._record(
                        state[v],
                        torch.zeros_like(state[v]),
                        torch.tensor(float("nan"), device=state[v].device),
                        torch.zeros_like(state[v]),
                        torch.zeros_like(state[v]),
                        v,
                        qso_beta=None,
                    )
                    continue

                qso_beta = None
                if v == "convergence":
                    qso_beta = self._compute_qso_beta(state["convergence"], operator)

                self._record(
                    state[v],
                    buf[v]["last_eps"],
                    last_loss.sqrt(),
                    buf[v]["grad_first"],
                    buf[v]["grad_last"],
                    v,
                    qso_beta=qso_beta,
                )
            if VARS:
                primary = "convergence" if "convergence" in buf else VARS[0]
                self._record_loss_component_summary(
                    buf[primary]["loss_buf"],
                    grad_balance_bufs=(
                        [buf[v]["loss_buf"] for v in VARS if v in buf]
                        + [buf[v]["individual_grad_buf"] for v in VARS if v in buf]
                    ),
                    outer_iter=outer_iter,
                    outer_ratio=ratio,
                )

        return state["source"].detach(), state["convergence"].detach()


# ============================================================================
# Public tri-latent strong-lensing samplers: source + convergence + lens_light
# ============================================================================


def _slm_has_light(state_like):
    return isinstance(state_like, dict) and ("lens_light" in state_like) and (state_like["lens_light"] is not None)


def _slm_return_state_tuple(state_like):
    if _slm_has_light(state_like):
        return (
            state_like["source"].detach(),
            state_like["convergence"].detach(),
            state_like["lens_light"].detach(),
        )
    return state_like["source"].detach(), state_like["convergence"].detach()


def _slm_optional_float(value):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    return float(value)


def _slm_positive_finite_float(value, name: str) -> float:
    out = float(value)
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    return out


def _slm_bool_config(value) -> bool:
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "y", "on"}:
            return True
        if low in {"false", "0", "no", "n", "off", "none", "null", ""}:
            return False
    return bool(value)


def _slm_apply_lens_light_footprint_noise_for_sampler(self, operator, var_name: str, eps: torch.Tensor):
    if str(var_name) != "lens_light":
        return eps
    if not getattr(self, "lens_light_footprint_noise_enabled", False):
        return eps
    if not hasattr(operator, "lens_light_footprint_noise_scale_like"):
        raise AttributeError(
            "Configured lens_light_footprint_noise_enabled=True, but operator does not implement "
            "lens_light_footprint_noise_scale_like(...)."
        )
    floor = float(getattr(self, "lens_light_footprint_noise_floor", 1.0))
    taper = float(getattr(self, "lens_light_footprint_noise_taper_pixels", 0.0))
    scale = operator.lens_light_footprint_noise_scale_like(eps, noise_floor=floor, taper_pixels=taper)
    if not getattr(self, "_lens_light_footprint_noise_logged", False):
        print(
            f"[StrongLensingMCMCSampler] lens-light footprint Langevin noise enabled: "
            f"floor={floor}, taper_pixels={taper}, scale_min={float(scale.min().item()):.4g}, "
            f"scale_max={float(scale.max().item()):.4g}",
            flush=True,
        )
        self._lens_light_footprint_noise_logged = True
    return eps * scale


def _slm_mask_downweight_value_for_sampler(self, ratio: float):
    start = getattr(self, "lens_light_mask_downweight_start", None)
    final = getattr(self, "lens_light_mask_downweight_final", None)
    if start is None or final is None:
        return None
    return _slm_schedule_factor(
        start,
        final,
        getattr(self, "lens_light_mask_downweight_scheme", "linear"),
        ratio,
        getattr(self, "lens_light_mask_downweight_delay_fraction", 0.0),
        getattr(self, "lens_light_mask_downweight_params", {}),
    )


def _slm_apply_lens_light_mask_downweight_for_sampler(self, operator, ratio: float):
    value = _slm_mask_downweight_value_for_sampler(self, ratio)
    if value is None:
        return None
    if not hasattr(operator, "set_lens_light_mask_downweight"):
        raise AttributeError(
            "Configured lens_light_mask_downweight_* schedule, but operator does not implement "
            "set_lens_light_mask_downweight(value)."
        )
    return operator.set_lens_light_mask_downweight(value)


def _slm_lens_light_arc_diag_mask(operator, var_name, source, convergence, lens_light, like_x):
    """Return latent-space selected arc mask for lens-light gradient diagnostics.

    The lens-light data-gradient mask is built in the image/likelihood plane.
    MCMC gradient-balance diagnostics compare latent-space gradients, so this
    helper rebuilds the same selected annulus geometry on the image plane and
    explicitly nearest-resizes it to the lens-light latent grid.  The returned
    mask is only used for plotting/statistics; it does not affect the sampler.
    """
    if str(var_name) != "lens_light" or lens_light is None or like_x is None:
        return None
    if not hasattr(operator, "_lens_light_generated_mask") or not hasattr(operator, "_forward_components"):
        return None
    mask_type = str(getattr(operator, "lens_light_mask_type", "none") or "none").lower()
    if mask_type in {"", "none", "null", "false", "off", "0"}:
        return None
    try:
        with torch.no_grad():
            comps = operator._forward_components(
                source.detach(),
                convergence.detach(),
                lens_light=lens_light.detach(),
                gt_input=False,
            )
            ref = comps.get("source_conv", None)
            if ref is None:
                ref = comps.get("light_conv", None)
            if ref is None:
                return None
            _, selected = operator._lens_light_generated_mask(ref, comps=comps, return_selected=True)
            if selected is None:
                return None
            mask = selected.to(dtype=torch.bool, device=like_x.device)
            if mask.shape[-2:] != like_x.shape[-2:]:
                import torch.nn.functional as F
                mask = F.interpolate(mask.float(), size=like_x.shape[-2:], mode="nearest").to(dtype=torch.bool)
            mask = _slm_broadcast_diag_mask(mask, like_x)
            return mask
    except Exception:
        # Diagnostics must not break inference; failed mask construction simply
        # means the plot will show whole-field/support statistics only.
        return None


class StrongLensingMCMCSampler(_StrongLensingMCMCSamplerBase):
    def __init__(
        self,
        *args,
        lr_light=None,
        tau_light=None,
        tau_light_start=None,
        tau_light_final=None,
        tau_light_scheme="linear",
        momentum_light=None,
        reg_light_start: float = 1.0,
        reg_light_final: float = 1.0,
        reg_light_scheme: str = "linear",
        reg_light_delay_fraction: float = 0.0,
        reg_light_warmup_fraction: float = 0.0,
        reg_light_hold_fraction=None,
        # Per-variable LR annealing factors.  These multiply the base LR after
        # the existing optional lr_min_ratio scheduler and before amp-aware
        # preconditioning.  A small light start factor approximates an early
        # lens-light freeze without discontinuously disabling that branch.
        lr_source_start_factor: float = 1.0,
        lr_source_final_factor: float = 1.0,
        lr_source_scheme: str = "constant",
        lr_source_delay_fraction: float = 0.0,
        lr_conv_start_factor: float = 1.0,
        lr_conv_final_factor: float = 1.0,
        lr_conv_scheme: str = "constant",
        lr_conv_delay_fraction: float = 0.0,
        lr_light_start_factor: float = 1.0,
        lr_light_final_factor: float = 1.0,
        lr_light_scheme: str = "constant",
        lr_light_delay_fraction: float = 0.0,
        lr_params=None,
        lens_light_mask_downweight_start=None,
        lens_light_mask_downweight_final=None,
        lens_light_mask_downweight_scheme: str = "linear",
        lens_light_mask_downweight_delay_fraction: float = 0.0,
        lens_light_mask_downweight_params=None,
        lens_light_footprint_noise_enabled: bool = False,
        lens_light_footprint_noise_floor: float = 1.0,
        lens_light_footprint_noise_taper_pixels: float = 0.0,
        prior_anchor_scale_lens_light: float = 1.0,
        **kwargs,
    ):
        self._tri_light_init_pending = True
        self.lens_light_mask_downweight_start = _slm_optional_float(lens_light_mask_downweight_start)
        self.lens_light_mask_downweight_final = _slm_optional_float(lens_light_mask_downweight_final)
        self.lens_light_mask_downweight_scheme = str(lens_light_mask_downweight_scheme)
        self.lens_light_mask_downweight_delay_fraction = float(lens_light_mask_downweight_delay_fraction)
        self.lens_light_mask_downweight_params = lens_light_mask_downweight_params if lens_light_mask_downweight_params is not None else {}
        self.lens_light_footprint_noise_enabled = _slm_bool_config(lens_light_footprint_noise_enabled)
        self.lens_light_footprint_noise_floor = float(lens_light_footprint_noise_floor)
        self.lens_light_footprint_noise_taper_pixels = float(lens_light_footprint_noise_taper_pixels)
        if not (0.0 <= self.lens_light_footprint_noise_floor <= 1.0):
            raise ValueError(
                "lens_light_footprint_noise_floor must be in [0, 1], "
                f"got {self.lens_light_footprint_noise_floor}"
            )
        if self.lens_light_footprint_noise_taper_pixels < 0.0:
            raise ValueError(
                "lens_light_footprint_noise_taper_pixels must be non-negative, "
                f"got {self.lens_light_footprint_noise_taper_pixels}"
            )
        self._lens_light_footprint_noise_logged = False
        self.lr_schedule_params = lr_params if lr_params is not None else {}
        self.lr_start_factor = {
            "source": float(lr_source_start_factor),
            "convergence": float(lr_conv_start_factor),
            "lens_light": float(lr_light_start_factor),
        }
        self.lr_final_factor = {
            "source": float(lr_source_final_factor),
            "convergence": float(lr_conv_final_factor),
            "lens_light": float(lr_light_final_factor),
        }
        self.lr_scheme = {
            "source": str(lr_source_scheme),
            "convergence": str(lr_conv_scheme),
            "lens_light": str(lr_light_scheme),
        }
        self.lr_delay_fraction = {
            "source": float(lr_source_delay_fraction),
            "convergence": float(lr_conv_delay_fraction),
            "lens_light": float(lr_light_delay_fraction),
        }
        if tau_light is not None:
            if tau_light_start is None:
                tau_light_start = tau_light
            if tau_light_final is None:
                tau_light_final = tau_light

        self._tri_light_init_cfg = {
            "lr_light": lr_light,
            "tau_light": tau_light,
            "tau_light_start": tau_light_start,
            "tau_light_final": tau_light_final,
            "tau_light_scheme": tau_light_scheme,
            "momentum_light": momentum_light,
            "reg_light_start": reg_light_start,
            "reg_light_final": reg_light_final,
            "reg_light_scheme": reg_light_scheme,
            "reg_light_delay_fraction": reg_light_delay_fraction,
            "reg_light_warmup_fraction": reg_light_warmup_fraction,
            "reg_light_hold_fraction": reg_light_hold_fraction,
        }
        super().__init__(*args, **kwargs)
        self.prior_anchor_scale["lens_light"] = _slm_positive_finite_float(
            prior_anchor_scale_lens_light, "prior_anchor_scale_lens_light"
        )

        self.lr["lens_light"] = lr_light if lr_light is not None else self.base_lr

        base_tau = self.tau
        self.tau_light_start = base_tau if tau_light_start is None else float(tau_light_start)
        self.tau_light_final = base_tau if tau_light_final is None else float(tau_light_final)
        self.tau_light_scheme = str(tau_light_scheme)

        default_m = 0.9 if self.mc_algo == "hmc" else 0.0
        self.momentum["lens_light"] = float(
            default_m if (momentum_light is None) else momentum_light
        )
        if self.mc_algo == "hmc" and not (0.0 <= self.momentum["lens_light"] < 1.0):
            raise ValueError(f"momentum[lens_light] must be in [0, 1). Got {self.momentum['lens_light']}.")

        self._prior_score_cache["lens_light"] = None
        self._velocity_cache["lens_light"] = None

        self.reg_light_start = float(reg_light_start)
        self.reg_light_final = float(reg_light_final)
        self.reg_light_scheme = str(reg_light_scheme)
        self.reg_delay_fraction["lens_light"] = float(reg_light_delay_fraction)
        self.reg_warmup_fraction["lens_light"] = float(reg_light_warmup_fraction)
        self.reg_hold_fraction["lens_light"] = _slm_reg_hold_fraction(reg_light_hold_fraction, reg_light_delay_fraction)

        self._tri_light_init_pending = False
        self.summary()

    def summary(self):
        if getattr(self, "_tri_light_init_pending", False):
            return _StrongLensingMCMCSamplerBase.summary(self)

        print("+" * 50)
        print("MCMC Sampler Summary")
        print("+" * 50)
        print(f"Prior Solver            : {self.prior_solver}")
        print(f"MCMC Algorithm          : {self.mc_algo}")
        print(f"Num Steps               : {self.num_steps}")
        print(f"Base Tau (parent)       : {self.tau}")
        print(f"Base LR  (parent)       : {getattr(self, 'base_lr', 'n/a')}")
        print(f"Use LR Scheduler        : {self.use_lr_scheduler}")
        print(f"Include xt term         : {self.include_xt_term}")
        print(f"Include prior term      : {self.include_prior_term}")
        print(f"Prior anchor scales     : {getattr(self, 'prior_anchor_scale', {})}")
        print(f"LR Min Ratio            : {self.lr_min_ratio}")
        print(f"Prior Sigma Min         : {self.prior_sigma_min}")
        print(f"Gradient diagnostics    : {self.gradient_balance_diagnostics_mode}")
        print(
            "Individual reg diagnostics: %s (%s)"
            % (
                self.individual_regularizer_gradient_diagnostics_enabled,
                self.individual_regularizer_gradient_diagnostics_sampling,
            )
        )
        print("-" * 50)
        print("StrongLensingMCMCSampler tri-latent settings")
        print("-" * 50)
        print(f"Update mode             : {self.update_mode}")
        print(f"LR (source)             : {self.lr['source']}")
        print(f"LR (convergence)        : {self.lr['convergence']}")
        print(f"LR (lens_light)         : {self.lr['lens_light']}")
        print("  LR annealing factors")
        print(f"    LR source           : {self.lr_start_factor.get('source', 1.0)} -> {self.lr_final_factor.get('source', 1.0)} ({self.lr_scheme.get('source', 'constant')}, delay_fraction={self.lr_delay_fraction.get('source', 0.0)})")
        print(f"    LR conv             : {self.lr_start_factor.get('convergence', 1.0)} -> {self.lr_final_factor.get('convergence', 1.0)} ({self.lr_scheme.get('convergence', 'constant')}, delay_fraction={self.lr_delay_fraction.get('convergence', 0.0)})")
        print(f"    LR light            : {self.lr_start_factor.get('lens_light', 1.0)} -> {self.lr_final_factor.get('lens_light', 1.0)} ({self.lr_scheme.get('lens_light', 'constant')}, delay_fraction={self.lr_delay_fraction.get('lens_light', 0.0)})")
        print("  Tau schedules")
        print(f"    Tau source start    : {self.tau_source_start}")
        print(f"    Tau source final    : {self.tau_source_final}")
        print(f"    Tau source scheme   : {self.tau_source_scheme}")
        print(f"    Tau conv start      : {self.tau_conv_start}")
        print(f"    Tau conv final      : {self.tau_conv_final}")
        print(f"    Tau conv scheme     : {self.tau_conv_scheme}")
        print(f"    Tau light start     : {self.tau_light_start}")
        print(f"    Tau light final     : {self.tau_light_final}")
        print(f"    Tau light scheme    : {self.tau_light_scheme}")
        print(f"    Tau params          : {self.tau_params}")
        print("  Momentum (HMC)")
        print(f"    Momentum (source)   : {self.momentum['source']}")
        print(f"    Momentum (conv)     : {self.momentum['convergence']}")
        print(f"    Momentum (light)    : {self.momentum['lens_light']}")
        print("-" * 50)
        print("Regularization schedules (λ(ratio))")
        print("-" * 50)
        print("Regularizer schedules  : per-regularizer config")
        print(f"Reg warmup fractions    : {getattr(self, 'reg_warmup_fraction', {})}")
        print(f"Reg hold fractions      : {getattr(self, 'reg_hold_fraction', {})}")
        print(f"Reg params              : {self.reg_params}")
        if self.lens_light_mask_downweight_start is not None and self.lens_light_mask_downweight_final is not None:
            print("Lens-light mask schedule")
            print(f"  downweight            : {self.lens_light_mask_downweight_start} -> {self.lens_light_mask_downweight_final} ({self.lens_light_mask_downweight_scheme}, delay_fraction={self.lens_light_mask_downweight_delay_fraction})")
        if getattr(self, "lens_light_footprint_noise_enabled", False):
            print("Lens-light footprint noise")
            print(f"  noise floor/taper     : {self.lens_light_footprint_noise_floor} / {self.lens_light_footprint_noise_taper_pixels} px")
        print("Reg gradients tau-scaled: False")
        print("+" * 50, flush=True)

    def _apply_lens_light_mask_downweight(self, operator, ratio: float):
        return _slm_apply_lens_light_mask_downweight_for_sampler(self, operator, ratio)

    def _compute_reg_scale_for_var(self, var_name: str, ratio: float, delay_fraction: float = 0.0) -> float:
        if var_name == "lens_light":
            return _slm_windowed_schedule_value(
                ratio,
                self.reg_light_start,
                self.reg_light_final,
                self.reg_light_scheme,
                params=self.reg_params,
                warmup_fraction=self.reg_warmup_fraction.get("lens_light", 0.0),
                hold_fraction=self.reg_hold_fraction.get("lens_light", self.reg_delay_fraction.get("lens_light", delay_fraction)),
            )
        return super()._compute_reg_scale_for_var(var_name, ratio, delay_fraction)

    def _compute_tau_for_var(self, var_name, ratio):
        if var_name == "lens_light":
            t0, t1 = self.tau_light_start, self.tau_light_final
            scheme = self.tau_light_scheme
            r = float(np.clip(ratio, 0.0, 1.0))
            if scheme == "linear":
                f = r
            elif scheme == "cosine":
                f = 0.5 * (1.0 - np.cos(np.pi * r))
            elif scheme == "power":
                p = float(self.tau_params.get("power", 2.0))
                f = r ** p
            elif scheme == "exp":
                k = float(self.tau_params.get("k", 4.0))
                f = 1.0 - np.exp(-k * r)
            elif scheme == "log":
                f = np.log(1.0 + r * (np.e - 1.0)) / np.log(np.e)
            else:
                raise ValueError(f"Unknown tau scheme: {scheme}")
            return float(t0 + (t1 - t0) * float(f))
        return super()._compute_tau_for_var(var_name, ratio)

    def score_fn_var(
        self,
        var_name,
        state,
        x,
        x0hat,
        model,
        xt,
        operator,
        measurement,
        sigma,
        ratio,
        *,
        detail=False,
        verbose=False,
        prior_latents=None,
        regularizer_inner_state_token=None,
        collect_individual_reg_grad_diagnostics=False,
    ):
        collect_individual_reg_grad_diagnostics = bool(
            collect_individual_reg_grad_diagnostics
            and self.gradient_balance_diagnostics_mode == "full"
        )
        if var_name == "source":
            s_src, s_kap, s_light, wrt_idx = x, state["convergence"], state.get("lens_light", None), 0
        elif var_name == "convergence":
            s_src, s_kap, s_light, wrt_idx = state["source"], x, state.get("lens_light", None), 1
        elif var_name == "lens_light":
            s_src, s_kap, s_light, wrt_idx = state["source"], state["convergence"], x, 2
        else:
            raise ValueError(f"Unknown var_name={var_name!r}")

        reg_scales = {
            "source": 1.0,
            "convergence": 1.0,
            "lens_light": 1.0,
            "image_plane": 1.0,
            "regularizer_ratio": float(np.clip(ratio, 0.0, 1.0)),
            "regularizer_stage": "daps",
            "regularizer_inner_state_token": regularizer_inner_state_token,
        }

        regularizer_configured = _slm_regularization_configured_for_wrt(operator, var_name, reg_scales, x=x)
        regularizer_active = _slm_regularization_active_for_wrt(operator, var_name, reg_scales, x=x)
        active_reg_scales = reg_scales if regularizer_configured else _slm_zero_reg_scales(reg_scales)

        with runtime_section(self, "mcmc/operator_gradient", detail=True):
            grad_active, loss_components = operator.gradient(
                s_src,
                s_kap,
                s_light,
                y=measurement,
                wrt=wrt_idx,
                return_loss=True,
                return_components=True,
                return_gradient_decomposition=True,
                return_reg_grad_details=bool(collect_individual_reg_grad_diagnostics),
                verbose=verbose,
                reg_scales=active_reg_scales,
                source_prior_latent=_slm_prior_latent(prior_latents, "source"),
                kappa_prior_latent=_slm_prior_latent(prior_latents, "convergence"),
                lens_light_prior_latent=_slm_prior_latent(prior_latents, "lens_light"),
            )
        data_loss = loss_components.get("loss_vec", torch.as_tensor(0.0, device=grad_active.device))

        grad_data, grad_reg = _slm_extract_data_and_regularizer_gradients(
            loss_components,
            grad_active,
            regularizer_active=regularizer_active,
        )

        tau_eff = self._compute_tau_for_var(var_name, ratio)
        if self.gradient_balance_diagnostics_mode == "full":
            diag_mask = _slm_lens_light_arc_diag_mask(
                operator,
                var_name,
                s_src,
                s_kap,
                s_light,
                x,
            )
            loss_components = _slm_add_grad_balance_components(
                loss_components,
                var_name,
                grad_data,
                grad_reg,
                tau_eff,
                regularizer_active=regularizer_active,
                diag_mask=diag_mask,
            )
            if collect_individual_reg_grad_diagnostics:
                loss_components["_individual_reg_grad_diagnostics"] = _slm_add_individual_grad_balance_components(
                    loss_components,
                    var_name,
                    grad_data,
                    tau_eff,
                    diag_mask=diag_mask,
                )

        # DAPS and PnP-DM share one statistically normalized data-energy scale.
        # Regularizer scores stay controlled by their own weights and schedules.
        data_term = -grad_data * _slm_data_energy_scale(tau_eff)
        reg_term = -grad_reg
        xt_term = (xt - x) / (sigma ** 2) if self.include_xt_term else torch.zeros_like(x)
        prior_term = self.get_prior_score_var(var_name, x, x0hat, xt, model, sigma)

        prior_anchor_term = self._prior_anchor_term(var_name, xt_term, prior_term)
        cur_score = data_term + reg_term + prior_anchor_term

        if detail:
            return cur_score, data_loss, data_term, xt_term, prior_term, loss_components

        return cur_score, data_loss

    def sample_joint(
        self,
        xt_dict,
        model_dict,
        x0hat_dict,
        operator,
        measurement,
        sigma_dict,
        *,
        ratio=1.0,
        which=("source", "convergence"),
        record: bool = False,
        verbose: bool = False,
        prior_adapter=None,
        outer_iter=None,
    ):
        available = []
        for k in ("source", "convergence", "lens_light"):
            if (k in which) and (k in x0hat_dict) and (x0hat_dict[k] is not None):
                available.append(k)
        VARS = tuple(available)

        state = {"source": x0hat_dict["source"].clone().detach(), "convergence": x0hat_dict["convergence"].clone().detach()}
        if _slm_has_light(x0hat_dict):
            state["lens_light"] = x0hat_dict["lens_light"].clone().detach()

        x0hat = {"source": x0hat_dict["source"], "convergence": x0hat_dict["convergence"], "lens_light": x0hat_dict.get("lens_light", None)}
        xt = {"source": xt_dict["source"], "convergence": xt_dict["convergence"], "lens_light": xt_dict.get("lens_light", None)}
        if isinstance(model_dict, dict):
            model = dict(model_dict)
        else:
            model = {"source": model_dict, "convergence": model_dict, "lens_light": model_dict}
        sig = {
            "source": sigma_dict.get("source", sigma_dict.get("convergence", None)),
            "convergence": sigma_dict["convergence"],
            "lens_light": sigma_dict.get("lens_light", None),
        }
        if prior_adapter is not None:
            if sig.get("lens_light", None) is None and x0hat.get("lens_light", None) is not None:
                sig["lens_light"] = sig.get("convergence")
            if "lens" not in sig and x0hat.get("lens_light", None) is not None:
                sig["lens"] = sig.get("convergence")

        self._apply_lens_light_mask_downweight(operator, ratio)
        _slm_refresh_amp_lr_values(self, operator, state, measurement)
        lr = {v: self._effective_lr(v, ratio, like_x=state[v]) for v in VARS}

        semantic_prior_scores = None
        if prior_adapter is not None:
            # A fixed external likelihood may temporarily remove lens_light from
            # the MCMC variable set. Coupled/hybrid prior scores must still see
            # the full semantic lens state; only active-variable scores are used.
            semantic_names = ("source", "convergence", "lens_light")
            semantic_state = {k: x0hat[k] for k in semantic_names if x0hat.get(k, None) is not None}
            semantic_xt = {k: xt[k] for k in semantic_names if xt.get(k, None) is not None}
            semantic_x0hat = {k: x0hat[k] for k in semantic_names if x0hat.get(k, None) is not None}
            semantic_prior_scores = prior_adapter.score(
                semantic_state,
                sig,
                solver=self.prior_solver,
                xt=semantic_xt,
                x0hat=semantic_x0hat,
                prior_sigma_min=self.prior_sigma_min,
                include_prior_term=self.include_prior_term,
            )

        for v in VARS:
            self.mc_prepare_var(v, x0hat[v])
            if semantic_prior_scores is not None and v in semantic_prior_scores:
                self._prior_score_cache[v] = semantic_prior_scores[v].detach()
            else:
                self.prepare_prior_score_var(v, x0hat[v], xt[v], model.get(v, None), sig[v])

        frozen_state = {k: v.clone().detach() for k, v in state.items()}
        B = state["source"].shape[0]
        alive = {v: torch.ones(B, device=state[v].device, dtype=torch.bool) for v in VARS}
        warned = {v: False for v in VARS}
        buf = {
            v: {
                "grad_first": None,
                "grad_last": None,
                "last_loss": None,
                "last_eps": None,
                "loss_buf": self._new_loss_component_buffer(),
                "individual_grad_buf": self._new_loss_component_buffer(),
            }
            for v in VARS
        }
        individual_grad_checkpoint_steps = _slm_individual_regularizer_gradient_checkpoint_steps(
            self.num_steps,
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        )
        collect_individual_reg_grad_diagnostics = False

        def _view_state_for_grad(var_name):
            if self.update_mode not in ("jacobi", "gauss_seidel"):
                raise ValueError(f"Unknown update_mode={self.update_mode}")
            return frozen_state if self.update_mode == "jacobi" else state

        def _freeze(var_name: str, new_dead: torch.Tensor, reason: str):
            if not new_dead.any():
                return
            if not warned[var_name]:
                print(
                    f"[StrongLensingMCMCSampler] {reason} in {var_name}: "
                    f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at 0",
                    flush=True,
                )
                warned[var_name] = True
            alive[var_name][new_dead] = False
            state[var_name] = state[var_name].clone()
            state[var_name][new_dead] = 0.0
            self._zero_velocity_where_(var_name, new_dead)

        def _update_var(var_name: str):
            dead = ~alive[var_name]
            if dead.any():
                state[var_name] = state[var_name].clone()
                state[var_name][dead] = 0.0

            vs = _view_state_for_grad(var_name)
            cur_score, data_loss, *detail_rest = self.score_fn_var(
                var_name=var_name,
                state={"source": vs["source"], "convergence": vs["convergence"], "lens_light": vs.get("lens_light", None)},
                x=state[var_name],
                x0hat=x0hat[var_name],
                model=model.get(var_name, None),
                xt=xt[var_name],
                operator=operator,
                measurement=measurement,
                sigma=sig[var_name],
                ratio=ratio,
                detail=True,
                verbose=False,
                prior_latents=x0hat,
                regularizer_inner_state_token=current_inner_state_token,
                collect_individual_reg_grad_diagnostics=collect_individual_reg_grad_diagnostics,
            )

            loss_components = detail_rest[-1] if detail_rest and isinstance(detail_rest[-1], dict) else None
            if record:
                self._update_loss_component_buffer(buf[var_name]["loss_buf"], loss_components)
                if isinstance(loss_components, dict):
                    self._update_loss_component_buffer(
                        buf[var_name]["individual_grad_buf"],
                        loss_components.get("_individual_reg_grad_diagnostics", None),
                    )

            _freeze(var_name, alive[var_name] & self._bad_mask_per_sample(cur_score), "NaN/Inf score")

            eps = _slm_langevin_epsilon(self, state[var_name])
            eps = _slm_apply_lens_light_footprint_noise_for_sampler(self, operator, var_name, eps)
            dead = ~alive[var_name]
            if dead.any():
                cur_score = cur_score.clone()
                eps = eps.clone()
                cur_score[dead] = 0.0
                eps[dead] = 0.0
                self._zero_velocity_where_(var_name, dead)

            x_new = self.mc_update_var(var_name, state[var_name], cur_score, lr[var_name], eps)
            if dead.any():
                alive_view = self._broadcast_mask(alive[var_name], state[var_name])
                state[var_name] = torch.where(alive_view, x_new, state[var_name])
            else:
                state[var_name] = x_new

            _freeze(var_name, alive[var_name] & self._bad_mask_per_sample(state[var_name]), "NaN/Inf state")

            if record:
                if buf[var_name]["grad_first"] is None:
                    buf[var_name]["grad_first"] = cur_score.detach()
                buf[var_name]["grad_last"] = cur_score.detach()
                buf[var_name]["last_loss"] = data_loss
                buf[var_name]["last_eps"] = eps

            dead = ~alive[var_name]
            if dead.any():
                state[var_name] = state[var_name].clone()
                state[var_name][dead] = 0.0

        steps = self.num_steps
        pbar = progress_range(steps) if verbose else range(steps)
        for inner_step in pbar:
            # All Jacobi variable gradients in one inner MCMC iteration are
            # evaluated at the same frozen semantic state.  Forward an
            # explicit token so detached temporal-regularizer work can be
            # shared across the source/lens-light VJPs without guessing from
            # tensor identities.  Gauss-Seidel deliberately disables this
            # reuse because the semantic state changes after each variable.
            current_inner_state_token = (
                int(inner_step) if self.update_mode == "jacobi" else None
            )
            collect_individual_reg_grad_diagnostics = bool(
                record and int(inner_step) in individual_grad_checkpoint_steps
            )
            for v in VARS:
                _update_var(v)
            if self.update_mode == "jacobi":
                for k in state.keys():
                    frozen_state[k] = state[k].clone().detach()

        if record and (self.trajectory is not None):
            for v in VARS:
                last_loss = buf[v]["last_loss"]
                if last_loss is None:
                    self._record(
                        state[v],
                        torch.zeros_like(state[v]),
                        torch.tensor(float("nan"), device=state[v].device),
                        torch.zeros_like(state[v]),
                        torch.zeros_like(state[v]),
                        v,
                        qso_beta=None,
                    )
                    continue
                qso_beta = None
                if v == "convergence":
                    qso_beta = self._compute_qso_beta(state["convergence"], operator)
                self._record(
                    state[v],
                    buf[v]["last_eps"],
                    last_loss.sqrt(),
                    buf[v]["grad_first"],
                    buf[v]["grad_last"],
                    v,
                    qso_beta=qso_beta,
                )
            primary = "convergence" if "convergence" in buf else (VARS[0] if VARS else None)
            if primary is not None:
                loss_buf = buf.get(primary, {}).get("loss_buf", None)
                if loss_buf is not None:
                    self._record_loss_component_summary(
                        loss_buf,
                        grad_balance_bufs=(
                            [buf[v]["loss_buf"] for v in VARS if v in buf]
                            + [buf[v]["individual_grad_buf"] for v in VARS if v in buf]
                        ),
                        outer_iter=outer_iter,
                        outer_ratio=ratio,
                    )

        return _slm_return_state_tuple(state)


def _slm_prepare_spatial_update_constraints(
    state,
    variables,
    *,
    update_masks=None,
    frozen_values=None,
):
    """Validate optional per-variable spatial update regions.

    A constrained variable may update only where its binary mask is true. The
    complementary pixels are projected to the supplied frozen tensor after
    every inner MCMC step, so they cannot drift through either gradients or
    Langevin noise and cannot feed transient changes into other variables.
    """
    update_masks = {} if update_masks is None else dict(update_masks)
    frozen_values = {} if frozen_values is None else dict(frozen_values)
    variables = set(variables)
    if set(update_masks) != set(frozen_values):
        raise ValueError(
            "PnP-DM spatial update constraints require identical update_masks "
            "and frozen_values keys"
        )
    unknown = set(update_masks) - variables
    if unknown:
        raise ValueError(
            "PnP-DM spatial update constraints reference inactive variables: "
            f"{sorted(unknown)}"
        )
    masks = {}
    anchors = {}
    for variable, raw_mask in update_masks.items():
        value = state[variable]
        anchor = frozen_values[variable]
        if not torch.is_tensor(raw_mask) or not torch.is_tensor(anchor):
            raise ValueError(
                f"PnP-DM spatial update constraint for {variable} requires tensor mask and frozen value"
            )
        if raw_mask.shape != value.shape or anchor.shape != value.shape:
            raise ValueError(
                f"PnP-DM spatial update constraint shape mismatch for {variable}: "
                f"state={tuple(value.shape)}, mask={tuple(raw_mask.shape)}, "
                f"frozen={tuple(anchor.shape)}"
            )
        if raw_mask.dtype == torch.bool:
            mask = raw_mask
        else:
            if not torch.isfinite(raw_mask).all():
                raise ValueError(
                    f"PnP-DM spatial update mask for {variable} contains NaN/Inf"
                )
            binary = (raw_mask == 0) | (raw_mask == 1)
            if not bool(binary.all().item()):
                raise ValueError(
                    f"PnP-DM spatial update mask for {variable} must be binary"
                )
            mask = raw_mask.to(dtype=torch.bool)
        masks[variable] = mask.to(device=value.device)
        anchors[variable] = anchor.to(device=value.device, dtype=value.dtype).detach()
    return masks, anchors


def _slm_project_spatial_update(value, mask, frozen_value):
    if mask is None:
        return value
    return torch.where(mask, value, frozen_value)


class StrongLensingPnPMCMCSampler(_StrongLensingPnPMCMCSamplerBase):
    def __init__(
        self,
        *,
        lr_light=None,
        tau_light=None,
        tau_light_start=None,
        tau_light_final=None,
        tau_light_scheme="linear",
        reg_light_start: float = 1.0,
        reg_light_final: float = 1.0,
        reg_light_scheme: str = "linear",
        reg_light_delay_fraction: float = 0.0,
        reg_light_warmup_fraction: float = 0.0,
        reg_light_hold_fraction=None,
        lr_source_start_factor: float = 1.0,
        lr_source_final_factor: float = 1.0,
        lr_source_scheme: str = "constant",
        lr_source_delay_fraction: float = 0.0,
        lr_conv_start_factor: float = 1.0,
        lr_conv_final_factor: float = 1.0,
        lr_conv_scheme: str = "constant",
        lr_conv_delay_fraction: float = 0.0,
        lr_light_start_factor: float = 1.0,
        lr_light_final_factor: float = 1.0,
        lr_light_scheme: str = "constant",
        lr_light_delay_fraction: float = 0.0,
        lr_params=None,
        lens_light_mask_downweight_start=None,
        lens_light_mask_downweight_final=None,
        lens_light_mask_downweight_scheme: str = "linear",
        lens_light_mask_downweight_delay_fraction: float = 0.0,
        lens_light_mask_downweight_params=None,
        lens_light_footprint_noise_enabled: bool = False,
        lens_light_footprint_noise_floor: float = 1.0,
        lens_light_footprint_noise_taper_pixels: float = 0.0,
        **kwargs,
    ):
        self._tri_light_init_pending = True
        self.lens_light_mask_downweight_start = _slm_optional_float(lens_light_mask_downweight_start)
        self.lens_light_mask_downweight_final = _slm_optional_float(lens_light_mask_downweight_final)
        self.lens_light_mask_downweight_scheme = str(lens_light_mask_downweight_scheme)
        self.lens_light_mask_downweight_delay_fraction = float(lens_light_mask_downweight_delay_fraction)
        self.lens_light_mask_downweight_params = lens_light_mask_downweight_params if lens_light_mask_downweight_params is not None else {}
        self.lens_light_footprint_noise_enabled = _slm_bool_config(lens_light_footprint_noise_enabled)
        self.lens_light_footprint_noise_floor = float(lens_light_footprint_noise_floor)
        self.lens_light_footprint_noise_taper_pixels = float(lens_light_footprint_noise_taper_pixels)
        if not (0.0 <= self.lens_light_footprint_noise_floor <= 1.0):
            raise ValueError(
                "lens_light_footprint_noise_floor must be in [0, 1], "
                f"got {self.lens_light_footprint_noise_floor}"
            )
        if self.lens_light_footprint_noise_taper_pixels < 0.0:
            raise ValueError(
                "lens_light_footprint_noise_taper_pixels must be non-negative, "
                f"got {self.lens_light_footprint_noise_taper_pixels}"
            )
        self._lens_light_footprint_noise_logged = False
        self.lr_schedule_params = lr_params if lr_params is not None else {}
        self.lr_start_factor = {
            "source": float(lr_source_start_factor),
            "convergence": float(lr_conv_start_factor),
            "lens_light": float(lr_light_start_factor),
        }
        self.lr_final_factor = {
            "source": float(lr_source_final_factor),
            "convergence": float(lr_conv_final_factor),
            "lens_light": float(lr_light_final_factor),
        }
        self.lr_scheme = {
            "source": str(lr_source_scheme),
            "convergence": str(lr_conv_scheme),
            "lens_light": str(lr_light_scheme),
        }
        self.lr_delay_fraction = {
            "source": float(lr_source_delay_fraction),
            "convergence": float(lr_conv_delay_fraction),
            "lens_light": float(lr_light_delay_fraction),
        }
        if tau_light is not None:
            if tau_light_start is None:
                tau_light_start = tau_light
            if tau_light_final is None:
                tau_light_final = tau_light

        self._tri_light_init_cfg = {
            "lr_light": lr_light,
            "tau_light": tau_light,
            "tau_light_start": tau_light_start,
            "tau_light_final": tau_light_final,
            "tau_light_scheme": tau_light_scheme,
            "reg_light_start": reg_light_start,
            "reg_light_final": reg_light_final,
            "reg_light_scheme": reg_light_scheme,
            "reg_light_delay_fraction": reg_light_delay_fraction,
            "reg_light_warmup_fraction": reg_light_warmup_fraction,
            "reg_light_hold_fraction": reg_light_hold_fraction,
        }
        super().__init__(lr_light=lr_light, tau_light_start=tau_light_start, tau_light_final=tau_light_final, tau_light_scheme=tau_light_scheme, reg_light_start=reg_light_start, reg_light_final=reg_light_final, reg_light_scheme=reg_light_scheme, reg_light_delay_fraction=reg_light_delay_fraction, reg_light_warmup_fraction=reg_light_warmup_fraction, reg_light_hold_fraction=reg_light_hold_fraction, **kwargs)
        self.lr["lens_light"] = lr_light if lr_light is not None else self.base_lr
        base_tau = self.base_tau
        self.tau_light_start = base_tau if tau_light_start is None else float(tau_light_start)
        self.tau_light_final = base_tau if tau_light_final is None else float(tau_light_final)
        self.tau_light_scheme = str(tau_light_scheme)
        self.reg_light_start = float(reg_light_start)
        self.reg_light_final = float(reg_light_final)
        self.reg_light_scheme = str(reg_light_scheme)
        self.reg_delay_fraction["lens_light"] = float(reg_light_delay_fraction)
        self.reg_warmup_fraction["lens_light"] = float(reg_light_warmup_fraction)
        self.reg_hold_fraction["lens_light"] = _slm_reg_hold_fraction(reg_light_hold_fraction, reg_light_delay_fraction)
        self._x_ref["lens_light"] = None
        self._tri_light_init_pending = False
        self.summary()

    def summary(self):
        if getattr(self, "_tri_light_init_pending", False):
            return _StrongLensingPnPMCMCSamplerBase.summary(self)
        print("+" * 50)
        print("PnP-DM StrongLensing Sampler Summary")
        print("+" * 50)
        print(f"Num Steps              : {self.num_steps}")
        print(f"Update mode            : {self.update_mode}")
        print(f"Use LR Scheduler       : {self.use_lr_scheduler}")
        print(f"Base LR                : {self.base_lr}")
        print(f"LR Min Ratio           : {self.lr_min_ratio}")
        print(f"LR (source)            : {self.lr['source']}")
        print(f"LR (convergence)       : {self.lr['convergence']}")
        print(f"LR (lens_light)        : {self.lr['lens_light']}")
        print("LR annealing factors")
        print(f"  LR source            : {self.lr_start_factor.get('source', 1.0)} -> {self.lr_final_factor.get('source', 1.0)} ({self.lr_scheme.get('source', 'constant')}, delay_fraction={self.lr_delay_fraction.get('source', 0.0)})")
        print(f"  LR conv              : {self.lr_start_factor.get('convergence', 1.0)} -> {self.lr_final_factor.get('convergence', 1.0)} ({self.lr_scheme.get('convergence', 'constant')}, delay_fraction={self.lr_delay_fraction.get('convergence', 0.0)})")
        print(f"  LR light             : {self.lr_start_factor.get('lens_light', 1.0)} -> {self.lr_final_factor.get('lens_light', 1.0)} ({self.lr_scheme.get('lens_light', 'constant')}, delay_fraction={self.lr_delay_fraction.get('lens_light', 0.0)})")
        print(f"Base Tau               : {self.base_tau}")
        print(f"Gradient diagnostics   : {self.gradient_balance_diagnostics_mode}")
        print(
            "Individual reg diagnostics: %s (%s)"
            % (
                self.individual_regularizer_gradient_diagnostics_enabled,
                self.individual_regularizer_gradient_diagnostics_sampling,
            )
        )
        print("-" * 50)
        print("Tau schedules")
        print("-" * 50)
        print(f"Tau source start       : {self.tau_source_start}")
        print(f"Tau source final       : {self.tau_source_final}")
        print(f"Tau source scheme      : {self.tau_source_scheme}")
        print(f"Tau conv start         : {self.tau_conv_start}")
        print(f"Tau conv final         : {self.tau_conv_final}")
        print(f"Tau conv scheme        : {self.tau_conv_scheme}")
        print(f"Tau light start        : {self.tau_light_start}")
        print(f"Tau light final        : {self.tau_light_final}")
        print(f"Tau light scheme       : {self.tau_light_scheme}")
        print(f"Tau params             : {self.tau_params}")
        print("-" * 50)
        print("Regularization schedules")
        print("-" * 50)
        print("Regularizer schedules : per-regularizer config")
        print(f"Reg warmup fractions    : {getattr(self, 'reg_warmup_fraction', {})}")
        print(f"Reg hold fractions      : {getattr(self, 'reg_hold_fraction', {})}")
        print(f"Reg params             : {self.reg_params}")
        if self.lens_light_mask_downweight_start is not None and self.lens_light_mask_downweight_final is not None:
            print("Lens-light mask schedule")
            print(f"  downweight           : {self.lens_light_mask_downweight_start} -> {self.lens_light_mask_downweight_final} ({self.lens_light_mask_downweight_scheme}, delay_fraction={self.lens_light_mask_downweight_delay_fraction})")
        if getattr(self, "lens_light_footprint_noise_enabled", False):
            print("Lens-light footprint noise")
            print(f"  noise floor/taper    : {self.lens_light_footprint_noise_floor} / {self.lens_light_footprint_noise_taper_pixels} px")
        print("+" * 50, flush=True)

    def _apply_lens_light_mask_downweight(self, operator, ratio: float):
        return _slm_apply_lens_light_mask_downweight_for_sampler(self, operator, ratio)

    def _compute_tau_for_var(self, var_name: str, ratio: float) -> float:
        if var_name == "lens_light":
            t0, t1 = self.tau_light_start, self.tau_light_final
            scheme = self.tau_light_scheme
            r = float(np.clip(ratio, 0.0, 1.0))
            if scheme == "linear":
                f = r
            elif scheme == "cosine":
                f = 0.5 * (1.0 - np.cos(np.pi * r))
            elif scheme == "power":
                p = float(self.tau_params.get("power", 2.0))
                f = r ** p
            elif scheme == "exp":
                k = float(self.tau_params.get("k", 4.0))
                f = 1.0 - np.exp(-k * r)
            elif scheme == "log":
                f = np.log(1.0 + r * (np.e - 1.0)) / np.log(np.e)
            else:
                raise ValueError(f"Unknown tau scheme: {scheme}")
            return float(t0 + (t1 - t0) * float(f))
        return super()._compute_tau_for_var(var_name, ratio)

    def _compute_reg_scale_for_var(self, var_name: str, ratio: float, delay_fraction: float = 0.0) -> float:
        if var_name == "lens_light":
            return _slm_windowed_schedule_value(
                ratio,
                self.reg_light_start,
                self.reg_light_final,
                self.reg_light_scheme,
                params=self.reg_params,
                warmup_fraction=self.reg_warmup_fraction.get("lens_light", 0.0),
                hold_fraction=self.reg_hold_fraction.get("lens_light", self.reg_delay_fraction.get("lens_light", delay_fraction)),
            )
        return super()._compute_reg_scale_for_var(var_name, ratio, delay_fraction)

    def _grad_for_var(
        self,
        var_name: str,
        z_source: torch.Tensor,
        z_conv: torch.Tensor,
        z_light: torch.Tensor,
        operator,
        measurement: torch.Tensor,
        *,
        ratio: float,
        verbose: bool = False,
        prior_latents=None,
        collect_individual_reg_grad_diagnostics=False,
    ):
        collect_individual_reg_grad_diagnostics = bool(
            collect_individual_reg_grad_diagnostics
            and self.gradient_balance_diagnostics_mode == "full"
        )
        wrt_idx = 0 if var_name == "source" else (1 if var_name == "convergence" else 2)

        reg_scales = {
            "source": 1.0,
            "convergence": 1.0,
            "lens_light": 1.0,
            "image_plane": 1.0,
            "regularizer_ratio": float(np.clip(ratio, 0.0, 1.0)),
            "regularizer_stage": "pnpdm",
        }

        tau_eff = self._compute_tau_for_var(var_name, ratio)

        with torch.enable_grad():
            z_source = z_source.detach().clone().requires_grad_(True)
            z_conv = z_conv.detach().clone().requires_grad_(True)
            z_light_req = None if z_light is None else z_light.detach().clone().requires_grad_(True)

            regularizer_configured = _slm_regularization_configured_for_wrt(
                operator,
                var_name,
                reg_scales,
                x=(z_source if var_name == "source" else (z_conv if var_name == "convergence" else z_light_req)),
            )
            regularizer_active = _slm_regularization_active_for_wrt(
                operator,
                var_name,
                reg_scales,
                x=(z_source if var_name == "source" else (z_conv if var_name == "convergence" else z_light_req)),
            )
            active_reg_scales = reg_scales if regularizer_configured else _slm_zero_reg_scales(reg_scales)

            with runtime_section(self, "mcmc/operator_gradient", detail=True):
                grad_active, loss_raw = operator.gradient(
                    z_source,
                    z_conv,
                    z_light_req,
                    y=measurement,
                    wrt=wrt_idx,
                    return_loss=True,
                    return_components=True,
                    return_gradient_decomposition=True,
                    return_reg_grad_details=bool(collect_individual_reg_grad_diagnostics),
                    verbose=verbose,
                    reg_scales=active_reg_scales,
                    source_prior_latent=_slm_prior_latent(prior_latents, "source"),
                    kappa_prior_latent=_slm_prior_latent(prior_latents, "convergence"),
                    lens_light_prior_latent=_slm_prior_latent(prior_latents, "lens_light"),
                )

            grad_data, grad_reg = _slm_extract_data_and_regularizer_gradients(
                loss_raw,
                grad_active,
                regularizer_active=regularizer_active,
            )

            # PnP-DM uses the same data-energy normalization as DAPS.
            # Regularizer gradients stay controlled by their own weights and schedules.
            scale = _slm_data_energy_scale(tau_eff)
            grad = grad_data * scale + grad_reg

            if not isinstance(loss_raw, dict):
                raise RuntimeError("Strong-lensing tri-latent PnP-DM requires component loss outputs")
            loss_components = dict(loss_raw)
            data_vec = loss_components.get("loss_data_vec", None)
            regularizer_vec = loss_components.get("loss_regularizer_vec", None)
            if not torch.is_tensor(data_vec) or not torch.is_tensor(regularizer_vec):
                raise RuntimeError(
                    "Strong-lensing tri-latent PnP-DM requires loss_data_vec and loss_regularizer_vec"
                )
            scaled_data_vec = data_vec * scale
            loss_components["loss_data_vec"] = scaled_data_vec
            loss_components["loss_vec"] = scaled_data_vec + regularizer_vec
            loss = loss_components["loss_vec"]

            if self.gradient_balance_diagnostics_mode == "full":
                diag_mask = _slm_lens_light_arc_diag_mask(
                    operator,
                    var_name,
                    z_source,
                    z_conv,
                    z_light_req,
                    z_light_req if var_name == "lens_light" else (z_conv if var_name == "convergence" else z_source),
                )
                loss_components = _slm_add_grad_balance_components(
                    loss_components,
                    var_name,
                    grad_data,
                    grad_reg,
                    tau_eff,
                    regularizer_active=regularizer_active,
                    diag_mask=diag_mask,
                )
                if collect_individual_reg_grad_diagnostics:
                    loss_components["_individual_reg_grad_diagnostics"] = _slm_add_individual_grad_balance_components(
                        loss_components,
                        var_name,
                        grad_data,
                        tau_eff,
                        diag_mask=diag_mask,
                    )

        return grad.detach(), loss.detach(), loss_components

    def sample_var(
        self,
        var_name,
        state,
        x,
        operator,
        measurement,
        rho,
        ratio,
        record: bool = False,
        verbose: bool = False,
        outer_iter=None,
    ):
        self._x_ref[var_name] = x.detach()
        x_ref = self._x_ref[var_name]
        self._apply_lens_light_mask_downweight(operator, ratio)
        _slm_refresh_amp_lr_values(self, operator, state, measurement)
        lr = self._effective_lr(var_name, ratio, like_x=x)

        z = x.clone().detach()
        B = z.shape[0]
        alive = torch.ones(B, device=z.device, dtype=torch.bool)
        warned = False

        grad_first = None
        epsilon = torch.zeros_like(z)
        last_grad = None
        last_loss = None
        loss_buf = self._new_loss_component_buffer()
        individual_grad_buf = self._new_loss_component_buffer()
        individual_grad_checkpoint_steps = _slm_individual_regularizer_gradient_checkpoint_steps(
            self.num_steps,
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        )

        pbar = progress_range(self.num_steps) if verbose else range(self.num_steps)
        for inner_step in pbar:
            collect_individual_reg_grad_diagnostics = bool(
                record and int(inner_step) in individual_grad_checkpoint_steps
            )
            dead = ~alive
            if dead.any():
                z = z.clone()
                z[dead] = x_ref[dead]

            if var_name == "source":
                z_source, z_conv, z_light = z, state["convergence"], state.get("lens_light", None)
            elif var_name == "convergence":
                z_source, z_conv, z_light = state["source"], z, state.get("lens_light", None)
            elif var_name == "lens_light":
                z_source, z_conv, z_light = state["source"], state["convergence"], z
            else:
                raise ValueError(f"Unknown var_name={var_name!r}")

            grad_result = self._grad_for_var(
                var_name,
                z_source,
                z_conv,
                z_light,
                operator,
                measurement,
                ratio=ratio,
                verbose=False,
                prior_latents=x_ref,
                collect_individual_reg_grad_diagnostics=collect_individual_reg_grad_diagnostics,
            )
            if isinstance(grad_result, tuple) and len(grad_result) == 3:
                grad, loss, loss_components = grad_result
            else:
                grad, loss = grad_result
                loss_components = None
            if record:
                self._update_loss_component_buffer(loss_buf, loss_components)
                if isinstance(loss_components, dict):
                    self._update_loss_component_buffer(
                        individual_grad_buf,
                        loss_components.get("_individual_reg_grad_diagnostics", None),
                    )
            last_grad = grad
            last_loss = loss
            if record and grad_first is None:
                grad_first = grad.detach()

            bad_grad = self._bad_mask_per_sample(grad)
            new_dead = alive & bad_grad
            if new_dead.any():
                if not warned:
                    print(
                        f"[StrongLensingPnPMCMCSampler] NaN/Inf grad in {var_name}: "
                        f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at x_ref",
                        flush=True,
                    )
                    warned = True
                alive[new_dead] = False
                z = z.clone()
                z[new_dead] = x_ref[new_dead]

            epsilon = _slm_langevin_epsilon(self, z)
            dead = ~alive
            if dead.any():
                grad = grad.clone()
                epsilon = epsilon.clone()
                grad[dead] = 0.0
                epsilon[dead] = 0.0

            z_new = self.mc_update_var(var_name, z, rho, grad, lr, epsilon)
            if dead.any():
                alive_view = self._broadcast_mask(alive, z)
                z = torch.where(alive_view, z_new, z)
            else:
                z = z_new

            bad_z = self._bad_mask_per_sample(z)
            new_dead = alive & bad_z
            if new_dead.any():
                if not warned:
                    print(
                        f"[StrongLensingPnPMCMCSampler] NaN/Inf state in {var_name}: "
                        f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at x_ref",
                        flush=True,
                    )
                    warned = True
                alive[new_dead] = False
                z = z.clone()
                z[new_dead] = x_ref[new_dead]

            dead = ~alive
            if dead.any():
                z = z.clone()
                z[dead] = x_ref[dead]

        if record:
            qso_beta = None
            if var_name == "convergence":
                qso_beta = self._compute_qso_beta(z, operator)
            self._record(
                z,
                epsilon,
                (last_loss.sqrt() if last_loss is not None else torch.tensor(float("nan"), device=z.device)),
                grad_first if grad_first is not None else torch.zeros_like(z),
                last_grad if last_grad is not None else torch.zeros_like(z),
                var_name,
                qso_beta=qso_beta,
            )
            self._record_loss_component_summary(
                loss_buf,
                grad_balance_bufs=[loss_buf, individual_grad_buf],
                outer_iter=outer_iter,
                outer_ratio=ratio,
            )
        return z.detach()

    def sample_joint(
        self,
        x_dict,
        operator,
        measurement,
        rho_dict,
        *,
        ratio=1.0,
        which=("source", "convergence"),
        record: bool = False,
        verbose: bool = False,
        outer_iter=None,
        update_masks=None,
        frozen_values=None,
    ):
        available = []
        for k in ("source", "convergence", "lens_light"):
            if (k in which) and (k in x_dict) and (x_dict[k] is not None):
                available.append(k)
        VARS = tuple(available)

        self._x_ref["source"] = x_dict["source"].detach()
        self._x_ref["convergence"] = x_dict["convergence"].detach()
        if _slm_has_light(x_dict):
            self._x_ref["lens_light"] = x_dict["lens_light"].detach()
        x_ref = {k: self._x_ref[k] for k in ["source", "convergence"]}
        if self._x_ref.get("lens_light", None) is not None:
            x_ref["lens_light"] = self._x_ref["lens_light"]

        state = {"source": x_dict["source"].clone().detach(), "convergence": x_dict["convergence"].clone().detach()}
        if _slm_has_light(x_dict):
            state["lens_light"] = x_dict["lens_light"].clone().detach()

        spatial_masks, spatial_anchors = _slm_prepare_spatial_update_constraints(
            state,
            VARS,
            update_masks=update_masks,
            frozen_values=frozen_values,
        )
        for variable in spatial_masks:
            state[variable] = _slm_project_spatial_update(
                state[variable],
                spatial_masks[variable],
                spatial_anchors[variable],
            )

        self._apply_lens_light_mask_downweight(operator, ratio)
        _slm_refresh_amp_lr_values(self, operator, state, measurement)
        lr = {v: self._effective_lr(v, ratio, like_x=state[v]) for v in VARS}
        frozen_state = {k: v.clone().detach() for k, v in state.items()}
        B = state["source"].shape[0]
        alive = {v: torch.ones(B, device=state[v].device, dtype=torch.bool) for v in VARS}
        warned = {v: False for v in VARS}
        buf = {
            v: {
                "grad_first": None,
                "grad_last": None,
                "last_loss": None,
                "last_eps": None,
                "loss_buf": self._new_loss_component_buffer(),
                "individual_grad_buf": self._new_loss_component_buffer(),
            }
            for v in VARS
        }
        individual_grad_checkpoint_steps = _slm_individual_regularizer_gradient_checkpoint_steps(
            self.num_steps,
            self.individual_regularizer_gradient_diagnostics_enabled,
            self.individual_regularizer_gradient_diagnostics_sampling,
        )
        collect_individual_reg_grad_diagnostics = False

        def _view_state_for_grad(var_name: str):
            if self.update_mode not in ("jacobi", "gauss_seidel"):
                raise ValueError(f"Unknown update_mode={self.update_mode}")
            return frozen_state if self.update_mode == "jacobi" else state

        def _freeze(var_name: str, new_dead: torch.Tensor, reason: str):
            if not new_dead.any():
                return
            if not warned[var_name]:
                print(
                    f"[StrongLensingPnPMCMCSampler] {reason} in {var_name}: "
                    f"{int(new_dead.sum().item())}/{new_dead.numel()} -> freeze at x_ref",
                    flush=True,
                )
                warned[var_name] = True
            alive[var_name][new_dead] = False
            state[var_name] = state[var_name].clone()
            state[var_name][new_dead] = x_ref[var_name][new_dead]

        def _update_var(var_name: str):
            spatial_mask = spatial_masks.get(var_name, None)
            spatial_anchor = spatial_anchors.get(var_name, None)
            dead = ~alive[var_name]
            if dead.any():
                state[var_name] = state[var_name].clone()
                state[var_name][dead] = x_ref[var_name][dead]
            state[var_name] = _slm_project_spatial_update(
                state[var_name], spatial_mask, spatial_anchor
            )

            vs = _view_state_for_grad(var_name)
            grad_result = self._grad_for_var(
                var_name,
                vs["source"],
                vs["convergence"],
                vs.get("lens_light", None),
                operator,
                measurement,
                ratio=ratio,
                verbose=False,
                prior_latents=x_ref,
                collect_individual_reg_grad_diagnostics=collect_individual_reg_grad_diagnostics,
            )
            if isinstance(grad_result, tuple) and len(grad_result) == 3:
                grad, loss, loss_components = grad_result
            else:
                grad, loss = grad_result
                loss_components = None
            if record:
                self._update_loss_component_buffer(buf[var_name]["loss_buf"], loss_components)
                if isinstance(loss_components, dict):
                    self._update_loss_component_buffer(
                        buf[var_name]["individual_grad_buf"],
                        loss_components.get("_individual_reg_grad_diagnostics", None),
                    )
            _freeze(var_name, alive[var_name] & self._bad_mask_per_sample(grad), "NaN/Inf grad")

            eps = _slm_langevin_epsilon(self, state[var_name])
            eps = _slm_apply_lens_light_footprint_noise_for_sampler(self, operator, var_name, eps)
            if spatial_mask is not None:
                grad = torch.where(spatial_mask, grad, torch.zeros_like(grad))
                eps = torch.where(spatial_mask, eps, torch.zeros_like(eps))
            dead = ~alive[var_name]
            if dead.any():
                grad = grad.clone()
                eps = eps.clone()
                grad[dead] = 0.0
                eps[dead] = 0.0

            x_new = self.mc_update_var(var_name, state[var_name], rho_dict[var_name], grad, lr[var_name], eps)
            if dead.any():
                alive_view = self._broadcast_mask(alive[var_name], state[var_name])
                state[var_name] = torch.where(alive_view, x_new, state[var_name])
            else:
                state[var_name] = x_new
            state[var_name] = _slm_project_spatial_update(
                state[var_name], spatial_mask, spatial_anchor
            )

            _freeze(var_name, alive[var_name] & self._bad_mask_per_sample(state[var_name]), "NaN/Inf state")

            if record:
                if buf[var_name]["grad_first"] is None:
                    buf[var_name]["grad_first"] = grad.detach()
                buf[var_name]["grad_last"] = grad.detach()
                buf[var_name]["last_loss"] = loss
                buf[var_name]["last_eps"] = eps

            dead = ~alive[var_name]
            if dead.any():
                state[var_name] = state[var_name].clone()
                state[var_name][dead] = x_ref[var_name][dead]
            state[var_name] = _slm_project_spatial_update(
                state[var_name], spatial_mask, spatial_anchor
            )

        steps = self.num_steps
        pbar = progress_range(steps) if verbose else range(steps)
        for inner_step in pbar:
            collect_individual_reg_grad_diagnostics = bool(
                record and int(inner_step) in individual_grad_checkpoint_steps
            )
            for v in VARS:
                _update_var(v)
            if self.update_mode == "jacobi":
                for k in state.keys():
                    frozen_state[k] = state[k].clone().detach()

        if record and (self.trajectory is not None):
            for v in VARS:
                last_loss = buf[v]["last_loss"]
                if last_loss is None:
                    self._record(
                        state[v],
                        torch.zeros_like(state[v]),
                        torch.tensor(float("nan"), device=state[v].device),
                        torch.zeros_like(state[v]),
                        torch.zeros_like(state[v]),
                        v,
                        qso_beta=None,
                    )
                    continue
                qso_beta = None
                if v == "convergence":
                    qso_beta = self._compute_qso_beta(state["convergence"], operator)
                self._record(
                    state[v],
                    buf[v]["last_eps"],
                    last_loss.sqrt(),
                    buf[v]["grad_first"],
                    buf[v]["grad_last"],
                    v,
                    qso_beta=qso_beta,
                )
            primary = "convergence" if "convergence" in buf else (VARS[0] if VARS else None)
            if primary is not None:
                loss_buf = buf.get(primary, {}).get("loss_buf", None)
                if loss_buf is not None:
                    self._record_loss_component_summary(
                        loss_buf,
                        grad_balance_bufs=(
                            [buf[v]["loss_buf"] for v in VARS if v in buf]
                            + [buf[v]["individual_grad_buf"] for v in VARS if v in buf]
                        ),
                        outer_iter=outer_iter,
                        outer_ratio=ratio,
                    )

        return _slm_return_state_tuple(state)



# ============================================================================
# Shared loss-component trajectory helpers
# The DAPS and PnP MCMC samplers have separate base classes, so shared helpers
# are regular module-level functions called directly by both public samplers.
# ============================================================================


# ============================================================================
# Per-variable LR annealing and amplitude-aware LR helpers.
# These helpers are called directly by the sampler classes; no runtime method
# reassignment is used.
# ============================================================================


def _slm_schedule_factor(start, final, scheme, ratio, delay_fraction=0.0, params=None):
    r = float(np.clip(ratio, 0.0, 1.0))
    delay_fraction = float(np.clip(delay_fraction, 0.0, 1.0 - 1e-8))
    if r <= delay_fraction:
        u = 0.0
    else:
        u = (r - delay_fraction) / (1.0 - delay_fraction)
    scheme = str(scheme or "constant").lower()
    params = params or {}
    if scheme in {"constant", "none", "off"}:
        f = 0.0
    elif scheme == "linear":
        f = u
    elif scheme == "cosine":
        f = 0.5 * (1.0 - np.cos(np.pi * u))
    elif scheme == "power":
        p = float(params.get("power", 2.0))
        f = u ** p
    elif scheme == "exp":
        k = float(params.get("k", 4.0))
        f = 1.0 - np.exp(-k * u)
    elif scheme == "log":
        f = np.log(1.0 + u * (np.e - 1.0)) / np.log(np.e)
    elif scheme == "log_flip":
        u_flip = 1.0 - u
        f = np.log(1.0 + u_flip * (np.e - 1.0)) / np.log(np.e)
    else:
        raise ValueError(f"Unknown lr annealing scheme: {scheme}")
    return float(start + (final - start) * float(f))


def _slm_lr_anneal_factor(self, var_name, ratio):
    start = getattr(self, "lr_start_factor", {}).get(var_name, 1.0)
    final = getattr(self, "lr_final_factor", {}).get(var_name, 1.0)
    scheme = getattr(self, "lr_scheme", {}).get(var_name, "constant")
    delay_fraction = getattr(self, "lr_delay_fraction", {}).get(var_name, 0.0)
    params = getattr(self, "lr_schedule_params", {})
    return _slm_schedule_factor(float(start), float(final), scheme, ratio, delay_fraction, params)



# ============================================================================
# Amplitude-aware LR preconditioning
# This preserves the physical loss but rescales the MCMC step size for latents
# whose image-plane contribution is multiplied by fitted/fixed amplitudes.
# ============================================================================

def _slm_capture_amp_values(self, operator):
    self._amp_lr_last_amp_a = getattr(operator, "last_amp_a", None)
    self._amp_lr_last_amp_b = getattr(operator, "last_amp_b", None)


def _slm_refresh_amp_lr_values(self, operator, state_like, measurement=None):
    """Refresh cached amplitudes used for amplitude-aware LR preconditioning.

    The MCMC LR is computed before the inner update loop, so relying only on
    amplitudes cached by the first likelihood-gradient call makes the first
    outer step un-preconditioned.  When possible, run a no-grad semantic forward
    pass on the current state to update operator.last_amp_a/b before computing
    the per-variable LR.  This does not alter the physical loss; it only makes
    the advertised amp-aware LR preconditioning effective from the start of the
    MCMC block.
    """
    try:
        if not bool(getattr(self, "amp_lr_precondition", False)):
            return
        if operator is None or not isinstance(state_like, dict):
            return
        source = state_like.get("source", None)
        convergence = state_like.get("convergence", None)
        lens_light = state_like.get("lens_light", None)
        if source is None or convergence is None:
            return
        # A refresh is only needed when a scaled component can affect the LR.
        if lens_light is None and not bool(getattr(self, "amp_lr_apply_source", True)):
            return
        with torch.no_grad():
            kwargs = {}
            if measurement is not None:
                kwargs["y_obs"] = measurement
                kwargs["update_ab"] = True
            operator.forward(source.detach(), convergence.detach(), lens_light.detach() if torch.is_tensor(lens_light) else None, **kwargs)
        _slm_capture_amp_values(self, operator)
    except Exception:
        # LR preconditioning must never break sampling; fall back to the last
        # cached values (or factor 1 if none exist).
        _slm_capture_amp_values(self, operator)


def _slm_lr_like(lr, like_x: torch.Tensor):
    """Return lr as a positive tensor broadcastable to ``like_x``."""
    if torch.is_tensor(lr):
        lr_t = lr.to(dtype=like_x.dtype, device=like_x.device)
    else:
        lr_t = torch.as_tensor(float(lr), dtype=like_x.dtype, device=like_x.device)
    while lr_t.ndim < like_x.ndim:
        lr_t = lr_t.unsqueeze(-1)
    return lr_t.clamp_min(0.0)


def _slm_amp_to_factor_tensor(self, amp, *, like_x=None, reduce_channels=False):
    """Convert an amplitude tensor into an LR preconditioning factor.

    ``amp`` is normally [B,C,1,1].  For source and lens-light variables we keep
    the C dimension so each band can have a different LR factor.  For
    one-channel convergence, ``reduce_channels=True`` collapses the band factors
    to [B,1,1,1] because the convergence latent itself has only one channel.
    """
    if not bool(getattr(self, "amp_lr_precondition", False)):
        return 1.0
    if amp is None:
        return 1.0
    try:
        ref = max(float(getattr(self, "amp_lr_reference", 1.0)), 1.0e-12)
        power = float(getattr(self, "amp_lr_power", 2.0))
        fmin = float(getattr(self, "amp_lr_min_factor", 1.0e-4))
        fmax = float(getattr(self, "amp_lr_max_factor", 1.0))
        amp_t = amp.detach().abs().float() if torch.is_tensor(amp) else torch.as_tensor(amp).abs().float()
        if amp_t.numel() == 0:
            return 1.0
        if like_x is not None:
            amp_t = amp_t.to(dtype=like_x.dtype, device=like_x.device)
        amp_t = amp_t.clamp_min(1.0e-12)
        fac = torch.pow(torch.as_tensor(ref, dtype=amp_t.dtype, device=amp_t.device) / amp_t, power)
        fac = torch.clamp(fac, min=fmin, max=fmax)

        if fac.ndim == 0:
            fac = fac.view(1, 1, 1, 1)
        elif fac.ndim == 1:
            fac = fac.view(-1, 1, 1, 1)
        elif fac.ndim == 2:
            fac = fac.view(fac.shape[0], fac.shape[1], 1, 1)
        elif fac.ndim > 4:
            fac = fac.reshape(fac.shape[0], fac.shape[1], *fac.shape[-2:])

        if reduce_channels and fac.ndim >= 2 and fac.shape[1] > 1:
            fac = fac.mean(dim=1, keepdim=True)

        if like_x is not None:
            if fac.ndim >= 2:
                if fac.shape[0] == 1 and like_x.shape[0] > 1:
                    fac = fac.expand(like_x.shape[0], *fac.shape[1:])
                if fac.shape[1] == 1 and like_x.shape[1] > 1 and not reduce_channels:
                    fac = fac.expand(fac.shape[0], like_x.shape[1], *fac.shape[2:])
                if fac.shape[1] != like_x.shape[1] and not reduce_channels:
                    raise ValueError(
                        f"Amplitude LR factor has channel count {fac.shape[1]} but {like_x.shape[1]} was expected."
                    )
            while fac.ndim < like_x.ndim:
                fac = fac.unsqueeze(-1)
            fac = fac.to(dtype=like_x.dtype, device=like_x.device)
        return fac
    except Exception:
        # LR preconditioning must never break sampling; fall back to no
        # preconditioning rather than failing a long inference run.
        return 1.0


def _slm_amp_lr_factor(self, var_name, like_x=None):
    if not bool(getattr(self, "amp_lr_precondition", False)):
        return 1.0
    if var_name == "source":
        if not bool(getattr(self, "amp_lr_apply_source", True)):
            return 1.0
        return _slm_amp_to_factor_tensor(
            self,
            getattr(self, "_amp_lr_last_amp_a", None),
            like_x=like_x,
            reduce_channels=False,
        )
    if var_name == "lens_light":
        if not bool(getattr(self, "amp_lr_apply_lens_light", True)):
            return 1.0
        return _slm_amp_to_factor_tensor(
            self,
            getattr(self, "_amp_lr_last_amp_b", None),
            like_x=like_x,
            reduce_channels=False,
        )
    if var_name == "convergence":
        if not bool(getattr(self, "amp_lr_apply_convergence", False)):
            return 1.0
        return _slm_amp_to_factor_tensor(
            self,
            getattr(self, "_amp_lr_last_amp_a", None),
            like_x=like_x,
            reduce_channels=True,
        )
    return 1.0


def _slm_precondition_lr(self, var_name, lr, like_x=None):
    fac = _slm_amp_lr_factor(self, var_name, like_x=like_x)
    if torch.is_tensor(fac):
        return fac * float(lr)
    return float(lr) * float(fac)


def _slm_precondition_scalar_lr(self, var_name, lr):
    """Scalar diagnostic summary of the preconditioned LR.

    Active sampler updates use ``_slm_precondition_lr(..., like_x=...)`` so
    multiband source/lens-light updates can receive per-band factors.
    """
    out = _slm_precondition_lr(self, var_name, lr, like_x=None)
    if torch.is_tensor(out):
        return float(out.detach().float().mean().item())
    return float(out)


# _effective_lr applies this preconditioner directly inside the sampler classes.


# Fresh-start semantic sampler: packed convergence/lens-light MCMC state is not
# supported. Coupled-prior tensor packing is adapter-only.
