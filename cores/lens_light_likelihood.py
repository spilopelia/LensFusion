"""Authoritative stage policy for lens-light likelihood endpoint ownership."""

from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class LensLightLikelihoodPolicy:
    """Resolve external-vs-latent lens-light likelihood ownership for one stage.

    The user-facing ``freeze_until_fraction`` is converted once into an integer
    ``release_step`` when the policy is bound to a concrete stage.  For a stage
    with ``N`` outer updates, the first ``ceil(f * N)`` updates are external.
    Thus ``N=100, f=0.5`` means steps 0..49 are external and 50..99 are latent.
    Endpoint values are exact: ``f=0`` is always latent and ``f=1`` is always
    external.
    """

    freeze_until_fraction: float = 0.0
    stage_name: object = None
    total_outer_steps: object = None
    external_reference: object = None

    def __post_init__(self):
        value = float(self.freeze_until_fraction)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(
                "lens_light_likelihood_freeze_until_fraction must be a finite "
                "fraction in [0, 1], got %r" % (self.freeze_until_fraction,)
            )
        object.__setattr__(self, "freeze_until_fraction", value)

        if self.stage_name is None and self.total_outer_steps is None:
            return
        if self.stage_name is None or self.total_outer_steps is None:
            raise ValueError("LensLightLikelihoodPolicy stage_name and total_outer_steps must be bound together")
        stage = str(self.stage_name).strip().lower()
        if stage not in {"daps", "pnpdm"}:
            raise ValueError("lens-light likelihood stage_name must be 'daps' or 'pnpdm'")
        total = int(self.total_outer_steps)
        if total <= 0:
            raise ValueError("lens-light likelihood total_outer_steps must be positive")
        if self.requires_external_reference and self.external_reference is None:
            raise ValueError(
                "lens_light_likelihood_freeze_until_fraction > 0 requires a materialized external lens-light reference"
            )
        object.__setattr__(self, "stage_name", stage)
        object.__setattr__(self, "total_outer_steps", total)

    @property
    def is_bound(self):
        return self.stage_name is not None

    @property
    def requires_external_reference(self):
        return self.freeze_until_fraction > 0.0

    @property
    def release_step(self):
        if not self.is_bound:
            return None
        if self.freeze_until_fraction <= 0.0:
            return 0
        if self.freeze_until_fraction >= 1.0:
            return int(self.total_outer_steps)
        return min(
            int(self.total_outer_steps),
            int(math.ceil(self.freeze_until_fraction * float(self.total_outer_steps))),
        )

    @property
    def always_external(self):
        if self.is_bound:
            return self.release_step == int(self.total_outer_steps)
        return self.freeze_until_fraction >= 1.0

    @property
    def always_latent(self):
        if self.is_bound:
            return self.release_step == 0
        return self.freeze_until_fraction <= 0.0

    @property
    def ever_uses_latent(self):
        return not self.always_external

    @property
    def requires_lens_regularizer_preprocessing(self):
        return not self.always_external

    def bind(self, *, stage_name, total_outer_steps, external_reference):
        return replace(
            self,
            stage_name=stage_name,
            total_outer_steps=int(total_outer_steps),
            external_reference=external_reference,
        )

    def _validate_step(self, step):
        if not self.is_bound:
            raise RuntimeError("LensLightLikelihoodPolicy must be bound to a stage before step queries")
        step = int(step)
        if not (0 <= step < int(self.total_outer_steps)):
            raise ValueError(
                "Invalid %s outer step %d for total_outer_steps=%d"
                % (self.stage_name, step, int(self.total_outer_steps))
            )
        return step

    def is_external(self, step):
        step = self._validate_step(step)
        return step < int(self.release_step)

    def endpoint_source(self, step):
        return "external" if self.is_external(step) else "latent"

    def lens_light_mcmc_active(self, step):
        return not self.is_external(step)

    def effective_mcmc_variables(self, step, variables):
        names = tuple(str(name) for name in variables)
        if self.is_external(step):
            names = tuple(name for name in names if name != "lens_light")
        return names

    def external_model_target(self, like=None):
        if self.external_reference is None:
            raise RuntimeError("No external lens-light reference is bound")
        target = self.external_reference.model_domain_target
        if like is not None:
            target = target.to(device=like.device, dtype=like.dtype)
        return target.detach()

    def external_reference_amplitude(self, like=None):
        if self.external_reference is None:
            raise RuntimeError("No external lens-light reference is bound")
        amp = self.external_reference.reference_amplitude
        if like is not None:
            amp = amp.to(device=like.device, dtype=like.dtype)
        return amp.detach()


def prepare_lens_light_regularizer_for_stage(operator, measurement, *, policy, announce=True):
    """Prepare lens-targeted regularizer geometry iff this stage can use it."""
    if not isinstance(policy, LensLightLikelihoodPolicy):
        raise TypeError("policy must be a LensLightLikelihoodPolicy")
    if not policy.is_bound:
        raise RuntimeError("lens-light regularizer preparation requires a stage-bound policy")
    prepare = getattr(operator, "prepare_lens_light_regularizer_mge_profile", None)
    if not callable(prepare):
        return False
    if not policy.requires_lens_regularizer_preprocessing:
        if announce:
            print(
                "[lens-light-likelihood] stage=%s freeze_fraction=%g release_step=%d "
                "regularizer_preprocessing=skipped"
                % (policy.stage_name, policy.freeze_until_fraction, policy.release_step),
                flush=True,
            )
        if hasattr(operator, "_lens_light_regularizer_mge_profile"):
            operator._lens_light_regularizer_mge_profile = None
        return False
    prepare(measurement)
    return True
