"""Authoritative stage policy for source-light likelihood endpoint ownership."""

from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class SourceLightLikelihoodPolicy:
    """Resolve external-vs-latent source likelihood ownership for one stage."""

    freeze_until_fraction: float = 0.0
    stage_name: object = None
    total_outer_steps: object = None
    external_reference: object = None

    def __post_init__(self):
        value = float(self.freeze_until_fraction)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(
                "source_likelihood_freeze_until_fraction must be a finite fraction in [0, 1], got %r"
                % (self.freeze_until_fraction,)
            )
        object.__setattr__(self, "freeze_until_fraction", value)
        if self.stage_name is None and self.total_outer_steps is None:
            return
        if self.stage_name is None or self.total_outer_steps is None:
            raise ValueError("SourceLightLikelihoodPolicy stage_name and total_outer_steps must be bound together")
        stage = str(self.stage_name).strip().lower()
        if stage not in {"daps", "pnpdm"}:
            raise ValueError("source-light likelihood stage_name must be 'daps' or 'pnpdm'")
        total = int(self.total_outer_steps)
        if total <= 0:
            raise ValueError("source-light likelihood total_outer_steps must be positive")
        if self.requires_external_reference and self.external_reference is None:
            raise ValueError(
                "source_likelihood_freeze_until_fraction > 0 requires a materialized external source-light reference"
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
    def requires_source_regularizer_preprocessing(self):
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
            raise RuntimeError("SourceLightLikelihoodPolicy must be bound to a stage before step queries")
        step = int(step)
        if not (0 <= step < int(self.total_outer_steps)):
            raise ValueError(
                "Invalid %s outer step %d for total_outer_steps=%d"
                % (self.stage_name, step, int(self.total_outer_steps))
            )
        return step

    def is_external(self, step):
        return self._validate_step(step) < int(self.release_step)

    def endpoint_source(self, step):
        return "external" if self.is_external(step) else "latent"

    def effective_mcmc_variables(self, step, variables):
        names = tuple(str(name) for name in variables)
        if self.is_external(step):
            names = tuple(name for name in names if name != "source")
        return names

    def external_model_target(self, like=None):
        if self.external_reference is None:
            raise RuntimeError("No external source-light reference is bound")
        target = self.external_reference.model_domain_target
        if like is not None:
            target = target.to(device=like.device, dtype=like.dtype)
        return target.detach()

    def external_reference_amplitude(self, like=None):
        if self.external_reference is None:
            raise RuntimeError("No external source-light reference is bound")
        amp = self.external_reference.reference_amplitude
        if like is not None:
            amp = amp.to(device=like.device, dtype=like.dtype)
        return amp.detach()
