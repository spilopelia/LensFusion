"""Runtime diagnostic-rendering policy helpers.

Large mock campaigns should persist authoritative tensors/bundles during
inference and defer expensive human-facing PNG rendering.  These helpers keep
that execution/output policy separate from scientific inference settings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple


VALID_RENDER_POLICIES = ("full", "sampled", "deferred")


@dataclass(frozen=True)
class RuntimeDiagnosticSelection:
    render_policy: str
    sample_limit_per_chunk: int
    sample_indices: Optional[Tuple[int, ...]]

    @property
    def enabled(self) -> bool:
        return self.render_policy != "deferred"

    @property
    def sampled(self) -> bool:
        return self.render_policy == "sampled"


def resolve_runtime_diagnostic_selection(config: Any, *, total_samples: int) -> RuntimeDiagnosticSelection:
    """Resolve one deterministic per-chunk rendering selection.

    ``full`` renders all runtime diagnostics, ``sampled`` renders the first
    ``sample_limit_per_chunk`` logical samples, and ``deferred`` renders none.
    Scientific tensors/manifests are unaffected by this policy.
    """

    total = int(total_samples)
    if total < 0:
        raise ValueError(f"total_samples must be non-negative, got {total_samples}")

    if config is None:
        policy = "full"
        limit = 4
    else:
        getter = config.get if hasattr(config, "get") else None
        if getter is not None:
            policy = getter("render_policy", "full")
            limit = getter("sample_limit_per_chunk", 4)
        else:
            policy = getattr(config, "render_policy", "full")
            limit = getattr(config, "sample_limit_per_chunk", 4)

    policy = str(policy or "full").strip().lower()
    if policy not in VALID_RENDER_POLICIES:
        raise ValueError(
            f"diagnostics.render_policy must be one of {VALID_RENDER_POLICIES}, got {policy!r}"
        )
    limit = int(limit)
    if limit < 0:
        raise ValueError("diagnostics.sample_limit_per_chunk must be non-negative")

    if policy == "full":
        indices = None
    elif policy == "deferred":
        indices = tuple()
    else:
        count = min(total, limit)
        indices = tuple(range(count))

    return RuntimeDiagnosticSelection(
        render_policy=policy,
        sample_limit_per_chunk=limit,
        sample_indices=indices,
    )
