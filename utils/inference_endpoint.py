"""Forward-model canonical endpoint runs with one physical-observation batch per run."""
from __future__ import annotations

from collections.abc import Callable


def render_endpoint_runs(
    source, convergence, lens_light, source_amplitude, lens_light_amplitude,
    *, forward_components: Callable,
):
    """Return run-first rendered components without flattening run into PSF batch.

    The operator's PSF/masks/noise/reference context belongs to the physical
    sample axis B, not to the Cartesian product of R logical runs and B samples.
    """
    if source.ndim < 3:
        raise ValueError("Endpoint source requires [run, sample, ...] axes")
    runs, batch = map(int, source.shape[:2])
    if runs < 1 or batch < 1:
        raise ValueError("Endpoint runs and physical sample batch must be non-empty")
    for name, value in (
        ("convergence", convergence), ("lens_light", lens_light),
        ("source_amplitude", source_amplitude),
        ("lens_light_amplitude", lens_light_amplitude),
    ):
        if value is not None and tuple(value.shape[:2]) != (runs, batch):
            raise ValueError(f"Endpoint {name} has mismatched [run, sample] axes")

    collected = {}
    for run in range(runs):
        result = forward_components(
            source[run], convergence[run],
            None if lens_light is None else lens_light[run],
            None if source_amplitude is None else source_amplitude[run],
            None if lens_light_amplitude is None else lens_light_amplitude[run],
        )
        if set(result) != (set(collected) if run else set(result)):
            raise ValueError("Endpoint forward-component keys differ between runs")
        for key, value in result.items():
            if int(value.shape[0]) != batch:
                raise ValueError(
                    f"Endpoint component {key} has batch {value.shape[0]}, expected {batch}"
                )
            collected.setdefault(key, []).append(value)
    # Preserve historical flattened component output used by materialization's
    # existing [R, B, ...] reshape; never flatten inputs for operator rendering.
    import torch
    return {key: torch.cat(values, dim=0) for key, values in collected.items()}
