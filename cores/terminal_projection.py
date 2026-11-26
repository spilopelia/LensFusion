"""Explicit terminal projection utilities for DAPS PF-ODE endpoints."""


SUPPORTED_TERMINAL_PROJECTIONS = {"none", "tweedie"}


def normalize_terminal_projection(value, *, config_name):
    """Normalize and validate an explicit terminal-projection mode."""
    mode = "none" if value is None else str(value).strip().lower()
    if mode not in SUPPORTED_TERMINAL_PROJECTIONS:
        raise ValueError(
            f"{config_name} must be 'none' or 'tweedie', got {value!r}."
        )
    return mode


def apply_pf_ode_terminal_projection(
    model,
    x_sigma_min,
    scheduler,
    *,
    mode,
    which,
):
    """Project a positive-sigma PF-ODE endpoint to a clean estimate.

    ``none`` preserves the endpoint returned by the PF-ODE. ``tweedie`` calls
    the prior model once at the scheduler's positive ``sigma_min``. The model
    is never evaluated at zero.
    """
    if mode == "none":
        return x_sigma_min
    if mode != "tweedie":
        raise RuntimeError(f"Unhandled terminal projection mode {mode!r}.")
    if not hasattr(model, "tweedie"):
        raise AttributeError(
            f"Model for {which} does not implement .tweedie(x, sigma), "
            "required by terminal_projection=tweedie."
        )
    sigma_min = scheduler.get_sigma_min().to(
        device=x_sigma_min.device,
        dtype=x_sigma_min.dtype,
    )
    return model.tweedie(x_sigma_min, sigma_min)
