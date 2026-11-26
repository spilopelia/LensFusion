"""Test-only minimal torchdiffeq interface for sampler runtime smoke tests.

The PnP-DM identity-denoiser harness never invokes ODE integration.  Raising
here keeps that assumption explicit while allowing the production sampler
module to import in minimal CPU CI environments without the optional package.
"""


def odeint(*args, **kwargs):
    del args, kwargs
    raise AssertionError("PnP-DM runtime smoke test unexpectedly invoked odeint")


def odeint_adjoint(*args, **kwargs):
    return odeint(*args, **kwargs)
