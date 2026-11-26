"""Runtime smoke test for tri-latent DAPS raw-trajectory recording fields."""
from pathlib import Path
import sys

import torch

from cores.lens_light_likelihood import LensLightLikelihoodPolicy
from cores.source_light_likelihood import SourceLightLikelihoodPolicy
from sampler import StrongLensingDAPS


class _RuntimeSmokeDAPS(StrongLensingDAPS):
    @torch.no_grad()
    def _pf_ode(self, model, x, sigma_max, *, which="source"):
        del model, sigma_max, which
        return x.clone()


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))


class _DeterministicMCMC(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.outer = []
        self.trajectory = None
        self.source_light_likelihood_policy = SourceLightLikelihoodPolicy(0.0)
        self.lens_light_likelihood_policy = LensLightLikelihoodPolicy(0.0)
        self._outer_iter = None

    def set_trajectory(self, trajectory):
        self.trajectory = trajectory

    def bind_source_light_likelihood_policy(self, *, stage_name, total_outer_steps, operator):
        self.source_light_likelihood_policy = self.source_light_likelihood_policy.bind(
            stage_name=stage_name,
            total_outer_steps=total_outer_steps,
            external_reference=operator.external_source_light_reference,
        )
        return self.source_light_likelihood_policy

    def bind_lens_light_likelihood_policy(self, *, stage_name, total_outer_steps, operator):
        self.lens_light_likelihood_policy = self.lens_light_likelihood_policy.bind(
            stage_name=stage_name,
            total_outer_steps=total_outer_steps,
            external_reference=operator.external_lens_light_reference,
        )
        return self.lens_light_likelihood_policy

    def set_outer_iteration_context(self, step, total_steps):
        self._outer_iter = int(step)
        self.outer.append((int(step), int(total_steps)))

    def apply_source_light_likelihood_policy(self, operator):
        external = self.source_light_likelihood_policy.is_external(self._outer_iter)
        operator.set_source_light_likelihood_source("external" if external else "latent")
        return external

    def apply_lens_light_likelihood_policy(self, operator):
        external = self.lens_light_likelihood_policy.is_external(self._outer_iter)
        operator.set_lens_light_likelihood_source("external" if external else "latent")
        return external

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
        record=False,
        prior_adapter=None,
        outer_iter=None,
    ):
        del xt_dict, model_dict, operator, measurement, sigma_dict, ratio, record, prior_adapter, outer_iter
        source = x0hat_dict["source"].clone()
        convergence = x0hat_dict["convergence"].clone()
        light = x0hat_dict.get("lens_light")
        return source, convergence, (None if light is None else light.clone())


class _Operator:
    def __init__(self, batch):
        self.source_pixel_scale = 0.1
        self.kappa_pixel_scale = 0.1
        self.lens_light_pixel_scale = 0.1
        self._amps = {
            "source": torch.ones(batch, 1, 1, 1),
            "lens_light": torch.full((batch, 1, 1, 1), 2.0),
        }
        self.external_source_light_reference = None
        self.external_lens_light_reference = None
        self._source_light_likelihood_source = "latent"
        self._lens_light_likelihood_source = "latent"

    def set_source_light_likelihood_source(self, source):
        if source != "latent":
            raise RuntimeError("This baseline runtime harness has no external source reference")
        self._source_light_likelihood_source = source

    def set_lens_light_likelihood_source(self, source):
        if source != "latent":
            raise RuntimeError("This baseline runtime harness has no external reference")
        self._lens_light_likelihood_source = source

    def set_amplitude_stage(self, stage, total_steps=None):
        self.stage = (stage, total_steps)

    def set_amp_observation(self, measurement, reset_cached=True):
        del reset_cached
        self.measurement = measurement

    def get_amplitude_state(self):
        return {key: value.clone() for key, value in self._amps.items()}

    def set_amplitude_state(self, state, strict=True):
        del strict
        for key, value in state.items():
            self._amps[key] = value.clone()

    def forward_measurement_components_with_amplitudes(
        self,
        source,
        convergence,
        lens_light=None,
        source_amplitude=None,
        lens_light_amplitude=None,
        **kwargs,
    ):
        del kwargs
        source_component = source * source_amplitude + 0.0 * convergence
        light_component = torch.zeros_like(source_component)
        if lens_light is not None:
            light_component = lens_light * lens_light_amplitude
        return {
            "source": source_component,
            "source_pre_psf": source_component,
            "lens_light": light_component,
            "total": source_component + light_component,
        }

    def forward(self, source, convergence, lens_light=None, **kwargs):
        del kwargs
        return self.forward_measurement_components_with_amplitudes(
            source,
            convergence,
            lens_light,
            source_amplitude=self._amps["source"],
            lens_light_amplitude=self._amps["lens_light"],
        )["total"]

    @staticmethod
    def _diagnostic_sigma_map(prediction, measurement):
        del measurement
        return torch.ones_like(prediction)



def main(output_dir):
    schedule = {
        "name": "edm",
        "num_steps": 2,
        "sigma_max": 0.3,
        "sigma_min": 0.015,
        "timestep": "poly-7",
    }
    diffusion = {
        "name": "edm",
        "num_steps": 2,
        "sigma_min": 0.01,
        "timestep": "poly-7",
        "terminal_projection": "none",
    }
    sampler = _RuntimeSmokeDAPS(
        annealing_scheduler_config=dict(schedule),
        diffusion_scheduler_config=dict(diffusion),
        annealing_scheduler_source_config=dict(schedule),
        annealing_scheduler_convergence_config=dict(schedule),
        mcmc_sampler_config={
            "num_steps": 1,
            "lr": 1.0e-5,
            "lr_light": 1.0e-5,
            "tau": 1.0,
            "tau_light": 1.0,
        },
        prior_polish_config={"mode": "none"},
    )
    sampler.mcmc_sampler = _DeterministicMCMC()

    batch = 1
    pixels = 5
    source = torch.zeros(batch, 1, pixels, pixels)
    convergence = torch.ones_like(source)
    lens_light = torch.zeros_like(source)
    lens_light[:, :, 2, 2] = 1.0
    operator = _Operator(batch)
    measurement = operator.forward(source, convergence, lens_light)
    model = {
        "source": _Model(),
        "coupled_lens": _Model(),
        "_lens_prior_mode": "coupled",
    }

    result = sampler.sample(
        model,
        operator=operator,
        measurement=measurement,
        x_source=source,
        x_kappa=convergence,
        x_lens_light=lens_light,
        mode="joint",
        record=True,
        verbose=False,
        skip_first_diffusion=True,
        lens_prior_mode="coupled",
    )
    assert set(result) >= {"source", "convergence", "lens_light"}
    traj = sampler.trajectory.compile()
    assert traj.value_data["outer_iter"].tolist() == [0.0, 1.0]
    assert traj.value_data["outer_fraction"].tolist() == [0.0, 1.0]
    for key in ("sigma_source", "sigma_convergence", "sigma_lens_light"):
        values = traj.value_data[key]
        assert tuple(values.shape) == (2,)
        assert torch.isclose(values[0], torch.tensor(0.3))
        assert torch.all(values > 0)
        assert values[1] < values[0]
    assert traj.tensor_data["x0hat_lens_light"].shape[0] == 2
    assert traj.tensor_data["y_hat_x0hat"].shape[0] == 2
    assert traj.tensor_data["y_hat_source_only_x0y"].shape[0] == 2

    # Large mock chunk children intentionally run record=False/trajectory.record=False.
    # A fresh sampler must therefore complete without relying on an old
    # self.trajectory attribute from a prior recorded invocation.
    sampler_no_record = _RuntimeSmokeDAPS(
        annealing_scheduler_config=dict(schedule),
        diffusion_scheduler_config=dict(diffusion),
        annealing_scheduler_source_config=dict(schedule),
        annealing_scheduler_convergence_config=dict(schedule),
        mcmc_sampler_config={
            "num_steps": 1,
            "lr": 1.0e-5,
            "lr_light": 1.0e-5,
            "tau": 1.0,
            "tau_light": 1.0,
        },
        prior_polish_config={"mode": "none"},
    )
    sampler_no_record.mcmc_sampler = _DeterministicMCMC()
    result_no_record = sampler_no_record.sample(
        model,
        operator=operator,
        measurement=measurement,
        x_source=source,
        x_kappa=convergence,
        x_lens_light=lens_light,
        mode="joint",
        record=False,
        verbose=False,
        skip_first_diffusion=True,
        lens_prior_mode="coupled",
    )
    assert set(result_no_record) >= {"source", "convergence", "lens_light"}
    assert sampler_no_record.trajectory is None
    assert sampler_no_record.mcmc_sampler.trajectory is None

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "daps_raw_trajectory_runtime_complete.txt").write_text("ok\n")


if __name__ == "__main__":
    main(sys.argv[1])
