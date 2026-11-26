"""Maintained launcher/config integration invariants, not campaign-value snapshots.

A scientific config value may legitimately change; the contract is that every
maintained launcher forwards the *effective* config and that the mock setup is
valid and has an independent materialization identity when science changes.
"""
from pathlib import Path
import math
import re

from omegaconf import OmegaConf
import pytest

from forward_operator.amplitude_config import (
    DEFAULT_LENS_LIGHT_MGE_AMPLITUDE_REFERENCE_MAX_SCALE,
    parse_amplitudes,
)
from utils.mock_population import resolve_mock_population_config


ROOT = Path(__file__).resolve().parents[1]
SERIES_ROOT = ROOT / "scripts/observation_experiment/cutout_cr_slacs_gold_reprocessed"


def _assignments(path):
    return dict(re.findall(r'^([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"$', path.read_text(), re.M))


def _text_value(value):
    return "null" if value is None else str(value)


def test_maintained_literature_series_forward_effective_mge_configuration():
    base = OmegaConf.load(ROOT / "configs/task/strong_lensing_source_fov_trilatent.yaml")
    overlay = OmegaConf.load(ROOT / "configs/experiment/observation_literature_masks_v3.yaml")
    merged = OmegaConf.merge(base, overlay.task)
    lens = parse_amplitudes(merged.operator.amplitudes).lens_light
    series = sorted(folder for folder in SERIES_ROOT.glob("literature_*") if folder.is_dir())
    assert series, "Maintained literature series must be discoverable"
    expected_systems = None
    for folder in series:
        system_scripts = sorted(folder.glob("slacs*.sh"))
        assert system_scripts and (folder / "submit.sh").is_file(), folder
        system_names = {script.name for script in system_scripts}
        if expected_systems is None:
            expected_systems = system_names
        else:
            assert system_names == expected_systems, "Series must cover the same maintained systems"
        for script in system_scripts:
            values = _assignments(script)
            assert float(values["lens_light_mge_fit_radius_pixels"]) == pytest.approx(
                lens.mge.fit_radius_pixels
            ), script
            assert values["lens_light_mge_sigma_max_pixels"] == _text_value(
                lens.mge.sigma_max_pixels
            ), script
            assert float(values["lens_light_mge_amplitude_reference_max_scale"]) == pytest.approx(
                lens.mge.amplitude_reference_max_scale
            ), script
            assert float(values["lens_light_amp_upper_factor"]) == pytest.approx(
                lens.bounds.upper_factor
            ), script
            assert float(values["lens_light_amp_fit_outer_radius_pixels"]) == pytest.approx(
                merged.operator.amplitudes.lens_light.fit_mask.arc_mask.outer_radius_pixels
            ), script
            body = script.read_text()
            for forwarded in (
                "amplitude_reference_max_scale:${lens_light_mge_amplitude_reference_max_scale}",
                "-r${lens_light_mge_fit_radius_pixels}",
                "mgescale${lens_light_mge_amplitude_reference_max_scale}",
            ):
                assert forwarded in body, script


def test_maintained_mock_profile_resolves_a_valid_mge_and_contrast():
    base = OmegaConf.load(ROOT / "configs/task/strong_lensing_source_fov_trilatent.yaml")
    profile = OmegaConf.load(ROOT / "configs/experiment/mock_observation_matched_population_native_cosmos_v1.yaml")
    mock = OmegaConf.merge(base, profile.task)
    pop = resolve_mock_population_config(profile.mock_population)
    assert math.isfinite(pop.peak_contrast_log10_min)
    assert math.isfinite(pop.peak_contrast_log10_max)
    assert pop.peak_contrast_log10_min < pop.peak_contrast_log10_max
    assert profile.mock_population.peak_contrast.definition == "source_over_lens"
    assert profile.mock_population.peak_contrast.domain == "psf_convolved_measurement"
    assert OmegaConf.to_container(profile, resolve=False)["name"]
    amp = parse_amplitudes(mock.operator.amplitudes).lens_light
    assert amp.mge.fit_radius_pixels > 0
    assert amp.mge.sigma_min_pixels <= amp.mge.resolved_sigma_max_pixels
    assert amp.mge.num_gaussians > 0
    assert math.isfinite(amp.mge.amplitude_reference_max_scale)
    assert amp.mge.amplitude_reference_max_scale > 0
    assert amp.bounds.upper_factor > 0


def test_shared_default_and_future_literature_overlay_are_consistent():
    base = OmegaConf.load(ROOT / "configs/task/strong_lensing_source_fov_trilatent.yaml")
    overlay = OmegaConf.load(ROOT / "configs/experiment/observation_literature_masks_v3.yaml")
    lens = parse_amplitudes(OmegaConf.merge(base, overlay.task).operator.amplitudes).lens_light
    assert lens.mge.amplitude_reference_max_scale == pytest.approx(
        DEFAULT_LENS_LIGHT_MGE_AMPLITUDE_REFERENCE_MAX_SCALE
    )
    if lens.mge.sigma_max_pixels is None:
        assert lens.mge.resolved_sigma_max_pixels == pytest.approx(lens.mge.fit_radius_pixels)
