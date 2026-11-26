"""Focused retrospective DAPS endpoint checks."""
from pathlib import Path
import json

import pytest
import torch

from post_eval import _load_daps_endpoint_views
from utils.daps_handoff import SCHEMA_VERSION


class _ToyOperator:
    def forward_measurement_components_with_amplitudes(
        self, source, convergence, lens_light=None, source_amplitude=1.0,
        lens_light_amplitude=None, gt_input=True,
    ):
        from utils.helpers import _scale_lightlike_for_display
        source_image = _scale_lightlike_for_display(source, source_amplitude)
        foreground = (torch.zeros_like(source_image) if lens_light is None else
                      _scale_lightlike_for_display(lens_light, lens_light_amplitude))
        return {"total": source_image + foreground, "source": source_image, "lens_light": foreground}


def _fixture(tmp_path):
    root = tmp_path / "chunk0000"
    handoffs = root / "stage_handoffs" / "daps"
    handoffs.mkdir(parents=True)
    (handoffs / "manifest.json").write_text(json.dumps({"schema_version": SCHEMA_VERSION, "stage": "daps"}))
    op_config = {"latent_mappings": {
        "source": dict(domain="zero_centered_unit", compression_func=None, compression_factor=1,
                       clip_min=0, clip_max=1),
        "convergence": dict(domain="compressed", compression_func="arcsinh", compression_factor=1,
                            clip_min=None, clip_max=None),
        "lens_light": dict(domain="zero_centered_unit", compression_func=None, compression_factor=1,
                           clip_min=0, clip_max=1),
    }}
    bundle = {
        "config": {"task": {"operator": op_config}},
        "identity": {"run_ids": torch.tensor([0, 1])},
        "meta": {"num_images": 3},
        "samples": {"source": torch.full((2, 3, 1, 2, 2), 0.99),
                    "convergence": torch.full((2, 3, 1, 2, 2), 0.99),
                    "y": torch.full((2, 3, 1, 2, 2), 100.0)},
    }
    for run in range(2):
        state = {"source": torch.zeros(3, 1, 2, 2),
                 "convergence": torch.ones(3, 1, 2, 2),
                 "lens_light": torch.zeros(3, 1, 2, 2)}
        payload = {"schema_version": SCHEMA_VERSION, "run_id": run,
                   "state": state,
                   "amplitudes": {"source": torch.full((3, 1, 1, 1), 2.0),
                                  "lens_light": torch.full((3, 1, 1, 1), 3.0)}}
        torch.save(payload, handoffs / f"run{run:04d}.pth")
    return root / "bundle" / "bundle_0000.pth", bundle, handoffs


def test_daps_uses_saved_state_and_amplitudes_without_changing_final_bundle(tmp_path):
    path, bundle, handoffs = _fixture(tmp_path)
    stage, fingerprints = _load_daps_endpoint_views(path, bundle, _ToyOperator(), torch.device("cpu"))
    assert len(fingerprints) == 3
    assert torch.allclose(stage["samples"]["source"], torch.full((2, 3, 1, 2, 2), 0.5))
    assert torch.allclose(stage["samples"]["convergence"], torch.sinh(torch.ones(2, 3, 1, 2, 2)))
    assert torch.allclose(stage["samples"]["source_amp_scaled"], torch.ones(2, 3, 1, 2, 2))
    assert torch.allclose(stage["samples"]["y"], torch.full((2, 3, 1, 2, 2), 2.5))
    assert torch.allclose(bundle["samples"]["y"], torch.full((2, 3, 1, 2, 2), 100.0))


def test_daps_missing_handoff_fails_instead_of_falling_back_to_final(tmp_path):
    path, bundle, handoffs = _fixture(tmp_path)
    (handoffs / "run0001.pth").unlink()
    with pytest.raises(FileNotFoundError):
        _load_daps_endpoint_views(path, bundle, _ToyOperator(), torch.device("cpu"))


def test_daps_manifest_identity_is_required(tmp_path):
    path, bundle, handoffs = _fixture(tmp_path)
    (handoffs / "manifest.json").write_text(json.dumps({"schema_version": SCHEMA_VERSION, "stage": "final"}))
    with pytest.raises(ValueError, match="Incompatible DAPS handoff manifest"):
        _load_daps_endpoint_views(path, bundle, _ToyOperator(), torch.device("cpu"))


def test_daps_reuses_original_precomputed_psf_and_centre(tmp_path, monkeypatch):
    path, bundle, _ = _fixture(tmp_path)
    bundle["identity"]["sample_ids"] = torch.tensor([100, 101, 102])
    bundle["config"]["mock_precomputed_inputs"] = {"root": str(tmp_path / "prepared")}
    centre = {"center_yx": [[12, 13], [12, 13], [12, 13]]}
    curation = [{"sample_id": 100}]

    def read_prepared(root, *, start_idx, count):
        assert (start_idx, count) == (100, 3)
        return {"psf": torch.ones(3, 3, 3), "observation_center": centre}, None, None, curation, None

    monkeypatch.setattr("utils.mock_prepared_inputs.load_prepared_mock_chunk", read_prepared)

    class Operator(_ToyOperator):
        def set_lens_light_mge_sample_curation(self, rows):
            self.curation = rows

        def restore_observation_center_state(self, state):
            self.centre = state

    operator = Operator()
    _load_daps_endpoint_views(path, bundle, operator, torch.device("cpu"))
    assert operator.psf.shape == (3, 1, 3, 3)
    assert operator._psf_is_custom is True
    assert operator.curation is curation
    assert operator.centre is centre


def test_post_eval_daps_manifest_hash_changes_with_saved_input(tmp_path):
    path, bundle, handoffs = _fixture(tmp_path)
    _, first = _load_daps_endpoint_views(path, bundle, _ToyOperator(), torch.device('cpu'))
    manifest = handoffs / 'manifest.json'
    doc = json.loads(manifest.read_text())
    doc['config_fingerprint'] = 'changed'
    manifest.write_text(json.dumps(doc))
    _, second = _load_daps_endpoint_views(path, bundle, _ToyOperator(), torch.device('cpu'))
    assert first[0]['sha256'] != second[0]['sha256']


def test_retrospective_daps_einstein_radius_uses_saved_mass_not_final_bundle(tmp_path):
    from utils.lensing_quantities import einstein_radius_hard
    path, bundle, handoffs = _fixture(tmp_path)
    grid = torch.arange(64, dtype=torch.float32) - 31.5
    yy, xx = torch.meshgrid(grid, grid, indexing='ij')
    expected_mass = (2.0 / (1 + torch.hypot(xx, yy) / 7.0)).view(1, 64, 64)
    bundle['meta']['num_images'] = 3
    for run in range(2):
        location = handoffs / f'run{run:04d}.pth'
        payload = torch.load(location, map_location='cpu', weights_only=False)
        payload['state']['convergence'] = torch.asinh(expected_mass).expand(3, -1, -1, -1).clone()
        payload['state']['source'] = torch.zeros(3, 1, 64, 64)
        payload['state']['lens_light'] = torch.zeros(3, 1, 64, 64)
        torch.save(payload, location)
    bundle['samples']['convergence'] = torch.full((2, 3, 1, 64, 64), 99.0)
    stage, _ = _load_daps_endpoint_views(path, bundle, _ToyOperator(), torch.device('cpu'))
    reconstructed = stage['samples']['convergence']
    assert torch.allclose(reconstructed[0, 0], expected_mass, atol=1e-6)
    direct_er = einstein_radius_hard(expected_mass, 0.06)
    recovered_er = einstein_radius_hard(reconstructed[0, 0], 0.06)
    assert torch.isfinite(direct_er).all()
    assert torch.allclose(recovered_er, direct_er, atol=1e-6)
    assert not torch.allclose(reconstructed[0, 0], bundle['samples']['convergence'][0, 0])
