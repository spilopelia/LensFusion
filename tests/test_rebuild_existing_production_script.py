from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "production" / "rebuild_existing_production.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("rebuild_existing_production", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_discovery_stops_at_config_and_does_not_descend_into_outputs(tmp_path):
    module = _load_module()
    run = tmp_path / "system" / "series" / "run"
    (run / "evaluation").mkdir(parents=True)
    (run / "config.yaml").write_text("task: {}\n")
    (run / "evaluation" / "evaluation_data.pt").write_bytes(b"cache")

    nested = run / "trajectory" / "fake_nested_run"
    nested.mkdir(parents=True)
    (nested / "config.yaml").write_text("task: {}\n")

    found = list(module.discover_run_roots(tmp_path))
    assert [item.root for item in found] == [run.resolve()]
    assert found[0].completed is True


def test_discovery_prunes_heavy_named_directories_before_a_run_root(tmp_path):
    module = _load_module()
    fake = tmp_path / "final" / "nested"
    fake.mkdir(parents=True)
    (fake / "config.yaml").write_text("task: {}\n")

    real = tmp_path / "slacs0216" / "run"
    real.mkdir(parents=True)
    (real / "config.yaml").write_text("task: {}\n")

    found = list(module.discover_run_roots(tmp_path))
    assert [item.root for item in found] == [real.resolve()]
    assert found[0].completed is False


def test_direct_config_path_is_supported(tmp_path):
    module = _load_module()
    run = tmp_path / "run"
    run.mkdir()
    config = run / "config.yaml"
    config.write_text("task: {}\n")
    found = list(module.discover_run_roots(config))
    assert [item.root for item in found] == [run.resolve()]


def test_mass_window_override_cli_and_wrapper_forwarding(tmp_path, monkeypatch):
    """The CPU maintenance wrapper transports the explicit replacement intact."""
    import os
    import subprocess
    module = _load_module()
    override = tmp_path / "windows.yaml"
    override.write_text("enabled: true\n")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--mass-window-config", str(override)])
    assert module._parse_args().mass_window_config == override
    binary = tmp_path / "bin"
    binary.mkdir()
    (binary / "conda").write_text("#!/bin/sh\nexit 0\n")
    (binary / "python").write_text(
        f"#!{sys.executable}\nimport json,os,sys\n"
        "open(os.environ['CAPTURE'], 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    for path in binary.iterdir():
        path.chmod(0o755)
    capture = tmp_path / "args.json"
    result = subprocess.run(
        ["bash", str(SCRIPT.parent / "submit_rebuild_existing_production.sh"),
         str(tmp_path), "--mass-window-config", str(override)],
        cwd=SCRIPT.parents[2], capture_output=True, text=True,
        env=dict(os.environ, PATH=str(binary) + os.pathsep + os.environ['PATH'],
                 SLURM_SUBMIT_DIR=str(SCRIPT.parents[2]), CAPTURE=str(capture)),
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())
    assert argv[argv.index('--mass-window-config') + 1] == str(override)


def test_rebuild_reads_driver_resolved_config_before_hydra_snapshot(tmp_path):
    from utils.production_report import _load_result_hydra_config
    (tmp_path / '.hydra').mkdir()
    (tmp_path / '.hydra/config.yaml').write_text('production: {enabled: false}\n')
    assert _load_result_hydra_config(tmp_path)['production']['enabled'] is False
    (tmp_path / 'config.yaml').write_text('production: {enabled: true}\n')
    assert _load_result_hydra_config(tmp_path)['production']['enabled'] is True


def test_default_root_matches_cluster_results_location():
    module = _load_module()
    assert str(module.DEFAULT_SEARCH_ROOT) == (
        "/home/user/ckwan1/ml_project/strong-lensing-sampling/results/cutout_cr_slacs"
    )


def test_literal_keyword_filters_are_explicit_and_composable(tmp_path):
    module = _load_module()
    path = tmp_path / "slacs0216" / "crop_7p68_binary_cosine" / "run0001"
    assert module._matches(
        path, include=None, exclude=None,
        require_keywords=("slacs0216", "crop_7p68_binary_cosine"),
        exclude_keywords=(),
    )
    assert not module._matches(
        path, include=None, exclude=None,
        require_keywords=("slacs0216", "ranked_sensitivity"),
        exclude_keywords=(),
    )
    assert not module._matches(
        path, include=None, exclude=None,
        require_keywords=("slacs0216",),
        exclude_keywords=("crop_7p68_binary_cosine",),
    )


def test_skip_existing_requires_current_production_analysis_version(tmp_path):
    module = _load_module()
    result_root = tmp_path / "result"
    production = result_root / "production"
    production.mkdir(parents=True)
    evaluation = result_root / "evaluation" / "evaluation_data.pt"
    evaluation.parent.mkdir(parents=True)
    evaluation.write_bytes(b"original-cache")
    capabilities = production / "capabilities.json"

    capabilities.write_text(json.dumps({"schema_version": 3}))
    assert module._existing_production_is_current(result_root) is False

    capabilities.write_text(json.dumps({
        "schema_version": 3,
        "production_analysis_version": module.PRODUCTION_ANALYSIS_VERSION,
    }))
    assert module._existing_production_is_current(result_root) is False
    capabilities.write_text(json.dumps({
        "production_analysis_version": module.PRODUCTION_ANALYSIS_VERSION,
        "build_complete": True,
    }))
    assert module._existing_production_is_current(result_root) is True
    evaluation.write_bytes(b"newer-cache")
    assert module._existing_production_is_current(result_root) is False


def test_recovery_enabled_by_default_and_opt_out_forwarded_by_both_wrappers(monkeypatch):
    module = _load_module()
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    assert module._parse_args().recover_evaluation is True
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--recover-evaluation-from-final"])
    args = module._parse_args()
    assert args.recover_evaluation is True
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--no-recover-evaluation"])
    assert module._parse_args().recover_evaluation is False

    for path in (SCRIPT.parent / "submit_rebuild_existing_production.sh",
                 SCRIPT.parents[1] / "prior_polish" / "submit_rebuild_existing_production.sh"):
        submit = path.read_text()
        assert 'RECOVER_EVALUATION_FROM_FINAL="${RECOVER_EVALUATION_FROM_FINAL:-true}"' in submit
        assert 'cmd+=(--no-recover-evaluation)' in submit
        assert 'cmd+=(--recover-evaluation-from-final)' not in submit
    submit = (SCRIPT.parent / "submit_rebuild_existing_production.sh").read_text()
    assert 'cli_args=("$@")' in submit
    assert 'cmd+=("${cli_args[@]}")' in submit
    assert 'SEARCH_ROOT="${cli_args[0]}"' in submit


def test_legacy_rebuild_recovers_component_ownership_from_amplitudes(tmp_path):
    import torch
    from utils.production_report import _resolve_rebuild_component_ownership

    torch.save(
        {
            "final_source_likelihood_source": "external",
            "final_lens_light_likelihood_source": "latent",
        },
        tmp_path / "amplitudes.pt",
    )
    ownership = _resolve_rebuild_component_ownership(tmp_path, None)
    assert ownership["source"]["final_owner"] == "external"
    assert ownership["source"]["provenance"] == "amplitudes_metadata"
    assert ownership["lens_light"]["final_owner"] == "latent"
    assert ownership["lens_light"]["provenance"] == "amplitudes_metadata"
    assert ownership["convergence"]["final_owner"] == "latent"
    assert ownership["convergence"]["provenance"] == "production_contract"


def test_cached_component_ownership_takes_precedence_over_amplitudes(tmp_path):
    import torch
    from utils.production_report import _resolve_rebuild_component_ownership

    torch.save(
        {
            "final_source_likelihood_source": "external",
            "final_lens_light_likelihood_source": "external",
        },
        tmp_path / "amplitudes.pt",
    )
    cached = {
        "source": {"final_owner": "latent"},
        "convergence": {"final_owner": "latent"},
        "lens_light": {"final_owner": "latent"},
    }
    ownership = _resolve_rebuild_component_ownership(tmp_path, cached)
    assert ownership["source"]["final_owner"] == "latent"
    assert ownership["lens_light"]["final_owner"] == "latent"
    assert ownership["source"]["provenance"] == "evaluation_cache"


def test_coherence_cli_and_wrapper_contract(monkeypatch):
    module = _load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), "--coherence-action", "audit-smoke"],
    )
    args = module._parse_args()
    assert args.coherence_action == "audit-smoke"

    submit = (SCRIPT.parent / "submit_rebuild_existing_production.sh").read_text()
    assert 'COHERENCE_ACTION="${COHERENCE_ACTION:-none}"' in submit
    assert 'cmd+=(--coherence-action "${COHERENCE_ACTION}")' in submit


def test_production_archive_preserves_review_controls(tmp_path):
    module = _load_module()
    root = tmp_path / "result"
    production = root / "production"
    production.mkdir(parents=True)
    (production / "selection.yaml").write_text("schema_version: 1\ninclude: {}\nexclude: {}\n")
    (production / "review.yaml").write_text("schema_version: 1\nrepresentative_sample: null\n")
    user_files = {
        "mass_window_config.yaml": b"enabled: true\nwindows: []\n",
        "review.ipynb": b'{"cells": [{"source": ["PRIMARY_EXCLUDE = [chosen]"]}]}',
        "subhalo_screen.ipynb": b'{"cells": [{"source": ["local viewer notes"]}]}',
    }
    for name, payload in user_files.items():
        (production / name).write_bytes(payload)
    (production / "figure.png").write_bytes(b"legacy")

    archived, controls = module._archive_production_for_coherence_migration(root)
    assert archived is not None and archived.is_dir()
    assert not production.exists()
    assert (archived / "figure.png").read_bytes() == b"legacy"

    module._restore_production_review_controls(root, controls)
    assert (production / "selection.yaml").is_file()
    assert (production / "review.yaml").is_file()
    for name, payload in user_files.items():
        assert (production / name).read_bytes() == payload
        assert (archived / name).read_bytes() == payload
    assert not (production / "figure.png").exists()


def test_rebuild_notebook_refresh_is_explicit(monkeypatch):
    module = _load_module()
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    assert module._parse_args().refresh_review_notebook is False
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--refresh-review-notebook"])
    assert module._parse_args().refresh_review_notebook is True


def test_completed_coherence_migration_requires_evaluation_and_production(tmp_path):
    module = _load_module()
    root = tmp_path / "result"
    manifest = root / "diagnostics" / "final_state_coherence" / "migration_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"evaluation_rebuilt": True, "production_rebuilt": False}))
    assert module._completed_coherence_migration(root) is False
    manifest.write_text(json.dumps({"evaluation_rebuilt": True, "production_rebuilt": True}))
    assert module._completed_coherence_migration(root) is True


def test_evaluation_cache_backup_restores_stale_cache_on_failed_refresh(tmp_path):
    module = _load_module()
    cache = tmp_path / "evaluation" / "evaluation_data.pt"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"old-cache")

    backup = module._snapshot_evaluation_cache(cache)
    assert backup is not None and backup.is_file()
    cache.write_bytes(b"new-but-invalid")
    module._restore_evaluation_cache(cache, backup)

    assert cache.read_bytes() == b"old-cache"
    assert not backup.exists()


def test_failed_refresh_of_previously_missing_cache_removes_partial_cache(tmp_path):
    module = _load_module()
    cache = tmp_path / "evaluation" / "evaluation_data.pt"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"partial")
    module._restore_evaluation_cache(cache, None)
    assert not cache.exists()


def test_existing_insufficient_cache_is_refreshed_before_production_rebuild(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import utils.observation_recovery as observation_recovery
    import utils.production_report as production_report

    module = _load_module()
    run = tmp_path / "run"
    (run / "evaluation").mkdir(parents=True)
    (run / "config.yaml").write_text("task: {}\n")
    cache_path = run / "evaluation" / "evaluation_data.pt"
    cache_path.write_bytes(b"stale-cache")

    state = {"recovered": False, "rebuilds": 0}

    def fake_assess(_root):
        if state["recovered"]:
            return SimpleNamespace(
                sufficient=True,
                required_capabilities=frozenset({"core", "new_product"}),
                available_capabilities=frozenset({"core", "new_product"}),
                missing_capabilities=frozenset(),
                declared_capabilities=frozenset(),
                contract_present=False,
                contract_schema_version=None,
                contract_consistent=True,
                status="current",
            )
        return SimpleNamespace(
            sufficient=False,
            required_capabilities=frozenset({"core", "new_product"}),
            available_capabilities=frozenset({"core"}),
            missing_capabilities=frozenset({"new_product"}),
            declared_capabilities=frozenset(),
            contract_present=False,
            contract_schema_version=None,
            contract_consistent=True,
            status="insufficient",
        )

    monkeypatch.setattr(production_report, "load_and_assess_production_evaluation_cache", lambda root: (({}, {}, {}), fake_assess(root)))
    monkeypatch.setattr(
        observation_recovery,
        "inspect_observation_final_recovery",
        lambda _root: SimpleNamespace(recoverable=True, reason="final artifacts present"),
    )

    def fake_recover(_root, *, copy_notebook=False):
        assert copy_notebook is False
        state["recovered"] = True
        cache_path.write_bytes(b"current-cache")
        return {
            "recovery_cache_path": cache_path,
            "final_state_coherence": {"status": "verified_coherent"},
        }

    monkeypatch.setattr(
        observation_recovery,
        "recover_observation_evaluation_from_final_artifacts",
        fake_recover,
    )

    def fake_rebuild(_root, **kwargs):
        state["rebuilds"] += 1
        return {
            "production_dir": run / "production",
            "selected": [True],
            "primary_selected": [True],
        }

    monkeypatch.setattr(production_report, "rebuild_production_report_from_cache", fake_rebuild)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            str(run),
            "--recover-evaluation-from-final",
            "--summary",
            "-",
        ],
    )

    assert module.main() == 0
    assert state["recovered"] is True
    assert state["rebuilds"] == 1
    assert cache_path.read_bytes() == b"current-cache"
    assert not list(cache_path.parent.glob(".evaluation_data.pt.pre_recovery.*.bak"))


def test_shared_mass_window_policy_replaces_retired_historical_settings(tmp_path):
    """New DAPS production must share a current-format policy with final production."""
    import yaml
    module = _load_module()
    run = tmp_path / "historical"
    run.mkdir()
    retired = {"softening_arcsec": 0.1, "softening_pixels": 2, "softening_provenance": "old"}
    (run / "config.yaml").write_text(yaml.safe_dump({"production": {"epl": {"window_comparison": retired}}}))
    policy, source = module._resolve_shared_mass_window_policy(run)
    assert policy == {"enabled": True}
    assert source.endswith("configs/post_eval/mass_windows.yaml")
    assert yaml.safe_load((run / "config.yaml").read_text())["production"]["epl"]["window_comparison"] == retired

    canonical = run / "production" / "mass_window_config.yaml"
    canonical.parent.mkdir()
    canonical.write_text("enabled: false\n")
    policy, source = module._resolve_shared_mass_window_policy(run)
    assert policy == {"enabled": False} and source == str(canonical)
    # CLI overrides both stage directories and established controls.
    policy, source = module._resolve_shared_mass_window_policy(run, {"enabled": True})
    assert policy == {"enabled": True} and source == "--mass-window-config"
    canonical.write_text(yaml.safe_dump(retired))
    import pytest
    with pytest.raises(ValueError, match="Unknown mass-window options"):
        module._resolve_shared_mass_window_policy(run)
