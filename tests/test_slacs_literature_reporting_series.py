from pathlib import Path
import csv
import os
import re
import subprocess


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "scripts" / "observation_experiment" / "cutout_cr_slacs_gold_reprocessed"
BASE = ROOT / "crop_7p68_scalar_mge" / "n10_traj"
SERIES = {
    "fixed_no": ROOT / "literature_fixed_fov_no_central",
    "auto_no": ROOT / "literature_auto_fov_no_central",
    "fixed_central": ROOT / "literature_fixed_fov_central",
    "auto_central": ROOT / "literature_auto_fov_central",
}
SETTINGS_MANIFEST = ROOT / "literature_system_settings.tsv"
SETTINGS_UPDATER = ROOT / "update_literature_system_settings.sh"
MANIFEST_KEYS = (
    "source_fov",
    "source_grid_center_x",
    "source_grid_center_y",
    "source_amp_init",
    "source_amp_init_sweep_values",
    "source_amp_bounds_min",
    "source_amp_bounds_max",
)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _assignment(text: str, key: str):
    match = re.search(rf'^{re.escape(key)}="([^"]*)"', text, re.MULTILINE)
    return None if match is None else match.group(1)


def _systems(directory: Path):
    return tuple(sorted(path.stem for path in directory.glob("slacs*.sh")))


SYSTEMS = _systems(BASE)


def test_literature_system_settings_manifest_is_complete_and_matches_launchers():
    with SETTINGS_MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = tuple(csv.DictReader(handle, delimiter="\t"))
    assert tuple(row["system"] for row in rows) == SYSTEMS
    assert tuple(rows[0]) == ("system", *MANIFEST_KEYS)
    assert all(all(value != "" for value in row.values()) for row in rows)

    for row in rows:
        system = row["system"]
        for directory in SERIES.values():
            text = _text(directory / f"{system}.sh")
            for key in MANIFEST_KEYS:
                expected = "0.0" if row[key] == "null" else row[key]
                assert _assignment(text, key) == expected, (system, directory.name, key)


def test_literature_system_settings_updater_check_mode_is_clean():
    completed = subprocess.run(
        ["bash", str(SETTINGS_UPDATER), "--check"],
        cwd=REPO,
        check=True,
        text=True,
        capture_output=True,
    )
    assert "Literature system settings are synchronized" in completed.stdout


def test_four_literature_series_cover_all_current_gold_systems_and_are_standalone():
    assert len(SYSTEMS) == 38
    expected = set(SYSTEMS)
    for directory in SERIES.values():
        assert directory.is_dir()
        assert set(_systems(directory)) == expected
        assert (directory / "README.md").is_file()
        assert (directory / "submit.sh").is_file()
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert 'cd "$SLURM_SUBMIT_DIR"' in text
            assert 'if [[ ! -f "posterior_sample_multi.py" ]]' in text
            assert not any(
                line.lstrip().startswith("source ") for line in text.splitlines()
            )


def test_all_four_series_preserve_source_contract_and_flatten_100_runs_over_one_observation():
    keys = (
        "source_fov",
        "source_amp_init",
        "source_amp_init_sweep_values",
        "source_amp_bounds_min",
        "source_amp_bounds_max",
        "source_grid_center_x",
        "source_grid_center_y",
    )
    for system in SYSTEMS:
        parent = _text(BASE / f"{system}.sh")
        for directory in SERIES.values():
            text = _text(directory / f"{system}.sh")
            # Observation mode materializes its physical batch from batch_size;
            # num_images is not the run-repeat axis. Keep one observed system,
            # then flatten 100 logical inference realizations into one GPU batch.
            assert _assignment(text, "num_images") == "1"
            assert _assignment(text, "batch_size") == "1"
            assert _assignment(text, "num_runs") == "100"
            assert '"++run_execution.mode=flatten_into_batch"' in text
            for key in keys:
                assert _assignment(text, key) == _assignment(parent, key), (system, key, directory)


def test_each_series_preserves_all_baseline_assignments_except_declared_literature_factors():
    allowed_changed = {
        "fov_mode",
        "experiment_tag",
        "num_runs",
        "num_images",
        "batch_size",
        "central_exclusion_radius_pixels",
        "hole_target_ring_inner_radius_pixels",
        "hole_target_ring_outer_radius_pixels",
        "clump_baseline_fit_min_radius_pixels",
        "hole_baseline_fit_min_radius_pixels",
        "coupled_lens_fov",
        "source_mask_pixel_radius",
        "source_mask_radius_arcsec",
        "fov_tag",
        "mask_tag",
        "grad_tag",
        "image_plane_regularizers",
        "save_root",
    }

    def assignments(text):
        return dict(re.findall(r'^([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"', text, re.MULTILINE))

    for system in SYSTEMS:
        baseline = assignments(_text(BASE / f"{system}.sh"))
        for directory in SERIES.values():
            candidate = assignments(_text(directory / f"{system}.sh"))
            for key, baseline_value in baseline.items():
                if key in allowed_changed:
                    continue
                assert candidate.get(key) == baseline_value, (system, directory.name, key)



def test_all_series_use_angular_0p40_lens_light_regularizer_core():
    for directory in SERIES.values():
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert _assignment(text, "central_exclusion_radius_pixels") == "null"
            assert _assignment(text, "central_exclusion_radius_arcsec") == "0.40"
            parent = _text(BASE / f"{system}.sh")
            expected_inner_arcsec = float(_assignment(parent, "hole_target_ring_inner_radius_pixels")) * 0.05
            expected_outer_arcsec = float(_assignment(parent, "hole_target_ring_outer_radius_pixels")) * 0.05
            assert _assignment(text, "hole_target_ring_inner_radius_pixels") == "null"
            assert abs(float(_assignment(text, "hole_target_ring_inner_radius_arcsec")) - expected_inner_arcsec) < 1.0e-9
            assert _assignment(text, "hole_target_ring_outer_radius_pixels") == "null"
            assert abs(float(_assignment(text, "hole_target_ring_outer_radius_arcsec")) - expected_outer_arcsec) < 1.0e-9
            assert _assignment(text, "clump_baseline_fit_min_radius_pixels") == "null"
            assert _assignment(text, "clump_baseline_fit_min_radius_arcsec") == "${central_exclusion_radius_arcsec}"
            assert _assignment(text, "hole_baseline_fit_min_radius_pixels") == "null"
            assert _assignment(text, "hole_baseline_fit_min_radius_arcsec") == "${central_exclusion_radius_arcsec}"
            assert "arc_mask_exclude_type:annulus_arcsec" in text
            assert "arc_mask_exclude_outer_radius_arcsec:${central_exclusion_radius_arcsec}" in text
            assert "hole_regularizer_entry+=\"arc_mask_type:annulus_arcsec" in text
            assert "diagnostic_central_exclusion_radius_arcsec:${central_exclusion_radius_arcsec}" in text

def test_fixed_series_use_matched_7p60_image_kappa_and_lens_light_fov():
    for directory in (SERIES["fixed_no"], SERIES["fixed_central"]):
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert _assignment(text, "image_pixels") == "153"
            assert _assignment(text, "image_fov") == "7.60"
            assert _assignment(text, "coupled_lens_fov") == "${image_fov}"
            assert _assignment(text, "kappa_fov") == "${coupled_lens_fov}"
            assert _assignment(text, "lens_light_fov") == "${coupled_lens_fov}"
            assert '++data.spatial_crop={mode:centered_fov,max_fov_arcsec:${image_fov}}' in text
            assert '++observation_geometry={mode:configured}' in text
            assert _assignment(text, "fov_tag") == "fov-fixed7p60-src${source_fov}-c${source_grid_center_x}-${source_grid_center_y}"


def test_auto_series_use_arc_extent_policy_and_do_not_put_realized_numeric_fov_in_path():
    for directory in (SERIES["auto_no"], SERIES["auto_central"]):
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert '++data.spatial_crop={mode:arc_mask_extent,arc_mask_path:${arc_mask_path},min_fov_arcsec:4.80,margin_arcsec:0.40}' in text
            assert '++observation_geometry={mode:match_resolved_measurement}' in text
            assert _assignment(text, "fov_tag") == "fov-auto-src${source_fov}-c${source_grid_center_x}-${source_grid_center_y}"
            assert "resolved_geometry.json" not in text  # produced by Python owner, not launcher logic


def test_all_series_use_same_observation_centered_0p20_non_arc_source_and_kappa_gradient_masks():
    for directory in SERIES.values():
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert _assignment(text, "source_mask_type") == "center_circle"
            assert _assignment(text, "source_mask_downweight") == "0.0"
            assert _assignment(text, "source_mask_pixel_radius") == "null"
            assert _assignment(text, "source_mask_radius_arcsec") == "0.20"
            assert _assignment(text, "source_mask_exclude_default_arc") == "true"
            assert _assignment(text, "source_mask_center_mode") == "observation_center"
            assert _assignment(text, "convergence_center_gradient_mask_mode") == "center_circle"
            assert _assignment(text, "convergence_center_gradient_mask_radius_pixels") == "null"
            assert _assignment(text, "convergence_center_gradient_mask_radius_arcsec") == "0.20"
            assert _assignment(text, "convergence_center_gradient_mask_weight") == "0.0"
            assert _assignment(text, "convergence_center_gradient_mask_exclude_default_arc") == "true"
            assert '++task.operator.source_mask_exclude_default_arc=${source_mask_exclude_default_arc}' in text
            assert 'exclude_default_arc:${convergence_center_gradient_mask_exclude_default_arc}' in text
            # Lens light itself remains free to fit the central residual.
            assert _assignment(text, "lens_light_center_gradient_mask_mode") == "none"


def test_central_regularizer_pair_is_exact_requested_literature_policy_and_no_central_pair_omits_it():
    for directory in (SERIES["fixed_central"], SERIES["auto_central"]):
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert _assignment(text, "central_lensed_exclusion_center_mode") == "observation_center"
            assert _assignment(text, "central_lensed_exclusion_weight") == "1000.0"
            assert _assignment(text, "central_lensed_exclusion_target_variables") == "[convergence]"
            assert _assignment(text, "central_lensed_exclusion_stage_weight") == "{daps:1.0,pnpdm:0.0}"
            assert _assignment(text, "central_lensed_exclusion_core_radius_pixels") == "null"
            assert _assignment(text, "central_lensed_exclusion_core_radius_arcsec") == "0.20"
            assert _assignment(text, "central_lensed_exclusion_penalty_type") == "l1"
            assert _assignment(text, "central_lensed_exclusion_normalize_by_mask") == "false"
            assert _assignment(text, "central_lensed_exclusion_source_field_domain") == "pre_psf"
            assert _assignment(text, "central_lensed_exclusion_kappa_gradient_policy") == "raw"
            assert _assignment(text, "central_lensed_exclusion_mask_mode") == "outside_arc"
            assert _assignment(text, "central_lensed_exclusion_source_floor_mode") == "relative_arc_peak"
            assert _assignment(text, "central_lensed_exclusion_source_floor_relative_arc_peak") == "0.001"
            assert (
                _assignment(text, "central_threshold_tag")
                == "${central_lensed_exclusion_source_floor_relative_arc_peak//./p}"
            )
            assert "-cen-w1000-th${central_threshold_tag}-r0p20-prepsf-dapsonly" in text
            assert "${central_lensed_exclusion_entry}" in _assignment(text, "image_plane_regularizers")
    for directory in (SERIES["fixed_no"], SERIES["auto_no"]):
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert "central_lensed_exclusion_entry" not in text
            assert "central_lensed_exclusion_weight" not in text


def test_all_literature_series_write_below_dedicated_literature_root():
    for directory in SERIES.values():
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert _assignment(text, "save_root") == "results/literature"


def test_literature_series_use_production_runtime_policy_without_disabling_production():
    for directory in SERIES.values():
        for system in SYSTEMS:
            text = _text(directory / f"{system}.sh")
            assert '"artifacts.sample_previews=False"' in text
            assert '"artifacts.per_sample_final=False"' in text
            assert '"trajectory.record=False"' in text
            assert '"trajectory.save_raw=False"' in text
            assert '"trajectory.save_video=False"' in text
            assert '"diagnostics.render_policy=deferred"' in text
            assert (
                '"++task.pixel.mcmc_sampler_config.'
                'gradient_balance_diagnostics.mode=off"'
            ) in text
            assert (
                '"++task.pnpdm.mcmc_sampler_config.'
                'gradient_balance_diagnostics.mode=off"'
            ) in text
            assert (
                '"task.pixel.mcmc_sampler_config.'
                'individual_regularizer_gradient_diagnostics.enabled=false"'
            ) in text
            assert (
                '"task.pnpdm.mcmc_sampler_config.'
                'individual_regularizer_gradient_diagnostics.enabled=false"'
            ) in text
            # Runtime profiling stays enabled by the maintained defaults; only
            # auxiliary rendering/probe work is suppressed. Production remains
            # the ordinary full-output path, not bundle_only/post_eval.
            assert '"runtime_profiling.enabled=false"' not in text
            assert '"++run_output.mode=bundle_only"' not in text


def test_submit_range_expands_in_canonical_order_and_enforces_ten_job_ceiling(tmp_path):
    directory = SERIES["fixed_no"]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "sbatch.log"
    fake = fake_bin / "sbatch"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$1" >> "$SBATCH_TEST_LOG"\n', encoding="utf-8")
    fake.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["SBATCH_TEST_LOG"] = str(log)

    subprocess.run(
        ["bash", str(directory / "submit.sh"), "0008-0330"],
        cwd=REPO,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    submitted = [Path(line).stem for line in log.read_text().splitlines()]
    assert submitted == ["slacs0008", "slacs0029", "slacs0157", "slacs0216", "slacs0252", "slacs0330"]

    before = log.read_text()
    completed = subprocess.run(
        ["bash", str(directory / "submit.sh"), "0008-0959"],
        cwd=REPO,
        env=env,
        text=True,
        capture_output=True,
    )
    assert completed.returncode != 0
    assert "maximum per invocation is 10" in completed.stderr
    assert log.read_text() == before


def test_all_literature_shell_scripts_parse_with_bash():
    for directory in SERIES.values():
        for path in sorted(directory.glob("*.sh")):
            subprocess.run(["bash", "-n", str(path)], check=True)
