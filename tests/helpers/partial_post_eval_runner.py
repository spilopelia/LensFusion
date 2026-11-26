"""Real tiny DAPS -> canonical writer -> actual partial/final post_eval CLI.

No Hydra/Slurm or posterior_sample_multi.py bootstrap claim. The sampler uses
existing deterministic denoiser/MCMC/forward numerical substitutes; evaluation
uses the real strong-lensing operator config, metrics, report and serializers.
Figure raster DPI is reduced, with actual PNG/PDF and coverage captions retained.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

from daps_raw_trajectory_runtime_runner import _RuntimeSmokeDAPS, _Model, _Operator, _DeterministicMCMC
from utils.inference_bundle import build_inference_bundle, save_inference_bundle
from utils.epl_reference import build_mock_mass_references
from utils.sample_chunk_execution import build_sample_chunk_work_units
from utils.post_eval_snapshot import load_post_eval_snapshot


def run(root, scope):
    import post_eval
    import utils.post_eval_figure_io as figures
    figures.ANALYTIC_PNG_DPI = 30
    figures.QC_PNG_DPI = 35
    root.mkdir(parents=True, exist_ok=True)
    size = 24
    coord = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(coord, coord, indexing="ij")
    source = (.8*torch.exp(-(x*x+y*y)/.15))[None, None]
    kappa = (.2+2*torch.exp(-torch.sqrt(.7*x*x+y*y/.7)/.45))[None, None]
    light = torch.exp(-(x*x+y*y)/.5)[None, None]
    model = {"source": _Model(), "coupled_lens": _Model(), "_lens_prior_mode": "coupled"}
    kernel_op = _Operator(1)
    measurement = kernel_op.forward(source, kappa, light)
    cfg_op = OmegaConf.to_container(OmegaConf.load("configs/task/strong_lensing_source_fov_trilatent.yaml").operator, resolve=True)
    cfg_op.update(device="cuda", pixels=size, src_pixels=size, kappa_pixels=size, lens_light_pixels=size,
                  image_fov=3.84, kappa_fov=3.84, lens_light_fov=3.84, source_fov=1.5, regularizers={})
    from forward_operator.geometry import StrongLensingGeometry
    geometry = StrongLensingGeometry(image_pixels=size, source_pixels=size, kappa_pixels=size,
        lens_light_pixels=size, image_fov=cfg_op['image_fov'], source_fov=cfg_op['source_fov'],
        kappa_fov=cfg_op['kappa_fov'], lens_light_fov=cfg_op['lens_light_fov'])
    config = dict(task=dict(operator=cfg_op, lens_light_reference=dict(enabled=True)), eval_fn_list=["psnr"], num_runs=2,
                  mock_measurement_selection=dict(enabled=False),
                  production=dict(epl=dict(window_comparison=dict(enabled=True))))
    schedule = dict(name="edm", num_steps=2, sigma_max=.03, sigma_min=.015, timestep="poly-7")
    endpoints = []
    for seed in (71, 72):
        torch.manual_seed(seed)
        sampler = _RuntimeSmokeDAPS(annealing_scheduler_config=dict(schedule),
            annealing_scheduler_source_config=dict(schedule),
            diffusion_scheduler_config=dict(schedule, sigma_min=.01, terminal_projection="none"),
            mcmc_sampler_config=dict(num_steps=1, lr=1e-5, lr_light=1e-5, tau=1., tau_light=1.),
            prior_polish_config=dict(mode="none"))
        sampler.mcmc_sampler = _DeterministicMCMC()
        endpoints.append(sampler.sample(model, operator=kernel_op, measurement=measurement,
            x_source=source, x_kappa=kappa, x_lens_light=light, mode="joint", record=False,
            verbose=False, skip_first_diffusion=True, lens_prior_mode="coupled"))
        assert sampler.trajectory is None
    src = torch.stack([e["source"] for e in endpoints])
    kap = torch.stack([e["convergence"] for e in endpoints])
    ll = torch.stack([e["lens_light"] for e in endpoints])
    pred = torch.stack([kernel_op.forward(e["source"], e["convergence"], e["lens_light"]) for e in endpoints])
    units = build_sample_chunk_work_units(start_idx=100, total_images=3, samples_per_gpu=1, num_runs=2, base_seed=42)
    (root/"chunk_plan.json").write_text(json.dumps(dict(schema_version=1, execution_kind="ordinary_mock_sample_chunks",
        global_start_idx=100, total_images=3, num_runs=2, chunk_count=3, chunks=[u.metadata() for u in units])))
    def publish(unit, destination=root, invalid_gt=False, missing_reference=False):
        gt_kappa = torch.full_like(kappa, .2) if invalid_gt else kappa
        gt_measurement = kernel_op.forward(source, gt_kappa, light)
        refs = build_mock_mass_references(gt_lens_light=light*2, reconstructed_lens_light=ll*2,
            num_runs=2, num_images=1, light_pixel_scale=geometry.lens_light_pixel_scale,
            measurement_shape_hw=(size,size), measurement_pixel_scale=geometry.image_pixel_scale,
            gt_host_center_yx=torch.tensor([[(size-1)/2, (size-1)/2+1]]),
            fitted_geometry=dict(center_yx=torch.tensor([[(size-1)/2+1, (size-1)/2+2]])),
            require_fitted_geometry=True)
        bundle = build_inference_bundle(config=config, mass_references=None if missing_reference else refs, block_tag=f"start{unit.start_idx:06d}_n000001",
            start_idx=unit.start_idx, num_images=1, num_runs=2, sampling_mode="DAPS", name="tiny_cpu",
            inference_mode="joint", lens_prior_mode="coupled", gt_source=source, gt_convergence=gt_kappa,
            gt_lens_light=light*2, gt_y=gt_measurement, y_n=gt_measurement+.001, sigma=torch.full_like(measurement,.05),
            gt_y_source_only=source, eval_mask=torch.ones_like(measurement,dtype=torch.bool),
            full_source_samples=src, full_source_samples_eval=src,
            full_convergence_samples=kap, full_lens_light_samples=ll, full_lens_light_samples_eval=ll*2,
            full_y_samples=pred, full_y_source_only_samples=src,
            source_amplitudes=torch.ones((2,1,1,1,1)), lens_light_amplitudes=torch.full((2,1,1,1,1),2.))
        return save_inference_bundle(destination/unit.name, bundle=bundle)[0]
    if scope == 'empty':
        publish(units[0], invalid_gt=True)
        sys.argv = ["post_eval.py", "--root", str(root), "--device", "cpu", "--n_panel", "0", "--coverage", "available"]
        post_eval.main()
        empty_partial = next((root/"post_eval/partial").iterdir())
        empty_summary = json.loads((empty_partial/"report/mock_batch_summary.json").read_text())
        assert empty_summary["systems"] == 1
        assert empty_summary["populations"]["recovery_gt_eligible"] == 0
        assert (empty_partial/"provenance/post_eval_artifacts.json").is_file()
        assert not list(root.glob("**/trajectory/*"))
        (root/"complete.json").write_text(json.dumps(dict(scope=scope)))
        return
    paths = [publish(units[0]), publish(units[2])]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    selection = root/"selection_input.txt"
    selection.write_text("0\n")
    args = ["post_eval.py", "--root", str(root), "--device", "cpu", "--n_panel", "1", "--chunk", "1",
            "--global_filter_mode", "none", "--sample_indices_txt", str(selection)]
    sys.argv = args+["--coverage", "available"]
    post_eval.main()
    partial = next((root/"post_eval/partial").iterdir())
    summary = json.loads((partial/"report/mock_batch_summary.json").read_text())
    assert summary["systems"] == 2
    assert summary['figure_display']['minimum_bin_systems'] == 30
    assert 'repeated_run_reliability' in summary
    assert (partial/'diagnostics/repeated_run_reliability.tsv').is_file()
    with np.load(partial/'diagnostics/mock_metrics.npz') as metrics:
        assert 'peak_contrast_gt_log10_postpsf_source_over_lens' in metrics
    assert list(partial.glob('report/png/*recovery_reliability.png'))
    from utils.lens_mass_scalars import load_mass_window_rows
    window_table = next(partial.rglob('window_fits.tsv'))
    window_rows = load_mass_window_rows(window_table)
    for row in window_rows:
        if row['role']=='gt':
            assert np.isclose(row['reference_center_x_pix'], (size-1)/2+1)
            assert row['reference_center_source'] == 'reviewed_gt_foreground_host'
        else:
            assert np.isclose(row['reference_center_x_pix'], (size-1)/2+2)
            assert np.isclose(row['reference_center_y_pix'], (size-1)/2+1)
            assert row['reference_center_source'] == 'active_lens_light_reference_geometry'


    assert summary["evaluation_coverage"]["missing_sample_ids"] == [101]
    assert summary["evaluation_coverage"]["provisional"]
    assert "PROVISIONAL" in (partial/"report/mock_batch_summary.txt").read_text()
    assert list(partial.glob("report/**/*.png")) and list(partial.glob("report/**/*.pdf"))
    assert (partial/"provenance/post_eval_artifacts.json").is_file()
    assert (partial/"provenance/ranked_selection.txt").read_bytes() == selection.read_bytes()
    saved_snapshot = json.loads((partial/"provenance/evaluation_snapshot.json").read_text())
    assert [r["sample_ids"] for r in saved_snapshot["bundles"]] == [[100], [102]]
    assert not (root/"report").exists()
    partial_bytes = (partial/"report/mock_batch_summary.json").read_bytes()
    if scope == 'coverage':
        publish(units[1])
        _, full_available, newer = load_post_eval_snapshot(root, coverage="available")
        assert full_available["sample_count"] == 3 and newer["snapshot_id"] != saved_snapshot["snapshot_id"]
        sys.argv = args  # Default complete mode, canonical final output root.
        post_eval.main()
        final = json.loads((root/"report/mock_batch_summary.json").read_text())
        assert final["systems"] == 3 and not final["evaluation_coverage"]["provisional"]
        assert final["evaluation_coverage"]["coverage_complete"]
        assert (partial/"report/mock_batch_summary.json").read_bytes() == partial_bytes
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p,digest in before.items())
        assert selection.read_text() == "0\n"
        assert not list(root.glob("**/trajectory/*"))
    render_input_root = root if scope == 'coverage' else partial
    if scope == 'replot':
        # Real aggregate artifacts -> separate saved-metrics CLI -> current figures.
        # No inference bundle/physical measurement is available to this consumer.
        import subprocess
        replot_root = root.parent/(root.name+"_saved_replot")
        metrics_path = render_input_root/'diagnostics/mock_metrics.npz'
        metrics_before = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        # Keep the separate real CLI/parser and saved-fit consumers, but lower only
        # raster resolution in this CPU smoke (the child otherwise uses 600 dpi).
        smoke_replot = (
            "import runpy,sys; import utils.post_eval_figure_io as f; "
            "f.ANALYTIC_PNG_DPI=30; f.QC_PNG_DPI=35; "
            "runpy.run_path(sys.argv.pop(1),run_name='__main__')")
        completed = subprocess.run([sys.executable, '-c', smoke_replot,
            str(Path(__file__).resolve().parents[2]/'scripts/post_eval/replot_saved_mock_metrics.py'),
            '--input-root', str(render_input_root), '--output-root', str(replot_root),
            '--report-prefix', 'mock_batch'], capture_output=True, text=True, timeout=80)
        assert completed.returncode == 0, completed.stdout+completed.stderr
        assert (replot_root/'report/png/mock_batch_recovery_reliability.png').is_file()
        assert (replot_root/'supplementary/structure/mass_calibration/pdf/effective_epl_calibration.pdf').is_file()
        assert (replot_root/'provenance/saved_metrics_render.json').is_file()
        from utils.lens_mass_scalars import load_mass_window_rows
        original_windows = render_input_root/'supplementary/structure/mass_calibration/windows/window_fits.tsv'
        replotted_windows = replot_root/'supplementary/structure/mass_calibration/windows/window_fits.tsv'
        assert original_windows.read_bytes() == replotted_windows.read_bytes()
        window_rows = load_mass_window_rows(original_windows)
        assert {row['window'] for row in window_rows} == {'reference', 'adaptive'}
        with np.load(metrics_path) as saved:
            selected_windows = dict(zip(saved['sample_ids'], saved['selected_run_idx']))
        assert all(int(row['run_id']) == int(selected_windows[int(row['system_id'])])
                   for row in window_rows if row['role'] == 'reconstruction' and row['selected'])

        mass_display = json.loads((replot_root/'diagnostics/mass/figure_display.json').read_text())
        assert mass_display['Position angle']['bounds'] == [0., 180.]
        for column in mass_display.values():
            counts = column['error']
            assert counts['finite'] == counts['below'] + counts['in_view'] + counts['above']
        assert hashlib.sha256(metrics_path.read_bytes()).hexdigest() == metrics_before

    missing_root = root / 'missing_references'
    missing_root.mkdir()
    (missing_root/'chunk_plan.json').write_bytes((root/'chunk_plan.json').read_bytes())
    publish(units[0], destination=missing_root, missing_reference=True)
    sys.argv = ["post_eval.py", "--root", str(missing_root), "--device", "cpu", "--coverage", "available"]
    try:
        post_eval.main()
    except ValueError as exc:
        assert 'Persisted mass references are required' in str(exc)
    else:
        raise AssertionError('A full-reference campaign cannot silently change its centre estimator')
    (root/"complete.json").write_text(json.dumps(dict(partial=str(partial), scope=scope)))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
