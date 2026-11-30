# LensFusion

Pixelated strong-lensing reconstruction of source light, convergence and lens light using diffusion priors. The supplied presets run DAPS followed by PnP-DM.

## Installation

```bash
conda env create -f environment.yml
conda activate Lensfusion
```

CPU checks used Python 3.12, PyTorch 2.5.1 and torchvision 0.20.1. Install matching GPU builds of `torch==2.5.1` and `torchvision==0.20.1` using the [official version instructions](https://pytorch.org/get-started/previous-versions/), then:

```bash
pip install -r requirements.txt
```

The default MGE backend uses SciPy. For optional PyAutoLens preprocessing, install `requirements-optional.txt` as well.

Use this environment as your notebook kernel. Run Python commands and `sbatch` from the repository root. Run the independent notebooks from `notebooks/`.

## Data and weights
Download files at https://doi.org/10.5281/zenodo.24577053
Place downloaded files as follows, or edit `configs/paths.yaml`:

| Location | Contents |
| --- | --- |
| `data/mock/lenses.h5` | Current randomized seed-42 lens test dataset |
| `data/mock/sources.h5` | Source test galaxies |
| `data/legacy/priors/source.pt` | Source EMA checkpoint |
| `data/legacy/priors/lens.pt` | Current scalar-conditioned coupled mock checkpoint |
| `data/legacy/priors/lens_slacs.pt` | Legacy coupled SLACS checkpoint |
| `data/legacy/slacs/slacsNNNN/f814W/` | Current science, noise, PSF, validity and arc-mask files |

`notebooks/setup_data.ipynb` copies the exact configured SLACS input files from the current cluster dataset. Its `SOURCE_ROOT` is prefilled from the original launchers. Inspect the plan, set `COPY_FILES=True`, then copy. It is self-contained: no `scripts._internal` import, Git URL or mask regeneration. Existing differing files stop the operation before any copy. The supplied source has no data or weights. Public download links remain to be supplied in the manifest.

Original filenames, split provenance and checkpoint roles are recorded in `data/manifest.yaml`. No training is required. The current assets are under `legacy/` to distinguish them from future releases.

## Mock demo

```bash
python scripts/mock.py
python scripts/mock.py --num-images 20 --num-runs 10 --batch-size 5 --name example
sbatch scripts/mock.sh --num-images 10
```

Default: ten systems, ten reconstructions per system, inline MGE preparation and trajectory video. Results are saved in `results/mock/demo/` or the selected `--name`. Use `--trajectory off` to disable recording/video. Video adds memory, rendering time and disk usage.

The demo uses the same scientific recipe as the sweep. Changing the population count changes its sampling design; a small demo is not necessarily a prefix of the 5,000-system population.

## Mock sweep

```bash
python scripts/mock_sweep.py all
```

Default: 5,000 systems × ten reconstructions, 100 systems per inference chunk, no trajectories. The pipeline is precompute → audit/READY → inference → post-evaluation. To run stages separately:

```bash
python scripts/mock_sweep.py precompute
python scripts/mock_sweep.py inference
python scripts/mock_sweep.py post_eval
```

Submit the dependent Slurm jobs with:

```bash
python scripts/mock_sweep.py submit
```

Set CPU workers, array sizes and GPUs per job in `configs/execution.yaml`; edit time/memory directives in the batch wrappers for your cluster. Activate the environment before submission. `sbatch scripts/mock_sweep.sh all` runs the stages within one GPU allocation instead.

Use `--num-images`, `--num-runs`, `--batch-size`, `--workers` and `--name` as needed. Reuse an unchanged campaign with `--resume`; changing data, curation or scientific settings requires a new name. An unresolved curation audit stops the pipeline for review. A successful precompute process alone does not authorize inference.

The campaign is `results/mock/sweep/`. Precompute generations and inference roots retain their internal hashes. The command prints the exact inference root containing `chunk_plan.json`. Evaluate that saved root directly:

```bash
python scripts/evaluate.py --run-dir RESULTS/mock/sweep/inference/HASH --stage both
python scripts/evaluate.py --run-dir RESULTS/mock/sweep/inference/HASH --coverage available
```

Here `RESULTS` means your configured results directory. `available` produces a labelled provisional snapshot. Evaluation reads saved inference products and needs no model weights. `--chunk-size` controls CPU evaluation batching.

## SLACS

```bash
python scripts/slacs.py 1627
python scripts/slacs.py 1627 --preview
sbatch scripts/slacs.sh 1627 --num-runs 100
```

Default: 100 reconstructions of one observation. `--preview` selects ten runs with trajectory video and the output name `preview`. You can also set `--num-runs`, `--trajectory off|video` and `--name` explicitly. SLACS physical batch size stays one.

Each system's source amplitude bounds/initial value, source FoV, grid offsets, hole-target radii and MGE geometry are in `configs/slacs_systems.yaml`. The default reproduces the legacy full 2×15 pointwise recipe. The new mock prior does not replace the legacy SLACS prior.

Results are saved in `results/slacs/slacs1627/full/` or the selected run name. Numerical outputs are in `evaluation/evaluation_data.pt`; figures and tables are in `production/`. Retrospective DAPS products use `evaluation/daps/` and `production/daps/`.

Rebuild existing production without rerunning inference:

```bash
python scripts/rebuild.py --run-dir results/slacs/slacs1627/full --stage both
```

Sufficient saved evaluation caches need no priors. Recovery of missing caches may need the original observation files and masks. Existing review selections and edited result-local notebooks are preserved.

## Review and figures

| Notebook | Purpose |
| --- | --- |
| `setup_data.ipynb` | Data staging and checks |
| `mock_qc.ipynb` | Mock QC example selection, plotting controls and paper export |
| `slacs_results.ipynb` | SLACS reconstruction and radial-profile figures |
| `slacs_literature.ipynb` | Scalar and literature comparisons |
| `production_review.ipynb` | Template for result-local reconstruction review |
| `production_subhalo_screen.ipynb` | Template for experimental subhalo review |

Set `INFERENCE_ROOT` and `REPORT_ROOT` in `mock_qc.ipynb` to the saved run/report. The QC regeneration CLI forwards the saved final/DAPS stage when initializing a cache. Keep reviewed selections with their reports.

The production templates are copied into result directories and run there. Subhalo screening is experimental. The publication notebooks preserve their existing exclusions and representative choices; select systems/sample IDs appropriate to your saved run before exporting.

## Arguments and inference settings

| Argument | Meaning |
| --- | --- |
| `--num-images` | Distinct physical mock systems |
| `--num-runs` | Reconstructions per system |
| `--batch-size` | Physical mock systems per inference chunk |
| `--seed` | Random seed; also sets mock population base seed |
| `--name` | Short run-directory name |
| `--trajectory off\|video` | Recording/rendering policy |
| `--config PATH` | Small overlay YAML merged over `configs/inference.yaml` |
| `--dry-run` | Print resolved settings without opening data/models |

If only `--num-images` is reduced below the configured batch size, the default batch is reduced to that count. An explicit batch size must not exceed the system count. Keep a campaign's chunk plan unchanged after creation.

Scientific settings belong in YAML. Common settings are in `configs/inference.yaml`, with workflow differences in `mock.yaml`, `mock_sweep.yaml` and `slacs.yaml`. Inspect the resolved config when experimenting:

```bash
python scripts/slacs.py 1627 --dry-run
```

| Setting | Config key |
| --- | --- |
| DAPS outer / diffusion steps | `sampler.annealing_scheduler_config.num_steps` / `diffusion_scheduler_config.num_steps` |
| PnP-DM outer / denoising steps | `sampler.pnpdm_annealing_scheduler_config.num_steps` / `pnpdm_diffusion_scheduler_config.common_kwargs.num_steps` |
| MCMC steps | `task.pixel.mcmc_sampler_config.num_steps`, `task.pnpdm.mcmc_sampler_config.num_steps` |
| MCMC step sizes | The same stage blocks' `lr`, `lr_source`, `lr_conv`, `lr_light` and amplitude preconditioning fields |
| Data weighting | The stage blocks' `tau` and per-latent schedules |
| PnP-DM coupling schedule | `sampler.pnpdm_annealing_scheduler_config` and `pnpdm_update_config` |
| Regularization | `task.operator.regularizers`, including weights, normalization and stage schedules |
| Full MGE reference | `task.lens_light_reference` |

Defaults use DAPS 250 outer/8 diffusion steps and PnP-DM 100 outer/40 denoising steps, with 400 MCMC steps per stage. Data energy scales as `1/(2 tau²)`; smaller tau strengthens the likelihood update. The variance-map recipe already includes pixel noise. Step size and likelihood weight control different things.

The existing backend, Hydra groups and evaluation helpers remain at their required paths. New public launchers contain no numerical inference implementation. Licence scope and unresolved third-party provenance are in `LICENSE.md` and `THIRD_PARTY_NOTICES.md`.

## Additional command controls

`mock.py` and `slacs.py` accept `--gpu`, `--save-dir`, `--execution-mode serial|flatten_into_batch` and `--resume`. GPU IDs are local to `CUDA_VISIBLE_DEVICES`, including the devices assigned by Slurm. `mock.py` also accepts `--start-idx`.

All three inference commands accept `--sampling-mode Both|DAPS|PnP-DM`. Single-stage runs require serial execution and checkpointing disabled. The launcher selects the corresponding MCMC task block. For SLACS, select `--execution-mode serial` explicitly when leaving the default two-stage flattened preset.

Resume is supported only for runs **started** with checkpointing enabled, serial execution, both stages and trajectories off. It cannot recover an interrupted flattened/video run retrospectively. For smaller GPUs, serial SLACS execution keeps one reconstruction at a time. `stage_batch_size` is an ordinary-mock sample-axis control, not batching over flattened SLACS runs.

Sweep-only resource controls: `--workers` (CPU fits), `--gpus-per-job`, `--tasks` (inference array count), and `--chunk-size` (post-evaluation CPU processing). They may change on reuse without changing the frozen scientific config or logical sample chunk plan. Each invocation records its execution settings; omitted controls reuse the campaign's saved defaults.

`evaluate.py` exposes `--stage final|daps|both`, `--coverage complete|available`, `--chunk-size`, `--output-root`, `--global-filter-mode`, `--hlr-filter-mode`, `--publication-qc-only` and `--publication-qc-config`. Filter choices retain the backend's validation. Scoped QC refresh or an explicit output root requires a single stage, not `both`. The QC regeneration CLI uses the saved stage for cache initialization.

`rebuild.py` exposes `--stage final|daps|both`, `--dry-run` and `--skip-existing`. Additional original backend options are forwarded; consult its `--help`. No unimplemented `--force` flag is advertised. Protected legacy rebuild entry points retain their site-specific fallback paths; the public wrapper always requires an explicit `--run-dir`.

### Small experiment overlays

You do not need to copy a full preset. For example, save this as `experiment.yaml`:

```yaml
task:
  pixel:
    mcmc_sampler_config:
      num_steps: 200
```

Then run `python scripts/mock.py --config experiment.yaml --name mcmc200`. Precedence is common config → workflow preset → preview/execution preset → user overlay → explicit CLI arguments. The resolved result and curation are frozen with the run. List-valued regularizer recipes are replaced as a whole; do not override one list entry with a partial list.

For a resumable serial SLACS run, use an overlay containing:

```yaml
run_execution:
  mode: serial
run_output:
  checkpoint:
    enabled: true
trajectory:
  record: false
  save_video: false
```

Start with `python scripts/slacs.py 1627 --config serial.yaml --name serial`; repeat with the same arguments plus `--resume` after interruption.

## Default settings reference

Values below are read from the resolved supplied presets. MCMC paths use `task.pixel` for DAPS and `task.pnpdm` for PnP-DM. A YAML null for a per-latent learning rate means inheritance from that stage's `lr`.

| Exact key | Mock | SLACS (1627) |
| --- | --- | --- |
| `sampler.annealing_scheduler_config.num_steps` | `250` | `250` |
| `sampler.annealing_scheduler_config.sigma_max` | `10.0` | `10.0` |
| `sampler.annealing_scheduler_config.sigma_min` | `0.015` | `0.015` |
| `sampler.annealing_scheduler_config.timestep` | `poly-7` | `poly-7` |
| `sampler.diffusion_scheduler_config.num_steps` | `8` | `8` |
| `sampler.prior_polish_config.mode` | `pfode` | `pfode` |
| `sampler.prior_polish_config.latents` | `['source', 'lens_light']` | `['source', 'lens_light']` |
| `sampler.prior_polish_config.pfode_steps` | `2` | `2` |
| `sampler.prior_polish_config.rho` | `0.03` | `0.03` |
| `sampler.pnpdm_annealing_scheduler_config.num_steps` | `100` | `100` |
| `sampler.pnpdm_annealing_scheduler_config.rho` | `0.3` | `0.3` |
| `sampler.pnpdm_annealing_scheduler_config.rho_decay_rate` | `0.9` | `0.9` |
| `sampler.pnpdm_annealing_scheduler_config.rho_min` | `0.015` | `0.015` |
| `sampler.pnpdm_diffusion_scheduler_config.common_kwargs.num_steps` | `40` | `40` |
| `sampler.pnpdm_update_config.lens_light_freeze_mode` | `start` | `start` |
| `sampler.pnpdm_update_config.lens_light_freeze_center_radius_pixels` | `4` | `4` |
| `task.pixel.mcmc_sampler_config.num_steps` | `400` | `400` |
| `task.pixel.mcmc_sampler_config.lr` | `1e-05` | `1e-05` |
| `task.pixel.mcmc_sampler_config.lr_source` | `None` | `None` |
| `task.pixel.mcmc_sampler_config.lr_conv` | `None` | `None` |
| `task.pixel.mcmc_sampler_config.lr_light` | `1e-05` | `1e-05` |
| `task.pixel.mcmc_sampler_config.tau` | `1.0` | `0.01` |
| `task.pixel.mcmc_sampler_config.amp_lr_precondition` | `True` | `True` |
| `task.pixel.mcmc_sampler_config.amp_lr_power` | `1.0` | `1.0` |
| `task.pixel.mcmc_sampler_config.amp_lr_min_factor` | `0.0001` | `0.0001` |
| `task.pixel.mcmc_sampler_config.lens_light_mask_downweight_start` | `0.005` | `0.005` |
| `task.pixel.mcmc_sampler_config.lens_light_mask_downweight_delay_fraction` | `0.3` | `0.3` |
| `task.pixel.mcmc_sampler_config.lens_light_mask_downweight_scheme` | `cosine` | `cosine` |
| `task.pnpdm.mcmc_sampler_config.num_steps` | `400` | `400` |
| `task.pnpdm.mcmc_sampler_config.lr` | `1e-06` | `1e-06` |
| `task.pnpdm.mcmc_sampler_config.lr_source` | `1e-06` | `1e-06` |
| `task.pnpdm.mcmc_sampler_config.lr_conv` | `1e-06` | `1e-06` |
| `task.pnpdm.mcmc_sampler_config.lr_light` | `1e-06` | `1e-06` |
| `task.pnpdm.mcmc_sampler_config.tau` | `1.0` | `0.01` |
| `task.pnpdm.mcmc_sampler_config.amp_lr_precondition` | `True` | `True` |
| `task.pnpdm.mcmc_sampler_config.amp_lr_power` | `1.0` | `1.0` |
| `task.pnpdm.mcmc_sampler_config.amp_lr_min_factor` | `0.0001` | `0.0001` |
| `task.pnpdm.mcmc_sampler_config.lens_light_mask_downweight_start` | `None` | `None` |
| `task.pnpdm.mcmc_sampler_config.lens_light_mask_downweight_delay_fraction` | `0.0` | `0.0` |
| `task.pnpdm.mcmc_sampler_config.lens_light_mask_downweight_scheme` | `linear` | `linear` |
| `observation_likelihood.mode` | `gaussian_varmap` | `gaussian_varmap` |
| `task.operator.amplitudes.source.bounds.min` | `0.2` | `0.3` |
| `task.operator.amplitudes.source.bounds.max` | `4.0` | `0.6` |
| `task.operator.amplitudes.source.stage_policy.daps.release_fraction` | `0.5` | `0.5` |
| `task.lens_light_reference.num_bases` | `2` | `2` |
| `task.lens_light_reference.gaussians_per_basis` | `15` | `15` |
| `task.lens_light_reference.scipy_maxiter` | `35` | `35` |
| `task.lens_light_reference.scipy_tol` | `1e-05` | `1e-05` |
| `task.lens_light_reference.protected_core_radius_arcsec` | `0.48` | `0.4` |
| `mock_population.einstein_radius.min_arcsec` | `0.5` | `not used` |
| `mock_population.einstein_radius.max_arcsec` | `2.0` | `not used` |
| `mock_population.peak_contrast.min_log10` | `-2.0` | `not used` |
| `mock_population.peak_contrast.max_log10` | `0.1` | `not used` |
| `mock_population.amplitude_support.source_min` | `0.3` | `not used` |
| `mock_population.amplitude_support.source_max` | `2.0` | `not used` |
| `mock_noise.background_sigma_min` | `0.007` | `0.007` |
| `mock_noise.background_sigma_max` | `0.01` | `0.01` |
| `mock_noise.signal_variance_coefficient_min` | `0.00035` | `0.00035` |
| `mock_noise.signal_variance_coefficient_max` | `0.00055` | `0.00055` |

### Image-plane regularizers

Entries are identified by name/diagnostic ID rather than a stable list index. Detailed reductions, activation schedules and masks remain in the workflow YAML.

| Preset | Name / diagnostic ID | Weight | Stage weights | Schedule | Mode |
| --- | --- | --- | --- | --- | --- |
| mock | `source_arc_support_from_backprojection` / `` | 10.0 | `{'daps': {'weight': 1.0, 'schedule': {'start': 0.0, 'final': 1.0, 'scheme': 'step', 'warmup_fraction': 0.0, 'hold_fraction': 0.5, 'warmup_mode': 'zero'}}, 'pnpdm': 1.0}` | `stage-specific` | `—` |
| mock | `arc_backprojection_compactness` / `kappa_backproject_compact` | 100.0 | `{'daps': 1.0, 'pnpdm': 0.0}` | `{'start': 1.0, 'final': 0.0, 'scheme': 'step', 'warmup_fraction': 0.0, 'hold_fraction': 0.5, 'warmup_mode': 'zero'}` | `—` |
| mock | `lens_light_arc_clump_suppression` / `clump_arc` | 10000.0 | `{'daps': 1.0, 'pnpdm': 0.0}` | `{'start': 1.0, 'final': 0.0, 'scheme': 'cosine', 'warmup_fraction': 0.0, 'hold_fraction': 0.9, 'warmup_mode': 'zero'}` | `pointwise_mge` |
| mock | `lens_light_arc_clump_suppression` / `hole_arc` | 10000.0 | `{'daps': 1.0, 'pnpdm': 0.0}` | `{'start': 1.0, 'final': 0.0, 'scheme': 'cosine', 'warmup_fraction': 0.0, 'hold_fraction': 0.9, 'warmup_mode': 'zero'}` | `pointwise_mge` |
| SLACS | `source_arc_support_from_backprojection` / `` | 10 | `{'daps': {'weight': 1.0, 'schedule': {'start': 0.0, 'final': 1.0, 'scheme': 'step', 'warmup_fraction': 0.0, 'hold_fraction': 0.5, 'warmup_mode': 'zero'}}, 'pnpdm': 1.0}` | `stage-specific` | `—` |
| SLACS | `arc_backprojection_compactness` / `kappa_backproject_compact` | 100.0 | `{'daps': 1.0, 'pnpdm': 0.0}` | `{'start': 1.0, 'final': 0.0, 'scheme': 'step', 'warmup_fraction': 0.0, 'hold_fraction': 0.5, 'warmup_mode': 'zero'}` | `—` |
| SLACS | `lens_light_arc_clump_suppression` / `clump_arc` | 10000.0 | `{'daps': 1.0, 'pnpdm': 0.0}` | `{'start': 1.0, 'final': 0.0, 'scheme': 'cosine', 'warmup_fraction': 0.0, 'hold_fraction': 0.9, 'warmup_mode': 'zero'}` | `pointwise_mge` |
| SLACS | `lens_light_arc_clump_suppression` / `hole_arc` | 10000.0 | `{'daps': 1.0, 'pnpdm': 0.0}` | `{'start': 1.0, 'final': 0.0, 'scheme': 'cosine', 'warmup_fraction': 0.0, 'hold_fraction': 0.9, 'warmup_mode': 'zero'}` | `pointwise_mge` |
| SLACS | `source_lensed_flux_in_invalid_pixels` / `invalid_source_pixels` | 10.0 | `{'daps': 1.0, 'pnpdm': 1.0}` | `stage-specific` | `—` |
| SLACS | `central_lensed_source_exclusion` / `central_kappa_exclusion` | 1000.0 | `{'daps': 1.0, 'pnpdm': 0.0}` | `stage-specific` | `—` |

Per-system source bounds/initial amplitudes, FoV/offsets, hole radii and MGE geometry stay in `configs/slacs_systems.yaml`. The SLACS checkpoint has a different conditioning interface from the mock checkpoint; changing a filename alone is insufficient to switch priors. Match architecture and the `task.prior_conditioning.coupled_lens` interface as well.

Mock noise range fields above are inactive for SLACS observation inference; its FITS noise map and Gaussian variance-map likelihood are used. In regularizer entries, `source_support_dilation_pixels=3`, `max_compactness_arcsec=0.3` and clump/hole `margin_fraction=0.05`. Source-amplitude release is controlled separately by the stage-policy field shown above.

### Fast mock QC refresh

`mock_qc.ipynb` initializes a disk-backed canonical selected-run image cache on its first publication-only refresh. Later jitter/selection changes reuse memory-mapped arrays without reloading inference bundles or recomputing image-fit scores. The cache lives under `REPORT_ROOT/diagnostics/publication_qc_cache/`; allow sufficient disk space. The completion manifest is published atomically and the cache is checked against the saved snapshot, sample IDs and selected runs. The default rank jitter is 10. The regeneration CLI forwards the saved stage on initialization. Later refreshes read only page-local slices of the canonical cache; saved classification and sample/run identities remain unchanged.

Cached QC can be refreshed from the notebook with `refresh_publication_gallery(rank_jitter=20, rank_jitter_seed=123)`. Figures are redisplayed from fresh image bytes. Alternatively:

```bash
python scripts/post_eval/regenerate_publication_qc.py --report-root REPORT --cache-only --rank-jitter 20 --rank-jitter-seed 123
```

Initialize a missing cache once by adding `--inference-root INFERENCE` and omitting `--cache-only`. For a canonical report at the inference root, the older `--inference-root INFERENCE`-only call remains supported. `--export-manuscript-figures` optionally refreshes paper aliases. Activate the environment before Slurm submission; the QC batch wrapper only sets resources and forwards Python arguments.
