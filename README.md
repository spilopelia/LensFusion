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

Place downloaded files as follows, or edit `configs/paths.yaml`:

| Location | Contents |
| --- | --- |
| `data/mock/lenses.h5` | Current randomized seed-42 lens test dataset |
| `data/mock/sources.h5` | Source test galaxies |
| `data/legacy/priors/source.pt` | Source EMA checkpoint |
| `data/legacy/priors/lens.pt` | Current scalar-conditioned coupled mock checkpoint |
| `data/legacy/priors/lens_slacs.pt` | Legacy coupled SLACS checkpoint |
| `data/legacy/slacs/slacsNNNN/f814W/` | Current science, noise, PSF, validity and arc-mask files |

`notebooks/setup_data.ipynb` stages the configured SLACS inputs from a pinned data repository or local copy and checks downloaded assets. Set its repository URL/revision in `data/manifest.yaml`. Different existing files and reviewed masks are preserved. The supplied source has no data or weights. Public download links remain to be supplied in the manifest.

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

Set `INFERENCE_ROOT` and `REPORT_ROOT` in `mock_qc.ipynb` to the saved run/report. Its regeneration path currently assumes final-stage QC; the saved-stage forwarding fix is deferred. Keep reviewed selections with their reports.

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
| `--config PATH` | Workflow YAML merged over `configs/inference.yaml` |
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
