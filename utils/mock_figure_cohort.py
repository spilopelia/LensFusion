"""Presentation cohort for mock mass-structure figures; never a measurement gate."""
import numpy as np


def mass_structure_plot_cohort(sample_ids, selected_runs, eligible, selected_success):
    """Use the canonical selected run's full-recovery flag without reclassifying."""
    ids = np.asarray(sample_ids)
    runs = np.asarray(selected_runs)
    eligible = np.asarray(eligible)
    success = np.asarray(selected_success)
    if ids.ndim != 1 or any(a.shape != ids.shape for a in (runs, eligible, success)):
        raise ValueError('Mass figure cohort arrays must match the sample-ID vector')
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Mass figure cohort has duplicate sample IDs')
    if not np.isin(eligible, [False, True]).all() or not np.isin(success, [False, True]).all():
        raise ValueError('Mass figure cohort flags must be boolean')
    eligible, success = eligible.astype(bool), success.astype(bool)
    if np.any(success & ~eligible):
        raise ValueError('Successful selected runs must be ground-truth eligible')
    mask = eligible & success
    audit = dict(selection='selected_run_full_recovery', total_systems=len(ids),
                 eligible_systems=int(eligible.sum()), plotted_systems=int(mask.sum()),
                 sample_ids=ids[mask].tolist(), selected_runs=runs[mask].tolist())
    return mask, audit
