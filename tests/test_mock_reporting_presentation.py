from pathlib import Path
import numpy as np
import pytest
import matplotlib.pyplot as plt
from utils.mock_reporting_plotting import binned_percentiles, draw_recovery_column
from utils.mock_evaluation_report import compute_mock_evaluation_metrics, save_mock_evaluation_report
from tests.test_mock_evaluation_report import _fixture, _tile_metrics, _single_component_stub


def test_prepsf_ratio_uses_physical_gt_peaks_and_is_independent_of_measurement_psf_space():
    payload = _fixture(batch=3)
    baseline = compute_mock_evaluation_metrics(**payload)
    expected = np.log10(payload['gt_lens_light'].flatten(1).amax(1).numpy() /
                        payload['gt_source'].flatten(1).amax(1).numpy())
    key = 'lens_light_ratio_gt_log10_prepsf_lens_over_intrinsic_source'
    np.testing.assert_allclose(baseline[key], expected)
    payload['gt_y_source_only'] *= .6
    changed = compute_mock_evaluation_metrics(**payload)
    np.testing.assert_allclose(changed[key], expected)
    assert not np.allclose(changed['arc_contrast_gt_log10_source_over_lens'],
                           baseline['arc_contrast_gt_log10_source_over_lens'])
    payload['gt_lens_light'] = None
    assert compute_mock_evaluation_metrics(**payload)[key] is None


def test_binned_spread_keeps_sparse_bins_as_gaps_and_includes_right_edge():
    x = np.array([0]*5 + [1]*2 + [2]*5, dtype=float)
    values = np.arange(12.)
    centers, med, lo, hi = binned_percentiles(x, values, n_bins=3, minimum_count=5)
    assert np.isnan(med[1])
    assert med[2] == np.median(values[-5:])
    assert lo[0] == np.percentile(values[:5],16)
    assert hi[2] == np.percentile(values[-5:],84)


def test_scalar_axes_square_with_conditional_percentiles_and_equal_lower_width():
    x=np.linspace(.2,2.,1000); y=x*1.05
    fig=plt.figure(figsize=(3.2,5.4),constrained_layout=True)
    gs=fig.add_gridspec(2,2,width_ratios=[1,.055],height_ratios=[3,1.6])
    upper=fig.add_subplot(gs[0,0]);bar=fig.add_subplot(gs[0,1]);lower=fig.add_subplot(gs[1,0],sharex=upper)
    draw_recovery_column(fig=fig,ax_hex=upper,cax=bar,ax_frac=lower,gt=x,rec=y,mask=None,
        xlabel='GT',ylabel='Reconstruction',title='ER')
    fig.canvas.draw()
    assert upper.get_xlim() == pytest.approx(upper.get_ylim())
    box=upper.get_window_extent()
    assert box.width/box.height == pytest.approx(1.,abs=1e-6)
    assert upper.get_position().width == pytest.approx(lower.get_position().width,abs=1e-4)
    assert {'One-to-one','Median','16th–84th percentiles'} <= {line.get_label() for line in upper.lines}
    plt.close(fig)


def test_headline_has_three_difficulty_panels_and_arc_contrast_is_supplementary(tmp_path,monkeypatch):
    import utils.mock_evaluation_report as mod
    captured={}
    def writer(fig,path,**kwargs):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        if path.name.endswith('robustness_overview.png'):
            captured['titles']=[ax.get_title() for ax in fig.axes if ax.get_title()]
        path.write_bytes(b'png');pdf=path.with_suffix('.pdf');pdf.write_bytes(b'pdf')
        return str(path),str(pdf)
    monkeypatch.setattr(mod,'save_analytic_figure',writer)
    m=_tile_metrics(compute_mock_evaluation_metrics(**_fixture()),target=60)
    report=save_mock_evaluation_report(out_root=tmp_path,metrics=m,report_prefix='mock5000',large_population=True)
    assert len(captured['titles'])==3
    assert 'Source half-light radius' in captured['titles'][0]
    assert 'Einstein radius' in captured['titles'][1]
    assert 'Source/lens peak contrast' in captured['titles'][2]
    assert Path(report['supplementary']['reporting_diagnostics']['recovery_vs_arc_contrast']).is_file()


def test_mass_pa_cut_only_filters_pa_and_arcsec_offset_agrees_with_normalized_offset(tmp_path):
    import torch
    from utils.mock_lens_scalar_evaluation import evaluate_mock_lens_scalars
    from tests.test_mock_lens_scalar_evaluation import _synthetic_epl
    maps=[_synthetic_epl(size=48,pixel_scale=.05,q=q)[0] for q in (.6,.96)]
    gt=torch.as_tensor(np.stack(maps))[:,None]
    rec=gt[None]
    recorded = []
    result=evaluate_mock_lens_scalars(out_dir=tmp_path,artifact_recorder=recorded.append,config={'mock_reporting':{'pa_max_gt_axis_ratio':.8}},
        sample_ids=[0,1],best_run_idx=[0,0],selected_run_success=[True,True], keep_mask=[True,True],gt_convergence=gt,
        full_convergence_samples=rec,convergence_pixel_scale=.05,evaluation_scope='selected',
        compute_radial_structure=False,save_detailed_tables=False)
    assert result['kept_systems']==2
    assert result['pa_selection']['eligible_selected_systems']==1
    assert result['pa_selection']['excluded_selected_systems']==1
    assert len(result['metrics']['effective_epl_q_best'])==2
    assert result['metrics']['mass_center_error_arcsec_best']==pytest.approx([0,0],abs=1e-7)
    assert Path(result['mass_centre_recovery']).is_file()
    bias = Path(result['effective_epl_bias_vs_gt'])
    assert bias.is_file() and recorded.count(str(bias)) == 1


def test_axial_error_treats_179_and_1_degrees_as_two_degrees():
    from utils.mock_reporting_plotting import _recovery_error_curve
    *_,error=_recovery_error_curve([179.],[1.],mode='axial')
    assert error[0]==2.


def test_nested_reliability_excludes_partial_assessment_and_matches_exact_subsets():
    from itertools import combinations
    from utils.mock_evaluation_report import _integer_recovery_counts, _reliability_curves
    codes = np.array([[7, 6, 7, 7], [6, 4, 7, 7], [4, 0, 7, 7]])
    assess = np.ones_like(codes, dtype=bool)
    assess[2, 2] = False
    assess[:, 3] = False
    m = dict(er_recovery_pass_runs=(codes & 4) != 0,
             source_r50_recovery_pass_runs=(codes & 2) != 0,
             source_fragmentation_recovery_pass_runs=(codes & 1) != 0,
             er_evaluable_runs=assess, source_r50_evaluable_runs=assess,
             source_fragmentation_evaluable_runs=assess)
    counts = _integer_recovery_counts(m)
    np.testing.assert_array_equal(counts['categories'], [[3, 2], [2, 1], [1, 0]])
    assert counts['incomplete'] == counts['missing'] == 1
    x, survival, budget = _reliability_curves(counts)
    assert np.all(np.diff(survival, axis=0) <= 0)
    assert np.all(np.diff(budget, axis=0) <= 0)
    assert np.all(np.diff(survival, axis=1) <= 0)
    assert np.all(np.diff(budget, axis=1) >= 0)
    np.testing.assert_allclose(budget[:, 0], counts['categories'].mean(axis=1)/3)
    np.testing.assert_allclose(budget[:, -1], survival[:, 0])
    for i, passes in enumerate(((codes[:, :2] & 4) != 0,
                                 ((codes[:, :2] & 6) == 6), (codes[:, :2] == 7))):
        for j, m in enumerate(x):
            expected = np.mean([np.any(passes[list(subset)], axis=0)
                                for subset in combinations(range(3), int(m))])
            assert budget[i, j] == pytest.approx(expected)


def test_signed_error_diagnostics_use_fractional_hlr_and_do_not_clip():
    from utils.mock_evaluation_report import _selected_signed_errors
    m = dict(er_gt=[1., 2.], er_selected=[1.1, 0.], er_selected_evaluable=[1,1],
             source_r50_gt=[.2,.2], source_r50_raw_selected=[.3,.5],
             source_r50_selected_evaluable=[1,1],
             source_fragmented_significant_flux_fraction_delta_selected=[-.15,.6],
             source_fragmentation_selected_evaluable=[1,1])
    er, hlr, frag = _selected_signed_errors(m)
    np.testing.assert_allclose(er, [.1,-1])
    np.testing.assert_allclose(hlr, [.5,1.5])
    np.testing.assert_allclose(frag, [-.15,.6])


@pytest.mark.parametrize('values', [[-1., 0., .03, 1.5, np.nan, np.inf], [0., 0.], []])
def test_error_histogram_retains_all_finite_errors_and_handles_empty_data(values):
    from utils.mock_reporting_plotting import plot_error_histogram
    fig, ax = plt.subplots()
    finite = np.asarray(values)[np.isfinite(values)]
    shown = plot_error_histogram(ax, values, xlabel='Signed error')
    np.testing.assert_array_equal(shown, finite)
    if finite.size:
        data = ax.patches[0].get_data()
        assert data.values.sum() == finite.size
        assert data.edges[0] <= finite.min() <= finite.max() <= data.edges[-1]
    else:
        assert any(text.get_text() == 'unavailable' for text in ax.texts)
    assert np.isfinite(ax.get_xlim()).all()
    plt.close(fig)


def test_error_histogram_rejects_a_display_that_would_discard_finite_failures():
    from utils.mock_reporting_plotting import plot_error_histogram
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='every finite value'):
        plot_error_histogram(ax, [-1., .1], xlabel='Signed error', extent=(-.5, .5))
    plt.close(fig)


def test_density_and_error_histogram_use_the_same_evaluable_positive_gt_pairs():
    from utils.mock_reporting_plotting import draw_recovery_histogram_column
    fig, (upper, cbar, lower) = plt.subplots(1, 3)
    density = draw_recovery_histogram_column(
        fig=fig, ax_hex=upper, cax=cbar, ax_error=lower,
        gt=[1., 2., 0., 1., 1.], rec=[1.1, 4., .2, np.nan, 1.],
        mask=[1, 1, 1, 1, 0], xlabel='GT', ylabel='Reconstruction',
        title='Scalar recovery', error_xlabel='Fractional error')
    assert density.get_array().sum() == 2
    assert lower.patches[0].get_data().values.sum() == 2
    assert density.norm.vmin == 0
    assert np.count_nonzero(density.get_array() == 0) > 0
    assert upper.get_xlim() == pytest.approx(upper.get_ylim())
    plt.close(fig)


def test_difficulty_with_missing_gt_component_is_explicitly_unavailable():
    from utils.mock_evaluation_report import plot_recovery_difficulty_axis
    fig, ax = plt.subplots()
    plot_recovery_difficulty_axis(ax, None, {'recovery_gt_eligible': [True, True]},
                                  xlabel='GT ratio', title='Lens-light peak ratio')
    assert any(text.get_text() == 'unavailable' for text in ax.texts)
    assert not ax.lines
    with pytest.raises(ValueError, match='one value per sample'):
        plot_recovery_difficulty_axis(ax, [1.], {'recovery_gt_eligible': [True, True]},
                                      xlabel='GT ratio', title='Ratio')
    plt.close(fig)


def test_reliability_export_shows_only_at_least_k_curve_without_assessment_caption(monkeypatch, tmp_path):
    import utils.mock_evaluation_report as mod
    def writer(fig, path, **kwargs):
        assert len(fig.axes) == 1
        assert fig.axes[0].get_xlabel() == 'At least k successful runs'
        for ax in fig.axes:
            assert len(ax.lines) == 3
            assert ax.get_ylim()[1] >= 1
        assert not any('assessable' in text.get_text().lower() for text in fig.texts)
        return str(path), str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod, 'save_analytic_figure', writer)
    ones = np.ones((3, 2), dtype=bool)
    metrics = {key: ones for key in ('er_recovery_pass_runs', 'source_r50_recovery_pass_runs',
        'source_fragmentation_recovery_pass_runs', 'er_evaluable_runs',
        'source_r50_evaluable_runs', 'source_fragmentation_evaluable_runs')}
    mod._save_recovery_reliability(metrics, tmp_path/'reliability.png')


@pytest.mark.parametrize('fail', [False, True])
def test_analytical_style_does_not_leak_into_qc_or_ranked_grid_defaults(fail):
    import matplotlib as mpl
    from utils.mock_reporting_plotting import report_style
    before = dict(mpl.rcParams)

    @report_style
    def render():
        if fail:
            raise RuntimeError('optional analytical rendering failed')

    if fail:
        with pytest.raises(RuntimeError, match='analytical rendering failed'):
            render()
    else:
        render()
    assert dict(mpl.rcParams) == before


def test_supplementary_fraction_histograms_keep_separate_group_normalization():
    from utils.mock_evaluation_report import _plot_binary_fraction_hist
    fig, ax = plt.subplots()
    _plot_binary_fraction_hist(ax, (([-1., 0., 1., np.nan], 'Group A'), ([0.], 'Group B')),
                               bins=[-1.5, -.5, .5, 1.5], xlabel='Difference', title='Groups')
    # Each outline integrates to one despite unequal finite group sizes.
    assert ax.patches[1].get_data().values.sum() == pytest.approx(1.)
    assert ax.patches[3].get_data().values.sum() == pytest.approx(1.)
    plt.close(fig)


def test_mass_calibration_keeps_exact_axial_errors_and_parameter_specific_ranges():
    from utils.mock_lens_scalar_evaluation import _mass_recovery_columns
    columns = _mass_recovery_columns(
        gt_q=[.6, .95, .7], rec_q=[.62, .96, .65],
        gt_gamma=[1.8, 2.1, 2.3], rec_gamma=[.8, 2.2, 3.4],
        gt_pa=[179., 1., 45.], rec_pa=[1., 179., np.nan],
        gt_q_for_pa=[.6, .95, .7], pa_error=[2., -2., 5.])
    q, pa, gamma = columns
    assert len(q['errors']) == len(gamma['errors']) == 3
    assert q['bounds'] == (.4, 1.)
    assert gamma['bounds'] == (1.4, 2.1)
    assert gamma['gt'][-1] > gamma['bounds'][1]  # Window never becomes a sample cut.
    np.testing.assert_array_equal(pa['errors'], [2.])
    np.testing.assert_array_equal(pa['rec'], [181.])
    assert pa['bounds'] == (0., 180.)
    assert pa['rec'][0] > pa['bounds'][1]  # Full residual survives a focused display.


def test_mass_calibration_aligns_square_views_without_discarding_error_inputs(monkeypatch, tmp_path):
    import utils.mock_lens_scalar_evaluation as mod
    captured = {}
    def writer(fig, path, **kwargs):
        fig.canvas.draw()
        for i in range(3):
            upper, lower = fig.axes[3*i:3*i+2]
            box = upper.get_window_extent()
            assert box.width == pytest.approx(box.height)
            assert upper.get_position().width == pytest.approx(lower.get_position().width)
            # Only in-window density cells are counted; errors retain all pairs.
            assert upper.collections[0].get_array().sum() == (3, 1, 1)[i]
            assert lower.get_xlim() == upper.get_xlim()
            assert lower.get_ylabel() in (r"$\Delta q$", r"$\Delta\gamma'$", r"Axial $\Delta$PA [deg]")
        densities = [fig.axes[3*i].collections[0] for i in range(3)]
        assert all(artist.get_clim() == densities[0].get_clim() for artist in densities)
        captured['written'] = True
        return str(path), str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod, 'save_analytic_figure', writer)
    mod._plot_mass_scalar_recovery(tmp_path/'mass.png',
        gt_q=[.6,.9,.7], rec_q=[.7,.95,.8], gt_gamma=[1.8,2.,2.2], rec_gamma=[.4,2.1,3.6],
        gt_pa=[179.,1.,45.], rec_pa=[1.,179.,46.], gt_q_for_pa=[.6,.9,.7], pa_error=[2.,-2.,1.])
    assert captured['written']


def test_fidelity_has_square_panels_shared_fidelity_range_and_complete_pair_counts(monkeypatch, tmp_path):
    import utils.mock_evaluation_report as mod
    def writer(fig, path, **kwargs):
        fig.canvas.draw()
        axes = fig.axes[:3]
        for ax, n in zip(axes, (4, 4, 3)):
            box = ax.get_window_extent()
            assert box.width == pytest.approx(box.height)
            assert ax.collections[0].get_array().sum() == n
            assert not any('Outside' in text.get_text() for text in ax.texts)
        assert axes[0].get_xlim() == pytest.approx(axes[0].get_ylim())
        assert axes[1].get_ylim() == pytest.approx(axes[2].get_ylim())
        assert all(ax.collections[0].get_clim() == axes[0].collections[0].get_clim() for ax in axes)
        assert sum('Outside view' in text.get_text() for text in fig.texts) == 3
        return str(path), str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod, 'save_analytic_figure', writer)
    mod._plot_measurement_plane_fidelity(dict(sample_ids=np.arange(5), recovery_gt_eligible=[1]*5,
        deflected_source_arc_flux_gt=[1,2,3,4,0], deflected_source_arc_flux_selected=[1.1,2.2,3.3,1e5,2],
        deflected_source_arc_normalized_l1_error_selected=[.1,.2,.3,1e3,np.nan],
        chi2_norm_selected=[1,2,np.nan,3,4]), tmp_path/'fidelity.png')


def test_sensitivity_points_are_observed_fractions_with_original_wilson_bounds():
    from utils.mock_evaluation_report import _plot_measurement_sensitivity_curve, _wilson_interval
    fig, ax = plt.subplots()
    _plot_measurement_sensitivity_curve(ax, np.repeat([0,0,1,1], 30), np.ones(120, dtype=bool),
        np.repeat([1,1,0,1], 30).astype(bool), np.repeat([1,0,1,1], 30).astype(bool),
        xlabel='GT', title='Sensitivity', n_bins=2)
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [1., .5])
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), [1., .5])
    # Only the plotted point changes; the interval vertices still match Wilson.
    for band, k, n in zip(ax.collections, ([60,30], [30,30]), ([60,60], [30,60])):
        _, lo, hi = _wilson_interval(np.asarray(k), np.asarray(n))
        shown = band.get_paths()[0].vertices[:, 1]
        for bound in np.r_[lo,hi]:
            assert np.any(np.isclose(shown, bound))
    plt.close(fig)


@pytest.mark.parametrize('gt,errors', [([], []), ([1.], [.2]), ([1.]*5, [.1]*5)])
def test_conditional_bias_handles_empty_and_sparse_samples_without_inventing_bins(gt, errors):
    from utils.mock_reporting_plotting import plot_conditional_error
    fig, ax = plt.subplots()
    plot_conditional_error(ax, gt, errors, xlabel='GT', ylabel='Error', title='Bias')
    assert np.isfinite(ax.get_xlim()).all() and np.isfinite(ax.get_ylim()).all()
    plt.close(fig)


@pytest.mark.parametrize('empty', [False, True])
def test_count_histogram_and_cdf_share_complete_cohort(monkeypatch, tmp_path, empty):
    import utils.mock_evaluation_report as mod
    codes = np.array([[7, 6, 4, 0], [7, 4, 4, 0], [7, 0, 0, 0]])
    assess = np.full_like(codes, not empty, dtype=bool)
    metrics = dict(er_recovery_pass_runs=(codes & 4) != 0,
                   source_r50_recovery_pass_runs=(codes & 2) != 0,
                   source_fragmentation_recovery_pass_runs=(codes & 1) != 0,
                   er_evaluable_runs=assess, source_r50_evaluable_runs=assess,
                   source_fragmentation_evaluable_runs=assess)
    captured = {}
    def writer(fig, path, **kwargs):
        if path.name == 'hist.png':
            captured['frequencies'] = np.asarray([ax.containers[0].datavalues for ax in fig.axes])
            np.testing.assert_array_equal(captured['frequencies'].sum(axis=1), [0 if empty else 4]*3)
        elif not empty:
            actual = np.asarray([line.get_ydata() for line in fig.axes[0].lines])
            np.testing.assert_allclose(actual, captured['frequencies'].cumsum(axis=1)/4)
            np.testing.assert_array_equal(actual[:, -1], [1, 1, 1])
        assert not any('assessable' in text.get_text().lower() for text in fig.texts)
        return str(path), str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod, 'save_analytic_figure', writer)
    mod._save_recovery_count_distributions(metrics, tmp_path/'hist.png')
    mod._save_recovery_count_cdf(metrics, tmp_path/'cdf.png')


def test_postpsf_peak_contrast_uses_saved_component_peaks_not_intrinsic_or_arc_flux():
    payload = _fixture(batch=3)
    metrics = compute_mock_evaluation_metrics(**payload)
    src = payload['gt_y_source_only']
    lens = payload['gt_y']-src
    expected = np.log10(src.flatten(1).amax(1).numpy()/lens.flatten(1).amax(1).numpy())
    key = 'peak_contrast_gt_log10_postpsf_source_over_lens'
    np.testing.assert_allclose(metrics[key], expected)
    payload['gt_source'] *= 2
    changed = compute_mock_evaluation_metrics(**payload)
    np.testing.assert_allclose(changed[key], expected)
    payload['gt_y_source_only'] = None
    assert compute_mock_evaluation_metrics(**payload)[key] is None


def test_fixed_window_overflow_preserves_statistics_and_audits_tails():
    from utils.mock_reporting_plotting import plot_error_histogram
    fig, ax = plt.subplots()
    data = np.array([-100., 0., 1., 100.])
    returned = plot_error_histogram(ax, data, xlabel='Percent', extent=(-20, 20), allow_overflow=True)
    np.testing.assert_array_equal(returned, data)
    assert ax.patches[0].get_data().values.sum() == 2
    assert not any('outside' in text.get_text().lower() for text in ax.texts)
    from utils.mock_reporting_plotting import view_counts
    assert view_counts(returned, (-20, 20)) == dict(finite=4, below=1, above=1, in_view=2)
    medians = [line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == '--']
    assert medians == [np.median(data)]
    plt.close(fig)


def test_sparse_bin_estimates_are_retained_and_dimmed_without_filtering_outliers():
    from utils.mock_reporting_plotting import plot_conditional_error, draw_recovery_density
    gt = np.repeat([.1, .3, .5], [30, 2, 30])
    errors = np.r_[np.zeros(30), [.2, .2], np.ones(30)*80]
    edges = [0, .2, .4, .6]
    fig, axes = plt.subplots(1, 2)
    centers, median, low, high = plot_conditional_error(axes[0], gt, errors,
        xlabel='GT', ylabel='Error [%]', title='', bin_edges=edges, ylim=(-50, 50))
    assert median[1] == .2 and median[2] == 80
    assert axes[0].lines[0].get_ydata()[1] == .2
    assert axes[0]._gt_bin_support["regions"] == [[.2, .4]]
    draw_recovery_density(fig=fig, ax=axes[1], cax=None, gt=gt, rec=gt*(1+errors/100),
        xlabel='GT', ylabel='Rec', title='', bounds=(0, .6), bin_edges=edges)
    median_line = next(line for line in axes[1].lines if line.get_label() == 'Median')
    assert median_line.get_path_effects() == []
    assert np.isfinite(median_line.get_ydata()[1])
    assert axes[1]._gt_bin_support == axes[0]._gt_bin_support
    plt.close(fig)



def test_saved_metrics_replot_rejects_in_place_and_incompatible_scalars(tmp_path):
    import json
    from utils.mock_evaluation_report import replot_saved_mock_evaluation
    source = tmp_path/'source'
    (source/'report').mkdir(parents=True)
    with pytest.raises(ValueError, match='outside the input tree'):
        replot_saved_mock_evaluation(input_root=source, output_root=source)
    (source/'report/mock_population_summary.json').write_text(json.dumps(
        dict(scalar_measurement_version='historical-incompatible')))
    with pytest.raises(ValueError, match='regenerate both GT and reconstruction'):
        replot_saved_mock_evaluation(input_root=source, output_root=tmp_path/'output')
    assert not (tmp_path/'output').exists()


def test_main_and_standalone_radius_trends_share_density_robustness_and_count_bins():
    from utils.mock_evaluation_report import _recovery_column_specifications, _draw_recovery_distribution_column, plot_recovery_difficulty_axis
    from utils.mock_reporting_plotting import RADIUS_DISPLAY
    m = _tile_metrics(compute_mock_evaluation_metrics(**_fixture()), target=120)
    for spec in _recovery_column_specifications(m):
        # Real populated/sparse bins; differences in cohort eligibility remain explicit.
        coordinate = 'er_gt' if spec['name'].startswith('er_') else 'source_r50_gt'
        m[coordinate] = np.linspace(*spec['display']['bounds'], 120)
        spec['gt'] = m[coordinate]
        fig = plt.figure(figsize=(7.2, 5.8))
        upper, lower = _draw_recovery_distribution_column(fig, spec, left=.08, width=.355)
        counts = fig.axes[-1].patches[0].get_data()
        fig2, axis = plt.subplots()
        plot_recovery_difficulty_axis(axis, m[coordinate], m, xlabel='GT', title='', display=spec['display'])
        robustness_counts = fig2.axes[-1].patches[0].get_data()
        np.testing.assert_array_equal(counts.edges, spec['display']['edges'])
        np.testing.assert_array_equal(robustness_counts.edges, counts.edges)
        np.testing.assert_allclose(lower.lines[0].get_xdata(), (counts.edges[:-1]+counts.edges[1:])/2)
        density_median = next(line for line in upper.lines if line.get_label() == 'Median')
        np.testing.assert_array_equal(density_median.get_xdata(), lower.lines[0].get_xdata())
        assert upper.get_xlim() == lower.get_xlim() == axis.get_xlim()
        np.testing.assert_array_equal(upper.get_xticks(), lower.get_xticks())
        np.testing.assert_array_equal(lower.get_xticks(), axis.get_xticks())
        assert fig.axes[-1].get_ylabel() == fig2.axes[-1].get_ylabel()
        assert fig.axes[-1].get_yticklabels()[0].get_fontsize() == fig2.axes[-1].get_yticklabels()[0].get_fontsize()
        assert not any('outside' in text.get_text().lower() or text.get_text().startswith('N=')
                       for ax in (*fig.axes, *fig2.axes) for text in ax.texts)
        plt.close(fig); plt.close(fig2)


def test_mass_views_share_gt_windows_and_keep_outlier_audit(monkeypatch, tmp_path):
    import utils.mock_lens_scalar_evaluation as mod
    parameters = dict(gt_q=[.5,.7,.9], rec_q=[.2,.75,1.],
        gt_gamma=[1.8,2.,2.2], rec_gamma=[.4,2.1,3.6],
        gt_pa=[179.,1.,45.], rec_pa=[1.,179.,46.], gt_q_for_pa=[.6,.6,.7], pa_error=[2.,-2.,1.])
    captured = {}
    def writer(fig, path, **kwargs):
        axes = [fig.axes[i] for i in (0,3,6)] if path.name == 'calibration.png' else fig.axes[:3]
        captured[path.name] = [ax.get_xlim() for ax in axes]
        assert not any('outside' in text.get_text().lower() for ax in fig.axes for text in ax.texts)
        return str(path), str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod, 'save_analytic_figure', writer)
    mod._plot_mass_scalar_recovery(tmp_path/'calibration.png', **parameters)
    mod._plot_mass_conditional_errors(tmp_path/'bias.png', **parameters)
    np.testing.assert_allclose(captured['calibration.png'], captured['bias.png'])
    audit = mod._mass_display_audit(**parameters)
    assert audit['Density slope']['reconstruction']['below'] == 1
    assert audit['Density slope']['reconstruction']['above'] == 1
    assert audit['Position angle']['reconstruction']['above'] == 1
    assert audit['Position angle']['reconstruction']['below'] == 1
    assert audit['Position angle']['error']['finite'] == 3


def test_radial_mass_trend_retains_gaps_and_uses_population_scatter_legend(monkeypatch, tmp_path):
    import utils.mock_lens_scalar_evaluation as mod
    radius = np.arange(5.)+.2
    values = np.zeros((40,5)); values[1:,2] = np.nan
    def writer(fig, path, **kwargs):
        for ax in fig.axes:
            assert np.isnan(ax.lines[0].get_ydata()[2])
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), radius)
            assert len(ax.collections[0].get_paths()) == 2  # Shading never bridges the gap.
        return str(path), str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod, 'save_analytic_figure', writer)
    mod._plot_radial_mass_structure(tmp_path/'radial.png', radius, values, values, values)


def test_mass_error_figure_combines_focused_and_full_tails_without_discarding_errors(monkeypatch, tmp_path):
    import utils.mock_lens_scalar_evaluation as mod
    values = ([-.5, -.01, .02, .5], [-1., 0., 1.], [-89., 0., 89.])
    def writer(fig, path, **kwargs):
        assert len(fig.axes) == 6
        for i, data in enumerate(values):
            focused, full = fig.axes[i], fig.axes[i+3]
            assert focused.patches[0].get_data().values.sum() == (2,1,1)[i]
            assert full.patches[0].get_data().values.sum() == len(data)
            assert full.get_xlim()[0] <= min(data) <= max(data) <= full.get_xlim()[1]
        return str(path), str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod, 'save_analytic_figure', writer)
    mod._plot_mass_error_distributions(tmp_path/'errors.png', *values)


def test_nonuniform_hlr_grid_keeps_data_and_empty_tail_gaps():
    from utils.mock_reporting_plotting import RADIUS_DISPLAY, MINIMUM_BIN_SYSTEMS, binned_percentiles
    edges = RADIUS_DISPLAY['hlr']['edges']
    # Preserve the existing unequal-width GT grid and its empty final bin.
    x = np.r_[np.full(18,.46), np.full(17,.49)]
    y = np.arange(len(x), dtype=float)
    centers, median, low, high = binned_percentiles(x, y, edges=edges)
    assert np.count_nonzero(np.isfinite(median)) == 1
    assert median[-2] == np.median(y)
    assert np.isnan(median[-1])  # Empty final bin remains a gap.
    assert len(x) >= MINIMUM_BIN_SYSTEMS
    assert RADIUS_DISPLAY['hlr']['bounds'][1] == edges[-1] == .55


def test_magnification_density_bias_and_counts_use_one_saved_coordinate_grid(monkeypatch, tmp_path):
    import utils.mock_evaluation_report as mod
    x = np.linspace(.5,20.,300)
    metrics = dict(effective_fov_magnification_gt=x, effective_fov_magnification_selected=x*1.1,
                   magnification_selected_evaluable=np.ones(len(x), dtype=bool))
    captured = {}
    def writer(fig, path, **kwargs):
        if path.name == 'density.png':
            ax = fig.axes[0]
            line = next(line for line in ax.lines if line.get_label() == 'Median')
            captured['x'] = line.get_xdata(); captured['lim'] = ax.get_xlim()
        else:
            np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), captured['x'])
            assert fig.axes[0].get_xlim() == captured['lim']
            assert fig.axes[1].patches[0].get_data().values.sum() == len(x)
        return str(path), str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod, 'save_analytic_figure', writer)
    mod._save_magnification_recovery(metrics, tmp_path/'density.png')
    mod._save_magnification_bias(metrics, tmp_path/'bias.png')


def test_numeric_ticks_cannot_expand_shared_explicit_scientific_windows():
    from utils.mock_reporting_plotting import apply_display_axis, set_numeric_x_axis
    fig, (upper, lower) = plt.subplots(2,1,sharex=True)
    # set_xticks normally expands view limits to include -0.1 and 0.6.
    spec = dict(bounds=(0.,.55), ticks=[-.1,0.,.1,.2,.3,.4,.5,.6])
    apply_display_axis(upper, spec, both=True)
    set_numeric_x_axis(lower, bounds=spec['bounds'], ticks=spec['ticks'])
    assert upper.get_xlim() == lower.get_xlim() == (0.,.55)
    assert upper.get_ylim() == (0.,.55)
    np.testing.assert_allclose(lower.get_xticks(), [0.,.1,.2,.3,.4,.5])
    # The last regular tick need not be forced onto the padded frame edge.
    assert lower.get_xticks()[-1] < lower.get_xlim()[1]
    plt.close(fig)


def test_nonnegative_diagnostics_and_histograms_have_explicit_numeric_domains():
    from utils.mock_evaluation_report import plot_repeatability_axis, plot_chi2_axis, _plot_binary_fraction_hist
    fig, axes = plt.subplots(1,3)
    plot_repeatability_axis(axes[0], dict(er_run_relative_std=[0.,.1,.5], source_r50_run_relative_std=[.2,.3,.4]))
    plot_chi2_axis(axes[1], dict(base_gt_eligible=[True,True], chi2_norm_all=[[.5,2.]], chi2_norm_selected=[.5,2.]))
    _plot_binary_fraction_hist(axes[2], (([-.4,0.,.2], 'A'), ([.1], 'B')), bins=np.linspace(-.5,.5,6), xlabel='Error', title='')
    assert axes[0].get_xlim()[0] == axes[1].get_xlim()[0] == 0.
    assert axes[0].get_xlim()[1] >= .5
    assert axes[2].get_xlim() == (-.5,.5)
    # Explicit histogram domain does not recode or discard in-window counts.
    assert axes[1].patches[0].get_data().values.sum() == 2
    plt.close(fig)


@pytest.mark.parametrize('counts,regions,boundaries', [
    ([30,30,30], [], []),
    ([2,30,30], [[0.,1.]], [1.]),
    ([30,30,2], [[2.,3.]], [2.]),
    ([2,30,2], [[0.,1.],[2.,3.]], [1.,2.]),
    ([30,2,30], [[1.,2.]], [1.,2.]),
    ([0,30,0], [], []),
    ([2,2,2], [[0.,3.]], []),
])
def test_gt_bin_support_handles_both_tails_gaps_and_empty_padding(counts,regions,boundaries):
    from utils.mock_reporting_plotting import gt_bin_support
    x=np.repeat([.5,1.5,2.5],counts)
    info=gt_bin_support(x,np.arange(4.))
    assert info['regions']==regions and info['boundaries']==boundaries
    assert info['counts']==counts and info['systems']==sum(counts)
    assert info['minimum_count']==30


def test_gt_bin_support_uses_one_percent_of_distinct_finite_cohort():
    from utils.mock_reporting_plotting import gt_bin_support
    x=np.r_[np.full(49,.5),np.full(4901,1.5),np.full(50,2.5),np.nan]
    info=gt_bin_support(x,[0,1,2,3])
    assert info['minimum_count']==50 and info['systems']==5000
    assert info['regions']==[[0.,1.]] and info['boundaries']==[1.]


def test_recovery_overview_hlr_left_and_er_right_and_explicit_pass_labels(monkeypatch,tmp_path):
    import utils.mock_evaluation_report as mod
    captured={}
    def writer(fig,path,**kwargs):
        if path.name=='overview.png':
            captured['titles']=[ax.get_title() for ax in fig.axes if ax.get_title() and ax.get_title() != 'Count']
        else:
            assert [line.get_label() for line in fig.axes[0].lines]==list(mod.RELIABILITY_LABELS)
            assert all(label.startswith('Pass ') for label in mod.RELIABILITY_LABELS)
        return str(path),str(path.with_suffix('.pdf'))
    monkeypatch.setattr(mod,'save_analytic_figure',writer)
    m=_tile_metrics(compute_mock_evaluation_metrics(**_fixture()),target=120)
    mod._save_recovery_overview(m,tmp_path/'overview.png')
    mod._save_recovery_reliability(m,tmp_path/'reliability.png')
    assert captured['titles']==['Source half-light radius','Einstein radius']


def test_default_gt_percentiles_keep_empty_gaps_and_include_last_edge():
    centers, median, low, high = binned_percentiles([0., 2.], [3., 9.], edges=[0.,1.,2.])
    np.testing.assert_array_equal(median, [3.,9.])
    centers, median, low, high = binned_percentiles([.5, 2.5], [3.,9.], edges=[0.,1.,2.,3.])
    assert np.isnan(median[1]) and np.isnan(low[1]) and np.isnan(high[1])
    assert median[0]==3. and median[2]==9.
