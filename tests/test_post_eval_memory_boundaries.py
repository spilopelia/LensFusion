"""Small numerical equivalence and recovery checks for bounded mock evaluation."""
import hashlib

import numpy as np
import torch

from eval import Evaluator, get_eval_fn
from utils.measurement_metrics import measurement_chi2_batched, measurement_chi2_torch
from utils.numerical_cache import NumericalCache, _identity
from utils.post_eval_array_store import PostEvalArrayStore
from utils.post_eval_batched_metrics import report_in_sample_chunks
from utils.utils import apply_eval_mask
from utils.mock_evaluation_report import (
    _flux_sum_under_mask, _normalized_l1_image_error_under_mask,
    _integrated_positive_flux,
)


def test_cached_report_matches_full_run_major_order_and_reuses_completed_chunks(tmp_path):
    torch.manual_seed(52)
    n_runs, n_systems = 3, 7
    gt = torch.rand(n_systems, 1, 12, 12)
    src = torch.rand(n_runs, n_systems, 1, 12, 12)
    prediction = torch.rand(n_runs, n_systems, 1, 12, 12)
    measurement = torch.rand(n_systems, 1, 12, 12)
    mask = (torch.rand(n_systems, 1, 12, 12) > .3).float()
    evaluator = Evaluator([get_eval_fn('psnr'), get_eval_fn('ssim')], bands=['i'])
    expected = evaluator.report({'source':gt}, apply_eval_mask(measurement, mask),
        {'source':src}, y_recon=apply_eval_mask(prediction, mask))
    cache = NumericalCache(tmp_path, owners=('eval.py', 'utils/image_metrics.py'))
    kwargs = dict(settings={'test': 'bounded'}, gt={'source':gt}, measurement=measurement,
                  x={'source':src}, y_recon=prediction, eval_mask=mask,
                  chunk_size=3, sample_ids=list(range(10, 17)))
    for turn in range(2):
        result = report_in_sample_chunks(cache, evaluator, **kwargs)
        for target, metrics in expected.items():
            for name, entry in metrics.items():
                assert np.allclose(result[target][name]['sample'], entry['sample'],
                                   rtol=0, atol=0, equal_nan=True)
                for statistic in ('mean', 'std', 'max', 'min'):
                    assert np.allclose(result[target][name][statistic], entry[statistic],
                                       rtol=1.e-6, atol=1.e-6, equal_nan=True)
    assert cache.stages['report']['misses'] == 3
    assert cache.stages['report']['hits'] == 3


def test_chi2_batched_matches_original_invalid_pixel_and_mask_semantics():
    torch.manual_seed(23)
    pred = torch.randn(3, 7, 1, 8, 8)
    y = torch.randn(7, 1, 8, 8)
    sigma = torch.rand(7, 1, 8, 8) + 0.1
    mask = (torch.rand(7, 1, 8, 8) > 0.25).float()
    pred[1, 2, 0, 0, 0] = float('nan')
    sigma[4, 0, 2, 2] = 0
    expected = measurement_chi2_torch(pred, y, sigma, mask)
    result = measurement_chi2_batched(pred, y, sigma, mask, chunk_size=2)
    for a, b in zip(result, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def test_file_backed_aggregation_and_out_of_order_reassembly(tmp_path):
    torch.manual_seed(41)
    first = torch.rand(3, 2, 1, 7, 6)
    second = torch.rand(3, 3, 1, 7, 6)
    store = PostEvalArrayStore(tmp_path, enabled=True)
    merged = store.concatenate('source', [first, second], 1)
    assert (tmp_path/'source.npy').is_file()
    assert np.array_equal(merged.numpy(), np.load(tmp_path/'source.npy', mmap_mode='r'))
    torch.testing.assert_close(merged, torch.cat([first,second],dim=1), rtol=0, atol=0)
    order = np.array([3, 0, 4, 1, 2])
    sorted_ = store.reordered('source', merged, order, 1)
    torch.testing.assert_close(sorted_, torch.cat([first,second],dim=1)[:,order], rtol=0, atol=0)


def test_noncontiguous_cache_identity_has_same_bytes_as_contiguous():
    source = np.arange(120, dtype=np.float32).reshape(3, 5, 8)
    view = source[:, ::2]
    assert not view.flags.c_contiguous
    expected = hashlib.sha256(np.ascontiguousarray(view).tobytes()).hexdigest()
    assert _identity(view)['array_sha256'] == expected
    assert _identity(view) == _identity(np.ascontiguousarray(view))


def test_batched_mock_flux_helpers_match_whole_tensor_reference():
    torch.manual_seed(21)
    runs = torch.rand(3, 5, 1, 6, 6)
    gt = torch.rand(5, 1, 6, 6)
    arc = (torch.rand(5, 1, 6, 6) > 0.4)
    expected_flux = torch.where(arc[None], runs.clamp_min(0), 0).sum(dim=(2,3,4)).numpy()
    np.testing.assert_allclose(_flux_sum_under_mask(runs, arc), expected_flux, rtol=0, atol=0)
    err = torch.where(arc[None], torch.abs(runs-gt[None]), 0).sum(dim=(2,3,4))
    denom = torch.where(arc, torch.abs(gt), 0).sum(dim=(1,2,3))
    np.testing.assert_allclose(_normalized_l1_image_error_under_mask(runs, gt, arc),
                               (err/denom[None]).numpy(), rtol=1.e-6, atol=1.e-6)
    np.testing.assert_allclose(_integrated_positive_flux(runs, pixel_scale=.1),
                               runs.sum(dim=(2,3,4)).double().numpy() * .01,
                               rtol=1.e-6, atol=1.e-6)


def test_interrupted_metric_chunk_reuses_only_completed_entries(tmp_path, monkeypatch):
    import pytest
    gt = torch.ones((5, 1, 8, 8))
    pred = torch.ones((2, 5, 1, 8, 8))
    evaluator = Evaluator([get_eval_fn('psnr')], bands=['i'])
    cache = NumericalCache(tmp_path, owners=('eval.py', 'utils/image_metrics.py'))
    options = dict(settings={'id': 'resume'}, gt={'source': gt}, x={'source': pred},
                   measurement=gt, y_recon=pred, eval_mask=None,
                   chunk_size=2, sample_ids=[4, 3, 2, 1, 0])
    original = evaluator._eval_pair
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:  # First chunk fully committed, second interrupted.
            raise RuntimeError('simulated interruption')
        return original(*args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(evaluator, '_eval_pair', interrupted)
        with pytest.raises(RuntimeError, match='simulated interruption'):
            report_in_sample_chunks(cache, evaluator, **options)
    assert cache.stages['report']['misses'] == 1
    result = report_in_sample_chunks(cache, evaluator, **options)
    assert len(result['source']['psnr']['sample']) == 10
    assert cache.stages['report']['hits'] == 1
    assert cache.stages['report']['misses'] == 3
