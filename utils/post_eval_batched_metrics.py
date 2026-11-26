"""Bounded, restartable evaluation of run-major post-evaluation image metrics.

Each cache entry covers a contiguous subset of *systems*, with every run for
those systems.  The published result keeps the historical run-major flattening,
not chunk-major ordering.  No alternative PSNR/SSIM implementation is used.
"""

import torch

from utils.numerical_cache import cached_numeric_call
from utils.utils import apply_eval_mask


def _slice_systems(x, start, stop):
    if isinstance(x, dict):
        return {name: _slice_systems(val, start, stop) for name, val in x.items()}
    if x is None:
        return None
    if x.ndim == 5:
        return x[:, start:stop]
    return x[start:stop]


def _combined_report(parts, counts, num_runs):
    """Reassemble exactly the existing [run, system] metric sample layout."""
    result = {}
    if not parts:
        return result
    expected_targets = set(parts[0])
    for piece in parts:
        if set(piece) != expected_targets:
            raise ValueError("Inconsistent metric targets between post-evaluation chunks")
    for target in parts[0]:
        result[target] = {}
        metrics = set(parts[0][target])
        for piece in parts:
            if set(piece[target]) != metrics:
                raise ValueError(f"Inconsistent {target} metrics between chunks")
        for metric in parts[0][target]:
            blocks = []
            for piece, count in zip(parts, counts):
                samples = torch.as_tensor(piece[target][metric]['sample'])
                if samples.numel() != num_runs * count:
                    raise ValueError(f"Unexpected per-run {target}/{metric} metric length")
                blocks.append(samples.reshape(num_runs, count))
            vals = torch.cat(blocks, dim=1).reshape(-1)
            # The original Evaluator._eval_pair summaries are torch reductions
            # over this flattened vector, including unbiased=False for std.
            result[target][metric] = dict(
                sample=vals.tolist(),
                mean=vals.mean().item(),
                std=vals.std(unbiased=False).item() if vals.numel() > 1 else [0.0],
                max=vals.max().item(),
                min=vals.min().item(),
            )
    return result


def report_in_sample_chunks(cache, evaluator, *, settings, gt, measurement, x,
                            y_recon, eval_mask, chunk_size, sample_ids=None):
    """Evaluate and cache bounded batches, while retaining whole-population results.

    Re-running after an interruption reuses verified, completed chunk entries.
    All original evaluator formulas and pixel masks are used unchanged.
    """
    if y_recon.ndim != 5:
        raise ValueError('Expected run-major modelled images [R,B,C,H,W]')
    runs, systems = (int(y_recon.shape[0]), int(y_recon.shape[1]))
    if int(measurement.shape[0]) != systems:
        raise ValueError('Measurement and modelled-image system counts disagree')
    step = max(1, int(chunk_size))
    pieces, counts = [], []
    for start in range(0, systems, step):
        stop = min(start + step, systems)
        masked_measurement = apply_eval_mask(measurement[start:stop],
            None if eval_mask is None else eval_mask[start:stop])
        masked_prediction = apply_eval_mask(y_recon[:, start:stop],
            None if eval_mask is None else eval_mask[start:stop])
        chunk_settings = dict(settings, chunk_schema='run_major_system_batch_v1',
            first_system=start, num_runs=runs,
            sample_ids=None if sample_ids is None else [int(v) for v in sample_ids[start:stop]])
        parts = cached_numeric_call(cache, evaluator.report, settings=chunk_settings,
            gt=_slice_systems(gt, start, stop), measurement=masked_measurement,
            x=_slice_systems(x, start, stop), y_recon=masked_prediction)
        pieces.append(parts)
        counts.append(stop - start)
        if (stop == systems or len(pieces) % 10 == 0):
            print(f'[post_eval metrics] evaluated/cached {stop}/{systems} systems', flush=True)
    return _combined_report(pieces, counts, runs)
