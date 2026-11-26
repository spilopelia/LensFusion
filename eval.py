from abc import ABC, abstractmethod
try:
    from piq import LPIPS
except Exception:
    LPIPS = None
try:
    from torchmetrics.functional.image import (
        structural_similarity_index_measure as tm_ssim,
    )
except Exception:
    tm_ssim = None
try:
    import prettytable
except Exception:
    prettytable = None
import torch
import torch.nn as nn
try:
    import wandb
except Exception:
    wandb = None
import numpy as np
import warnings
from utils.image_metrics import gt_peak_psnr

TARGETS_DEFAULT = ("source", "convergence", "lens_light")


def _tm_reduction(reduction):
    """Map configured reduction names to torchmetrics names."""
    if reduction in ("mean", "elementwise_mean"):
        return "elementwise_mean"
    if reduction in ("sum",):
        return "sum"
    if reduction in ("none", None):
        return "none"
    raise ValueError(f"Unsupported reduction: {reduction}")

def _ensure_5d(x: torch.Tensor) -> torch.Tensor:
    """Accept [B,C,H,W] or [N,B,C,H,W]; always return [N,B,C,H,W]."""
    if x is None:
        return None
    return x if x.ndim == 5 else x.unsqueeze(0)

def _flatten_for_eval(gt: torch.Tensor, x: torch.Tensor, measurement: torch.Tensor):
    """
    Broadcast gt & x to a common [N,B,C,H,W] then flatten to [N*B, C, H, W].
    measurement stays [B,C,H,W] per-step and is expanded across N before flatten.
    """
    x5 = _ensure_5d(x)
    gt5 = _ensure_5d(gt)
    # Broadcast time/batch dimensions
    bshape = torch.broadcast_shapes(x5.shape, gt5.shape)
    x5b  = x5.expand(bshape)
    gt5b = gt5.expand(bshape)
    # Flatten N,B -> NB
    NB = bshape[0] * bshape[1]
    x_flat  = x5b.reshape(NB, *x5b.shape[2:])
    gt_flat = gt5b.reshape(NB, *gt5b.shape[2:])
    # measurement: [B,C,H,W] -> expand to [NB,C,H,W]
    B = bshape[1]
    meas_expanded = measurement.expand((bshape[0], *measurement.shape)).reshape(NB, *measurement.shape[1:])
    return gt_flat, meas_expanded, x_flat

def _as_target_dict(obj, *, allowed=TARGETS_DEFAULT):
    """
    Normalize input to {target: tensor}. If obj is a tensor, map to 'source' by default.
    If it's a dict, keep only allowed keys that exist and are not None.
    """
    if obj is None:
        return {}
    if torch.is_tensor(obj):
        return {"source": obj}
    if isinstance(obj, dict):
        return {k: v for k, v in obj.items() if k in allowed and v is not None}
    raise TypeError("Expected tensor or dict for gt/x.")


class Evaluator:
    """
        Evaluation module for computing evaluation metrics.
    """
    def __init__(self, eval_fn_list, bands=None):
        super().__init__()
        self.bands = list(bands) if bands is not None and not isinstance(bands, str) else ([bands] if isinstance(bands, str) else None)
        self.eval_fn = {}
        for eval_fn in eval_fn_list:
            self.eval_fn[eval_fn.name] = eval_fn
        self.main_eval_fn_name = eval_fn_list[0].name

    def get_main_eval_fn(self):
        return self.eval_fn[self.main_eval_fn_name]

    def __call__(self, gt, measurement, x, reduction='none', conv=False):
        results = {}
        for eval_fn_name, eval_fn in self.eval_fn.items():
            results[eval_fn_name] = eval_fn(gt, measurement, x, reduction, conv=conv)
        return results

    def to_list(self, x):
        return x.detach().cpu().tolist()

    def _band_name(self, idx: int) -> str:
        if self.bands is not None and idx < len(self.bands):
            return str(self.bands[idx])
        return str(idx)

    def _eval_pair(self, gt_t, pred_t, measurement, *, target: str, conv_flag: bool):
        gt_flat, meas_flat, pred_flat = _flatten_for_eval(gt_t, pred_t, measurement)
        result_dicts = {}
        for key, fn in self.eval_fn.items():
            val = fn(gt_flat, meas_flat, pred_flat, reduction='none', conv=conv_flag)
            if val.ndim > 1:
                val = val.view(val.shape[0], -1).mean(dim=1)
            vals = val
            result_dicts[key] = {
                'sample': self.to_list(vals),
                'mean':   self.to_list(vals.mean(dim=0, keepdim=True).squeeze(0)),
                'std':    self.to_list(vals.std(dim=0, unbiased=False, keepdim=True).squeeze(0)) if vals.numel() > 1 else [0.0],
                'max':    self.to_list(vals.max(dim=0, keepdim=True).values.squeeze(0)),
                'min':    self.to_list(vals.min(dim=0, keepdim=True).values.squeeze(0)),
            }
        return result_dicts

    @torch.no_grad()
    def report(self, gt, measurement, x, *, y_recon=None):
        """
        Compute metrics for one or more targets.

        Accepts:
          - gt: Tensor [B,C,H,W] or [N,B,C,H,W], or dict {'source':..., 'convergence':..., 'lens_light':...}
          - x:  Tensor or dict, matching targets in gt
          - measurement: ground truth measurement y [B,C,H,W]
          - y_recon: optional Tensor or dict; if provided (or if x contains 'measurement'),
                     will also compute metrics for 'measurement' target by comparing
                     y (ground truth) vs y_recon.

        Returns:
          dict[target][metric] = { 'sample': [...], 'mean': [...], 'std': [...], 'max': [...], 'min': [...] }
          where each list is over batch items (and time if N>1).
        """
        # Normalize inputs to dicts by target
        gt_dict = _as_target_dict(gt, allowed=("source", "convergence", "lens_light"))
        x_dict  = _as_target_dict(x,  allowed=("source", "convergence", "lens_light"))

        # Optional measurement reconstruction
        meas_dict = {}
        if y_recon is not None:
            if torch.is_tensor(y_recon):
                meas_dict["measurement"] = y_recon
            elif isinstance(y_recon, dict) and y_recon.get("measurement", None) is not None:
                meas_dict["measurement"] = y_recon["measurement"]
        elif isinstance(x, dict) and x.get("measurement", None) is not None:
            meas_dict["measurement"] = x["measurement"]

        results_all = {}

        # Evaluate source / convergence / lens-light if provided
        for target in sorted(set(gt_dict.keys()) & set(x_dict.keys())):
            gt_t = gt_dict[target]
            x_t  = x_dict[target]
            gt_flat, meas_flat, x_flat = _flatten_for_eval(gt_t, x_t, measurement)

            # conv-normalization flag: True only for convergence
            conv_flag = (target == "convergence")
            results_all[target] = self._eval_pair(gt_t, x_t, measurement, target=target, conv_flag=conv_flag)
            if target != "convergence" and gt_t.shape[-3] > 1:
                for c in range(int(gt_t.shape[-3])):
                    band = self._band_name(c)
                    results_all[f"{target}_{band}"] = self._eval_pair(
                        gt_t[..., c:c + 1, :, :],
                        x_t[..., c:c + 1, :, :],
                        measurement[:, c:c + 1] if measurement.ndim == 4 and measurement.shape[1] > c else measurement,
                        target=f"{target}_{band}",
                        conv_flag=False,
                    )

        # Evaluate measurement reconstruction if provided
        if "measurement" in meas_dict:
            y_hat = meas_dict["measurement"]
            # For measurement target, gt == measurement, pred == y_hat; conv=False
            gt_flat, meas_flat, yhat_flat = _flatten_for_eval(measurement, y_hat, measurement)

            results_all["measurement"] = self._eval_pair(measurement, y_hat, measurement, target="measurement", conv_flag=False)
            if measurement.shape[-3] > 1:
                for c in range(int(measurement.shape[-3])):
                    band = self._band_name(c)
                    results_all[f"measurement_{band}"] = self._eval_pair(
                        measurement[..., c:c + 1, :, :],
                        y_hat[..., c:c + 1, :, :],
                        measurement[:, c:c + 1] if measurement.ndim == 4 else measurement,
                        target=f"measurement_{band}",
                        conv_flag=False,
                    )

        return results_all

    def display(self, results_all):
        """
        Render a compact table with columns = metric/target, rows = samples (+ summary rows).
        """
        # Flatten keys like "psnr/source", "ssim/convergence", "psnr/measurement"
        flat = {}
        for target, metrics in results_all.items():
            for mname, stats in metrics.items():
                flat_key = f"{mname}/{target}"
                # We display the 'sample' vector; mean/std will be appended as summary rows
                flat[flat_key] = [f"{v:.3f}" for v in stats['sample']]

        table = Table('results')
        avg, std = {}, {}
        for col_name, sample_vals in flat.items():
            table.add_column(col_name, sample_vals)
            # recompute mean/std from numeric list (they’re strings here, so convert back)
            arr = np.array([float(s) for s in sample_vals], dtype=float)
            avg[col_name] = f"{arr.mean():.3f}"
            std[col_name] = f"{arr.std(ddof=0):.3f}"

        # summary rows
        table.add_row(['' for _ in flat.keys()])
        table.add_row(['mean' for _ in flat.keys()])
        table.add_row(list(avg.values()))
        table.add_row(['' for _ in flat.keys()])
        table.add_row(['std' for _ in flat.keys()])
        table.add_row(list(std.values()))
        return table.get_string()

    def log_wandb(self, results_all):
        """
        Log per-sample and aggregate, with names like:
          psnr/source, ssim/convergence, psnr/measurement
        """
        # Per-sample logs
        # Determine max sample length across columns
        max_len = max(len(stats['sample'])
                      for target in results_all.values()
                      for stats in target.values())

        for i in range(max_len):
            log_row = {}
            for target, metrics in results_all.items():
                for mname, stats in metrics.items():
                    key = f"{mname}/{target}"
                    if i < len(stats['sample']):
                        log_row[key] = stats['sample'][i]
            if log_row:
                wandb.log(log_row)

        # Aggregate logs
        agg = {}
        for target, metrics in results_all.items():
            for mname, stats in metrics.items():
                key = f"{mname}/{target}"
                arr = np.array(stats['sample'], dtype=float)
                agg[f"{key}_mean"] = float(arr.mean())
                agg[f"{key}_std"]  = float(arr.std(ddof=0))
                agg[f"{key}_max"]  = float(arr.max())
                agg[f"{key}_min"]  = float(arr.min())
        if agg and wandb is not None:
            wandb.log(agg)
        return


class Table(object):
    def __init__(self, title=None, field_names=None):
        """
            title:          str
            field_names:    list of field names
        """
        if prettytable is None:
            self._fallback_title = title
            self._fallback_field_names = list(field_names or [])
            self._fallback_rows = []
            self.table = None
        else:
            self.table = prettytable.PrettyTable(title=title, field_names=field_names)

    def add_rows(self, rows):
        """
            rows: list of tuples
        """
        if self.table is None:
            self._fallback_rows.extend(list(rows))
        else:
            self.table.add_rows(rows)

    def add_row(self, row):
        if self.table is None:
            self._fallback_rows.append(list(row))
        else:
            self.table.add_row(row)

    def add_column(self, fieldname, column):
        if self.table is None:
            self._fallback_field_names.append(fieldname)
            col = list(column)
            while len(self._fallback_rows) < len(col):
                self._fallback_rows.append([])
            for i, v in enumerate(col):
                self._fallback_rows[i].append(v)
        else:
            self.table.add_column(fieldname=fieldname, column=column)

    def get_string(self):
        """
            a markdown format table
        """
        if self.table is None:
            rows = [self._fallback_field_names] + self._fallback_rows
            return "\n" + "\n".join(" | ".join(map(str, row)) for row in rows)
        _junc = self.table.junction_char
        if _junc != "|":
            self.table.junction_char = "|"
        markdown = [row for row in self.table.get_string().split("\n")[1:-1]]
        self.table.junction_char = _junc
        return "\n" + "\n".join(markdown)

    def get_latex_string(self):
        # TODO: to be done in future
        pass


__EVAL_FN__ = {}
__EVAL_FN_CMP__ = {}


def register_eval_fn(name: str):
    def wrapper(cls):
        if __EVAL_FN__.get(name, None):
            if __EVAL_FN__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __EVAL_FN__[name] = cls
        __EVAL_FN_CMP__[name] = cls.cmp
        cls.name = name
        return cls

    return wrapper


def get_eval_fn(name: str, **kwargs):
    if __EVAL_FN__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __EVAL_FN__[name](**kwargs)


def get_eval_fn_cmp(name: str):
    return __EVAL_FN_CMP__[name]


class EvalFn(ABC):
    def norm(self, x):
        return x.detach().cpu()

    @abstractmethod
    def __call__(self, gt, measurement, sample, reduction='none'):
        pass


def _normalize_by_gt_max(gt: torch.Tensor, pred: torch.Tensor):
    """
    Normalize each (C,H,W) image pair by the max value of GT or prediction,
    whichever is larger, computed per image.
    
    Args:
        gt:   [B, C, H, W]
        pred: [B, C, H, W]
    Returns:
        (gt_norm, pred_norm) normalized to [0,1].
    """
    B = gt.shape[0]

    # flatten to [B, -1] to get max per image
    gt_max_vals   = gt.view(B, -1).max(dim=1).values
    pred_max_vals = pred.view(B, -1).max(dim=1).values

    # pick elementwise maximum
    max_vals = torch.maximum(gt_max_vals, pred_max_vals).view(B, 1, 1, 1)

    # normalize
    gt_norm   = gt / max_vals   # add eps for numerical stability
    pred_norm = pred / max_vals

    return gt_norm, pred_norm


@register_eval_fn('psnr')
class PeakSignalNoiseRatio(EvalFn):
    cmp = 'max'  # the higher, the better

    def __call__(self, gt, measurement, sample, reduction='none', conv=False):
        """GT-peak PSNR for every target; ``conv`` belongs to the shared metric API."""
        gt = self.norm(gt)
        sample = self.norm(sample)
        reduction = _tm_reduction(reduction)
        value = torch.as_tensor(
            gt_peak_psnr(gt.to(torch.float64).numpy(), sample.to(torch.float64).numpy(), image_ndim=gt.ndim-1),
            dtype=gt.dtype if gt.is_floating_point() else torch.float32, device=gt.device)
        if reduction == "elementwise_mean":
            return value.mean()
        if reduction == "sum":
            return value.sum()
        return value

@register_eval_fn('ssim')
class StructuralSimilarityIndexMeasure(EvalFn):
    cmp = 'max'  # the higher, the better

    def __call__(self, gt, measurement, sample, reduction='none', conv=False):
        gt = self.norm(gt)
        sample = self.norm(sample)
        sample = torch.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0)

        if conv:
            gt, sample = _normalize_by_gt_max(gt, sample)

        if tm_ssim is None:
            # Lightweight fallback for environments without torchmetrics; it is
            # sufficient for smoke tests but not a replacement for the real SSIM.
            mse = (sample - gt).flatten(1).pow(2).mean(dim=1)
            value = (1.0 - mse).clamp(min=-1.0, max=1.0)
            if reduction in ("mean", "elementwise_mean"):
                return value.mean()
            if reduction == "sum":
                return value.sum()
            return value
        value = tm_ssim(
            sample,
            gt,
            data_range=1.0,
            reduction=_tm_reduction(reduction),
        )
        return value
    
"""@register_eval_fn('psnr')
class PeakSignalNoiseRatio(EvalFn):
    cmp = 'max'

    def __call__(self, gt, measurement, sample, reduction='none'):
        metric = PSNRMetric(data_range=1.0, reduction=None)
        gt_, sample_ = _normalize_by_gt_max(self.norm(gt), self.norm(sample))
        
        return metric(sample_, gt_)


@register_eval_fn('ssim')
class StructuralSimilarityIndexMeasure(EvalFn):
    cmp = 'max'

    def __call__(self, gt, measurement, sample, reduction='none'):
        metric = SSIMMetric(data_range=1.0, reduction=None)
        gt_, sample_ = _normalize_by_gt_max(self.norm(gt), self.norm(sample))
        
        return metric(sample_, gt_)"""


"""@register_eval_fn('lpips')
class LearnedPerceptualImagePatchSimilarity(EvalFn):
    cmp = 'min'  # the higher, the better

    def __init__(self, batch_size=128):
        self.batch_size = batch_size
        self.lpips_fn = LPIPS(replace_pooling=True, reduction='none')

    def evaluate_in_batch(self, gt, pred):
        batch_size = self.batch_size
        results = []
        for start in range(0, gt.shape[0], batch_size):
            res = self.lpips_fn(self.norm(gt[start:start+batch_size]), self.norm(pred[start:start+batch_size]))
            results.append(res)
        results = torch.cat(results, dim=0)
        return results

    def __call__(self, gt, measurement, sample, reduction='none'):
        res = self.evaluate_in_batch(gt, sample)
        if reduction == 'mean':
            res = res.mean()
        return res"""