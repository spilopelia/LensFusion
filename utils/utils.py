import torch
from torch.nn.functional import interpolate
from typing import Union, Sequence, Optional, Dict, Any, Tuple
import json
import os
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm, SymLogNorm
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, Image as PILImage
import numpy as np
import imageio
import math

from cores.trajectory import Trajectory
from utils.spatial import SpatialCrop, apply_spatial_crop, choose_interior_half_tick
from utils.plot_orientation import imshow_tensor
from utils.lensing_quantities import (
    einstein_radius_auto_center_yx,
    einstein_radius_hard,
    half_light_radius,
)
from utils.plot_style import cmap_for_quantity, positive_log_norm_from_max
from utils.publication_style import publication_context

# ================================================================
# Shared bundle / evaluation helpers
# ================================================================

def discover_bundle_files(root, pattern=None):
    """Discover bundle_*.pth files under a run root."""
    root = Path(root)

    if not pattern:
        for sub in ("bundle", "bundles", ""):
            base = (root / sub) if sub else root
            cands = sorted(base.glob("bundle_*.pth"))
            if cands:
                return [c for c in cands if c.is_file()]
        return []

    p = Path(pattern)
    if p.is_absolute():
        if p.exists() and p.is_file():
            return [p]
        return [c for c in sorted(p.parent.glob(p.name)) if c.is_file()]

    rp = root / p
    if rp.exists() and rp.is_file():
        return [rp]
    if rp.exists() and rp.is_dir():
        return [c for c in sorted(rp.glob("bundle_*.pth")) if c.is_file()]

    return [c for c in sorted(root.glob(pattern)) if c.is_file()]


def normalize_inference_mode_name(val):
    if val is None:
        return None
    mode = str(val).strip().lower()
    if mode in {"joint", "source_only", "lens_only"}:
        return mode
    raise ValueError(f"Unsupported inference mode: {val}; expected joint, source_only, or lens_only.")


def stack_sigma_blocks(sigmas):
    """Merge bundle sigma payloads into one object and flag per-sample tensors."""
    if not sigmas:
        return None, False
    s0 = sigmas[0]
    if s0 is None:
        return None, False

    if torch.is_tensor(s0):
        if s0.numel() > 1 and s0.dim() >= 3:
            try:
                merged = torch.cat([s for s in sigmas if torch.is_tensor(s)], dim=0)
                return merged, True
            except Exception:
                return s0, False
        return s0, False

    return float(s0), False


def strip_tensor_to_bhw(x):
    """Return a torch tensor shaped [B,H,W] or [R,B,H,W] with singleton channel removed."""
    if x is None:
        return None
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)

    if x.dim() == 5:
        if x.shape[2] != 1:
            raise ValueError(f"Expected channel=1 at dim=2 for 5D tensor, got {tuple(x.shape)}")
        return x[:, :, 0]
    if x.dim() == 4:
        if x.shape[1] != 1:
            raise ValueError(f"Expected channel=1 at dim=1 for 4D tensor, got {tuple(x.shape)}")
        return x[:, 0]
    if x.dim() == 3:
        return x
    raise ValueError(f"Unsupported tensor dim={x.dim()} shape={tuple(x.shape)}")


def apply_eval_mask(x, eval_mask):
    """Apply an observation-space validity mask to measurement-space tensors.

    Supports x shaped [B,C,H,W] or [R,B,C,H,W]. eval_mask may be [B,1,H,W], [B,H,W],
    [1,H,W], or [H,W]. Returns x unchanged when eval_mask is None.
    """
    if eval_mask is None or x is None:
        return x
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    mask = eval_mask if torch.is_tensor(eval_mask) else torch.as_tensor(eval_mask, dtype=x.dtype, device=x.device)
    mask = mask.to(dtype=x.dtype, device=x.device)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        if x.dim() == 4:
            if mask.shape[0] == x.shape[0]:
                mask = mask.unsqueeze(1)
            elif mask.shape[0] == x.shape[1]:
                mask = mask.unsqueeze(0)
            else:
                raise ValueError(f"Ambiguous 3D eval_mask shape {tuple(mask.shape)} for tensor {tuple(x.shape)}")
        else:
            mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError(f"Unsupported eval_mask shape {tuple(mask.shape)}")

    if x.dim() == 4:
        if mask.shape[0] == 1 and x.shape[0] > 1:
            mask = mask.expand(x.shape[0], -1, -1, -1)
        return x * mask
    if x.dim() == 5:
        if mask.shape[0] == 1 and x.shape[1] > 1:
            mask = mask.expand(x.shape[1], -1, -1, -1)
        return x * mask.unsqueeze(0)
    raise ValueError(f"Unsupported tensor shape for apply_eval_mask: {tuple(x.shape)}")


def write_ascii_table(headers, rows, out_path, fmts=None, sep=" | ", mode="w"):
    """Simple aligned ASCII table writer shared by post-eval scripts."""
    def _fmt_cell(x, spec):
        if spec is None:
            return str(x)
        return ("{:" + spec + "}").format(x)

    fmts = fmts or [None] * len(headers)
    str_rows = [
        [_fmt_cell(row[i], fmts[i] if i < len(fmts) else None) for i in range(len(headers))]
        for row in rows
    ]
    widths = [max(len(headers[i]), max((len(r[i]) for r in str_rows), default=0)) for i in range(len(headers))]

    def _justify(cells):
        return sep.join(cells[i].ljust(widths[i]) for i in range(len(cells)))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, mode) as f:
        f.write(_justify(headers) + "\n")
        f.write(sep.join("-" * w for w in widths) + "\n")
        for line in str_rows:
            f.write(_justify(line) + "\n")


def compute_full_y_samples(
    operator,
    src_runs,
    conv_runs,
    device,
    chunk=256,
    quasar_theta_ij=None,
    quasar_peak_values=None,
    light_runs=None,
    *,
    show_progress: bool = True,
    desc: str = "forward",
    mock_gt_already_scaled: bool = False,
):
    """Forward-model y for [R,B,C,H,W] source/convergence/(optional) light runs.

    Set mock_gt_already_scaled=True only when src_runs/light_runs have already
    been multiplied by their external amplitudes and the operator should use
    unit amplitudes during composition.
    """
    R = int(src_runs.shape[0])
    B = int(src_runs.shape[1])
    chunk = int(chunk)

    def _maybe_tqdm(it, total, label):
        try:
            from tqdm import tqdm as tqdm_std
        except Exception:
            try:
                from tqdm.auto import tqdm as tqdm_std
            except Exception:
                tqdm_std = None
        if (not show_progress) or (tqdm_std is None):
            return it
        return tqdm_std(it, total=total, desc=label, leave=False)

    has_light = light_runs is not None
    if has_light and not hasattr(operator, "forward_with_lens_light"):
        raise AttributeError("Operator has no forward_with_lens_light method.")

    if quasar_theta_ij is None or quasar_peak_values is None:
        src_flat = src_runs.reshape(R * B, *src_runs.shape[2:])
        conv_flat = conv_runs.reshape(R * B, *conv_runs.shape[2:])
        light_flat = light_runs.reshape(R * B, *light_runs.shape[2:]) if has_light else None

        y_out = []
        it = _maybe_tqdm(range(0, R * B, chunk), total=(R * B + chunk - 1) // chunk, label=f"{desc} (RB chunks)")
        for s in it:
            with torch.no_grad():
                src_b = src_flat[s:s + chunk].to(device)
                conv_b = conv_flat[s:s + chunk].to(device)
                if has_light:
                    light_b = light_flat[s:s + chunk].to(device)
                    y_b = operator.forward_with_lens_light(src_b, conv_b, light_b, gt_input=True, mock_gt_already_scaled=mock_gt_already_scaled)
                    del light_b
                else:
                    y_b = operator.forward(src_b, conv_b, gt_input=True, mock_gt_already_scaled=mock_gt_already_scaled)
            y_out.append(y_b.detach().cpu())
            del src_b, conv_b, y_b

        y_flat = torch.cat(y_out, dim=0)
        return y_flat.view(R, B, *y_flat.shape[1:])

    quasar_theta_ij = torch.as_tensor(quasar_theta_ij)
    quasar_peak_values = torch.as_tensor(quasar_peak_values)

    y_runs_per_b = []
    b_it = _maybe_tqdm(range(B), total=B, label=f"{desc} (per-sample)")
    for b in b_it:
        operator.quasar_theta_ij = quasar_theta_ij[b:b + 1].to(device)
        operator.quasar_peak_values = quasar_peak_values[b:b + 1].to(device)

        src_rb_cpu = src_runs[:, b]
        conv_rb_cpu = conv_runs[:, b]
        light_rb_cpu = light_runs[:, b] if has_light else None

        y_out = []
        it = _maybe_tqdm(range(0, R, chunk), total=(R + chunk - 1) // chunk, label=f"{desc} b={b} (R chunks)")
        for s in it:
            with torch.no_grad():
                src_b = src_rb_cpu[s:s + chunk].to(device)
                conv_b = conv_rb_cpu[s:s + chunk].to(device)
                if has_light:
                    light_b = light_rb_cpu[s:s + chunk].to(device)
                    y_b = operator.forward_with_lens_light(src_b, conv_b, light_b, gt_input=True, mock_gt_already_scaled=mock_gt_already_scaled)
                    del light_b
                else:
                    y_b = operator.forward(src_b, conv_b, gt_input=True, mock_gt_already_scaled=mock_gt_already_scaled)
            y_out.append(y_b.detach().cpu())
            del src_b, conv_b, y_b

        y_runs_per_b.append(torch.cat(y_out, dim=0))

    operator.quasar_theta_ij = None
    operator.quasar_peak_values = None
    return torch.stack(y_runs_per_b, dim=1)

def add_bright_dot_within_mask(
    batch: torch.Tensor,                 # (B,1,H,W)
    threshold: float = 0.3,              # pixels > threshold are valid candidates
    dot_value: float = 1.0,              # peak/assigned value or additive amount
    radius: int = 0,                     # 0 => single pixel; >0 => filled disk radius (px)
    mode: str = "set",                   # "set" (assign), "add" (add), or "gaussian"
    gaussian_sigma: Optional[float] = None,  # if mode="gaussian"; default=max(radius,1.0)
    clamp_max: Optional[float] = None,   # e.g., 1.0 to cap dynamic range
    seed: Optional[int] = None           # for reproducibility
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      out    : (B,1,H,W) with bright dots added
      coords : (B,2) long tensor of chosen (x,y) per image (for logging/inspection)
               coords[:,0] = x, coords[:,1] = y
    """
    assert batch.dim() == 4 and batch.size(1) == 1, "batch must be (B,1,H,W)"
    B, _, H, W = batch.shape
    device = batch.device
    out = batch.clone()

    # Candidate pixels: original > threshold
    mask = (batch[:, 0] > threshold).float()        # (B,H,W)
    probs = mask.reshape(B, -1)                     # (B,H*W)

    # Fallback: if no candidate in an image, sample uniformly from the whole image
    empty_rows = probs.sum(dim=1) == 0
    if empty_rows.any():
        probs[empty_rows] = 1.0
    probs = probs / probs.sum(dim=1, keepdim=True)

    # RNG (optional reproducibility)
    g = None
    if seed is not None:
        g = torch.Generator(device=device).manual_seed(seed)

    # Sample one location per image
    flat_idx = torch.multinomial(probs, num_samples=1, replacement=True, generator=g).squeeze(1)  # (B,)
    ys = (flat_idx // W).long()
    xs = (flat_idx % W).long()
    coords = torch.stack([xs, ys], dim=1)  # (B,2), x then y

    # Fast path: single pixel set/add
    if radius <= 0 and mode != "gaussian":
        idx_b = torch.arange(B, device=device)
        if mode == "set":
            out[idx_b, 0, ys, xs] = dot_value
        elif mode == "add":
            out[idx_b, 0, ys, xs] = out[idx_b, 0, ys, xs] + dot_value
        else:
            raise ValueError("mode must be 'set', 'add', or 'gaussian'")
    else:
        # Build per-image disk/gaussian mask centered at (xs, ys)
        Y, X = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing="ij"
        )
        dy = Y.unsqueeze(0) - ys.view(B, 1, 1)
        dx = X.unsqueeze(0) - xs.view(B, 1, 1)
        d2 = dx**2 + dy**2

        if mode == "gaussian":
            sigma = gaussian_sigma if gaussian_sigma is not None else max(radius, 1.0)
            gmask = torch.exp(-d2 / (2.0 * (sigma**2)))  # peak=1 at center
            out[:, 0] = out[:, 0] + dot_value * gmask
        else:
            # Filled disk
            disk = (d2 <= (radius**2))
            if mode == "set":
                out[:, 0] = torch.where(
                    disk, torch.as_tensor(dot_value, dtype=out.dtype, device=device), out[:, 0]
                )
            elif mode == "add":
                out[:, 0] = out[:, 0] + disk.to(out.dtype) * dot_value
            else:
                raise ValueError("mode must be 'set', 'add', or 'gaussian'")

    if clamp_max is not None:
        out.clamp_(max=clamp_max)

    return out, coords

@torch.no_grad()
def add_spot_until_valid(
    source_gt: torch.Tensor,            # (B,1,H,W)
    kappa_gt: torch.Tensor,             # (B,1,H,W) -- whatever your operator expects
    operator,                           # must have .phys.image_peaks_from_source_spot(...)
    *,
    threshold: float = 0.05,
    mode: str = "gaussian",
    gaussian_sigma: float = 0.8,
    dot_value: float = 1.0,
    clamp_max: Optional[float] = 1.0,
    window: int = 5,
    topk: int = 5,
    peak_rel_thresh: float = 0.01,
    min_peaks: int = 2,                 # <-- new: require at least this many valid peaks
    max_retries: int = 5,
    seed: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], torch.Tensor]:
    """
    Returns:
      source_out : (B,1,H,W) with bright dots added
      coords     : (B,2) long tensor of chosen (x,y)
      coord_dict : dict from operator.phys.image_peaks_from_source_spot(...)
      bad_mask   : (B,) bool; True if still invalid (all-NaN or < min_peaks) after max_retries
    """
    B = source_gt.size(0)
    device = source_gt.device

    # Keep a clean base so we can re-draw without accumulating
    base = source_gt.clone()
    source_out = base.clone()

    # Storage for coordinates
    coords = torch.zeros(B, 2, dtype=torch.long, device=device)

    def _count_valid_peaks(theta_t: torch.Tensor) -> torch.Tensor:
        """
        Returns (B,) int tensor: number of valid (non-NaN) peaks per item.
        If shape is (B, K, 2), we treat a peak as valid when both coords are non-NaN.
        Otherwise, we count non-NaN scalars per item.
        """
        if theta_t.dim() >= 3 and theta_t.size(-1) == 2:
            # (B, K, 2) -> valid if both x,y present
            valid = ~torch.isnan(theta_t).any(dim=-1)        # (B, K)
            return valid.sum(dim=1).to(torch.int64)          # (B,)
        else:
            # Fallback: count non-NaN scalars
            flat = theta_t.view(B, -1)
            return (~torch.isnan(flat)).sum(dim=1).to(torch.int64)

    # Helper to run the operator and compute which batch items are invalid
    def eval_and_bad(_coords):
        cd = operator.phys.image_peaks_from_source_spot(
            _coords, kappa_gt, psf=None, peak_rel_thresh=peak_rel_thresh, window=window, topk=topk
        )
        theta = cd['theta_ij']
        if not torch.is_tensor(theta):
            theta = torch.as_tensor(theta, device=device, dtype=torch.float32)

        # invalid if all NaN OR valid peak count < min_peaks
        all_nan = torch.isnan(theta).view(B, -1).all(dim=1)
        n_valid = _count_valid_peaks(theta)
        bad_b = all_nan | (n_valid < int(min_peaks))
        return cd, bad_b

    # First attempt: draw for all items
    from math import isnan  # just to avoid linter yelling about torch import order
    source_out, coords = add_bright_dot_within_mask(
        source_out, threshold=threshold, mode=mode,
        gaussian_sigma=gaussian_sigma, dot_value=dot_value, clamp_max=clamp_max, seed=seed
    )
    coord_dict, bad = eval_and_bad(coords)

    # Retry only the bad items, up to max_retries
    retries = 0
    while bad.any() and retries < max_retries:
        retries += 1
        idx = bad.nonzero(as_tuple=False).squeeze(1)  # indices to fix

        # Reset those items to the clean base, then redraw only these slices
        sub_in = base[idx].clone()
        sub_out, sub_coords = add_bright_dot_within_mask(
            sub_in, threshold=threshold, mode=mode,
            gaussian_sigma=gaussian_sigma, dot_value=dot_value, clamp_max=clamp_max,
            seed=None if seed is None else (seed + retries)
        )

        # Write back
        source_out[idx] = sub_out
        coords[idx] = sub_coords

        # Re-evaluate validity
        coord_dict, bad = eval_and_bad(coords)

    return source_out, coords, coord_dict, bad

def _ensure_5d_runs(x: torch.Tensor, runs: int) -> torch.Tensor:
    """
    Make x shape [R,B,C,H,W] by expanding over runs if it's [B,C,H,W].
    If x already has [R,B,C,H,W], just validate R and return.
    """
    if x.ndim == 5:
        assert x.shape[0] == runs, f"Runs mismatch: x has R={x.shape[0]} but expected R={runs}"
        return x
    elif x.ndim == 4:
        return x.unsqueeze(0).expand(runs, *x.shape)
    else:
        raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(x.shape)}")
        
def resize(y, x, task_name):
    if y.shape != x.shape:
        ry = interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False)
    else:
        ry = y
    if task_name == 'phase_retrieval':
        def norm_01(y):
            tmp = (y - y.mean()) / y.std()
            tmp = tmp.clip(-0.5, 0.5) * 3
            return tmp
        ry = norm_01(ry) * 2 - 1
    return ry

def safe_dir(dir):
    p = Path(dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _prepare_video_frame(frame):
    """Prepare a frame for ffmpeg/imageio on both Linux and Windows.

    Enforces RGB uint8, finite values, C-contiguity, and even height/width for
    yuv420p/libx264. This avoids Windows ffmpeg pipe failures that can surface
    as OSError: [Errno 22] Invalid argument.
    """
    if isinstance(frame, PILImage.Image):
        arr = np.asarray(frame.convert("RGB"))
    else:
        arr = np.asarray(frame)

    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Video frame must be HxW, HxWx3, or HxWx4; got shape {arr.shape}")

    if arr.dtype != np.uint8:
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        if np.issubdtype(arr.dtype, np.floating):
            amin = float(np.nanmin(arr)) if arr.size else 0.0
            amax = float(np.nanmax(arr)) if arr.size else 0.0
            if 0.0 <= amin and amax <= 1.0:
                arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    h, w = arr.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

    return np.ascontiguousarray(arr)


def _make_mp4_writer(output_path, fps=10):
    """Create an ffmpeg writer with Windows-safe defaults."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        str(out),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_params=["-threads", "1", "-pix_fmt", "yuv420p", "-loglevel", "error"],
    )


def _append_video_frame(writer, frame):
    writer.append_data(_prepare_video_frame(frame))


def _save_gt_per_sample(
    out_dir: Path,
    gt_source_np,
    gt_conv_np,
    y_gt_np,
    y_n_np,
    gt_lens_light_np=None,
    y_gt_source_only_np=None,
    y_n_source_only_np=None,
):
    """
    Save per-sample ground-truth artifacts as PNG (and optional .npy).

    Optional source-only measurement panels are the measurement with lens-light
    contribution removed, i.e. the deflected-source-only image.
    """
    out_dir = safe_dir(out_dir)

    # Images
    (_plot_array_to_image(gt_source_np, 'gray', 'GT Source (x)',      'Intensity')).save(out_dir / 'gt_source.png')
    (_plot_array_to_image(gt_conv_np,   'hot', 'GT Convergence',      'Convergence')).save(out_dir / 'gt_convergence.png')
    (_plot_array_to_image(y_gt_np,      'gray', 'GT Measurement (y)',  'Intensity')).save(out_dir / 'gt_y.png')
    (_plot_array_to_image(y_n_np,       'gray', 'Noisy Measurement',   'Intensity')).save(out_dir / 'gt_y_n.png')
    if gt_lens_light_np is not None:
        (_plot_array_to_image(gt_lens_light_np, 'gray', 'GT Lens light', 'Light Intensity')).save(out_dir / 'gt_lens_light.png')
    if y_gt_source_only_np is not None:
        (_plot_array_to_image(y_gt_source_only_np, 'gray', 'GT y (source only)', 'Intensity')).save(out_dir / 'gt_y_source_only.png')
    if y_n_source_only_np is not None:
        (_plot_array_to_image(y_n_source_only_np, 'gray', 'Noisy y (source only)', 'Intensity')).save(out_dir / 'gt_y_n_source_only.png')

def _mask_invalid_for_display(array, valid_pixel_mask):
    """Return a float display copy with invalid observation pixels set to NaN."""
    if array is None or valid_pixel_mask is None:
        return array
    arr = np.asarray(array, dtype=np.float32).copy()
    mask = np.asarray(valid_pixel_mask, dtype=bool)
    mask = np.squeeze(mask)
    if mask.ndim == 2:
        if tuple(arr.shape[-2:]) != tuple(mask.shape):
            raise ValueError(
                f"display validity mask shape {mask.shape} does not match array {arr.shape}"
            )
        return np.where(mask, arr, np.nan).astype(np.float32, copy=False)
    if mask.ndim == 3:
        if arr.ndim < 3 or tuple(arr.shape[-3:]) != tuple(mask.shape):
            raise ValueError(
                f"display validity mask shape {mask.shape} does not match array {arr.shape}"
            )
        return np.where(mask, arr, np.nan).astype(np.float32, copy=False)
    raise ValueError(f"display validity mask must reduce to [H,W] or [C,H,W], got {mask.shape}")


def _save_final_artifacts_per_sample_source(
    out_dir: Path,
    yhat_np, resid_src_np, resid_y_np, resid_yn_np,
    x0hat_np=None, x0y_np=None, z_np=None, xt_np=None,
):
    recon_dir = safe_dir(out_dir / "recon")
    resid_dir = safe_dir(out_dir / "residuals")

    # --- recon arrays + images ---
    if x0hat_np is not None:
        np.save(recon_dir / 'source_x0hat_final.npy', x0hat_np)
        (_plot_array_to_image(x0hat_np, 'gray', 'x0hat (final)', 'Intensity')
         ).save(recon_dir / 'source_x0hat_final.png')

    if x0y_np is not None:
        np.save(recon_dir / 'source_x0y_final.npy', x0y_np)
        (_plot_array_to_image(x0y_np, 'gray', 'x0y (final)', 'Intensity')
         ).save(recon_dir / 'source_x0y_final.png')

    if z_np is not None:
        np.save(recon_dir / 'source_z_final.npy', z_np)
        (_plot_array_to_image(z_np, 'gray', 'z (final)', 'Intensity')
         ).save(recon_dir / 'source_z_final.png')

    if xt_np is not None:
        np.save(recon_dir / 'source_xt_final.npy', xt_np)
        (_plot_array_to_image(xt_np, 'gray', 'xt (final)', 'Intensity')
         ).save(recon_dir / 'source_xt_final.png')

    np.save(recon_dir / 'y_hat_final.npy', yhat_np)
    (_plot_array_to_image(yhat_np, 'gray', 'y_hat (final)', 'Intensity')
     ).save(recon_dir / 'y_hat_final.png')

    # --- residual arrays + images ---
    np.save(resid_dir / 'residual_source.npy', resid_src_np)
    (_plot_array_to_image(resid_src_np, 'bwr', 'Residual source', 'bwr_a')
     ).save(resid_dir / 'residual_source.png')

    np.save(resid_dir / 'residual_y.npy', resid_y_np)
    (_plot_array_to_image(resid_y_np, 'bwr', 'Residual y', 'bwr_a')
     ).save(resid_dir / 'residual_y.png')

    np.save(resid_dir / 'residual_y_n_norm.npy', resid_yn_np)
    (_plot_array_to_image(resid_yn_np, 'bwr', 'Norm resid y_n', 'bwr_norm')
     ).save(resid_dir / 'residual_y_n_norm.png')

def _save_final_artifacts_per_sample_measurement(
    out_dir: Path,
    *,
    yhat_np,
    resid_y_np,
    resid_yn_np,
    yhat_source_only_np=None,
    ygt_source_only_np=None,
    y_n_source_only_np=None,
    resid_y_source_only_np=None,
    valid_pixel_mask_np=None,
):
    """Save measurement-space reconstructions and residuals in a common folder."""
    meas_dir = safe_dir(out_dir / "measurement")

    if valid_pixel_mask_np is not None:
        valid_bool = np.asarray(valid_pixel_mask_np, dtype=bool)
        np.save(meas_dir / 'valid_pixel_mask.npy', valid_bool)
        (_plot_array_to_image(valid_bool.astype(np.float32), 'gray', 'Valid observation pixels', 'Valid=1')
         ).save(meas_dir / 'valid_pixel_mask.png')

    np.save(meas_dir / 'y_hat_final.npy', yhat_np)
    (_plot_array_to_image(_mask_invalid_for_display(yhat_np, valid_pixel_mask_np), 'gray', 'y_hat (final)', 'Intensity')
     ).save(meas_dir / 'y_hat_final.png')

    np.save(meas_dir / 'residual_y.npy', resid_y_np)
    (_plot_array_to_image(_mask_invalid_for_display(resid_y_np, valid_pixel_mask_np), 'bwr', 'Residual y', 'bwr_a')
     ).save(meas_dir / 'residual_y.png')

    np.save(meas_dir / 'residual_y_n_norm.npy', resid_yn_np)
    (_plot_array_to_image(_mask_invalid_for_display(resid_yn_np, valid_pixel_mask_np), 'bwr', 'Norm resid y_n', 'bwr_norm')
     ).save(meas_dir / 'residual_y_n_norm.png')

    if yhat_source_only_np is not None:
        np.save(meas_dir / 'y_hat_source_only_final.npy', yhat_source_only_np)
        (_plot_array_to_image(_mask_invalid_for_display(yhat_source_only_np, valid_pixel_mask_np), 'gray', 'y_hat source-only (final)', 'Intensity')
         ).save(meas_dir / 'y_hat_source_only_final.png')
    if ygt_source_only_np is not None:
        np.save(meas_dir / 'gt_y_source_only.npy', ygt_source_only_np)
        (_plot_array_to_image(_mask_invalid_for_display(ygt_source_only_np, valid_pixel_mask_np), 'gray', 'GT y source-only', 'Intensity')
         ).save(meas_dir / 'gt_y_source_only.png')
    if y_n_source_only_np is not None:
        np.save(meas_dir / 'y_n_source_only.npy', y_n_source_only_np)
        (_plot_array_to_image(_mask_invalid_for_display(y_n_source_only_np, valid_pixel_mask_np), 'gray', 'Noisy y source-only', 'Intensity')
         ).save(meas_dir / 'y_n_source_only.png')
    if resid_y_source_only_np is not None:
        np.save(meas_dir / 'residual_y_source_only.npy', resid_y_source_only_np)
        (_plot_array_to_image(_mask_invalid_for_display(resid_y_source_only_np, valid_pixel_mask_np), 'bwr', 'Residual y source-only', 'bwr_a')
         ).save(meas_dir / 'residual_y_source_only.png')

def _save_measurement_crop_artifact(
    recon_dir: Path,
    *,
    array,
    crop: SpatialCrop,
    stem: str,
    cmap: str,
    title: str,
    colorbar_label: str,
):
    cropped = apply_spatial_crop(np.asarray(array), crop)
    np.save(recon_dir / f"{stem}_measurement_crop.npy", cropped)
    (_plot_array_to_image(cropped, cmap, title, colorbar_label)
     ).save(recon_dir / f"{stem}_measurement_crop.png")
    (recon_dir / f"{stem}_measurement_crop.json").write_text(
        json.dumps(crop.to_dict(), indent=2) + "\n"
    )


def _save_final_artifacts_per_sample_conv(
    out_dir: Path,
    yhat_np, resid_conv_np, resid_y_np, resid_yn_np,
    measurement_crop: SpatialCrop,
    x0hat_np=None, x0y_np=None, z_np=None, xt_np=None,
):
    recon_dir = safe_dir(out_dir / "recon")
    resid_dir = safe_dir(out_dir / "residuals")

    # --- recon arrays + images ---
    if x0hat_np is not None:
        np.save(recon_dir / 'conv_x0hat_final.npy', x0hat_np)
        (_plot_array_to_image(x0hat_np, 'hot', 'x0hat (final)', 'Convergence')
         ).save(recon_dir / 'conv_x0hat_final.png')
        _save_measurement_crop_artifact(
            recon_dir,
            array=x0hat_np,
            crop=measurement_crop,
            stem="conv_x0hat_final",
            cmap="hot",
            title="x0hat measurement footprint",
            colorbar_label="Convergence",
        )

    if x0y_np is not None:
        np.save(recon_dir / 'conv_x0y_final.npy', x0y_np)
        (_plot_array_to_image(x0y_np, 'hot', 'x0y (final)', 'Convergence')
         ).save(recon_dir / 'conv_x0y_final.png')

    if z_np is not None:
        np.save(recon_dir / 'conv_z_final.npy', z_np)
        (_plot_array_to_image(z_np, 'hot', 'z (final)', 'Convergence')
         ).save(recon_dir / 'conv_z_final.png')

    if xt_np is not None:
        np.save(recon_dir / 'conv_xt_final.npy', xt_np)
        (_plot_array_to_image(xt_np, 'hot', 'xt (final)', 'Convergence')
         ).save(recon_dir / 'conv_xt_final.png')

    np.save(recon_dir / 'y_hat_final.npy', yhat_np)
    (_plot_array_to_image(yhat_np, 'gray', 'y_hat (final)', 'Intensity')
     ).save(recon_dir / 'y_hat_final.png')

    # --- residual arrays + images ---
    np.save(resid_dir / 'residual_conv.npy', resid_conv_np)
    (_plot_array_to_image(resid_conv_np, 'bwr', 'Residual conv', 'bwr_a')
     ).save(resid_dir / 'residual_conv.png')

    np.save(resid_dir / 'residual_y.npy', resid_y_np)
    (_plot_array_to_image(resid_y_np, 'bwr', 'Residual y', 'bwr_a')
     ).save(resid_dir / 'residual_y.png')

    np.save(resid_dir / 'residual_y_n_norm.npy', resid_yn_np)
    (_plot_array_to_image(resid_yn_np, 'bwr', 'Norm resid y_n', 'bwr_norm')
     ).save(resid_dir / 'residual_y_n_norm.png')


def save_radial_profile_mp4(
    gt,
    x0hat_traj,
    output_path,
    *,
    pixel_scale=1.0,      # arcsec/pixel; 1.0 => pixel units
    center="peak",        # "peak", "center", or (x,y) in pixel coords
    n_bins=128,
    r_max=None,           # in pixels; None -> auto to nearest edge
    ylog=False,
    fps=10,
    dpi=200,
    figsize=(4, 3),
    title="Azimuthal κ(r)",
    gt_alpha=0.35,
    gt_linewidth=1.0,
    pred_linewidth=1.0,
    save_last_frame_as_png=True,
):
    """
    Save an MP4 where each frame shows line curves:
      - GT κ(r) as a faint background reference
      - κ̂_t(r) for iteration t

    Inputs:
      gt           : (H,W) or (1,H,W)
      x0hat_traj   : (T,H,W) or (T,1,H,W)
      output_path  : .mp4 path

    Behavior:
      - y-axis limits are fixed from GT profile only for all frames.
      - Uses constrained layout and even pixel sizing to avoid label cropping in H.264.
      - If save_last_frame_as_png is True, also saves the final frame as a PNG
        with the same basename as output_path.
    """
    import numpy as np
    import imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os

    # ---------- helpers (scoped) ----------
    def _to_np2d(a):
        if hasattr(a, "detach"):
            a = a.detach().cpu().numpy()
        a = np.asarray(a)
        a = np.squeeze(a)
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        assert a.ndim == 2, f"need (H,W) or (1,H,W); got {a.shape}"
        return a

    def _center_from(gt_img, center_opt, H, W):
        if center_opt == "peak":
            iy, ix = np.unravel_index(np.nanargmax(gt_img), gt_img.shape)
            return float(ix), float(iy)
        if center_opt == "center":
            return (W - 1) * 0.5, (H - 1) * 0.5
        cx, cy = center_opt
        return float(cx), float(cy)

    def _shared_edges(H, W, cx, cy, n_bins_, r_max_):
        if r_max_ is None:
            r_max_ = min(cx, cy, W - 1 - cx, H - 1 - cy)
        return np.linspace(0.0, float(r_max_), int(n_bins_) + 1)

    def _azimuthal_mean_with_edges(img, cx, cy, edges_pix):
        """Per-bin mean using fixed edges and np.bincount."""
        H, W = img.shape
        y = np.arange(H)[:, None]
        x = np.arange(W)[None, :]
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        idx = np.digitize(r.ravel(), edges_pix) - 1
        valid = (idx >= 0) & (idx < len(edges_pix) - 1)
        vals = img.ravel()[valid]
        ids = idx[valid]

        cnt = np.bincount(ids, minlength=len(edges_pix) - 1).astype(np.float64)
        s1 = np.bincount(ids, weights=vals, minlength=len(edges_pix) - 1)

        with np.errstate(divide="ignore", invalid="ignore"):
            mu = s1 / cnt
        mu[cnt == 0] = np.nan
        return mu

    # ---------- data prep ----------
    gt = _to_np2d(gt)
    xtraj = x0hat_traj.detach().cpu().numpy() if hasattr(x0hat_traj, "detach") else np.asarray(x0hat_traj)
    xtraj = np.squeeze(xtraj)
    if xtraj.ndim == 4 and xtraj.shape[1] == 1:
        xtraj = xtraj[:, 0, :, :]
    assert xtraj.ndim == 3, f"x0hat_traj must be (T,H,W) or (T,1,H,W); got {xtraj.shape}"
    T, H, W = xtraj.shape

    cx, cy = _center_from(gt, center, H, W)
    edges_pix = _shared_edges(H, W, cx, cy, n_bins, r_max)
    r_centers_pix = 0.5 * (edges_pix[:-1] + edges_pix[1:])
    r_axis = r_centers_pix * float(pixel_scale)
    unit = "arcsec" if pixel_scale != 1.0 else "pixels"

    mu_gt = _azimuthal_mean_with_edges(gt, cx, cy, edges_pix)

    # ---------- y-limits from GT only ----------
    if ylog:
        gt_vals = mu_gt[np.isfinite(mu_gt) & (mu_gt > 0)]
    else:
        gt_vals = mu_gt[np.isfinite(mu_gt)]

    if gt_vals.size:
        y0, y1 = float(gt_vals.min()), float(gt_vals.max())
        if y0 == y1:
            if ylog:
                y0, y1 = max(y0 / 1.25, 1e-12), y1 * 1.25
            else:
                pad = (abs(y1) if y1 != 0 else 1.0) * 0.05
                y0, y1 = y1 - pad, y1 + pad
    else:
        y0, y1 = (1e-12, 1.0) if ylog else (-1.0, 1.0)

    # ---------- writer ----------
    writer = _make_mp4_writer(output_path, fps=fps)

    png_output_path = None
    if save_last_frame_as_png:
        png_output_path = os.path.splitext(output_path)[0] + ".png"

    last_frame = None

    try:
        for t in range(T):
            pred = _to_np2d(xtraj[t])
            mu_p = _azimuthal_mean_with_edges(pred, cx, cy, edges_pix)

            if ylog:
                mu_p = mu_p.copy()
                mu_p[~np.isfinite(mu_p) | (mu_p <= 0)] = np.nan

            try:
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi, layout="constrained")
            except TypeError:
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
                fig.subplots_adjust(bottom=0.22)

            ax.plot(r_axis, mu_gt, label="GT κ(r)", alpha=gt_alpha, linewidth=gt_linewidth, zorder=0)
            ax.plot(r_axis, mu_p, label=f"Iter {t+1} κ̂(r)", linewidth=pred_linewidth, zorder=1)

            if ylog:
                ax.set_yscale("log")
            ax.set_ylim(y0, y1)

            ax.set_xlabel(f"Radius [{unit}]")
            ax.set_ylabel("κ (azimuthal mean)")
            ax.set_title(f"{title}  |  Iter {t+1}/{T}")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best", fontsize=8, frameon=False)

            # Draw once
            fig.canvas.draw()
            w, h = fig.canvas.get_width_height()

            # Ensure even dimensions for H.264
            if (w % 2) or (h % 2):
                new_w = w + (1 if (w % 2) else 0)
                new_h = h + (1 if (h % 2) else 0)
                fig.set_size_inches(new_w / dpi, new_h / dpi, forward=True)
                fig.canvas.draw()
                w, h = fig.canvas.get_width_height()

            frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            frame = frame.reshape(h, w, 3)
            _append_video_frame(writer, frame)
            last_frame = frame  # keep for PNG if needed

            plt.close(fig)
    finally:
        writer.close()

    # Save PNG from the last video frame (no bbox_inches issues)
    if save_last_frame_as_png and (last_frame is not None) and (png_output_path is not None):
        imageio.imwrite(png_output_path, last_frame)

# Canonical Einstein-radius and half-light-radius helpers are imported from
# utils.lensing_quantities above.

def hlr_if_single_galaxy(
    I_bhw,                    # [B,H,W] or [H,W]
    pixel_scale,              # accepted but not used here
    *,
    mode="astrodendro",       # only "astrodendro" supported now
    clip_neg=True,

    # kept (used when dendro_min_value is None)
    thr_top_frac=0.10,

    # astrodendro params
    dendro_min_value=0.01,        # if None -> quantile-based using thr_top_frac
    dendro_min_delta_frac=0.3,    # fraction of (p99-p50) used for min_delta if not set
    dendro_min_npix=60,
    dendro_smooth_sigma=1.0,      # optional smoothing (NO cv2; uses torch if >0)
    return_debug=False,
):
    """
    Returns:
      keep_single: BoolTensor [B]  (True if n_gal_rec <= 1)
      n_gal_rec:   LongTensor [B]  (number of significant components / leaves)

    Notes:
      - Only mode="astrodendro" is supported in this cv2-free version.
      - Optional smoothing is implemented with torch (no opencv dependency).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    if I_bhw.dim() == 2:
        I_bhw = I_bhw.unsqueeze(0)
    if I_bhw.dim() != 3:
        raise ValueError(f"I_bhw must be (B,H,W) or (H,W). Got shape={tuple(I_bhw.shape)}")

    mode = str(mode).strip().lower()
    try:
        from astrodendro import Dendrogram
    except Exception as e:
        raise ImportError("mode='astrodendro' requires astrodendro.") from e

    def _gaussian_blur2d_torch_np(x: np.ndarray, sigma: float) -> np.ndarray:
        """Gaussian blur for a single 2D numpy array using torch conv2d (no cv2/scipy)."""
        if sigma is None or float(sigma) <= 0:
            return x
        sigma = float(sigma)
        k = int(2 * round(3 * sigma) + 1)
        k = max(k, 3)
        if k % 2 == 0:
            k += 1
        pad = k // 2

        # 1D kernel
        ax = torch.arange(-pad, pad + 1, dtype=torch.float32)
        k1 = torch.exp(-0.5 * (ax / sigma) ** 2)
        k1 = k1 / (k1.sum() + 1e-12)
        k2 = torch.outer(k1, k1)  # 2D separable kernel
        k2 = k2[None, None, :, :]  # [1,1,k,k]

        xt = torch.from_numpy(x).to(dtype=torch.float32)[None, None, :, :]  # [1,1,H,W]
        # reflect padding (closer to typical image smoothing behavior)
        xt = F.pad(xt, (pad, pad, pad, pad), mode="reflect")
        yt = F.conv2d(xt, k2)
        return yt[0, 0].cpu().numpy()

    B, H, W = I_bhw.shape
    dbg = {"mode": mode, "per_sample": []} if return_debug else None

    n_gal = torch.zeros((B,), dtype=torch.long, device=I_bhw.device)

    for b in range(B):
        I = I_bhw[b].detach().float().cpu().numpy()
        if clip_neg:
            I = np.clip(I, 0.0, None)

        if (not np.isfinite(I).all()) or (float(np.max(I)) <= 0.0):
            n_gal[b] = 0
            if dbg is not None:
                dbg["per_sample"].append({"b": b, "status": "empty_or_nonfinite"})
            continue

        I_use = I.astype(np.float32)
        smoothed = False
        if dendro_smooth_sigma is not None and float(dendro_smooth_sigma) > 0:
            I_use = _gaussian_blur2d_torch_np(I_use, float(dendro_smooth_sigma))
            smoothed = True

        flat = I_use.reshape(-1)

        if dendro_min_value is None:
            q = float(np.quantile(flat, 1.0 - float(thr_top_frac)))
            q = max(q, 1e-6 * float(np.max(flat)))
            min_value_eff = q
        else:
            q = None
            min_value_eff = float(dendro_min_value)

        p50 = float(np.quantile(flat, 0.50))
        p99 = float(np.quantile(flat, 0.99))
        peak_scale = max(p99 - p50, 1e-12)
        min_delta_eff = float(dendro_min_delta_frac) * peak_scale

        d = Dendrogram.compute(
            I_use,
            min_value=min_value_eff,
            min_delta=min_delta_eff,
            min_npix=int(dendro_min_npix),
            verbose=False,
        )

        n_leaves = int(len(d.leaves))
        n_gal[b] = n_leaves

        if dbg is not None:
            dbg["per_sample"].append({
                "b": b,
                "status": "ok",
                "q": q,
                "min_value": float(min_value_eff),
                "min_delta": float(min_delta_eff),
                "min_npix": int(dendro_min_npix),
                "n_leaves": n_leaves,
                "smoothed": smoothed,
            })

    keep_single = (n_gal <= 1)
    if return_debug:
        return keep_single, n_gal, dbg
    return keep_single, n_gal

def _resolve_sigma_for_image(sigma, *, target_shape, sample_index=None, eps=1e-8):
    """
    Resolve sigma into either:
      - a positive scalar, or
      - a 2D positive sigma map matching target_shape=(H,W)

    Supports:
      scalar
      [H,W]
      [1,H,W]
      [B,H,W]        (requires sample_index)
      [1,1,H,W]
      [B,1,H,W]      (requires sample_index)
    """
    if hasattr(sigma, "detach"):
        arr = sigma.detach().cpu().numpy()
    else:
        arr = np.asarray(sigma)

    if np.ndim(arr) == 0 or np.size(arr) == 1:
        val = float(np.asarray(arr).reshape(-1)[0])
        return True, max(val, float(eps))

    arr = np.asarray(arr, dtype=np.float32)
    target_shape = tuple(target_shape)

    candidates = []

    if arr.ndim == 2 and arr.shape == target_shape:
        candidates.append(arr)

    if arr.ndim == 3:
        if arr.shape == (1, *target_shape):
            candidates.append(arr[0])
        if sample_index is not None and arr.shape[-2:] == target_shape and 0 <= sample_index < arr.shape[0]:
            candidates.append(arr[sample_index])

    if arr.ndim == 4:
        if arr.shape == (1, 1, *target_shape):
            candidates.append(arr[0, 0])
        if (
            sample_index is not None
            and arr.shape[-2:] == target_shape
            and arr.shape[1] == 1
            and 0 <= sample_index < arr.shape[0]
        ):
            candidates.append(arr[sample_index, 0])

    arr_sq = np.squeeze(arr)
    if arr_sq.ndim == 2 and arr_sq.shape == target_shape:
        candidates.append(arr_sq)
    elif arr_sq.ndim == 3:
        if arr_sq.shape == (1, *target_shape):
            candidates.append(arr_sq[0])
        if sample_index is not None and arr_sq.shape[-2:] == target_shape and 0 <= sample_index < arr_sq.shape[0]:
            candidates.append(arr_sq[sample_index])

    if not candidates:
        raise ValueError(
            f"Could not resolve sigma with shape {arr.shape} "
            f"to scalar or 2D map matching target_shape={target_shape}"
        )

    sigma_map = np.asarray(candidates[0], dtype=np.float32)
    sigma_map = np.where(np.isfinite(sigma_map) & (sigma_map > float(eps)), sigma_map, np.nan)
    return False, sigma_map

def _sigma_normalize_image(img2d, sigma, *, sample_index=None, eps=1e-8):
    """
    Divide a 2D image by sigma, where sigma may be a scalar or a 2D/per-sample sigma map.
    Returns:
      normalized_img, sigma_is_scalar, sigma_resolved
    """
    img2d = np.asarray(img2d, dtype=np.float32).squeeze()
    sigma_is_scalar, sigma_resolved = _resolve_sigma_for_image(
        sigma,
        target_shape=img2d.shape,
        sample_index=sample_index,
        eps=eps,
    )

    if sigma_is_scalar:
        out = img2d / float(sigma_resolved)
    else:
        valid = np.isfinite(sigma_resolved) & (sigma_resolved > float(eps))
        out = np.divide(
            img2d,
            sigma_resolved,
            out=np.zeros_like(img2d, dtype=np.float32),
            where=valid,
        )

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out, sigma_is_scalar, sigma_resolved

def _normalized_residual_delta(
    final_prediction,
    auxiliary_prediction,
    measurement,
    sigma,
):
    """Return ``[(final-y_n) - (auxiliary-y_n)] / sigma``.

    Computing the residual difference first and applying the measurement-noise
    normalization once makes the displayed quantity explicit and avoids any
    ambiguity that this panel might be an unnormalized prediction difference.
    """
    final_arr = np.asarray(final_prediction)
    auxiliary_arr = np.asarray(auxiliary_prediction)
    measurement_arr = np.asarray(measurement)
    residual_delta = (
        (final_arr - measurement_arr) - (auxiliary_arr - measurement_arr)
    )
    normalized_delta, _, _ = _sigma_normalize_image(residual_delta, sigma)
    return normalized_delta


def _format_chi2_full_digits(value):
    """Format a trajectory chi-square without scientific notation."""
    value = float(value)
    if not np.isfinite(value):
        return str(value)
    return f"{value:.0f}"


def _trajectory_video_title(
    *,
    mode,
    iteration,
    amp_source_aux,
    amp_source_final,
    amp_lens_light_aux,
    amp_lens_light_final,
    chi2_aux,
    chi2_final,
    nvalid_aux,
    nvalid_final,
    source_fov=None,
    source_grid_center=None,
):
    """Build an ASCII-only title in the same order as the displayed states."""
    mode_norm = str(mode).strip().lower()
    if mode_norm == "daps":
        state_pair = "x0hat/x0y"
        amp_source_first, amp_source_second = amp_source_aux, amp_source_final
        amp_light_first, amp_light_second = amp_lens_light_aux, amp_lens_light_final
        chi2_first, chi2_second = chi2_aux, chi2_final
        nvalid_first, nvalid_second = nvalid_aux, nvalid_final
        first_label, second_label = "prior", "corrected"
    elif mode_norm == "pnpdm":
        # PnP-DM panels show the prior/denoised x state before the likelihood z
        # state, matching the prior-then-likelihood ordering used by DAPS.
        state_pair = "x/z"
        amp_source_first, amp_source_second = amp_source_final, amp_source_aux
        amp_light_first, amp_light_second = amp_lens_light_final, amp_lens_light_aux
        chi2_first, chi2_second = chi2_final, chi2_aux
        nvalid_first, nvalid_second = nvalid_final, nvalid_aux
        first_label, second_label = "denoised", "data"
    else:
        state_pair = "aux/final"
        amp_source_first, amp_source_second = amp_source_aux, amp_source_final
        amp_light_first, amp_light_second = amp_lens_light_aux, amp_lens_light_final
        chi2_first, chi2_second = chi2_aux, chi2_final
        nvalid_first, nvalid_second = nvalid_aux, nvalid_final
        first_label, second_label = "aux", "final"
    title = (
        f"Iteration: {int(iteration)} | "
        f"amp_source[{state_pair}]={float(amp_source_first):.4g}/{float(amp_source_second):.4g} | "
        f"amp_lens_light[{state_pair}]={float(amp_light_first):.4g}/{float(amp_light_second):.4g} | "
        f"chi2_{first_label}={_format_chi2_full_digits(chi2_first)} (N={int(nvalid_first)}) | "
        f"chi2_{second_label}={_format_chi2_full_digits(chi2_second)} (N={int(nvalid_second)})"
    )
    if source_grid_center is not None or source_fov is not None:
        center = source_grid_center or (0.0, 0.0)
        cx, cy = float(center[0]), float(center[1])
        geometry = f"src center=({cx:+.3f},{cy:+.3f}) arcsec"
        if source_fov is not None:
            geometry += f" | src FoV={float(source_fov):.3f} arcsec"
        title += " | " + geometry
    return title


def concat_daps_pnp_trajectories(tr_daps, tr_pnp):
    """
    Concatenate DAPS and PnPDM trajectories along the *iteration* axis.

    Returns a Trajectory-like object whose `tensor_data` and `value_data`
    are lists of per-step items:

        combined.tensor_data[key] : list[step_tensors_or_None], len = T1 + T2
        combined.value_data[key]  : list[step_values_or_None], len = T1 + T2

    Supports both:
      - uncompiled trajectories (tensor_data[key] is list/tuple over time)
      - compiled trajectories (tensor_data[key] is tensor/array with leading T)
    """
    import numpy as np
    try:
        import torch
        HAS_TORCH = True
    except ImportError:
        HAS_TORCH = False

    # --- extract tensor_data / value_data for both phases ---
    def _extract(tr):
        if tr is None:
            return {}, {}
        td = getattr(tr, "tensor_data", None)
        vd = getattr(tr, "value_data", None)
        if td is None and isinstance(tr, dict):
            td = tr.get("tensor_data", {})
            vd = tr.get("value_data", {})
        if td is None:
            td = {}
        if vd is None:
            vd = {}
        return td, vd

    td1, vd1 = _extract(tr_daps)
    td2, vd2 = _extract(tr_pnp)

    # --- determine number of steps in each phase from tensor_data ---
    def _num_steps(td):
        """
        Infer T from tensor_data dict.

        Handles:
          - lists/tuples of per-step tensors (uncompiled)
          - tensors/ndarrays of shape [T, ...] (compiled)
        """
        for v in td.values():
            # uncompiled: list/tuple of per-step items
            if isinstance(v, (list, tuple)):
                return len(v)

            # compiled torch tensor: [T, ...]
            if HAS_TORCH and torch.is_tensor(v):
                if v.ndim >= 1:
                    return v.shape[0]

            # compiled numpy array: [T, ...]
            if isinstance(v, np.ndarray):
                if v.ndim >= 1:
                    return v.shape[0]

        return 0

    T1 = _num_steps(td1)
    T2 = _num_steps(td2)

    # --- normalize arbitrary container to list-of-steps of length T ---
    def _as_steps(v, T):
        if T == 0:
            return []
        if v is None:
            return [None] * T

        # Already list/tuple → treat as per-step list
        if isinstance(v, (list, tuple)):
            lst = list(v)
            if len(lst) < T:
                lst = lst + [None] * (T - len(lst))
            elif len(lst) > T:
                lst = lst[:T]
            return lst

        # Torch / numpy / scalar → convert to numpy array, then slice on axis 0
        try:
            if HAS_TORCH and torch.is_tensor(v):
                a = v.detach().cpu().numpy()
            else:
                a = np.asarray(v)
        except Exception:
            # Fallback: just repeat as-is
            return [v] * T

        if a.ndim == 0:
            # scalar: repeat
            return [a] * T

        # Assume first dimension is time
        L = a.shape[0]
        steps = [a[t] for t in range(min(T, L))]
        if L < T:
            steps += [None] * (T - L)
        return steps

    # --- tensor_data: union of keys, pad missing phases with None ---
    new_tensor_data = {}
    all_t_keys = set(td1.keys()) | set(td2.keys())
    for k in all_t_keys:
        steps1 = td1.get(k, None)
        steps2 = td2.get(k, None)
        list1 = _as_steps(steps1, T1)
        list2 = _as_steps(steps2, T2)
        new_tensor_data[k] = list1 + list2  # length T1 + T2

    # --- value_data: do the same (per-iteration scalars or small arrays) ---
    new_value_data = {}
    all_v_keys = set(vd1.keys()) | set(vd2.keys())
    for k in all_v_keys:
        vals1 = vd1.get(k, None)
        vals2 = vd2.get(k, None)
        list1 = _as_steps(vals1, T1)
        list2 = _as_steps(vals2, T2)
        new_value_data[k] = list1 + list2

    # --- wrap in a Trajectory object (uncompiled, list-of-steps form) ---
    combined = Trajectory()
    combined.tensor_data = new_tensor_data
    combined.value_data = new_value_data

    # Static analysis context is stage-independent. Prefer the DAPS context
    # because it contains the observation/masks/radial-bin geometry used by the
    # first-stage lens-light regularizer. If both stages provide a context,
    # require exact key/value agreement instead of silently choosing one.
    static1 = getattr(tr_daps, "static_data", {}) if tr_daps is not None else {}
    static2 = getattr(tr_pnp, "static_data", {}) if tr_pnp is not None else {}
    if static1 and static2:
        if set(static1) != set(static2):
            raise ValueError(
                "DAPS/PnP-DM trajectory static context keys differ: "
                f"daps={sorted(static1)}, pnpdm={sorted(static2)}"
            )
        for key in static1:
            a, b = static1[key], static2[key]
            if HAS_TORCH and torch.is_tensor(a) and torch.is_tensor(b):
                if not torch.equal(a.detach().cpu(), b.detach().cpu()):
                    raise ValueError(f"DAPS/PnP-DM static trajectory tensor differs for {key!r}")
            elif a != b:
                raise ValueError(f"DAPS/PnP-DM static trajectory metadata differs for {key!r}")
    combined.static_data = dict(static1 or static2)
    combined._compile = False  # in list-of-steps form; compile() can be called later if desired

    return combined

from matplotlib.cm import ScalarMappable


# - Works for tensors/arrays shaped:
#     [R,B,1,H,W] or [R,B,H,W] or [B,1,H,W] or [B,H,W] or [H,W]
# - Centering: uses GT peak (brightest pixel) per-sample, applied to BOTH GT and recon.
# - Produces a 2-panel figure:
#     (top) radial profile GT vs recon with band (mean±std across B; for B=1 band is trivial)
#     (bot) fractional error (recon-GT)/GT with band (mean±std or median 16–84% across B)
#
# Typical usage in your main script:
#   from utils.radial_profile_plots import save_radial_profiles_all_runs
#   save_radial_profiles_all_runs(...)

from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

try:
    import torch
except Exception:
    torch = None

ArrayLike = Union[np.ndarray, "torch.Tensor"]

def _to_numpy_array(x: ArrayLike) -> np.ndarray:
    if x is None:
        raise ValueError("Input is None")
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _strip_to_bhw(x: ArrayLike) -> np.ndarray:
    """
    Return numpy array with shape [B,H,W] or [R,B,H,W].

    This helper intentionally forms an aggregate light map by summing
    multiband channels.  It is still useful for scalar diagnostics such as HLR
    summaries.  Radial-profile plots that should show one curve per band use
    _runs_to_rbchw/_gt_to_bchw instead.
    """
    x = _to_numpy_array(x)
    if x.ndim == 5:  # [R,B,C,H,W]
        return x[:, :, 0] if x.shape[2] == 1 else x.sum(axis=2)
    if x.ndim == 4:  # [B,C,H,W]
        return x[:, 0] if x.shape[1] == 1 else x.sum(axis=1)
    if x.ndim == 3:  # [B,H,W]
        return x
    if x.ndim == 2:  # [H,W]
        return x[None, ...]
    raise ValueError(f"Unsupported ndarray ndim={x.ndim} shape={x.shape}")


def _runs_to_rbchw(x: ArrayLike) -> np.ndarray:
    """Return run samples as [R,B,C,H,W], preserving photometric bands."""
    x = _to_numpy_array(x)
    if x.ndim == 5:  # [R,B,C,H,W]
        return x
    if x.ndim == 4:  # [R,B,H,W]
        return x[:, :, None, :, :]
    if x.ndim == 3:  # [B,H,W] -> one run
        return x[None, :, None, :, :]
    if x.ndim == 2:  # [H,W] -> one run, one sample
        return x[None, None, None, :, :]
    raise ValueError(f"Unsupported run ndarray ndim={x.ndim} shape={x.shape}")


def _gt_to_bchw(x: ArrayLike) -> np.ndarray:
    """Return GT maps as [B,C,H,W], preserving photometric bands."""
    x = _to_numpy_array(x)
    if x.ndim == 4:  # [B,C,H,W]
        return x
    if x.ndim == 3:  # [B,H,W]
        return x[:, None, :, :]
    if x.ndim == 2:  # [H,W]
        return x[None, None, :, :]
    raise ValueError(f"Unsupported GT ndarray ndim={x.ndim} shape={x.shape}")


def _align_gt_channels(gt_bchw: np.ndarray, C: int, *, name: str) -> np.ndarray:
    if gt_bchw.shape[1] == C:
        return gt_bchw
    if gt_bchw.shape[1] == 1 and C > 1:
        return np.repeat(gt_bchw, C, axis=1)
    raise ValueError(f"{name} channel mismatch: GT has C={gt_bchw.shape[1]}, recon has C={C}.")


def _default_band_names(C: int):
    common = ["g", "r", "i", "z"]
    if C <= len(common):
        return common[:C]
    return [f"band{c}" for c in range(C)]

def _set_log_ticks_like_paper(ax):
    xt = np.array([0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00, 5.00, 10.0])
    yt = np.array([0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0])

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    xt = xt[(xt >= xlim[0]) & (xt <= xlim[1])]
    yt = yt[(yt >= ylim[0]) & (yt <= ylim[1])]

    if len(xt) > 0:
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{t:g}" for t in xt])
    if len(yt) > 0:
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{t:g}" for t in yt])

def radial_profile_and_frac_peak_gt_center_single(
    gt_bhw: np.ndarray,
    pred_bhw: np.ndarray,
    *,
    pixel_scale: float = 1.0,
    r_max_plot: Optional[float] = None,
    eps_frac: float = 1e-8,
    center_yx: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-sample radial profiles (no stacking).

    Inputs:
      gt_bhw, pred_bhw: [1,H,W] or [H,W]
    Centering:
      uses ``center_yx`` for both maps when supplied; otherwise uses the GT
      brightest pixel.

    Returns:
      r, prof_gt, prof_pred, frac = (pred - gt)/gt
      (all 1D arrays, trimmed to bins that exist and optional r_max_plot)
    """
    gt = np.asarray(gt_bhw, dtype=np.float64)
    pr = np.asarray(pred_bhw, dtype=np.float64)

    # accept [1,H,W] or [H,W]
    if gt.ndim == 3:
        if gt.shape[0] != 1:
            raise ValueError(f"Expected B=1 for per-sample profile; got gt shape {gt.shape}")
        gt = gt[0]
    if pr.ndim == 3:
        if pr.shape[0] != 1:
            raise ValueError(f"Expected B=1 for per-sample profile; got pred shape {pr.shape}")
        pr = pr[0]

    if gt.ndim != 2 or pr.ndim != 2 or gt.shape != pr.shape:
        raise ValueError(f"Need gt/pred with same shape [H,W]. Got {gt.shape} vs {pr.shape}")

    H, W = gt.shape
    if H != W:
        raise ValueError(f"Expected square maps H==W; got H={H}, W={W}")
    N = H

    if center_yx is None:
        # peak center from GT (robust to NaN/inf)
        flat = np.nan_to_num(gt.ravel(), nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        argmax = int(np.argmax(flat))
        cy, cx = divmod(argmax, N)
    else:
        center = np.asarray(center_yx, dtype=np.float64).reshape(-1)
        if center.size != 2 or not np.all(np.isfinite(center)):
            raise ValueError("center_yx must contain two finite values")
        cy, cx = float(center[0]), float(center[1])
        if not (0.0 <= cy <= H - 1 and 0.0 <= cx <= W - 1):
            raise ValueError("center_yx lies outside the radial-profile map")

    # integer pixel radius bins out to corner
    rmax_pix = int(np.floor(np.sqrt((N - 1) ** 2 + (N - 1) ** 2)))
    n_bins = rmax_pix + 1

    coord = np.arange(N, dtype=np.float64)
    dy = coord - float(cy)
    dx = coord - float(cx)
    rb = np.sqrt((dy * dy)[:, None] + (dx * dx)[None, :]).astype(np.int16).ravel()

    def _annuli_mean(img2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w = img2d.ravel()
        m = np.isfinite(w)
        sums = np.bincount(rb[m], weights=w[m], minlength=n_bins).astype(np.float64)
        cnts = np.bincount(rb[m], minlength=n_bins).astype(np.int64)
        prof = np.full(n_bins, np.nan, dtype=np.float64)
        ok = cnts > 0
        prof[ok] = sums[ok] / cnts[ok]
        return prof, cnts

    prof_gt, cnt_gt = _annuli_mean(gt)
    prof_pr, cnt_pr = _annuli_mean(pr)

    # fractional error per radius bin
    frac = np.full(n_bins, np.nan, dtype=np.float64)
    v = np.isfinite(prof_gt) & np.isfinite(prof_pr) & (np.abs(prof_gt) > float(eps_frac))
    frac[v] = (prof_pr[v] - prof_gt[v]) / prof_gt[v]

    radii = (np.arange(n_bins, dtype=np.float64) * float(pixel_scale))

    # trim bins that exist
    keep = (cnt_gt > 0) | (cnt_pr > 0)
    if r_max_plot is not None:
        keep &= (radii <= float(r_max_plot))

    return radii[keep], prof_gt[keep], prof_pr[keep], frac[keep]

def _profile_input_to_chw(x: ArrayLike, *, name: str) -> np.ndarray:
    """Return one sample/profile input as [C,H,W], preserving bands."""
    arr = _to_numpy_array(x).astype(np.float64, copy=False)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"{name} expects one sample when 4D, got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim == 3:
        # Interpret as [C,H,W].  Legacy [1,H,W] remains valid.
        pass
    else:
        raise ValueError(f"{name} must be [H,W], [C,H,W], or [1,C,H,W], got shape {arr.shape}")
    if arr.ndim != 3 or arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f"{name} expects square map(s) [C,H,W], got shape {arr.shape}")
    return arr


def plot_radial_profiles_gt_vs_pred_and_frac(
    *,
    gt_bhw: np.ndarray,
    pred_bhw: np.ndarray,
    pixel_scale: float,
    out_path_png: Union[str, Path],
    out_path_npz: Optional[Union[str, Path]] = None,
    title: str = "Radial profile",
    xlabel: str = "Radius (arcsec)",
    ylabel: str = "Mean value (annuli)",
    sigma_level: float = 1.0,
    logx: bool = False,
    logy: bool = False,
    r_max_plot: Optional[float] = None,
    min_frac_support: Optional[float] = None,
    eps: float = 1e-12,
    eps_frac: float = 1e-8,
    set_log_ticks: bool = False,
    frac_curve_stat: str = "mean",              # kept for API compatibility
    frac_ylim: Optional[Tuple[float, float]] = None,
    frac_ylim_clip: Tuple[float, float] = (0.05, 1.00),
    frac_tick_decimals: int = 2,
    styles: Optional[Dict[str, Dict[str, Any]]] = None,
    band_names: Optional[list] = None,
    center_yx: Optional[Sequence[float]] = None,
) -> str:
    """
    2-panel radial-profile figure for one sample/run.

    For single-band inputs this behaves like the legacy function.  For
    multiband source/lens-light inputs, each band is plotted as its own GT and
    reconstruction curve on the same axes rather than summing bands into one
    brightness map.
    """
    out_path_png = Path(out_path_png)
    if out_path_npz is not None:
        out_path_npz = Path(out_path_npz)

    gt_chw = _profile_input_to_chw(gt_bhw, name="gt_bhw")
    pr_chw = _profile_input_to_chw(pred_bhw, name="pred_bhw")
    C = max(gt_chw.shape[0], pr_chw.shape[0])
    if gt_chw.shape[0] == 1 and C > 1:
        gt_chw = np.repeat(gt_chw, C, axis=0)
    if pr_chw.shape[0] == 1 and C > 1:
        pr_chw = np.repeat(pr_chw, C, axis=0)
    if gt_chw.shape[0] != C or pr_chw.shape[0] != C:
        raise ValueError(f"Channel mismatch in radial profile: gt C={gt_chw.shape[0]}, pred C={pr_chw.shape[0]}")
    if gt_chw.shape[-2:] != pr_chw.shape[-2:]:
        raise ValueError(f"Spatial mismatch in radial profile: gt {gt_chw.shape}, pred {pr_chw.shape}")

    names = band_names if band_names is not None else _default_band_names(C)
    if len(names) != C:
        names = [f"band{c}" for c in range(C)]

    per_band = []
    for c in range(C):
        r, m_gt, m_pr, f = radial_profile_and_frac_peak_gt_center_single(
            gt_chw[c][None], pr_chw[c][None],
            pixel_scale=float(pixel_scale),
            r_max_plot=r_max_plot,
            eps_frac=float(eps_frac),
            center_yx=center_yx,
        )
        per_band.append((r, m_gt, m_pr, f))

    if out_path_npz is not None:
        payload = {
            "pixel_scale": float(pixel_scale),
            "r_max_plot": None if r_max_plot is None else float(r_max_plot),
            "eps_frac": float(eps_frac),
            "band_names": np.asarray(names, dtype=object),
        }
        for c, (r, m_gt, m_pr, f) in enumerate(per_band):
            tag = str(names[c])
            payload[f"r_{tag}"] = r
            payload[f"gt_{tag}"] = m_gt
            payload[f"pred_{tag}"] = m_pr
            payload[f"frac_{tag}"] = f
        np.savez_compressed(out_path_npz, **payload)

    # If logy requested but nothing positive, disable logy to avoid empty plot.
    if logy:
        has_pos = False
        for _, m_gt, m_pr, _ in per_band:
            has_pos = has_pos or np.any(np.isfinite(m_gt) & (m_gt > 0)) or np.any(np.isfinite(m_pr) & (m_pr > 0))
        if not has_pos:
            logy = False

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(9.2, 8.2), dpi=150, sharex=True,
        gridspec_kw={"height_ratios": [3.0, 2.0]},
        constrained_layout=True,
    )

    def _mask(r_, m_):
        mm = np.isfinite(r_) & np.isfinite(m_)
        if logx:
            mm &= (r_ > 0)
        if logy:
            mm &= (m_ > 0)
        return mm

    all_frac_vals = []
    for c, (r, m_gt, m_pr, f) in enumerate(per_band):
        suffix = "" if C == 1 else f" {names[c]}"
        mg = _mask(r, m_gt)
        mp = _mask(r, m_pr)
        line_gt, = ax0.plot(r[mg], m_gt[mg], ls="-", lw=2.2, label=f"GT{suffix}")
        color = line_gt.get_color()
        ax0.plot(r[mp], m_pr[mp], ls="--", lw=2.0, color=color, label=f"Recon{suffix}")

        mf = np.isfinite(r) & np.isfinite(f)
        if logx:
            mf &= (r > 0)
        if mf.any():
            ax1.plot(r[mf], f[mf], ls="-", marker="o", ms=2.5, lw=1.6, color=color, label=f"frac{suffix}")
            all_frac_vals.append(f[mf])

    if logx:
        ax0.set_xscale("log")
        ax1.set_xscale("log")
    if logy:
        ax0.set_yscale("log")

    ax0.set_title(title)
    ax0.set_ylabel(ylabel)
    ax0.grid(True, linestyle=":", alpha=0.4)
    ax0.legend(loc="best", fontsize=8, ncol=2 if C > 1 else 1)

    ax1.axhline(0.0, color="k", linestyle="--", lw=1.2, label="no bias")
    if all_frac_vals:
        vals = np.concatenate(all_frac_vals)
        if frac_ylim is None:
            ymax = float(np.nanmax(np.abs(vals))) if vals.size else 0.0
            lo_clip, hi_clip = float(frac_ylim_clip[0]), float(frac_ylim_clip[1])
            ymax = float(np.clip(ymax, lo_clip, hi_clip))
            pad = max(0.02, 0.10 * ymax)
            ax1.set_ylim(-(ymax + pad), +(ymax + pad))
        else:
            ax1.set_ylim(float(frac_ylim[0]), float(frac_ylim[1]))

    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(r"(recon − GT) / GT")
    ax1.yaxis.set_major_formatter(FormatStrFormatter(f"%.{int(frac_tick_decimals)}f"))
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=8, ncol=2 if C > 1 else 1)

    if set_log_ticks and (logx or logy):
        _set_log_ticks_like_paper(ax0)

    fig.savefig(out_path_png)
    plt.close(fig)
    return str(out_path_png)

from pathlib import Path
from typing import Optional, Union

def save_radial_profiles_all_runs(
    *,
    image_dir: Union[str, Path],
    full_source_samples: Optional["ArrayLike"] = None,
    full_kappa_samples: Optional["ArrayLike"] = None,
    full_lens_light_samples: Optional["ArrayLike"] = None,
    gt_source: Optional["ArrayLike"] = None,
    gt_kappa: Optional["ArrayLike"] = None,
    gt_lens_light: Optional["ArrayLike"] = None,
    pixel_scale_source: Optional[float] = None,
    pixel_scale_kappa: Optional[float] = None,
    pixel_scale_lens_light: Optional[float] = None,
    kappa_center_yx: Optional["ArrayLike"] = None,
    file_tag: str = "recon",
    frac_curve_stat: str = "mean",
    kappa_logx: bool = True,
    kappa_logy: bool = True,
    source_logx: bool = False,
    source_logy: bool = False,
    lens_light_logx: bool = False,
    lens_light_logy: bool = False,
    eps_frac_kappa: float = 1e-8,
    eps_frac_source: float = 1e-6,
    eps_frac_lens_light: float = 1e-6,
) -> None:
    """Save per-sample/per-run radial profiles for any subset of source, kappa, and lens-light."""
    do_source = full_source_samples is not None
    do_kappa = full_kappa_samples is not None
    do_light = full_lens_light_samples is not None
    if not (do_source or do_kappa or do_light):
        raise ValueError("Provide at least one of full_source_samples, full_kappa_samples, or full_lens_light_samples.")

    if do_source and (gt_source is None or pixel_scale_source is None):
        raise ValueError("Source requested but gt_source/pixel_scale_source is missing.")
    if do_kappa and (gt_kappa is None or pixel_scale_kappa is None):
        raise ValueError("Kappa requested but gt_kappa/pixel_scale_kappa is missing.")
    if do_light and (gt_lens_light is None or pixel_scale_lens_light is None):
        raise ValueError("Lens light requested but gt_lens_light/pixel_scale_lens_light is missing.")

    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)

    src_runs = _runs_to_rbchw(full_source_samples) if do_source else None
    kap_runs = _runs_to_rbchw(full_kappa_samples) if do_kappa else None
    light_runs = _runs_to_rbchw(full_lens_light_samples) if do_light else None

    dims = []
    if do_source:
        if src_runs.ndim != 5: raise ValueError(f"Expected source runs as [R,B,C,H,W], got {src_runs.shape}")
        dims.append(src_runs.shape[:2])
    if do_kappa:
        if kap_runs.ndim != 5: raise ValueError(f"Expected kappa runs as [R,B,C,H,W], got {kap_runs.shape}")
        dims.append(kap_runs.shape[:2])
    if do_light:
        if light_runs.ndim != 5: raise ValueError(f"Expected lens-light runs as [R,B,C,H,W], got {light_runs.shape}")
        dims.append(light_runs.shape[:2])
    R, B = dims[0]
    if any(d != (R, B) for d in dims[1:]):
        raise ValueError(f"Run dims mismatch across provided arrays: {dims}")

    gt_src = _gt_to_bchw(gt_source) if do_source else None
    gt_kap = _gt_to_bchw(gt_kappa) if do_kappa else None
    gt_light = _gt_to_bchw(gt_lens_light) if do_light else None
    if do_source:
        if gt_src.ndim != 4 or gt_src.shape[0] != B:
            raise ValueError(f"GT source shape mismatch: {None if gt_src is None else gt_src.shape}, expected [B,C,H,W] with B={B}")
        gt_src = _align_gt_channels(gt_src, src_runs.shape[2], name="source")
    if do_kappa:
        if gt_kap.ndim != 4 or gt_kap.shape[0] != B:
            raise ValueError(f"GT kappa shape mismatch: {None if gt_kap is None else gt_kap.shape}, expected [B,C,H,W] with B={B}")
        gt_kap = _align_gt_channels(gt_kap, kap_runs.shape[2], name="kappa")
    if do_light:
        if gt_light.ndim != 4 or gt_light.shape[0] != B:
            raise ValueError(f"GT lens-light shape mismatch: {None if gt_light is None else gt_light.shape}, expected [B,C,H,W] with B={B}")
        gt_light = _align_gt_channels(gt_light, light_runs.shape[2], name="lens-light")

    kappa_centers = None
    if kappa_center_yx is not None:
        if not do_kappa:
            raise ValueError("kappa_center_yx was provided without kappa profiles")
        kappa_centers = _to_numpy_array(kappa_center_yx).astype(np.float64, copy=False)
        if kappa_centers.ndim == 1 and kappa_centers.size == 2:
            kappa_centers = kappa_centers.reshape(1, 2)
        if kappa_centers.shape == (1, 2) and B > 1:
            kappa_centers = np.repeat(kappa_centers, B, axis=0)
        if kappa_centers.shape != (B, 2):
            raise ValueError(
                f"kappa_center_yx must have shape [2] or [B,2], got {kappa_centers.shape}"
            )
        if not np.all(np.isfinite(kappa_centers)):
            raise ValueError("kappa_center_yx contains non-finite values")

    for b in range(B):
        sd = image_dir / f"{b:05d}"
        sd.mkdir(parents=True, exist_ok=True)
        gt_src_b = gt_src[b] if do_source else None
        gt_kap_b = gt_kap[b] if do_kappa else None
        gt_light_b = gt_light[b] if do_light else None
        for r in range(R):
            if do_source:
                src_b = src_runs[r, b]
                plot_radial_profiles_gt_vs_pred_and_frac(
                    gt_bhw=gt_src_b, pred_bhw=src_b, pixel_scale=float(pixel_scale_source),
                    out_path_png=sd / f"{file_tag}_run{r:04d}_source_radprof.png",
                    out_path_npz=sd / f"{file_tag}_run{r:04d}_source_radprof.npz",
                    title="Source radial profile (GT vs recon)",
                    xlabel=r"source-plane radius $|\beta|$ [arcsec]",
                    ylabel="mean brightness (annuli)",
                    logx=bool(source_logx), logy=bool(source_logy), set_log_ticks=False,
                    frac_curve_stat=str(frac_curve_stat), eps_frac=float(eps_frac_source),
                    styles={"gt": dict(ls="-", lw=3.2, color="k", label="source GT"),
                            "pred": dict(ls="--", lw=2.8, label="source recon")},
                )
            if do_kappa:
                kap_b = kap_runs[r, b]
                plot_radial_profiles_gt_vs_pred_and_frac(
                    gt_bhw=gt_kap_b, pred_bhw=kap_b, pixel_scale=float(pixel_scale_kappa),
                    out_path_png=sd / f"{file_tag}_run{r:04d}_conv_radprof.png",
                    out_path_npz=sd / f"{file_tag}_run{r:04d}_conv_radprof.npz",
                    title="Convergence radial profile (GT vs recon)",
                    xlabel=r"lens-plane radius $\theta$ [arcsec]",
                    ylabel=r"$\kappa$ (annuli mean)",
                    logx=bool(kappa_logx), logy=bool(kappa_logy), set_log_ticks=True,
                    frac_curve_stat=str(frac_curve_stat), eps_frac=float(eps_frac_kappa),
                    center_yx=None if kappa_centers is None else kappa_centers[b],
                    styles={"gt": dict(ls="-", lw=3.2, color="k", label="kappa GT"),
                            "pred": dict(ls="--", lw=2.8, label="kappa recon")},
                )
            if do_light:
                light_b = light_runs[r, b]
                plot_radial_profiles_gt_vs_pred_and_frac(
                    gt_bhw=gt_light_b, pred_bhw=light_b, pixel_scale=float(pixel_scale_lens_light),
                    out_path_png=sd / f"{file_tag}_run{r:04d}_lens_light_radprof.png",
                    out_path_npz=sd / f"{file_tag}_run{r:04d}_lens_light_radprof.npz",
                    title="Lens-light radial profile (GT vs recon)",
                    xlabel=r"lens-plane radius $\theta$ [arcsec]",
                    ylabel="mean brightness (annuli)",
                    logx=bool(lens_light_logx), logy=bool(lens_light_logy), set_log_ticks=False,
                    frac_curve_stat=str(frac_curve_stat), eps_frac=float(eps_frac_lens_light),
                    styles={"gt": dict(ls="-", lw=3.2, color="k", label="lens-light GT"),
                            "pred": dict(ls="--", lw=2.8, label="lens-light recon")},
                )

# =========================
# Final lens-light visualization overrides
# =========================
def _video_norm_from_gt(gt_data, colorbar_label=None):
    """Return the shared max-based norms used by maintained scientific panels."""
    data = np.asarray(gt_data, dtype=np.float32)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return Normalize(vmin=0.0, vmax=1.0), [0.0, 1.0], ["0", "1"]

    label = "" if colorbar_label is None else str(colorbar_label)
    data_min = float(np.nanmin(finite))
    data_max = float(np.nanmax(finite))
    if label == "Convergence" or ("Intensity" in label) or ("Light" in label):
        norm, ticks, labels = positive_log_norm_from_max(finite)
        return norm, list(ticks), list(labels)
    if not np.isfinite(data_min) or not np.isfinite(data_max) or data_max <= data_min:
        data_min, data_max = 0.0, 1.0
    return Normalize(vmin=data_min, vmax=data_max), [data_min, data_max], [f"{data_min:.3g}", f"{data_max:.3g}"]

def _video_residual_norm():
    return Normalize(vmin=-5.0, vmax=5.0), [-5.0, 0.0, 5.0], ["≤-5", "0", "≥5"]


def _video_latent_gt_residual_norm(kind, gt_data):
    """Return one fixed GT-derived diverging norm for a latent residual pair."""
    arr = np.asarray(gt_data, dtype=np.float32)
    finite = np.abs(arr[np.isfinite(arr)])
    p99 = float(np.nanpercentile(finite, 99.0)) if finite.size else 0.0
    kind = str(kind).strip().lower()
    if kind == "convergence":
        vmax = max(0.1, p99)
        linthresh = min(0.01, max(vmax * 0.1, 1.0e-4))
        norm = SymLogNorm(linthresh=linthresh, linscale=1.0, vmin=-vmax, vmax=vmax, base=10, clip=True)
        candidate = [-vmax, -0.1, -0.01, 0.0, 0.01, 0.1, vmax]
        ticks = []
        for value in candidate:
            if -vmax <= value <= vmax and not any(np.isclose(value, old) for old in ticks):
                ticks.append(float(value))
        labels = [f"{value:.2g}" for value in ticks]
        return norm, ticks, labels, {"norm": "symlog", "vmin": -vmax, "vmax": vmax, "linthresh": linthresh, "gt_p99_abs": p99}
    floor = 0.05 if kind == "source" else 0.01
    vmax = max(floor, 0.2 * p99)
    norm = Normalize(vmin=-vmax, vmax=vmax, clip=True)
    ticks = [-vmax, 0.0, vmax]
    labels = [f"{-vmax:.3g}", "0", f"{vmax:.3g}"]
    return norm, ticks, labels, {"norm": "linear", "vmin": -vmax, "vmax": vmax, "gt_p99_abs": p99}


def _video_residual_clip_fraction(data, norm):
    arr = np.asarray(data, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    vmin = getattr(norm, "vmin", None)
    vmax = getattr(norm, "vmax", None)
    if vmin is None or vmax is None:
        return 0.0
    return float(np.mean((finite < float(vmin)) | (finite > float(vmax))))


def _video_norm_kwargs(norm_tuple):
    norm, ticks, labels = norm_tuple
    return {
        "norm_override": norm,
        "ticks_override": ticks,
        "ticklabels_override": labels,
    }


def _video_convergence_norm_kwargs(data, fallback_data=None):
    """Return a convergence colormap range derived from the supplied data.

    For convergence trajectory videos this helper is intentionally used on
    individual frames for x0hat/x0y/xt/z panels, so those panels can autoscale
    to the current timestep.  The GT convergence panel still uses a fixed
    GT-derived range.
    """
    ref = data if data is not None else fallback_data
    if ref is None:
        ref = np.asarray([0.0, 1.0], dtype=np.float32)
    try:
        arr = np.asarray(ref, dtype=np.float32)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            arr = np.asarray([0.0, 1.0], dtype=np.float32)
    except Exception:
        arr = np.asarray([0.0, 1.0], dtype=np.float32)
    return _video_norm_kwargs(_video_norm_from_gt(arr, "Convergence"))


def _video_lightlike_norm_kwargs(data, fallback_data=None):
    """Return a light-intensity colormap range from the actual plotted data.

    Trajectory videos plot source/lens-light components after applying the
    current fitted amplitude.  The colorbar must therefore be computed from
    that same amplitude-scaled array.  This helper is intentionally used per
    frame/panel for lens-light trajectory panels, matching the dynamic-range
    behavior used for convergence panels.
    """
    ref = data if _array_has_informative_range(data) else fallback_data
    if not _array_has_informative_range(ref):
        ref = np.asarray([0.0, 1.0], dtype=np.float32)
    return _video_norm_kwargs(_video_norm_from_gt(ref, "Light Intensity"))


def _video_sigma_ratio_norm_kwargs(data, *, min_delta=0.05, quantile=0.99):
    """Return one trajectory-wide display range centered on sigma ratio 1."""
    arr = np.asarray(data, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        delta = float(min_delta)
    else:
        delta = max(
            float(np.nanquantile(np.abs(finite - 1.0), float(quantile))),
            float(min_delta),
        )
    vmin = 1.0 - delta
    vmax = 1.0 + delta
    ticks = [vmin, 1.0, vmax]
    labels = [f"{vmin:.3g}", "1", f"{vmax:.3g}"]
    return _video_norm_kwargs((Normalize(vmin=vmin, vmax=vmax), ticks, labels))


def _video_reference_lightlike_for_display(ref):
    """Return a GT/reference light-like panel exactly as provided by the caller.

    In mock mode, posterior_sample_multi/post_eval_multi pass GT source and
    lens-light tensors that have already been scaled by the mock amplitudes used
    to construct the measurement.  Trajectory videos must therefore not multiply
    those reference tensors by the current fitted amp_a/amp_b again.  In
    observation mode the reference tensors are only placeholders, and they should
    also remain unscaled.
    """
    if ref is None:
        return None
    return np.asarray(ref, dtype=np.float32)


def _video_dynamic_symmetric_norm_kwargs(data, *, min_abs=1e-6):
    """Return symmetric colorbar kwargs [-max_abs, max_abs] from plotted data."""
    try:
        arr = np.asarray(data, dtype=np.float32)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            abs_max = float(min_abs)
        else:
            abs_max = max(float(np.nanmax(np.abs(finite))), float(min_abs))
    except Exception:
        abs_max = float(min_abs)
    return _video_norm_kwargs((Normalize(vmin=-abs_max, vmax=abs_max), [-abs_max, 0.0, abs_max], [f"{-abs_max:.3g}", "0", f"{abs_max:.3g}"]))



def _prepare_array_for_imshow(data):
    """Return a 2D image array suitable for matplotlib imshow.

    Scientific light/convergence tensors are often stored as [C,H,W] or
    [H,W,C] in the multiband pipeline.  Matplotlib interprets 3D arrays as RGB
    only when the last dimension is 3/4, which is not what we want for
    photometric bands.  For plotting/saved PNG artifacts, tile multiband arrays
    horizontally while preserving the native tensors on disk.
    """
    arr = np.asarray(data, dtype=np.float32)
    arr = np.squeeze(arr)

    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim == 2:
        return arr

    if arr.ndim == 3:
        # Prefer channel-first when it looks like [C,H,W].  If the last axis is
        # the small band axis, convert [H,W,C] -> [C,H,W].  This deliberately
        # tiles RGB-like [H,W,3/4] scientific band data instead of treating it
        # as a true-color image.
        if arr.shape[0] <= 32 and arr.shape[1] > 1 and arr.shape[2] > 1:
            chw = arr
        elif arr.shape[-1] <= 32 and arr.shape[0] > 1 and arr.shape[1] > 1:
            chw = np.moveaxis(arr, -1, 0)
        else:
            # Ambiguous volumetric data: use the first slice rather than
            # crashing in a diagnostic plot.
            chw = arr.reshape((-1,) + arr.shape[-2:])

        if chw.shape[0] == 1:
            return chw[0]

        # Horizontal montage: [C,H,W] -> [H, C*W + gaps].  A NaN gap makes band
        # boundaries visible while staying ignored by nanmin/nanmax.
        C, H, W = chw.shape
        gap = max(1, W // 64)
        parts = []
        for c in range(C):
            parts.append(chw[c])
            if c != C - 1:
                parts.append(np.full((H, gap), np.nan, dtype=np.float32))
        return np.concatenate(parts, axis=1)

    # Higher-dimensional diagnostic arrays: flatten leading dimensions into a
    # channel axis and tile.  This keeps plotting robust for accidentally
    # unsqueezed [T,C,H,W] snippets while preserving saved .npy tensors.
    flat = arr.reshape((-1,) + arr.shape[-2:])
    return _prepare_array_for_imshow(flat)

def _plot_array_to_image(
    data,
    cmap,
    title,
    colorbar_label=None,
    coords=None,
    coords2=None,
    *,
    norm_override=None,
    ticks_override=None,
    ticklabels_override=None,
):
    """
    Final override with better defaults for light-intensity-like data.

    Supported colorbar_label groups:
      - 'Convergence'
      - any label containing 'Intensity' or 'Light'
      - 'bwr', 'bwr_a', 'bwr_norm', 'Potential'

    norm_override/ticks_override are used by video diagnostics to keep every
    trajectory panel on the same GT-derived data range.
    """
    fig, ax = plt.subplots(figsize=(3, 3), dpi=100)
    data = _prepare_array_for_imshow(data)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        data_min, data_max = 0.0, 1.0
    else:
        data_min, data_max = float(np.nanmin(finite)), float(np.nanmax(finite))
    norm, base_ticks, base_labels = None, [], []
    show_max_tick = True
    r3 = lambda x: round(float(x), 3)
    label = "" if colorbar_label is None else str(colorbar_label)

    if norm_override is not None:
        norm = norm_override
        base_ticks = list(ticks_override or [])
        base_labels = list(ticklabels_override or [f"{float(t):.2g}" for t in base_ticks])
        show_max_tick = False

    elif label == 'Convergence':
        # Saved κ panels use exactly the same max-based three-decade log stretch
        # as maintained trajectory/video and production panels.
        norm, ticks, labels = positive_log_norm_from_max(data)
        base_ticks = list(ticks)
        base_labels = list(labels)
        show_max_tick = False

    elif ('Intensity' in label) or ('Light' in label):
        # Source/lens-light/measurement saved PNGs share the trajectory/video
        # log normalization; no percentile clipping or separate linear stretch.
        norm, ticks, labels = positive_log_norm_from_max(data)
        base_ticks = list(ticks)
        base_labels = list(labels)
        show_max_tick = False

    elif label == 'bwr':
        show_max_tick = False
        norm = SymLogNorm(linthresh=1.0, linscale=1.0, vmin=-10000, vmax=10000, base=10)
        base_ticks = [-10000, -1000, 1000, 10000]
        base_labels = ['≤-10k', '-1k', '1k', '≥10k']

    elif label == 'bwr_a':
        show_max_tick = False
        abs_max = max(abs(data_min), abs(data_max), 1e-6)
        norm = Normalize(vmin=-abs_max, vmax=abs_max)
        base_ticks = [r3(-abs_max), 0, r3(abs_max)]
        base_labels = [f'{r3(-abs_max)}', '0', f'{r3(abs_max)}']

    elif label == 'bwr_norm':
        show_max_tick = False
        # Normalized measurement residuals are intentionally fixed to [-5, 5]
        # so (y_hat - y_n) / sigma panels remain directly comparable across
        # frames and runs.  Unnormalized latent/raw residual panels should use
        # label='bwr_a', which autosets a symmetric range from the plotted data.
        lim = 5.0
        norm = Normalize(vmin=-lim, vmax=lim)
        base_ticks = [r3(-lim), 0, r3(lim)]
        base_labels = [f'{r3(-lim)}', '0', f'{r3(lim)}']

    elif label == 'Potential':
        show_max_tick = False
        norm = Normalize(vmin=r3(data_min), vmax=r3(data_max))
        base_ticks = [r3(data_min), r3(data_max)]
        base_labels = [f"{r3(data_min)}", f"{r3(data_max)}"]

    else:
        norm = Normalize(vmin=r3(data_min), vmax=r3(data_max))

    im = imshow_tensor(ax, data, cmap=cmap, norm=norm)
    ax.set_title(title, fontsize=10)
    ax.axis('off')
    cbar = fig.colorbar(im, ax=ax)
    if colorbar_label:
        cbar.set_label(colorbar_label, fontsize=8)

    final_ticks, final_labels = list(base_ticks), list(base_labels)
    if show_max_tick and len(final_ticks) > 0 and not any(np.isclose(data_max, t) for t in final_ticks if np.isfinite(t)):
        final_ticks.append(r3(data_max))
        final_labels.append(f'{r3(data_max)}')
    if final_ticks:
        sorted_pairs = sorted(zip(final_ticks, final_labels), key=lambda p: p[0])
        final_ticks, final_labels = zip(*sorted_pairs)
        cbar.set_ticks(final_ticks)
        cbar.ax.set_yticklabels(final_labels)

    def _scatter_any(arr, *, color, marker, size=36, lw=1.5):
        if arr is None:
            return
        try:
            if isinstance(arr, torch.Tensor):
                arr = arr.detach().float().cpu().numpy()
            else:
                arr = np.asarray(arr, dtype=float)
        except Exception:
            return
        arr = np.reshape(arr, (-1, 2))
        mask = np.isfinite(arr).all(axis=1)
        arr = arr[mask]
        if arr.size == 0:
            return
        H, W = int(data.shape[0]), int(data.shape[1])
        xs = np.clip(arr[:, 0], 0, W - 1)
        ys = np.clip(arr[:, 1], 0, H - 1)
        ax.scatter(xs, ys, marker=marker, s=size, linewidths=lw,
                   facecolors='none' if marker == 'o' else color,
                   edgecolors=color if marker == 'o' else None,
                   color=None if marker == 'o' else color, zorder=5)

    _scatter_any(coords,  color='red',  marker='x', size=36, lw=1.6)
    _scatter_any(coords2, color='cyan', marker='o', size=28, lw=1.6)

    fig.canvas.draw()
    try:
        img_np = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    except Exception:
        img_np = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img_np = img_np.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return PILImage.fromarray(img_np)

def _save_final_artifacts_per_sample_lens_light(
    out_dir: Path,
    yhat_np, resid_light_np, resid_y_np, resid_yn_np,
    measurement_crop: SpatialCrop,
    x0hat_np=None, x0y_np=None, z_np=None, xt_np=None,
):
    recon_dir = safe_dir(out_dir / "recon")
    resid_dir = safe_dir(out_dir / "residuals")

    if x0hat_np is not None:
        np.save(recon_dir / 'lens_light_x0hat_final.npy', x0hat_np)
        (_plot_array_to_image(x0hat_np, 'gray', 'x0hat (final)', 'Light Intensity')
         ).save(recon_dir / 'lens_light_x0hat_final.png')
        _save_measurement_crop_artifact(
            recon_dir,
            array=x0hat_np,
            crop=measurement_crop,
            stem="lens_light_x0hat_final",
            cmap="gray",
            title="x0hat measurement footprint",
            colorbar_label="Light Intensity",
        )

    if x0y_np is not None:
        np.save(recon_dir / 'lens_light_x0y_final.npy', x0y_np)
        (_plot_array_to_image(x0y_np, 'gray', 'x0y (final)', 'Light Intensity')
         ).save(recon_dir / 'lens_light_x0y_final.png')

    if z_np is not None:
        np.save(recon_dir / 'lens_light_z_final.npy', z_np)
        (_plot_array_to_image(z_np, 'gray', 'z (final)', 'Light Intensity')
         ).save(recon_dir / 'lens_light_z_final.png')

    if xt_np is not None:
        np.save(recon_dir / 'lens_light_xt_final.npy', xt_np)
        (_plot_array_to_image(xt_np, 'gray', 'xt (final)', 'Light Intensity')
         ).save(recon_dir / 'lens_light_xt_final.png')

    np.save(recon_dir / 'y_hat_final.npy', yhat_np)
    (_plot_array_to_image(yhat_np, 'gray', 'y_hat (final)', 'Light Intensity')
     ).save(recon_dir / 'y_hat_final.png')

    if resid_light_np is not None:
        np.save(resid_dir / 'residual_lens_light.npy', resid_light_np)
        (_plot_array_to_image(resid_light_np, 'bwr', 'Residual lens light', 'bwr_a')
         ).save(resid_dir / 'residual_lens_light.png')

    np.save(resid_dir / 'residual_y.npy', resid_y_np)
    (_plot_array_to_image(resid_y_np, 'bwr', 'Residual y', 'bwr_a')
     ).save(resid_dir / 'residual_y.png')

    np.save(resid_dir / 'residual_y_n_norm.npy', resid_yn_np)
    (_plot_array_to_image(resid_yn_np, 'bwr', 'Norm resid y_n', 'bwr_norm')
     ).save(resid_dir / 'residual_y_n_norm.png')

def tensor_to_pils_single(x, cmap="hot", title="", colorbar_label=None):
    pils = []
    if x is None:
        return pils
    for xi in x:
        data = xi.squeeze().detach().cpu().numpy() if hasattr(xi, "detach") else np.asarray(xi).squeeze()
        img = _plot_array_to_image(data, cmap=cmap, title=title, colorbar_label=colorbar_label)
        pils.append(img)
    return pils

def save_mp4_video_lens_light(
    mode,
    gt_lens_light,
    y_n,
    y_gt,
    x0hat_traj,
    y_hat_traj,
    sigma,
    output_path,
    fps=10,
    space=0,
    font=None,
    *,
    x0y_traj=None,
    xt_traj=None,
    grad_first_traj=None,
    grad_last_traj=None,
    z_traj=None,
    grad_traj=None,
    amp_b_traj=None,
    y_gt_source_only=None,
    y_n_source_only=None,
    y_hat_source_only_traj=None,
    observation_mode=False,
):
    import imageio
    from PIL import Image as PILImage, ImageDraw

    def _to_np_single(t):
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy().squeeze()
        return np.squeeze(np.array(t))

    def _to_np_traj(t):
        if t is None:
            return None
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy()
        return np.array(t)

    light_np = _to_np_single(gt_lens_light)
    ygt_np = _to_np_single(y_gt)
    yn_np = _to_np_single(y_n)
    ygt_source_only_np = _to_np_single(y_gt_source_only) if y_gt_source_only is not None else None
    yn_source_only_np = _to_np_single(y_n_source_only) if y_n_source_only is not None else None
    has_source_only_panels = (not bool(observation_mode)) and (ygt_source_only_np is not None) and (yn_source_only_np is not None)

    light_norm_kwargs = _video_lightlike_norm_kwargs(light_np)
    y_norm_kwargs = _video_norm_kwargs(_video_norm_from_gt(ygt_np, "Light Intensity"))
    y_source_only_norm_kwargs = (
        _video_norm_kwargs(_video_norm_from_gt(ygt_source_only_np, "Light Intensity"))
        if ygt_source_only_np is not None else y_norm_kwargs
    )
    resid_norm_kwargs = _video_norm_kwargs(_video_residual_norm())

    img_gt = _plot_array_to_image(light_np, 'gray', 'GT lens light', 'Light Intensity', **light_norm_kwargs)
    width, height = img_gt.size
    title_height = 40
    grid_cols = 7
    grid_w = width * grid_cols + space * (grid_cols - 1)
    grid_h = height * 2 + title_height + space
    blank_tile = PILImage.new("RGB", (width, height), "white")

    x0hat_arr = _to_np_traj(x0hat_traj)
    yhat_arr = _to_np_traj(y_hat_traj)
    if yhat_arr is None:
        raise ValueError("save_mp4_video_multi requires y_hat_traj; measurement panels must show reconstructed y_hat.")
    yhat_source_only_arr = _to_np_traj(y_hat_source_only_traj) if y_hat_source_only_traj is not None else None
    if valid_pixel_mask is not None:
        yn_np = _mask_invalid_for_display(yn_np, valid_pixel_mask)
        ygt_np = _mask_invalid_for_display(ygt_np, valid_pixel_mask)
        yhat_arr = _mask_invalid_for_display(yhat_arr, valid_pixel_mask)
        ygt_source_only_np = _mask_invalid_for_display(ygt_source_only_np, valid_pixel_mask)
        yn_source_only_np = _mask_invalid_for_display(yn_source_only_np, valid_pixel_mask)
        yhat_source_only_arr = _mask_invalid_for_display(yhat_source_only_arr, valid_pixel_mask)
    x0y_arr = _to_np_traj(x0y_traj) if x0y_traj is not None else None
    xt_arr = _to_np_traj(xt_traj) if xt_traj is not None else None
    gf_arr = _to_np_traj(grad_first_traj) if grad_first_traj is not None else None
    gl_arr = _to_np_traj(grad_last_traj) if grad_last_traj is not None else None
    z_arr = _to_np_traj(z_traj) if z_traj is not None else None
    g_arr = _to_np_traj(grad_traj) if grad_traj is not None else None
    amp_arr = _to_np_traj(amp_b_traj) if amp_b_traj is not None else None

    T = x0hat_arr.shape[0]
    writer = _make_mp4_writer(output_path, fps=fps)
    last_frame = None

    def _amp_scalar(idx):
        if amp_arr is None:
            return 1.0
        a = np.asarray(amp_arr[idx]).reshape(-1)
        return float(a[0]) if a.size else 1.0

    for idx in range(T):
        amp_b = _amp_scalar(idx)
        x0hat_np = np.squeeze(x0hat_arr[idx]) * amp_b
        yhat_np = np.squeeze(yhat_arr[idx])
        yhat_source_only_np = np.squeeze(yhat_source_only_arr[idx]) if yhat_source_only_arr is not None else None

        light_ref_np = _video_reference_lightlike_for_display(light_np)
        light_ref_norm_kwargs_i = _video_lightlike_norm_kwargs(light_ref_np)
        light_x0hat_norm_kwargs_i = _video_lightlike_norm_kwargs(x0hat_np)
        if mode == 'daps':
            aux_np = (np.squeeze(x0y_arr[idx]) if x0y_arr is not None else np.squeeze(x0hat_arr[idx])) * amp_b
            xt_np = (np.squeeze(xt_arr[idx]) if xt_arr is not None else np.squeeze(x0hat_arr[idx])) * amp_b
            aux_norm_kwargs_i = _video_lightlike_norm_kwargs(aux_np)
            xt_norm_kwargs_i = _video_lightlike_norm_kwargs(xt_np)
            gfirst = np.squeeze(gf_arr[idx]) if gf_arr is not None else np.zeros_like(x0hat_np)
            glast  = np.squeeze(gl_arr[idx]) if gl_arr is not None else np.zeros_like(x0hat_np)
            top = [
                _plot_array_to_image(light_ref_np, 'gray', 'GT lens light', 'Light Intensity', **light_ref_norm_kwargs_i),
                _plot_array_to_image(x0hat_np, 'gray', 'x0hat', 'Light Intensity', **light_x0hat_norm_kwargs_i),
                _plot_array_to_image(aux_np, 'gray', 'x0y', 'Light Intensity', **aux_norm_kwargs_i),
                _plot_array_to_image(xt_np, 'gray', 'xt', 'Light Intensity', **xt_norm_kwargs_i),
                _plot_array_to_image(np.nan_to_num(x0hat_np - light_ref_np, copy=False), 'bwr', 'Residual light', 'bwr_a'),
                _plot_array_to_image(gfirst, 'bwr', 'grad(first)', 'bwr'),
                _plot_array_to_image(glast, 'bwr', 'grad(last)', 'bwr'),
            ]
        elif mode == 'pnpdm':
            z_np = (np.squeeze(z_arr[idx]) if z_arr is not None else np.squeeze(x0hat_arr[idx])) * amp_b
            z_norm_kwargs_i = _video_lightlike_norm_kwargs(z_np)
            gfirst = np.squeeze(gf_arr[idx]) if gf_arr is not None else np.zeros_like(x0hat_np)
            glast  = np.squeeze(gl_arr[idx]) if gl_arr is not None else np.zeros_like(x0hat_np)
            top = [
                _plot_array_to_image(light_ref_np, 'gray', 'GT lens light', 'Light Intensity', **light_ref_norm_kwargs_i),
                _plot_array_to_image(x0hat_np, 'gray', 'x0hat', 'Light Intensity', **light_x0hat_norm_kwargs_i),
                _plot_array_to_image(z_np, 'gray', 'z', 'Light Intensity', **z_norm_kwargs_i),
                _plot_array_to_image(np.nan_to_num(x0hat_np - light_ref_np, copy=False), 'bwr', 'Residual light', 'bwr_a'),
                _plot_array_to_image(gfirst, 'bwr', 'grad(first)', 'bwr'),
                _plot_array_to_image(glast, 'bwr', 'grad(last)', 'bwr'),
                blank_tile,
            ]
        else:
            xt_np = (np.squeeze(xt_arr[idx]) if xt_arr is not None else np.squeeze(x0hat_arr[idx])) * amp_b
            xt_norm_kwargs_i = _video_lightlike_norm_kwargs(xt_np)
            g_np = np.squeeze(g_arr[idx]) if g_arr is not None else np.zeros_like(x0hat_np)
            top = [
                _plot_array_to_image(light_ref_np, 'gray', 'GT lens light', 'Light Intensity', **light_ref_norm_kwargs_i),
                _plot_array_to_image(x0hat_np, 'gray', 'x0hat', 'Light Intensity', **light_x0hat_norm_kwargs_i),
                _plot_array_to_image(xt_np, 'gray', 'xt', 'Light Intensity', **xt_norm_kwargs_i),
                _plot_array_to_image(np.nan_to_num(x0hat_np - light_ref_np, copy=False), 'bwr', 'Residual light', 'bwr_a'),
                _plot_array_to_image(g_np, 'bwr', 'grad', 'bwr'),
                blank_tile,
                blank_tile,
            ]

        resid_yn, _, _ = _sigma_normalize_image(yhat_np - yn_np, sigma)
        resid_aux_yn = None
        if yhat_aux_np is not None:
            resid_aux_yn, _, _ = _sigma_normalize_image(yhat_aux_np - yn_np, sigma)
        has_yhat_minus_light_panel_i = _video_has_yhat_minus_light_panel(yhat_source_only_np, light_x0hat_np)
        yhat_source_only_norm_kwargs_i = _video_lightlike_norm_kwargs(yhat_source_only_np) if has_yhat_minus_light_panel_i else y_norm_kwargs
        yhat_source_only_aux_norm_kwargs_i = (
            _video_lightlike_norm_kwargs(yhat_source_only_aux_np)
            if yhat_source_only_aux_np is not None else yhat_source_only_norm_kwargs_i
        )
        aux_total_title = "ŷ x0hat" if mode == "daps" else ("ŷ z" if mode == "pnpdm" else "ŷ aux")
        aux_source_title = "ŷ x0hat − light̂" if mode == "daps" else ("ŷ z − light̂" if mode == "pnpdm" else "ŷ aux − light̂")
        aux_resid_title = "(ŷx0hat−yₙ)/σ" if mode == "daps" else ("(ŷz−yₙ)/σ" if mode == "pnpdm" else "(ŷaux−yₙ)/σ")
        main_total_title = "ŷ x0y" if mode == "daps" else ("ŷ x" if mode == "pnpdm" else "ŷ")
        main_source_title = "ŷ x0y − light̂" if mode == "daps" else ("ŷ x − light̂" if mode == "pnpdm" else "ŷ − light̂")
        main_resid_title = "(ŷx0y−yₙ)/σ" if mode == "daps" else ("(ŷx−yₙ)/σ" if mode == "pnpdm" else "(ŷ−yₙ)/σ")

        aux_panels = []
        if yhat_aux_np is not None:
            aux_panels.append(_plot_array_to_image(yhat_aux_np, "gray", aux_total_title, "Light Intensity", **y_norm_kwargs))
            if yhat_source_only_aux_np is not None:
                aux_panels.append(_plot_array_to_image(yhat_source_only_aux_np, "gray", aux_source_title, "Light Intensity", **yhat_source_only_aux_norm_kwargs_i))
            aux_panels.append(_plot_array_to_image(resid_aux_yn, "bwr", aux_resid_title, "bwr_norm", **resid_norm_kwargs))

        if has_source_only_panels and yhat_source_only_np is not None:
            resid_y_source_only = np.nan_to_num(yhat_source_only_np - ygt_source_only_np, copy=False)
            rows.append([
                _plot_array_to_image(y_ref_np, "gray", y_ref_title, "Light Intensity", coords=theta_ij, coords2=None, **y_norm_kwargs),
                _plot_array_to_image(yn_np, "gray", "yₙ", "Light Intensity", coords=theta_ij, coords2=None, **y_norm_kwargs),
                _plot_array_to_image(yn_source_only_np, "gray", "yₙ - light", "Light Intensity", **y_source_only_norm_kwargs),
                *aux_panels,
                _plot_array_to_image(yhat_np, "gray", main_total_title, "Light Intensity", **y_norm_kwargs),
                _plot_array_to_image(yhat_source_only_np, "gray", main_source_title, "Light Intensity", **y_source_only_norm_kwargs),
                _plot_array_to_image(resid_yn, "bwr", main_resid_title, "bwr_norm", **resid_norm_kwargs),
                _plot_array_to_image(resid_y_source_only, "bwr", "(ŷ-light̂)-(y-light)", "bwr_a"),
            ])
        elif has_yhat_minus_light_panel_i:
            rows.append([
                _plot_array_to_image(y_ref_np, "gray", y_ref_title, "Light Intensity", coords=theta_ij, coords2=None, **y_norm_kwargs),
                _plot_array_to_image(yn_np, "gray", "yₙ", "Light Intensity", coords=theta_ij, coords2=None, **y_norm_kwargs),
                *aux_panels,
                _plot_array_to_image(yhat_np, "gray", main_total_title, "Light Intensity", **y_norm_kwargs),
                _plot_array_to_image(yhat_source_only_np, "gray", main_source_title, "Light Intensity", **yhat_source_only_norm_kwargs_i),
                _plot_array_to_image(resid_yn, "bwr", main_resid_title, "bwr_norm", **resid_norm_kwargs),
                _plot_array_to_image(resid_y, "bwr", raw_resid_title, "bwr_a"),
            ])
        else:
            rows.append([
                _plot_array_to_image(y_ref_np, "gray", y_ref_title, "Light Intensity", coords=theta_ij, coords2=None, **y_norm_kwargs),
                _plot_array_to_image(yn_np, "gray", "yₙ", "Light Intensity", coords=theta_ij, coords2=None, **y_norm_kwargs),
                *aux_panels,
                _plot_array_to_image(yhat_np, "gray", main_total_title, "Light Intensity", **y_norm_kwargs),
                _plot_array_to_image(resid_yn, "bwr", main_resid_title, "bwr_norm", **resid_norm_kwargs),
                _plot_array_to_image(resid_y, "bwr", raw_resid_title, "bwr_a"),
            ])

        canvas = PILImage.new("RGB", (grid_w, grid_h), "white")
        draw = ImageDraw.Draw(canvas)
        title = f"Iteration: {idx + 1} | amp_b={amp_b:.3g}"
        try:
            tw = draw.textlength(title, font=font) if font else draw.textlength(title)
        except Exception:
            tw = len(title) * 7
        draw.text(((grid_w - tw)//2, 10), title, fill="black", font=font)

        xoff = 0
        for img in top:
            canvas.paste(img, (xoff, title_height))
            xoff += width + space
        xoff = 0
        for img in bottom:
            canvas.paste(img, (xoff, title_height + height))
            xoff += width + space

        arr = np.array(canvas)
        _append_video_frame(writer, arr)
        last_frame = arr
    writer.close()
    if last_frame is not None:
        PILImage.fromarray(last_frame).save((output_path[:-4] + "_last.png") if output_path.lower().endswith(".mp4") else (output_path + "_last.png"))




def _video_has_yhat_minus_light_panel(yhat_source_only_data, lens_light_data):
    """Return True when a trajectory video can display y_hat with lens light removed.

    The panel is meaningful only when the caller provides the explicit
    source-only forward trajectory and the run actually has a lens-light
    trajectory/component.  This prevents source-only or no-light runs from
    showing a duplicated y_hat panel.
    """
    return (yhat_source_only_data is not None) and (lens_light_data is not None)

def _array_has_informative_range(data, *, min_dynamic=1e-8):
    if data is None:
        return False
    try:
        arr = np.asarray(data, dtype=np.float32)
        finite = arr[np.isfinite(arr)]
    except Exception:
        return False
    if finite.size == 0:
        return False
    vmin = float(np.nanmin(finite))
    vmax = float(np.nanmax(finite))
    return bool(np.isfinite(vmin) and np.isfinite(vmax) and (vmax - vmin) > float(min_dynamic) and vmax > 0)


def _video_norm_from_ref_or_data(ref, data, colorbar_label):
    """Use GT/placeholder range only if informative; otherwise use the plotted data.

    Observation mode uses placeholder GT source/kappa/lens-light tensors.  A
    placeholder all-zero GT should not force a black/empty trajectory video; in
    that case the plotted latent frame supplies the color range.
    """
    if _array_has_informative_range(ref):
        return _video_norm_from_gt(ref, colorbar_label)
    if _array_has_informative_range(data):
        return _video_norm_from_gt(data, colorbar_label)
    return _video_norm_from_gt(np.asarray([0.0, 1.0], dtype=np.float32), colorbar_label)


def tensor_to_pils_single_by_band(x, cmap="hot", title="", colorbar_label=None, bands=None):
    """Return per-sample, per-band PIL images for [B,C,H,W] tensors.

    Output is a list of dictionaries: out[b][band_name] = PIL image.  This is
    used for saved sample diagnostics where a multiband montage plus one
    colorbar can become unreadable/squeezed.
    """
    out = []
    if x is None:
        return out
    band_names = None if bands is None else [str(b) for b in bands]
    for xi in x:
        arr = xi.detach().cpu().numpy() if hasattr(xi, "detach") else np.asarray(xi)
        arr = np.asarray(arr, dtype=np.float32)
        arr = np.squeeze(arr)
        if arr.ndim == 2:
            arr = arr[None]
        elif arr.ndim == 3:
            if arr.shape[0] <= 64 and arr.shape[1] > 1 and arr.shape[2] > 1:
                pass
            elif arr.shape[-1] <= 64 and arr.shape[0] > 1 and arr.shape[1] > 1:
                arr = np.moveaxis(arr, -1, 0)
            else:
                arr = arr.reshape((-1,) + arr.shape[-2:])
        else:
            arr = arr.reshape((-1,) + arr.shape[-2:])
        C = int(arr.shape[0])
        names = band_names if band_names is not None and len(band_names) >= C else [str(i) for i in range(C)]
        sample = {}
        for c in range(C):
            bname = str(names[c])
            btitle = f"{title} {bname}" if C > 1 and title else title
            sample[bname] = _plot_array_to_image(arr[c], cmap=cmap, title=btitle, colorbar_label=colorbar_label)
        out.append(sample)
    return out


def save_mp4_video_multiband_latents_panel(
    *,
    gt_source,
    gt_conv,
    src_x0hat_traj,
    conv_x0hat_traj,
    output_path,
    gt_lens_light=None,
    light_x0hat_traj=None,
    y_hat_traj=None,
    y_hat_source_only_traj=None,
    gt_y=None,
    y_n=None,
    bands=None,
    fps=10,
    space=4,
    font=None,
    amp_a_traj=None,
    amp_b_traj=None,
    mode="daps",
    src_aux_traj=None,
    conv_aux_traj=None,
    light_aux_traj=None,
    observation_mode=False,
    valid_pixel_mask=None,
):
    """Render an all-band latent trajectory panel.

    Layout, for every band row:
      source:      GT | x0hat/x | x0y/z
      convergence: GT | x0hat/x | x0y/z
      lens light:  GT | x0hat/x | x0y/z  (when lens light exists)
      measurement: y_hat/y_n | y_hat-light_hat | GT

    The function keeps convergence one-channel internally and repeats it across
    rows only for display.  Source, lens-light, and measurement panels are
    selected per band.  Light-like colorbar ranges are computed per band so a
    large-amplitude band does not set the dynamic range for every other band.
    """
    from PIL import Image as PILImage, ImageDraw

    def _np(t):
        if t is None:
            return None
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    def _strip_single_batch(a):
        if a is None:
            return None
        a = np.asarray(a)
        if a.ndim >= 4 and a.shape[0] == 1:
            return a[0]
        return a

    def _as_chw(a, *, fallback_C=None):
        if a is None:
            return None
        a = np.asarray(a, dtype=np.float32)
        a = np.squeeze(a)
        if a.ndim == 0:
            return a.reshape(1, 1, 1)
        if a.ndim == 1:
            return a.reshape(1, 1, -1)
        if a.ndim == 2:
            return a[None]
        if a.ndim == 3:
            # Scientific multiband data are either [C,H,W] or [H,W,C].  Prefer
            # channel-first when a small leading axis is present, otherwise move
            # a small trailing axis to the front.
            if a.shape[0] <= 64 and a.shape[1] > 1 and a.shape[2] > 1:
                return a
            if a.shape[-1] <= 64 and a.shape[0] > 1 and a.shape[1] > 1:
                return np.moveaxis(a, -1, 0)
            return a.reshape((-1,) + a.shape[-2:])
        # Flatten all leading dimensions except H,W into channel-like rows.
        return a.reshape((-1,) + a.shape[-2:])

    def _as_tchw(a):
        if a is None:
            return None
        a = np.asarray(a, dtype=np.float32)
        a = np.squeeze(a)
        if a.ndim == 2:
            return a.reshape(1, 1, *a.shape)
        if a.ndim == 3:
            # [T,H,W]
            return a[:, None]
        if a.ndim == 4:
            # [T,C,H,W] or [T,H,W,C]
            if a.shape[1] <= 64 and a.shape[2] > 1 and a.shape[3] > 1:
                return a
            if a.shape[-1] <= 64 and a.shape[1] > 1 and a.shape[2] > 1:
                return np.moveaxis(a, -1, 1)
            return a.reshape((a.shape[0], -1) + a.shape[-2:])
        if a.ndim >= 5:
            # [T,B,C,H,W] from unsliced trajectory: keep the first batch entry.
            if a.shape[1] == 1:
                return _as_tchw(a[:, 0])
            return _as_tchw(a[:, 0])
        return None

    def _band_count_chw(a):
        return 0 if a is None else int(a.shape[0])

    def _band_count_tchw(a):
        return 0 if a is None else int(a.shape[1])

    gt_src = _as_chw(_strip_single_batch(_np(gt_source)))
    gt_conv_np = _as_chw(_strip_single_batch(_np(gt_conv)))
    gt_light = _as_chw(_strip_single_batch(_np(gt_lens_light)))
    gt_y_np = _as_chw(_strip_single_batch(_np(gt_y)))
    y_n_np = _as_chw(_strip_single_batch(_np(y_n)))
    valid_mask_chw = _as_chw(_strip_single_batch(_np(valid_pixel_mask))) if valid_pixel_mask is not None else None

    src_main = _as_tchw(_np(src_x0hat_traj))
    conv_main = _as_tchw(_np(conv_x0hat_traj))
    light_main = _as_tchw(_np(light_x0hat_traj))
    yhat_tr = _as_tchw(_np(y_hat_traj))
    if yhat_tr is None:
        raise ValueError("save_mp4_video_multiband_latents_panel requires y_hat_traj; measurement panels must show reconstructed y_hat.")
    yhat_source_only_tr = _as_tchw(_np(y_hat_source_only_traj))
    src_aux = _as_tchw(_np(src_aux_traj))
    conv_aux = _as_tchw(_np(conv_aux_traj))
    light_aux = _as_tchw(_np(light_aux_traj))
    amp_a = _np(amp_a_traj)
    amp_b = _np(amp_b_traj)

    if gt_src is None or src_main is None or conv_main is None:
        return None

    C = max(
        1,
        _band_count_chw(gt_src), _band_count_chw(gt_light), _band_count_chw(gt_y_np), _band_count_chw(y_n_np),
        _band_count_tchw(src_main), _band_count_tchw(light_main), _band_count_tchw(yhat_tr),
    )
    band_names = [str(b) for b in (bands if bands is not None else list(range(C)))]
    if len(band_names) < C:
        band_names += [str(i) for i in range(len(band_names), C)]

    T = int(src_main.shape[0])
    has_light = (gt_light is not None) or (light_main is not None) or (light_aux is not None)
    mode_l = str(mode or "").lower()
    if mode_l == "daps":
        main_label, aux_label = "x0hat", "x0y"
    elif mode_l == "pnpdm":
        main_label, aux_label = "x", "z"
    elif mode_l == "dps":
        main_label, aux_label = "x0hat", "xt"
    else:
        main_label, aux_label = "x", "aux"

    def _select_chw(chw, c, like=None):
        if chw is None:
            if like is not None:
                return np.zeros_like(like, dtype=np.float32)
            H = W = 128
            return np.zeros((H, W), dtype=np.float32)
        idx = c if chw.shape[0] > 1 and c < chw.shape[0] else 0
        return np.asarray(chw[idx], dtype=np.float32)

    def _select_tchw(tchw, ti, c, like=None):
        if tchw is None:
            return _select_chw(None, c, like=like)
        ti = min(ti, tchw.shape[0] - 1)
        idx = c if tchw.shape[1] > 1 and c < tchw.shape[1] else 0
        return np.asarray(tchw[ti, idx], dtype=np.float32)

    def _amp_at(arr, idx, c, default=1.0):
        if arr is None:
            return float(default)
        try:
            a = np.asarray(arr[idx], dtype=np.float32).reshape(-1)
        except Exception:
            a = np.asarray(arr, dtype=np.float32).reshape(-1)
        if a.size == C:
            return float(a[c])
        if a.size:
            return float(a[min(c, a.size - 1)])
        return float(default)

    # Determine tile size from the first source GT panel.
    first_src_norm = _video_norm_kwargs(_video_norm_from_gt(_select_chw(gt_src, 0), "Light Intensity"))
    tile_w, tile_h = _plot_array_to_image(_select_chw(gt_src, 0), "gray", "", "Light Intensity", **first_src_norm).size
    title_height = 54
    row_label_w = 90

    ref_label = "ref" if bool(observation_mode) else "GT"
    meas_ref_label = "observed y" if bool(observation_mode) else "measurement GT"
    columns = [
        (f"src {ref_label}", "source_gt"),
        (f"src {main_label}", "source_main"),
        (f"src {aux_label}", "source_aux"),
        (f"kap {ref_label}", "conv_gt"),
        (f"kap {main_label}", "conv_main"),
        (f"kap {aux_label}", "conv_aux"),
    ]
    if has_light:
        columns.extend([
            (f"light {ref_label}", "light_gt"),
            (f"light {main_label}", "light_main"),
            (f"light {aux_label}", "light_aux"),
        ])
    columns.append(("reconstructed y", "measurement"))
    if has_light and yhat_source_only_tr is not None:
        columns.append(("reconstructed y-light", "measurement_source_only"))
    columns.append((meas_ref_label, "measurement_gt"))

    n_cols = len(columns)
    grid_w = row_label_w + n_cols * tile_w + (n_cols - 1) * space
    grid_h = title_height + C * tile_h + (C - 1) * space
    writer = _make_mp4_writer(output_path, fps=fps)
    last_frame = None

    for ti in range(T):
        canvas = PILImage.new("RGB", (grid_w, grid_h), "white")
        draw = ImageDraw.Draw(canvas)
        for j, (title, _) in enumerate(columns):
            draw.text((row_label_w + j * (tile_w + space) + 4, 8), title, fill=(0, 0, 0), font=font)

        for c in range(C):
            y0 = title_height + c * (tile_h + space)
            draw.text((8, y0 + tile_h // 2 - 8), f"band {band_names[c]}", fill=(0, 0, 0), font=font)

            a = _amp_at(amp_a, ti, c, 1.0)
            b = _amp_at(amp_b, ti, c, 1.0)
            gt_src_c = _select_chw(gt_src, c)
            gt_src_phys_c = _video_reference_lightlike_for_display(gt_src_c)
            src_main_c = _select_tchw(src_main, ti, c, like=gt_src_c) * a
            src_aux_c = _select_tchw(src_aux if src_aux is not None else src_main, ti, c, like=gt_src_c) * a

            gt_conv_c = _select_chw(gt_conv_np, 0)
            conv_main_c = _select_tchw(conv_main, ti, 0, like=gt_conv_c)
            conv_aux_c = _select_tchw(conv_aux if conv_aux is not None else conv_main, ti, 0, like=gt_conv_c)

            gt_light_c = _select_chw(gt_light, c, like=gt_src_c) if has_light else None
            gt_light_phys_c = _video_reference_lightlike_for_display(gt_light_c) if gt_light_c is not None else None
            light_main_c = _select_tchw(light_main, ti, c, like=(gt_light_c if gt_light_c is not None else gt_src_c)) * b if has_light else None
            light_aux_c = _select_tchw(light_aux if light_aux is not None else light_main, ti, c, like=(gt_light_c if gt_light_c is not None else gt_src_c)) * b if has_light else None

            y_obs_c = _select_chw(y_n_np, c, like=gt_src_c)
            if bool(observation_mode):
                y_ref_c = y_obs_c
            else:
                if gt_y_np is None:
                    raise ValueError("Mock-mode trajectory plotting requires gt_y for the measurement reference.")
                y_ref_c = _select_chw(gt_y_np, c, like=y_obs_c)
            y_hat_c = _select_tchw(yhat_tr, ti, c, like=y_obs_c)
            y_hat_source_only_c = (
                _select_tchw(yhat_source_only_tr, ti, c, like=y_obs_c)
                if yhat_source_only_tr is not None else None
            )
            if valid_mask_chw is not None:
                valid_c = _select_chw(valid_mask_chw, c, like=y_obs_c).astype(bool)
                y_obs_c = _mask_invalid_for_display(y_obs_c, valid_c)
                y_hat_c = _mask_invalid_for_display(y_hat_c, valid_c)
                if y_hat_source_only_c is not None:
                    y_hat_source_only_c = _mask_invalid_for_display(y_hat_source_only_c, valid_c)

            if bool(observation_mode):
                conv_ref_for_norm = conv_main_c
            else:
                conv_ref_for_norm = gt_conv_c
            source_ref_norm = _video_lightlike_norm_kwargs(gt_src_phys_c)
            source_main_norm = _video_lightlike_norm_kwargs(src_main_c)
            source_aux_norm = _video_lightlike_norm_kwargs(src_aux_c)
            conv_norm = _video_convergence_norm_kwargs(conv_ref_for_norm if _array_has_informative_range(conv_ref_for_norm) else conv_main_c)
            meas_norm = _video_norm_kwargs(_video_norm_from_ref_or_data(y_ref_c, y_hat_c, "Light Intensity"))

            data_by_key = {
                "source_gt": (gt_src_phys_c, "gray", "Light Intensity", source_ref_norm),
                "source_main": (src_main_c, "gray", "Light Intensity", source_main_norm),
                "source_aux": (src_aux_c, "gray", "Light Intensity", source_aux_norm),
                "conv_gt": (gt_conv_c, "hot", "Convergence", conv_norm),
                "conv_main": (conv_main_c, "hot", "Convergence", conv_norm),
                "conv_aux": (conv_aux_c, "hot", "Convergence", conv_norm),
                "measurement": (y_hat_c, "gray", "Light Intensity", meas_norm),
                "measurement_gt": (y_ref_c, "gray", "Light Intensity", meas_norm),
            }
            if has_light and y_hat_source_only_c is not None:
                data_by_key["measurement_source_only"] = (
                    y_hat_source_only_c,
                    "gray",
                    "Light Intensity",
                    _video_lightlike_norm_kwargs(y_hat_source_only_c),
                )
            if has_light:
                data_by_key.update({
                    "light_gt": (gt_light_phys_c, "gray", "Light Intensity", _video_lightlike_norm_kwargs(gt_light_phys_c)),
                    "light_main": (light_main_c, "gray", "Light Intensity", _video_lightlike_norm_kwargs(light_main_c)),
                    "light_aux": (light_aux_c, "gray", "Light Intensity", _video_lightlike_norm_kwargs(light_aux_c)),
                })

            for j, (_, key) in enumerate(columns):
                arr, cmap, label, norm_kwargs = data_by_key[key]
                tile = _plot_array_to_image(arr, cmap, "", label, **(norm_kwargs or {}))
                canvas.paste(tile, (row_label_w + j * (tile_w + space), y0))

        frame = np.asarray(canvas)
        _append_video_frame(writer, frame)
        last_frame = frame

    if last_frame is not None:
        _append_video_frame(writer, last_frame)
    writer.close()
    if last_frame is not None:
        last_path = (output_path[:-4] + "_last.png") if str(output_path).lower().endswith(".mp4") else (str(output_path) + "_last.png")
        PILImage.fromarray(_prepare_video_frame(last_frame)).save(last_path)
    return output_path

def save_mp4_video_source_planes(
    mode,
    *,
    source_plane_labels,
    gt_source,
    gt_conv,
    gt_lens_light,
    src_x0hat_traj,
    src_aux_traj,
    src_xt_traj,
    conv_x0hat_traj,
    conv_aux_traj,
    conv_xt_traj,
    light_x0hat_traj,
    light_aux_traj,
    light_xt_traj,
    src_grad_first_traj,
    src_grad_last_traj,
    conv_grad_first_traj,
    conv_grad_last_traj,
    light_grad_first_traj,
    light_grad_last_traj,
    amp_a_traj,
    amp_b_traj,
    display_y,
    display_valid_pixel_mask,
    likelihood_y,
    likelihood_valid_pixel_mask,
    y_hat_full_traj,
    y_hat_aux_full_traj,
    y_hat_source_only_full_traj,
    y_hat_source_only_aux_full_traj,
    y_hat_likelihood_traj,
    y_hat_aux_likelihood_traj,
    sigma,
    output_path,
    fps=10,
    space=4,
    font=None,
    observation_mode=True,
):
    """Render one physical-band trajectory with multiple independent source planes.

    Source planes get separate latent rows.  Shared convergence, lens light, and
    measurement are rendered once.  Full measurement panels use detector
    validity only; normalized residual panels use the actual likelihood mask.
    """
    from PIL import Image as PILImage, ImageDraw

    labels = [str(v) for v in source_plane_labels]
    P = len(labels)
    if P < 1:
        raise ValueError("source_plane_labels must contain at least one plane")

    def _np(t):
        if t is None:
            return None
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    def _single(t):
        arr = _np(t)
        return None if arr is None else np.squeeze(arr)

    src_prior = _np(src_x0hat_traj)
    src_aux = _np(src_aux_traj)
    src_xt = _np(src_xt_traj)
    if src_prior is None or src_prior.ndim != 4 or int(src_prior.shape[1]) != P:
        raise ValueError(
            "source-plane video expects src_x0hat_traj [T,P,H,W]; "
            f"got {None if src_prior is None else tuple(src_prior.shape)} for P={P}"
        )
    T = int(src_prior.shape[0])

    arrays = {
        "src_aux": src_aux,
        "src_xt": src_xt,
        "conv_prior": _np(conv_x0hat_traj),
        "conv_aux": _np(conv_aux_traj),
        "conv_xt": _np(conv_xt_traj),
        "light_prior": _np(light_x0hat_traj),
        "light_aux": _np(light_aux_traj),
        "light_xt": _np(light_xt_traj),
        "src_g1": _np(src_grad_first_traj),
        "src_gl": _np(src_grad_last_traj),
        "conv_g1": _np(conv_grad_first_traj),
        "conv_gl": _np(conv_grad_last_traj),
        "light_g1": _np(light_grad_first_traj),
        "light_gl": _np(light_grad_last_traj),
        "y_full": _np(y_hat_full_traj),
        "y_aux_full": _np(y_hat_aux_full_traj),
        "y_src_full": _np(y_hat_source_only_full_traj),
        "y_src_aux_full": _np(y_hat_source_only_aux_full_traj),
        "y_lik": _np(y_hat_likelihood_traj),
        "y_aux_lik": _np(y_hat_aux_likelihood_traj),
        "amp_a": _np(amp_a_traj),
        "amp_b": _np(amp_b_traj),
    }
    for name, arr in arrays.items():
        if arr is not None and name not in {"amp_a", "amp_b"} and int(arr.shape[0]) != T:
            raise ValueError(f"source-plane video {name} has T={arr.shape[0]}, expected {T}")

    display = _single(display_y)
    likelihood = _single(likelihood_y)
    if display is None or likelihood is None:
        raise ValueError("source-plane video requires display_y and likelihood_y")
    display = _mask_invalid_for_display(display, display_valid_pixel_mask)

    gt_src = _np(gt_source)
    gt_kappa = _single(gt_conv)
    gt_light = _single(gt_lens_light)
    detector_mask = display_valid_pixel_mask
    likelihood_mask = likelihood_valid_pixel_mask

    def _frame(arr, i, channel=None):
        if arr is None:
            return None
        out = arr[i]
        if channel is not None:
            out = out[channel]
        return np.squeeze(out)

    def _amp_plane(i, p):
        arr = arrays["amp_a"]
        if arr is None:
            return 1.0
        vals = np.asarray(arr[i]).reshape(-1)
        if vals.size == 1:
            return float(vals[0])
        if vals.size != P:
            raise ValueError(f"source amplitude trajectory has {vals.size} values, expected 1 or P={P}")
        return float(vals[p])

    def _amp_light(i):
        arr = arrays["amp_b"]
        if arr is None:
            return 1.0
        vals = np.asarray(arr[i]).reshape(-1)
        return float(vals[0]) if vals.size else 1.0

    # Resolve tile size from one source plane, not from the P-channel tensor.
    probe = np.squeeze(src_prior[0, 0])
    tile_w, tile_h = _plot_array_to_image(probe, "gray", labels[0], "Light Intensity").size
    title_height = 48
    n_cols = 7
    have_light = arrays["light_prior"] is not None
    n_rows = P + 1 + (1 if have_light else 0) + 1
    grid_w = n_cols * tile_w + (n_cols - 1) * space
    grid_h = title_height + n_rows * tile_h + (n_rows - 1) * space
    blank = PILImage.new("RGB", (tile_w, tile_h), "white")
    writer = _make_mp4_writer(output_path, fps=fps)
    last_frame = None
    resid_norm_kwargs = _video_norm_kwargs(_video_residual_norm())

    if mode == "daps":
        prior_name, like_name, state_name = "x0hat", "x0y", "xt"
    elif mode == "pnpdm":
        prior_name, like_name, state_name = "x", "z", "state"
    else:
        prior_name, like_name, state_name = "prior", "aux", "state"

    for i in range(T):
        rows = []
        for p, label in enumerate(labels):
            amp = _amp_plane(i, p)
            prior = _frame(src_prior, i, p) * amp
            aux = _frame(src_aux if src_aux is not None else src_prior, i, p) * amp
            state = _frame(src_xt if src_xt is not None else src_prior, i, p) * amp
            g1 = _frame(arrays["src_g1"], i, p)
            gl = _frame(arrays["src_gl"], i, p)
            if observation_mode:
                ref_tile = _plot_array_to_image(np.zeros_like(prior), "gray", f"{label}: no GT", "Light Intensity")
            else:
                if gt_src is None or np.asarray(gt_src).ndim < 3 or int(np.asarray(gt_src).shape[-3]) != P:
                    raise ValueError("mock source-plane video requires one GT source channel per plane")
                ref = np.squeeze(np.asarray(gt_src)[p]) * amp
                ref_tile = _plot_array_to_image(ref, "gray", f"GT {label}", "Light Intensity", **_video_lightlike_norm_kwargs(ref))
            row = [
                ref_tile,
                _plot_array_to_image(prior, "gray", f"{label} {prior_name}", "Light Intensity", **_video_lightlike_norm_kwargs(prior)),
                _plot_array_to_image(aux, "gray", f"{label} {like_name}", "Light Intensity", **_video_lightlike_norm_kwargs(aux)),
                _plot_array_to_image(state, "gray", f"{label} {state_name}", "Light Intensity", **_video_lightlike_norm_kwargs(state)),
                _plot_array_to_image(np.zeros_like(prior) if g1 is None else g1, "bwr", f"{label} grad(1st)", "bwr"),
                _plot_array_to_image(np.zeros_like(prior) if gl is None else gl, "bwr", f"{label} grad(last)", "bwr"),
                blank,
            ]
            rows.append(row)

        kprior = _frame(arrays["conv_prior"], i)
        kaux = _frame(arrays["conv_aux"] if arrays["conv_aux"] is not None else arrays["conv_prior"], i)
        kstate = _frame(arrays["conv_xt"] if arrays["conv_xt"] is not None else arrays["conv_prior"], i)
        kg1 = _frame(arrays["conv_g1"], i)
        kgl = _frame(arrays["conv_gl"], i)
        if observation_mode:
            kref = _plot_array_to_image(np.zeros_like(kprior), "hot", "κ: no GT", "Convergence")
        else:
            kref = _plot_array_to_image(gt_kappa, "hot", "GT κ", "Convergence", **_video_convergence_norm_kwargs(gt_kappa))
        rows.append([
            kref,
            _plot_array_to_image(kprior, "hot", f"κ {prior_name}", "Convergence", **_video_convergence_norm_kwargs(kprior)),
            _plot_array_to_image(kaux, "hot", f"κ {like_name}", "Convergence", **_video_convergence_norm_kwargs(kaux)),
            _plot_array_to_image(kstate, "hot", f"κ {state_name}", "Convergence", **_video_convergence_norm_kwargs(kstate)),
            _plot_array_to_image(np.zeros_like(kprior) if kg1 is None else kg1, "bwr", "κ grad(1st)", "bwr"),
            _plot_array_to_image(np.zeros_like(kprior) if kgl is None else kgl, "bwr", "κ grad(last)", "bwr"),
            blank,
        ])

        if have_light:
            amp_l = _amp_light(i)
            lprior = _frame(arrays["light_prior"], i) * amp_l
            laux = _frame(arrays["light_aux"] if arrays["light_aux"] is not None else arrays["light_prior"], i) * amp_l
            lstate = _frame(arrays["light_xt"] if arrays["light_xt"] is not None else arrays["light_prior"], i) * amp_l
            lg1 = _frame(arrays["light_g1"], i)
            lgl = _frame(arrays["light_gl"], i)
            if observation_mode:
                lref = _plot_array_to_image(
                    gt_light if gt_light is not None else np.zeros_like(lprior),
                    "gray", "fixed/reference light", "Light Intensity",
                    **_video_lightlike_norm_kwargs(gt_light if gt_light is not None else lprior),
                )
            else:
                lref = _plot_array_to_image(gt_light, "gray", "GT lens light", "Light Intensity", **_video_lightlike_norm_kwargs(gt_light))
            rows.append([
                lref,
                _plot_array_to_image(lprior, "gray", f"light {prior_name}", "Light Intensity", **_video_lightlike_norm_kwargs(lprior)),
                _plot_array_to_image(laux, "gray", f"light {like_name}", "Light Intensity", **_video_lightlike_norm_kwargs(laux)),
                _plot_array_to_image(lstate, "gray", f"light {state_name}", "Light Intensity", **_video_lightlike_norm_kwargs(lstate)),
                _plot_array_to_image(np.zeros_like(lprior) if lg1 is None else lg1, "bwr", "light grad(1st)", "bwr"),
                _plot_array_to_image(np.zeros_like(lprior) if lgl is None else lgl, "bwr", "light grad(last)", "bwr"),
                blank,
            ])

        y_full = _frame(arrays["y_full"], i)
        y_aux_full = _frame(arrays["y_aux_full"], i) if arrays["y_aux_full"] is not None else None
        y_src_full = _frame(arrays["y_src_full"], i) if arrays["y_src_full"] is not None else None
        y_lik = _frame(arrays["y_lik"], i)
        y_aux_lik = _frame(arrays["y_aux_lik"], i) if arrays["y_aux_lik"] is not None else None
        y_full_disp = _mask_invalid_for_display(y_full, detector_mask)
        y_aux_full_disp = None if y_aux_full is None else _mask_invalid_for_display(y_aux_full, detector_mask)
        y_src_full_disp = None if y_src_full is None else _mask_invalid_for_display(y_src_full, detector_mask)
        resid, _, _ = _sigma_normalize_image(y_lik - likelihood, sigma)
        resid = _mask_invalid_for_display(resid, likelihood_mask)
        resid_aux = None
        if y_aux_lik is not None:
            resid_aux, _, _ = _sigma_normalize_image(y_aux_lik - likelihood, sigma)
            resid_aux = _mask_invalid_for_display(resid_aux, likelihood_mask)
        y_norm = _video_lightlike_norm_kwargs(display)
        mrow = [
            _plot_array_to_image(display, "gray", "observed y (full)", "Light Intensity", **y_norm),
            _plot_array_to_image(y_aux_full_disp if y_aux_full_disp is not None else y_full_disp, "gray", f"ŷ({like_name}) full" if y_aux_full_disp is not None else "ŷ full", "Light Intensity", **y_norm),
            _plot_array_to_image(y_full_disp, "gray", f"ŷ({prior_name}) full" if mode == "pnpdm" else "ŷ(corrected) full", "Light Intensity", **y_norm),
            _plot_array_to_image(y_src_full_disp if y_src_full_disp is not None else np.zeros_like(display), "gray", "ŷ full - light", "Light Intensity", **_video_lightlike_norm_kwargs(y_src_full_disp if y_src_full_disp is not None else display)),
            _plot_array_to_image(np.zeros_like(resid) if resid_aux is None else resid_aux, "bwr", f"likelihood residual {like_name}", "bwr_norm", **resid_norm_kwargs),
            _plot_array_to_image(resid, "bwr", "likelihood residual corrected", "bwr_norm", **resid_norm_kwargs),
            _plot_array_to_image(np.asarray(_mask_invalid_for_display(np.ones_like(display), likelihood_mask)), "gray", "likelihood support", "Mask"),
        ]
        rows.append(mrow)

        canvas = PILImage.new("RGB", (grid_w, grid_h), "white")
        draw = ImageDraw.Draw(canvas)
        title = f"{str(mode).upper()} | frame {i + 1}/{T} | source planes={P}"
        try:
            tw = draw.textlength(title, font=font) if font else draw.textlength(title)
        except Exception:
            tw = len(title) * 7
        draw.text(((grid_w - tw) // 2, 10), title, fill="black", font=font)
        yoff = title_height
        for row in rows:
            xoff = 0
            for col in range(n_cols):
                canvas.paste(row[col] if col < len(row) else blank, (xoff, yoff))
                xoff += tile_w + space
            yoff += tile_h + space
        last_frame = np.asarray(canvas)
        _append_video_frame(writer, last_frame)

    writer.close()
    if last_frame is not None:
        output_path_str = str(output_path)
        png_path = output_path_str[:-4] + "_last.png" if output_path_str.lower().endswith(".mp4") else output_path_str + "_last.png"
        PILImage.fromarray(last_frame).save(png_path)


def save_mp4_video_multi(
    mode,
    gt_source,
    gt_conv,
    y_n,
    y_gt,
    src_x0hat_traj,
    conv_x0hat_traj,
    y_hat_traj,
    sigma,
    output_path,
    fps=10,
    space=4,
    font=None,
    *,
    gt_lens_light=None,
    light_x0hat_traj=None,
    src_x0y_traj=None,
    src_xt_traj=None,
    conv_x0y_traj=None,
    conv_xt_traj=None,
    light_x0y_traj=None,
    light_xt_traj=None,
    src_grad_first_traj=None,
    src_grad_last_traj=None,
    conv_grad_first_traj=None,
    conv_grad_last_traj=None,
    light_grad_first_traj=None,
    light_grad_last_traj=None,
    src_z_traj=None,
    conv_z_traj=None,
    light_z_traj=None,
    src_grad_traj=None,
    conv_grad_traj=None,
    light_grad_traj=None,
    quasar_coords=None,
    qso_beta_traj=None,
    amp_a_traj=None,
    amp_b_traj=None,
    y_gt_source_only=None,
    y_n_source_only=None,
    y_hat_source_only_traj=None,
    y_hat_aux_traj=None,
    y_hat_source_only_aux_traj=None,
    amp_a_pre_traj=None,
    amp_b_pre_traj=None,
    amp_a_post_traj=None,
    amp_b_post_traj=None,
    chi2_aux_traj=None,
    chi2_final_traj=None,
    nvalid_aux_traj=None,
    nvalid_final_traj=None,
    observation_mode=False,
    valid_pixel_mask=None,
    likelihood_sigma_ratio_traj=None,
    display_y_n=None,
    display_valid_pixel_mask=None,
    y_hat_full_traj=None,
    y_hat_aux_full_traj=None,
    y_hat_source_only_full_traj=None,
    y_hat_source_only_aux_full_traj=None,
    source_fov=None,
    source_grid_center=None,
):
    """Video grid for joint/multi-field inference, with optional source-only measurement panels.

    Mock mode: GT panels and ranges use true mock targets; measurement reference is noiseless y.
    Observation mode: latent GT panels are placeholders/reference tensors only, latent color ranges
    come from reconstructed latents, and measurement reference is the observed y_n.
    """
    import imageio
    from PIL import Image as PILImage, ImageDraw

    def _to_np_single(t):
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy().squeeze()
        return np.squeeze(np.array(t))

    def _to_np_traj(t):
        if t is None:
            return None
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy()
        return np.array(t)

    src_np = _to_np_single(gt_source)
    conv_np = _to_np_single(gt_conv)
    ygt_np = _to_np_single(y_gt)
    yn_np = _to_np_single(y_n)
    display_yn_np = _to_np_single(display_y_n) if display_y_n is not None else np.array(yn_np, copy=True)
    light_np = _to_np_single(gt_lens_light) if gt_lens_light is not None else None
    ygt_source_only_np = _to_np_single(y_gt_source_only) if y_gt_source_only is not None else None
    yn_source_only_np = _to_np_single(y_n_source_only) if y_n_source_only is not None else None
    has_source_only_panels = (not bool(observation_mode)) and (ygt_source_only_np is not None) and (yn_source_only_np is not None)

    src_spot = quasar_coords.get("src_spot", None) if isinstance(quasar_coords, dict) else None
    theta_ij = quasar_coords.get("theta_ij", None) if isinstance(quasar_coords, dict) else None
    src_ref_title = "src ref" if bool(observation_mode) else "GT src"
    conv_ref_title = "κ ref" if bool(observation_mode) else "GT κ"
    light_ref_title = "lens light ref" if bool(observation_mode) else "GT lens light"

    tile_w, tile_h = _plot_array_to_image(src_np, "gray", src_ref_title, "Light Intensity").size
    title_height = 48
    if mode == "daps":
        latent_columns = 7 if bool(observation_mode) else 8
    elif mode == "pnpdm":
        latent_columns = 6 if bool(observation_mode) else 7
    else:
        latent_columns = 5
    has_yhat_minus_light_panel = _video_has_yhat_minus_light_panel(y_hat_source_only_traj, light_x0hat_traj)
    has_aux_forward = y_hat_aux_traj is not None
    measurement_columns = 2 + (1 if has_source_only_panels else 0)
    if has_aux_forward:
        measurement_columns += 3 + (1 if y_hat_source_only_aux_traj is not None else 0)
    measurement_columns += 2 + (1 if has_yhat_minus_light_panel else 0)
    if likelihood_sigma_ratio_traj is not None:
        measurement_columns += 1
    n_cols = max(latent_columns, measurement_columns)
    n_rows = 4 if light_np is not None and light_x0hat_traj is not None else 3
    grid_w = n_cols * tile_w + (n_cols - 1) * space
    grid_h = title_height + n_rows * tile_h + (n_rows - 1) * space
    blank_tile = PILImage.new("RGB", (tile_w, tile_h), "white")

    src_x0hat_arr = _to_np_traj(src_x0hat_traj)
    conv_x0hat_arr = _to_np_traj(conv_x0hat_traj)
    light_x0hat_arr = _to_np_traj(light_x0hat_traj)
    yhat_arr = _to_np_traj(y_hat_traj)
    if yhat_arr is None:
        raise ValueError("save_mp4_video_multi requires y_hat_traj; measurement panels must show reconstructed y_hat.")
    yhat_source_only_arr = _to_np_traj(y_hat_source_only_traj) if y_hat_source_only_traj is not None else None
    yhat_aux_arr = _to_np_traj(y_hat_aux_traj) if y_hat_aux_traj is not None else None
    yhat_source_only_aux_arr = _to_np_traj(y_hat_source_only_aux_traj) if y_hat_source_only_aux_traj is not None else None
    yhat_full_arr = _to_np_traj(y_hat_full_traj) if y_hat_full_traj is not None else yhat_arr
    yhat_aux_full_arr = _to_np_traj(y_hat_aux_full_traj) if y_hat_aux_full_traj is not None else yhat_aux_arr
    yhat_source_only_full_arr = _to_np_traj(y_hat_source_only_full_traj) if y_hat_source_only_full_traj is not None else yhat_source_only_arr
    yhat_source_only_aux_full_arr = _to_np_traj(y_hat_source_only_aux_full_traj) if y_hat_source_only_aux_full_traj is not None else yhat_source_only_aux_arr
    likelihood_sigma_ratio_arr = (
        _to_np_traj(likelihood_sigma_ratio_traj)
        if likelihood_sigma_ratio_traj is not None
        else None
    )

    if display_valid_pixel_mask is not None:
        display_yn_np = _mask_invalid_for_display(display_yn_np, display_valid_pixel_mask)
        yhat_full_arr = _mask_invalid_for_display(yhat_full_arr, display_valid_pixel_mask)
        yhat_aux_full_arr = _mask_invalid_for_display(yhat_aux_full_arr, display_valid_pixel_mask)
        yhat_source_only_full_arr = _mask_invalid_for_display(yhat_source_only_full_arr, display_valid_pixel_mask)
        yhat_source_only_aux_full_arr = _mask_invalid_for_display(yhat_source_only_aux_full_arr, display_valid_pixel_mask)

    if valid_pixel_mask is not None:
        yn_np = _mask_invalid_for_display(yn_np, valid_pixel_mask)
        ygt_np = _mask_invalid_for_display(ygt_np, valid_pixel_mask)
        yhat_arr = _mask_invalid_for_display(yhat_arr, valid_pixel_mask)
        ygt_source_only_np = _mask_invalid_for_display(ygt_source_only_np, valid_pixel_mask)
        yn_source_only_np = _mask_invalid_for_display(yn_source_only_np, valid_pixel_mask)
        yhat_source_only_arr = _mask_invalid_for_display(yhat_source_only_arr, valid_pixel_mask)
        yhat_aux_arr = _mask_invalid_for_display(yhat_aux_arr, valid_pixel_mask)
        yhat_source_only_aux_arr = _mask_invalid_for_display(yhat_source_only_aux_arr, valid_pixel_mask)
        likelihood_sigma_ratio_arr = _mask_invalid_for_display(
            likelihood_sigma_ratio_arr, valid_pixel_mask
        )

    src_x0y_arr = _to_np_traj(src_x0y_traj) if src_x0y_traj is not None else None
    src_xt_arr = _to_np_traj(src_xt_traj) if src_xt_traj is not None else None
    conv_x0y_arr = _to_np_traj(conv_x0y_traj) if conv_x0y_traj is not None else None
    conv_xt_arr = _to_np_traj(conv_xt_traj) if conv_xt_traj is not None else None
    light_x0y_arr = _to_np_traj(light_x0y_traj) if light_x0y_traj is not None else None
    light_xt_arr = _to_np_traj(light_xt_traj) if light_xt_traj is not None else None
    src_z_arr = _to_np_traj(src_z_traj) if src_z_traj is not None else None
    conv_z_arr = _to_np_traj(conv_z_traj) if conv_z_traj is not None else None
    light_z_arr = _to_np_traj(light_z_traj) if light_z_traj is not None else None
    src_gfirst_arr = _to_np_traj(src_grad_first_traj) if src_grad_first_traj is not None else None
    src_glast_arr = _to_np_traj(src_grad_last_traj) if src_grad_last_traj is not None else None
    conv_gfirst_arr = _to_np_traj(conv_grad_first_traj) if conv_grad_first_traj is not None else None
    conv_glast_arr = _to_np_traj(conv_grad_last_traj) if conv_grad_last_traj is not None else None
    light_gfirst_arr = _to_np_traj(light_grad_first_traj) if light_grad_first_traj is not None else None
    light_glast_arr = _to_np_traj(light_grad_last_traj) if light_grad_last_traj is not None else None
    src_grad_arr = _to_np_traj(src_grad_traj) if src_grad_traj is not None else None
    conv_grad_arr = _to_np_traj(conv_grad_traj) if conv_grad_traj is not None else None
    light_grad_arr = _to_np_traj(light_grad_traj) if light_grad_traj is not None else None
    qso_beta_arr = _to_np_traj(qso_beta_traj) if qso_beta_traj is not None else None
    amp_a_arr = _to_np_traj(amp_a_traj) if amp_a_traj is not None else None
    amp_b_arr = _to_np_traj(amp_b_traj) if amp_b_traj is not None else None
    amp_a_pre_arr = _to_np_traj(amp_a_pre_traj) if amp_a_pre_traj is not None else amp_a_arr
    amp_b_pre_arr = _to_np_traj(amp_b_pre_traj) if amp_b_pre_traj is not None else amp_b_arr
    amp_a_post_arr = _to_np_traj(amp_a_post_traj) if amp_a_post_traj is not None else amp_a_arr
    amp_b_post_arr = _to_np_traj(amp_b_post_traj) if amp_b_post_traj is not None else amp_b_arr
    chi2_aux_arr = _to_np_traj(chi2_aux_traj) if chi2_aux_traj is not None else None
    chi2_final_arr = _to_np_traj(chi2_final_traj) if chi2_final_traj is not None else None
    nvalid_aux_arr = _to_np_traj(nvalid_aux_traj) if nvalid_aux_traj is not None else None
    nvalid_final_arr = _to_np_traj(nvalid_final_traj) if nvalid_final_traj is not None else None

    if bool(observation_mode):
        conv_norm_ref = conv_x0hat_arr if _array_has_informative_range(conv_x0hat_arr) else conv_np
        y_ref_np = display_yn_np
        y_ref_title = "observed y (full)"
    else:
        conv_norm_ref = conv_np
        y_ref_np = ygt_np
        y_ref_title = "GT y"
    # Source, convergence, and lens-light trajectory panels use per-panel
    # dynamic ranges from the exact arrays being plotted.  Reference/GT panels
    # keep their own ranges and are not used to set reconstructed-panel ranges.
    # This keeps amp_a * source and amp_b * lens_light in consistent physical
    # display units without a placeholder/GT tensor suppressing the color scale.
    conv_gt_norm_kwargs = _video_convergence_norm_kwargs(conv_norm_ref)
    y_norm_kwargs = _video_norm_kwargs(_video_norm_from_ref_or_data(y_ref_np, display_yn_np, "Light Intensity"))
    y_source_only_norm_kwargs = (
        _video_norm_kwargs(_video_norm_from_gt(ygt_source_only_np, "Light Intensity"))
        if ygt_source_only_np is not None and not bool(observation_mode) else y_norm_kwargs
    )
    resid_norm_kwargs = _video_norm_kwargs(_video_residual_norm())

    latent_residual_norms = {}
    latent_residual_norm_kwargs = {}
    residual_scale_metadata = {}
    if not bool(observation_mode):
        for latent_name, gt_arr in (
            ("source", src_np),
            ("convergence", conv_np),
            ("lens_light", light_np),
        ):
            if gt_arr is None:
                continue
            norm, ticks, labels, meta = _video_latent_gt_residual_norm(latent_name, gt_arr)
            latent_residual_norms[latent_name] = norm
            latent_residual_norm_kwargs[latent_name] = _video_norm_kwargs((norm, ticks, labels))
            residual_scale_metadata[latent_name] = meta
        scale_path = Path(str(output_path)).with_suffix(".residual_scales.json")
        scale_path.parent.mkdir(parents=True, exist_ok=True)
        scale_path.write_text(json.dumps(residual_scale_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    T = int(src_x0hat_arr.shape[0])

    trajectory_arrays = {
        "conv_x0hat_traj": conv_x0hat_arr,
        "light_x0hat_traj": light_x0hat_arr,
        "y_hat_traj": yhat_arr,
        "y_hat_source_only_traj": yhat_source_only_arr,
        "y_hat_aux_traj": yhat_aux_arr,
        "y_hat_source_only_aux_traj": yhat_source_only_aux_arr,
        "y_hat_full_traj": yhat_full_arr,
        "y_hat_aux_full_traj": yhat_aux_full_arr,
        "y_hat_source_only_full_traj": yhat_source_only_full_arr,
        "y_hat_source_only_aux_full_traj": yhat_source_only_aux_full_arr,
        "src_x0y_traj": src_x0y_arr,
        "src_xt_traj": src_xt_arr,
        "conv_x0y_traj": conv_x0y_arr,
        "conv_xt_traj": conv_xt_arr,
        "light_x0y_traj": light_x0y_arr,
        "light_xt_traj": light_xt_arr,
        "src_z_traj": src_z_arr,
        "conv_z_traj": conv_z_arr,
        "light_z_traj": light_z_arr,
        "src_grad_first_traj": src_gfirst_arr,
        "src_grad_last_traj": src_glast_arr,
        "conv_grad_first_traj": conv_gfirst_arr,
        "conv_grad_last_traj": conv_glast_arr,
        "light_grad_first_traj": light_gfirst_arr,
        "light_grad_last_traj": light_glast_arr,
        "src_grad_traj": src_grad_arr,
        "conv_grad_traj": conv_grad_arr,
        "light_grad_traj": light_grad_arr,
        "qso_beta_traj": qso_beta_arr,
        "amp_source_traj": amp_a_arr,
        "amp_lens_light_traj": amp_b_arr,
        "amp_source_pre_traj": amp_a_pre_arr,
        "amp_lens_light_pre_traj": amp_b_pre_arr,
        "amp_source_post_traj": amp_a_post_arr,
        "amp_lens_light_post_traj": amp_b_post_arr,
        "chi2_aux_traj": chi2_aux_arr,
        "chi2_final_traj": chi2_final_arr,
        "nvalid_aux_traj": nvalid_aux_arr,
        "nvalid_final_traj": nvalid_final_arr,
        "likelihood_sigma_ratio_traj": likelihood_sigma_ratio_arr,
    }
    for name, arr in trajectory_arrays.items():
        if arr is not None and int(np.asarray(arr).shape[0]) != T:
            raise ValueError(
                f"Trajectory time-length mismatch for {name}: expected {T} frames "
                f"from src_x0hat_traj, got {int(np.asarray(arr).shape[0])}."
            )

    def _scalar_at(arr, idx, default=float("nan")):
        if arr is None:
            return float(default)
        values = np.asarray(arr[idx]).reshape(-1)
        return float(values[0]) if values.size else float(default)

    def _amp(arr, idx, default=1.0):
        value = _scalar_at(arr, idx, default)
        return float(default) if not np.isfinite(value) else value

    def _count_at(arr, idx, default=0):
        value = _scalar_at(arr, idx, default)
        return int(default) if not np.isfinite(value) else int(round(value))

    def _latent_gt_residual_tile(data, latent_name, title):
        norm = latent_residual_norms[latent_name]
        clip_fraction = _video_residual_clip_fraction(data, norm)
        display_title = f"{title} | clip {100.0 * clip_fraction:.1f}%"
        return _plot_array_to_image(
            data,
            "RdBu_r",
            display_title,
            "Residual",
            **latent_residual_norm_kwargs[latent_name],
        )

    delta_residual_arr = None
    delta_residual_norm_kwargs = None
    if yhat_aux_arr is not None:
        delta_frames = []
        for frame_index in range(T):
            delta_frames.append(
                _normalized_residual_delta(
                    np.squeeze(yhat_arr[frame_index]),
                    np.squeeze(yhat_aux_arr[frame_index]),
                    yn_np,
                    sigma,
                )
            )
        delta_residual_arr = np.stack(delta_frames, axis=0)
        # Use the same fixed sigma-residual scale as the adjacent auxiliary and
        # final residual panels.  The values remain noise-normalized before
        # plotting; only the display range is clipped consistently to [-5, 5].
        delta_residual_norm_kwargs = dict(resid_norm_kwargs)

    likelihood_sigma_ratio_norm_kwargs = (
        _video_sigma_ratio_norm_kwargs(likelihood_sigma_ratio_arr)
        if likelihood_sigma_ratio_arr is not None
        else None
    )

    writer = _make_mp4_writer(output_path, fps=fps)
    last_frame = None

    for idx in range(T):
        amp_a_pre = _amp(amp_a_pre_arr, idx, _amp(amp_a_arr, idx, 1.0))
        amp_b_pre = _amp(amp_b_pre_arr, idx, _amp(amp_b_arr, idx, 1.0))
        amp_a_post = _amp(amp_a_post_arr, idx, _amp(amp_a_arr, idx, 1.0))
        amp_b_post = _amp(amp_b_post_arr, idx, _amp(amp_b_arr, idx, 1.0))
        amp_a = amp_a_post
        amp_b = amp_b_post

        x0hat_amp_a = amp_a_pre if mode == "daps" else amp_a_post
        x0hat_amp_b = amp_b_pre if mode == "daps" else amp_b_post
        src_x0hat_np = np.squeeze(src_x0hat_arr[idx]) * x0hat_amp_a
        conv_x0hat_np = np.squeeze(conv_x0hat_arr[idx])
        light_x0hat_np = np.squeeze(light_x0hat_arr[idx]) * x0hat_amp_b if light_x0hat_arr is not None else None
        yhat_np = np.squeeze(yhat_arr[idx])
        yhat_aux_np = np.squeeze(yhat_aux_arr[idx]) if yhat_aux_arr is not None else None
        yhat_source_only_np = np.squeeze(yhat_source_only_arr[idx]) if yhat_source_only_arr is not None else None
        yhat_source_only_aux_np = np.squeeze(yhat_source_only_aux_arr[idx]) if yhat_source_only_aux_arr is not None else None
        yhat_full_np = np.squeeze(yhat_full_arr[idx])
        yhat_aux_full_np = np.squeeze(yhat_aux_full_arr[idx]) if yhat_aux_full_arr is not None else None
        yhat_source_only_full_np = np.squeeze(yhat_source_only_full_arr[idx]) if yhat_source_only_full_arr is not None else None
        yhat_source_only_aux_full_np = np.squeeze(yhat_source_only_aux_full_arr[idx]) if yhat_source_only_aux_full_arr is not None else None

        beta_now = np.squeeze(qso_beta_arr[idx]) if qso_beta_arr is not None else None

        def _scaled(arr, amp):
            if arr is None:
                return None
            return np.squeeze(arr[idx]) * amp

        if mode == "daps":
            src_aux = _scaled(src_x0y_arr if src_x0y_arr is not None else src_x0hat_arr, amp_a_post)
            src_xt = _scaled(src_xt_arr if src_xt_arr is not None else src_x0hat_arr, amp_a)
            conv_aux = np.squeeze(conv_x0y_arr[idx]) if conv_x0y_arr is not None else conv_x0hat_np
            conv_xt = np.squeeze(conv_xt_arr[idx]) if conv_xt_arr is not None else conv_x0hat_np
            light_aux = _scaled(light_x0y_arr if light_x0y_arr is not None else light_x0hat_arr, amp_b_post) if light_x0hat_arr is not None else None
            light_xt = _scaled(light_xt_arr if light_xt_arr is not None else light_x0hat_arr, amp_b) if light_x0hat_arr is not None else None
            src_g1 = np.squeeze(src_gfirst_arr[idx]) if src_gfirst_arr is not None else np.zeros_like(src_x0hat_np)
            src_gl = np.squeeze(src_glast_arr[idx]) if src_glast_arr is not None else np.zeros_like(src_x0hat_np)
            conv_g1 = np.squeeze(conv_gfirst_arr[idx]) if conv_gfirst_arr is not None else np.zeros_like(conv_x0hat_np)
            conv_gl = np.squeeze(conv_glast_arr[idx]) if conv_glast_arr is not None else np.zeros_like(conv_x0hat_np)
            light_g1 = np.squeeze(light_gfirst_arr[idx]) if light_gfirst_arr is not None and light_x0hat_arr is not None else (np.zeros_like(light_x0hat_np) if light_x0hat_np is not None else None)
            light_gl = np.squeeze(light_glast_arr[idx]) if light_glast_arr is not None and light_x0hat_arr is not None else (np.zeros_like(light_x0hat_np) if light_x0hat_np is not None else None)
        elif mode == "pnpdm":
            src_aux = _scaled(src_z_arr if src_z_arr is not None else src_x0hat_arr, amp_a_pre)
            conv_aux = np.squeeze(conv_z_arr[idx]) if conv_z_arr is not None else conv_x0hat_np
            light_aux = _scaled(light_z_arr if light_z_arr is not None else light_x0hat_arr, amp_b_pre) if light_x0hat_arr is not None else None
            src_g1 = np.squeeze(src_gfirst_arr[idx]) if src_gfirst_arr is not None else np.zeros_like(src_x0hat_np)
            src_gl = np.squeeze(src_glast_arr[idx]) if src_glast_arr is not None else np.zeros_like(src_x0hat_np)
            conv_g1 = np.squeeze(conv_gfirst_arr[idx]) if conv_gfirst_arr is not None else np.zeros_like(conv_x0hat_np)
            conv_gl = np.squeeze(conv_glast_arr[idx]) if conv_glast_arr is not None else np.zeros_like(conv_x0hat_np)
            light_g1 = np.squeeze(light_gfirst_arr[idx]) if light_gfirst_arr is not None and light_x0hat_arr is not None else (np.zeros_like(light_x0hat_np) if light_x0hat_np is not None else None)
            light_gl = np.squeeze(light_glast_arr[idx]) if light_glast_arr is not None and light_x0hat_arr is not None else (np.zeros_like(light_x0hat_np) if light_x0hat_np is not None else None)
        else:
            src_aux = _scaled(src_xt_arr if src_xt_arr is not None else src_x0hat_arr, amp_a)
            conv_aux = np.squeeze(conv_xt_arr[idx]) if conv_xt_arr is not None else conv_x0hat_np
            light_aux = _scaled(light_xt_arr if light_xt_arr is not None else light_x0hat_arr, amp_b) if light_x0hat_arr is not None else None
            src_g = np.squeeze(src_grad_arr[idx]) if src_grad_arr is not None else np.zeros_like(src_x0hat_np)
            conv_g = np.squeeze(conv_grad_arr[idx]) if conv_grad_arr is not None else np.zeros_like(conv_x0hat_np)
            light_g = np.squeeze(light_grad_arr[idx]) if light_grad_arr is not None and light_x0hat_arr is not None else (np.zeros_like(light_x0hat_np) if light_x0hat_np is not None else None)

        rows = []
        src_ref_np = _video_reference_lightlike_for_display(src_np)
        src_resid = np.nan_to_num(src_x0hat_np - src_ref_np, copy=False)
        src_ref_norm_kwargs_i = _video_lightlike_norm_kwargs(src_ref_np)
        src_x0hat_norm_kwargs_i = _video_lightlike_norm_kwargs(src_x0hat_np)
        src_aux_norm_kwargs_i = _video_lightlike_norm_kwargs(src_aux)
        if mode == "daps":
            src_xt_norm_kwargs_i = _video_lightlike_norm_kwargs(src_xt)
            if bool(observation_mode):
                rows.append([
                    _plot_array_to_image(src_ref_np, "gray", src_ref_title, "Light Intensity", coords=src_spot, coords2=None, **src_ref_norm_kwargs_i),
                    _plot_array_to_image(src_x0hat_np, "gray", "x0hat src", "Light Intensity", coords=src_spot, coords2=beta_now, **src_x0hat_norm_kwargs_i),
                    _plot_array_to_image(src_aux, "gray", "x0y src", "Light Intensity", **src_aux_norm_kwargs_i),
                    _plot_array_to_image(src_xt, "gray", "xt src", "Light Intensity", **src_xt_norm_kwargs_i),
                    _plot_array_to_image(src_resid, "bwr", "Residual src", "bwr_a"),
                    _plot_array_to_image(src_g1, "bwr", "src grad(1st)", "bwr"),
                    _plot_array_to_image(src_gl, "bwr", "src grad(last)", "bwr"),
                ])
            else:
                src_like_resid = np.nan_to_num(src_aux - src_ref_np, copy=False)
                rows.append([
                    _plot_array_to_image(src_ref_np, "gray", src_ref_title, "Light Intensity", coords=src_spot, coords2=None, **src_ref_norm_kwargs_i),
                    _plot_array_to_image(src_x0hat_np, "gray", "x0hat src [prior]", "Light Intensity", coords=src_spot, coords2=beta_now, **src_x0hat_norm_kwargs_i),
                    _latent_gt_residual_tile(src_resid, "source", "x0hat − GT src"),
                    _plot_array_to_image(src_aux, "gray", "x0y src [likelihood]", "Light Intensity", **src_aux_norm_kwargs_i),
                    _latent_gt_residual_tile(src_like_resid, "source", "x0y − GT src"),
                    _plot_array_to_image(src_xt, "gray", "xt src", "Light Intensity", **src_xt_norm_kwargs_i),
                    _plot_array_to_image(src_g1, "bwr", "src grad(1st)", "bwr"),
                    _plot_array_to_image(src_gl, "bwr", "src grad(last)", "bwr"),
                ])
        elif mode == "pnpdm":
            if bool(observation_mode):
                rows.append([
                    _plot_array_to_image(src_ref_np, "gray", src_ref_title, "Light Intensity", coords=src_spot, coords2=None, **src_ref_norm_kwargs_i),
                    _plot_array_to_image(src_x0hat_np, "gray", "x src", "Light Intensity", coords=src_spot, coords2=beta_now, **src_x0hat_norm_kwargs_i),
                    _plot_array_to_image(src_aux, "gray", "z src", "Light Intensity", **src_aux_norm_kwargs_i),
                    _plot_array_to_image(src_resid, "bwr", "Residual src", "bwr_a"),
                    _plot_array_to_image(src_g1, "bwr", "src grad(1st)", "bwr"),
                    _plot_array_to_image(src_gl, "bwr", "src grad(last)", "bwr"),
                ])
            else:
                src_like_resid = np.nan_to_num(src_aux - src_ref_np, copy=False)
                rows.append([
                    _plot_array_to_image(src_ref_np, "gray", src_ref_title, "Light Intensity", coords=src_spot, coords2=None, **src_ref_norm_kwargs_i),
                    _plot_array_to_image(src_x0hat_np, "gray", "x src [prior]", "Light Intensity", coords=src_spot, coords2=beta_now, **src_x0hat_norm_kwargs_i),
                    _latent_gt_residual_tile(src_resid, "source", "x − GT src"),
                    _plot_array_to_image(src_aux, "gray", "z src [likelihood]", "Light Intensity", **src_aux_norm_kwargs_i),
                    _latent_gt_residual_tile(src_like_resid, "source", "z − GT src"),
                    _plot_array_to_image(src_g1, "bwr", "src grad(1st)", "bwr"),
                    _plot_array_to_image(src_gl, "bwr", "src grad(last)", "bwr"),
                ])
        else:
            rows.append([
                _plot_array_to_image(src_ref_np, "gray", src_ref_title, "Light Intensity", coords=src_spot, coords2=None, **src_ref_norm_kwargs_i),
                _plot_array_to_image(src_x0hat_np, "gray", "x0hat src", "Light Intensity", coords=src_spot, coords2=beta_now, **src_x0hat_norm_kwargs_i),
                _plot_array_to_image(src_aux, "gray", "xt src", "Light Intensity", **src_aux_norm_kwargs_i),
                _plot_array_to_image(src_resid, "bwr", "Residual src", "bwr_a"),
                _plot_array_to_image(src_g, "bwr", "src grad", "bwr"),
            ])

        conv_resid = np.nan_to_num(conv_x0hat_np - conv_np, copy=False)
        # Convergence trajectory panels use their own per-timestep colormap
        # ranges.  This avoids a high-noise/high-sigma first frame setting the
        # color scale for the rest of the movie.
        conv_x0hat_norm_kwargs_i = _video_convergence_norm_kwargs(conv_x0hat_np, conv_np)
        conv_aux_norm_kwargs_i = _video_convergence_norm_kwargs(conv_aux, conv_x0hat_np)
        if mode == "daps":
            conv_xt_norm_kwargs_i = _video_convergence_norm_kwargs(conv_xt, conv_x0hat_np)
        elif mode == "pnpdm":
            conv_z_norm_kwargs_i = conv_aux_norm_kwargs_i
        else:
            conv_xt_norm_kwargs_i = conv_aux_norm_kwargs_i
        if mode == "daps":
            if bool(observation_mode):
                rows.append([
                    _plot_array_to_image(conv_np, "hot", conv_ref_title, "Convergence", **conv_gt_norm_kwargs),
                    _plot_array_to_image(conv_x0hat_np, "hot", "x0hat κ", "Convergence", **conv_x0hat_norm_kwargs_i),
                    _plot_array_to_image(conv_aux, "hot", "x0y κ", "Convergence", **conv_aux_norm_kwargs_i),
                    _plot_array_to_image(conv_xt, "hot", "xt κ", "Convergence", **conv_xt_norm_kwargs_i),
                    _plot_array_to_image(conv_resid, "bwr", "Residual κ", "bwr_a"),
                    _plot_array_to_image(conv_g1, "bwr", "κ grad(1st)", "bwr"),
                    _plot_array_to_image(conv_gl, "bwr", "κ grad(last)", "bwr"),
                ])
            else:
                conv_like_resid = np.nan_to_num(conv_aux - conv_np, copy=False)
                rows.append([
                    _plot_array_to_image(conv_np, "hot", conv_ref_title, "Convergence", **conv_gt_norm_kwargs),
                    _plot_array_to_image(conv_x0hat_np, "hot", "x0hat κ [prior]", "Convergence", **conv_x0hat_norm_kwargs_i),
                    _latent_gt_residual_tile(conv_resid, "convergence", "x0hat − GT κ"),
                    _plot_array_to_image(conv_aux, "hot", "x0y κ [likelihood]", "Convergence", **conv_aux_norm_kwargs_i),
                    _latent_gt_residual_tile(conv_like_resid, "convergence", "x0y − GT κ"),
                    _plot_array_to_image(conv_xt, "hot", "xt κ", "Convergence", **conv_xt_norm_kwargs_i),
                    _plot_array_to_image(conv_g1, "bwr", "κ grad(1st)", "bwr"),
                    _plot_array_to_image(conv_gl, "bwr", "κ grad(last)", "bwr"),
                ])
        elif mode == "pnpdm":
            if bool(observation_mode):
                rows.append([
                    _plot_array_to_image(conv_np, "hot", conv_ref_title, "Convergence", **conv_gt_norm_kwargs),
                    _plot_array_to_image(conv_x0hat_np, "hot", "x κ", "Convergence", **conv_x0hat_norm_kwargs_i),
                    _plot_array_to_image(conv_aux, "hot", "z κ", "Convergence", **conv_z_norm_kwargs_i),
                    _plot_array_to_image(conv_resid, "bwr", "Residual κ", "bwr_a"),
                    _plot_array_to_image(conv_g1, "bwr", "κ grad(1st)", "bwr"),
                    _plot_array_to_image(conv_gl, "bwr", "κ grad(last)", "bwr"),
                ])
            else:
                conv_like_resid = np.nan_to_num(conv_aux - conv_np, copy=False)
                rows.append([
                    _plot_array_to_image(conv_np, "hot", conv_ref_title, "Convergence", **conv_gt_norm_kwargs),
                    _plot_array_to_image(conv_x0hat_np, "hot", "x κ [prior]", "Convergence", **conv_x0hat_norm_kwargs_i),
                    _latent_gt_residual_tile(conv_resid, "convergence", "x − GT κ"),
                    _plot_array_to_image(conv_aux, "hot", "z κ [likelihood]", "Convergence", **conv_z_norm_kwargs_i),
                    _latent_gt_residual_tile(conv_like_resid, "convergence", "z − GT κ"),
                    _plot_array_to_image(conv_g1, "bwr", "κ grad(1st)", "bwr"),
                    _plot_array_to_image(conv_gl, "bwr", "κ grad(last)", "bwr"),
                ])
        else:
            rows.append([
                _plot_array_to_image(conv_np, "hot", conv_ref_title, "Convergence", **conv_gt_norm_kwargs),
                _plot_array_to_image(conv_x0hat_np, "hot", "x0hat κ", "Convergence", **conv_x0hat_norm_kwargs_i),
                _plot_array_to_image(conv_aux, "hot", "xt κ", "Convergence", **conv_xt_norm_kwargs_i),
                _plot_array_to_image(conv_resid, "bwr", "Residual κ", "bwr_a"),
                _plot_array_to_image(conv_g, "bwr", "κ grad", "bwr"),
            ])

        if light_np is not None and light_x0hat_np is not None:
            light_ref_np = _video_reference_lightlike_for_display(light_np)
            light_resid = np.nan_to_num(light_x0hat_np - light_ref_np, copy=False)
            light_ref_norm_kwargs_i = _video_lightlike_norm_kwargs(light_ref_np)
            light_x0hat_norm_kwargs_i = _video_lightlike_norm_kwargs(light_x0hat_np)
            light_aux_norm_kwargs_i = _video_lightlike_norm_kwargs(light_aux)
            if mode == "daps":
                light_xt_norm_kwargs_i = _video_lightlike_norm_kwargs(light_xt)
                if bool(observation_mode):
                    rows.append([
                        _plot_array_to_image(light_ref_np, "gray", light_ref_title, "Light Intensity", **light_ref_norm_kwargs_i),
                        _plot_array_to_image(light_x0hat_np, "gray", "x0hat light", "Light Intensity", **light_x0hat_norm_kwargs_i),
                        _plot_array_to_image(light_aux, "gray", "x0y light", "Light Intensity", **light_aux_norm_kwargs_i),
                        _plot_array_to_image(light_xt, "gray", "xt light", "Light Intensity", **light_xt_norm_kwargs_i),
                        _plot_array_to_image(light_resid, "bwr", "Residual light", "bwr_a"),
                        _plot_array_to_image(light_g1, "bwr", "light grad(1st)", "bwr"),
                        _plot_array_to_image(light_gl, "bwr", "light grad(last)", "bwr"),
                    ])
                else:
                    light_like_resid = np.nan_to_num(light_aux - light_ref_np, copy=False)
                    rows.append([
                        _plot_array_to_image(light_ref_np, "gray", light_ref_title, "Light Intensity", **light_ref_norm_kwargs_i),
                        _plot_array_to_image(light_x0hat_np, "gray", "x0hat light [prior]", "Light Intensity", **light_x0hat_norm_kwargs_i),
                        _latent_gt_residual_tile(light_resid, "lens_light", "x0hat − GT light"),
                        _plot_array_to_image(light_aux, "gray", "x0y light [likelihood]", "Light Intensity", **light_aux_norm_kwargs_i),
                        _latent_gt_residual_tile(light_like_resid, "lens_light", "x0y − GT light"),
                        _plot_array_to_image(light_xt, "gray", "xt light", "Light Intensity", **light_xt_norm_kwargs_i),
                        _plot_array_to_image(light_g1, "bwr", "light grad(1st)", "bwr"),
                        _plot_array_to_image(light_gl, "bwr", "light grad(last)", "bwr"),
                    ])
            elif mode == "pnpdm":
                if bool(observation_mode):
                    rows.append([
                        _plot_array_to_image(light_ref_np, "gray", light_ref_title, "Light Intensity", **light_ref_norm_kwargs_i),
                        _plot_array_to_image(light_x0hat_np, "gray", "x light", "Light Intensity", **light_x0hat_norm_kwargs_i),
                        _plot_array_to_image(light_aux, "gray", "z light", "Light Intensity", **light_aux_norm_kwargs_i),
                        _plot_array_to_image(light_resid, "bwr", "Residual light", "bwr_a"),
                        _plot_array_to_image(light_g1, "bwr", "light grad(1st)", "bwr"),
                        _plot_array_to_image(light_gl, "bwr", "light grad(last)", "bwr"),
                    ])
                else:
                    light_like_resid = np.nan_to_num(light_aux - light_ref_np, copy=False)
                    rows.append([
                        _plot_array_to_image(light_ref_np, "gray", light_ref_title, "Light Intensity", **light_ref_norm_kwargs_i),
                        _plot_array_to_image(light_x0hat_np, "gray", "x light [prior]", "Light Intensity", **light_x0hat_norm_kwargs_i),
                        _latent_gt_residual_tile(light_resid, "lens_light", "x − GT light"),
                        _plot_array_to_image(light_aux, "gray", "z light [likelihood]", "Light Intensity", **light_aux_norm_kwargs_i),
                        _latent_gt_residual_tile(light_like_resid, "lens_light", "z − GT light"),
                        _plot_array_to_image(light_g1, "bwr", "light grad(1st)", "bwr"),
                        _plot_array_to_image(light_gl, "bwr", "light grad(last)", "bwr"),
                    ])
            else:
                rows.append([
                    _plot_array_to_image(light_ref_np, "gray", light_ref_title, "Light Intensity", **light_ref_norm_kwargs_i),
                    _plot_array_to_image(light_x0hat_np, "gray", "x0hat light", "Light Intensity", **light_x0hat_norm_kwargs_i),
                    _plot_array_to_image(light_aux, "gray", "xt light", "Light Intensity", **light_aux_norm_kwargs_i),
                    _plot_array_to_image(light_resid, "bwr", "Residual light", "bwr_a"),
                    _plot_array_to_image(light_g, "bwr", "light grad", "bwr"),
                ])

        resid_yn, _, _ = _sigma_normalize_image(yhat_np - yn_np, sigma)
        resid_aux_yn = None
        if yhat_aux_np is not None:
            resid_aux_yn, _, _ = _sigma_normalize_image(yhat_aux_np - yn_np, sigma)
        has_yhat_minus_light_panel_i = _video_has_yhat_minus_light_panel(yhat_source_only_np, light_x0hat_np)
        yhat_source_only_norm_kwargs_i = _video_lightlike_norm_kwargs(yhat_source_only_np) if has_yhat_minus_light_panel_i else y_norm_kwargs
        aux_label = "x0hat" if mode == "daps" else ("z" if mode == "pnpdm" else "aux")
        final_label = "x0y" if mode == "daps" else ("x" if mode == "pnpdm" else "final")

        measurement_row = [
            _plot_array_to_image(y_ref_np, "gray", y_ref_title, "Light Intensity", coords=theta_ij, coords2=None, **y_norm_kwargs),
            _plot_array_to_image(yn_np, "gray", "likelihood y support" if observation_mode else "yₙ", "Light Intensity", coords=theta_ij, coords2=None, **y_norm_kwargs),
        ]
        if has_source_only_panels:
            measurement_row.append(
                _plot_array_to_image(yn_source_only_np, "gray", "yₙ - light", "Light Intensity", **y_source_only_norm_kwargs)
            )

        def _append_forward_state(prediction, source_only, residual, label, *, full_prediction=None, full_source_only=None):
            shown_prediction = prediction if full_prediction is None else full_prediction
            shown_source = source_only if full_source_only is None else full_source_only
            measurement_row.append(
                _plot_array_to_image(shown_prediction, "gray", f"ŷ({label}) full" if observation_mode else f"ŷ({label})", "Light Intensity", **y_norm_kwargs)
            )
            if shown_source is not None:
                measurement_row.append(
                    _plot_array_to_image(
                        shown_source, "gray", f"ŷ({label}) full - light̂" if observation_mode else f"ŷ({label}) - light̂", "Light Intensity",
                        **_video_lightlike_norm_kwargs(shown_source),
                    )
                )
            measurement_row.append(
                _plot_array_to_image(residual, "bwr", f"likelihood residual ({label})" if observation_mode else f"(ŷ({label})-yₙ)/σ", "bwr_norm", **resid_norm_kwargs)
            )

        if mode == "pnpdm":
            # Prior/denoised x first, likelihood/MCMC z second.
            _append_forward_state(
                yhat_np,
                yhat_source_only_np if has_yhat_minus_light_panel_i else None,
                resid_yn,
                final_label,
                full_prediction=yhat_full_np,
                full_source_only=yhat_source_only_full_np,
            )
            if yhat_aux_np is not None:
                _append_forward_state(
                    yhat_aux_np,
                    yhat_source_only_aux_np,
                    resid_aux_yn,
                    aux_label,
                    full_prediction=yhat_aux_full_np,
                    full_source_only=yhat_source_only_aux_full_np,
                )
        else:
            if yhat_aux_np is not None:
                _append_forward_state(
                    yhat_aux_np,
                    yhat_source_only_aux_np,
                    resid_aux_yn,
                    aux_label,
                    full_prediction=yhat_aux_full_np,
                    full_source_only=yhat_source_only_aux_full_np,
                )
            _append_forward_state(
                yhat_np,
                yhat_source_only_np if has_yhat_minus_light_panel_i else None,
                resid_yn,
                final_label,
                full_prediction=yhat_full_np,
                full_source_only=yhat_source_only_full_np,
            )
        if delta_residual_arr is not None:
            measurement_row.append(
                _plot_array_to_image(
                    delta_residual_arr[idx],
                    "bwr",
                    "delta_r/sigma",
                    "bwr_norm",
                    **delta_residual_norm_kwargs,
                )
            )
        if likelihood_sigma_ratio_arr is not None:
            measurement_row.append(
                _plot_array_to_image(
                    likelihood_sigma_ratio_arr[idx],
                    "RdBu_r",
                    "sigma_lik/sigma_ref",
                    "Sigma ratio",
                    **likelihood_sigma_ratio_norm_kwargs,
                )
            )
        rows.append(measurement_row)

        canvas = PILImage.new("RGB", (grid_w, grid_h), "white")
        draw = ImageDraw.Draw(canvas)

        def _raw_chi2_from_residual(resid):
            if resid is None:
                return float("nan"), 0
            arr = np.asarray(resid, dtype=float)
            finite = np.isfinite(arr)
            return float(np.sum(arr[finite] ** 2)), int(finite.sum())

        chi2_aux_fallback, nvalid_aux_fallback = _raw_chi2_from_residual(resid_aux_yn)
        chi2_final_fallback, nvalid_final_fallback = _raw_chi2_from_residual(resid_yn)
        chi2_aux = _scalar_at(chi2_aux_arr, idx, chi2_aux_fallback)
        chi2_main = _scalar_at(chi2_final_arr, idx, chi2_final_fallback)
        nvalid_aux = _count_at(nvalid_aux_arr, idx, nvalid_aux_fallback)
        nvalid_main = _count_at(nvalid_final_arr, idx, nvalid_final_fallback)
        title = _trajectory_video_title(
            mode=mode,
            iteration=idx + 1,
            amp_source_aux=amp_a_pre,
            amp_source_final=amp_a_post,
            amp_lens_light_aux=amp_b_pre,
            amp_lens_light_final=amp_b_post,
            chi2_aux=chi2_aux,
            chi2_final=chi2_main,
            nvalid_aux=nvalid_aux,
            nvalid_final=nvalid_main,
            source_fov=source_fov,
            source_grid_center=source_grid_center,
        )
        try:
            tw = draw.textlength(title, font=font) if font else draw.textlength(title)
        except Exception:
            tw = len(title) * 7
        draw.text(((grid_w - tw)//2, 10), title, fill="black", font=font)

        y_off = title_height
        for row in rows:
            x_off = 0
            for j in range(n_cols):
                img = row[j] if j < len(row) else blank_tile
                canvas.paste(img, (x_off, y_off))
                x_off += tile_w + space
            y_off += tile_h + space

        arr = np.array(canvas)
        _append_video_frame(writer, arr)
        last_frame = arr

    writer.close()
    if last_frame is not None:
        output_path_str = str(output_path)
        png_path = (output_path_str[:-4] + "_last.png") if output_path_str.lower().endswith(".mp4") else (output_path_str + "_last.png")
        PILImage.fromarray(last_frame).save(png_path)

def save_mp4_video_conv(
    mode,
    gt_source,
    gt_conv,
    y_n,
    y_gt,
    x0hat_traj,
    y_hat_traj,
    sigma,
    output_path,
    fps=10,
    space=0,
    font=None,
    *,
    quasar_coords=None,
    qso_beta_traj=None,
    x0y_traj=None,
    xt_traj=None,
    grad_first_traj=None,
    grad_last_traj=None,
    z_traj=None,
    grad_traj=None,
    gt_lens_light=None,
    light_x0hat_traj=None,
    light_x0y_traj=None,
    light_xt_traj=None,
    light_grad_first_traj=None,
    light_grad_last_traj=None,
    light_z_traj=None,
    light_grad_traj=None,
    amp_b_traj=None,
    y_gt_source_only=None,
    y_n_source_only=None,
    y_hat_source_only_traj=None,
    observation_mode=False,
    valid_pixel_mask=None,
):
    import numpy as np, imageio
    from PIL import Image as PILImage, ImageDraw

    assert mode in {"daps", "pnpdm", "dps"}

    def _to_np_single(t):
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy().squeeze()
        return np.squeeze(np.array(t))

    def _to_np_traj(t):
        if t is None:
            return None
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy()
        return np.array(t)

    src_np = _to_np_single(gt_source)
    conv_np = _to_np_single(gt_conv)
    ygt_np = _to_np_single(y_gt)
    yn_np = _to_np_single(y_n)
    light_np = _to_np_single(gt_lens_light) if gt_lens_light is not None else None
    ygt_source_only_np = _to_np_single(y_gt_source_only) if y_gt_source_only is not None else None
    yn_source_only_np = _to_np_single(y_n_source_only) if y_n_source_only is not None else None
    has_source_only_panels = (not bool(observation_mode)) and (ygt_source_only_np is not None) and (yn_source_only_np is not None)

    x0hat_arr = _to_np_traj(x0hat_traj)
    yhat_arr = _to_np_traj(y_hat_traj)
    if yhat_arr is None:
        raise ValueError("save_mp4_video_multi requires y_hat_traj; measurement panels must show reconstructed y_hat.")
    yhat_source_only_arr = _to_np_traj(y_hat_source_only_traj) if y_hat_source_only_traj is not None else None
    x0y_arr = _to_np_traj(x0y_traj) if x0y_traj is not None else None
    xt_arr = _to_np_traj(xt_traj) if xt_traj is not None else None
    z_arr = _to_np_traj(z_traj) if z_traj is not None else None
    gf_arr = _to_np_traj(grad_first_traj) if grad_first_traj is not None else None
    gl_arr = _to_np_traj(grad_last_traj) if grad_last_traj is not None else None
    g_arr = _to_np_traj(grad_traj) if grad_traj is not None else None

    light_x0hat_arr = _to_np_traj(light_x0hat_traj)
    light_x0y_arr = _to_np_traj(light_x0y_traj) if light_x0y_traj is not None else None
    light_xt_arr = _to_np_traj(light_xt_traj) if light_xt_traj is not None else None
    light_z_arr = _to_np_traj(light_z_traj) if light_z_traj is not None else None
    light_gf_arr = _to_np_traj(light_grad_first_traj) if light_grad_first_traj is not None else None
    light_gl_arr = _to_np_traj(light_grad_last_traj) if light_grad_last_traj is not None else None
    light_g_arr = _to_np_traj(light_grad_traj) if light_grad_traj is not None else None
    amp_b_arr = _to_np_traj(amp_b_traj) if amp_b_traj is not None else None

    src_norm_kwargs = _video_norm_kwargs(_video_norm_from_gt(src_np, "Light Intensity"))
    # Convergence-focused videos also use per-panel fixed ranges for the
    # convergence row: GT range for GT, trajectory range for each reconstructed
    # latent panel.
    conv_gt_norm_kwargs = _video_convergence_norm_kwargs(conv_np)
    # Lens-light trajectory panels use per-frame, amplitude-scaled dynamic ranges.
    y_norm_kwargs = _video_norm_kwargs(_video_norm_from_gt(ygt_np, "Light Intensity"))
    y_source_only_norm_kwargs = (
        _video_norm_kwargs(_video_norm_from_gt(ygt_source_only_np, "Light Intensity"))
        if ygt_source_only_np is not None else y_norm_kwargs
    )
    resid_norm_kwargs = _video_norm_kwargs(_video_residual_norm())

    width, height = _plot_array_to_image(conv_np, 'hot', 'GT κ', 'Convergence', **conv_gt_norm_kwargs).size
    title_height = 40
    n_cols = 7
    n_rows = 3 if (light_np is not None and light_x0hat_arr is not None) else 2
    grid_w = width * n_cols + space * (n_cols - 1)
    grid_h = title_height + n_rows * height + (n_rows - 1) * space
    blank = PILImage.new('RGB', (width, height), 'white')
    writer = _make_mp4_writer(output_path, fps=fps)
    last_frame = None

    def _amp(idx):
        if amp_b_arr is None:
            return 1.0
        a = np.asarray(amp_b_arr[idx]).reshape(-1)
        return float(a[0]) if a.size else 1.0

    T = x0hat_arr.shape[0]
    for idx in range(T):
        x0hat_np = np.squeeze(x0hat_arr[idx])
        yhat_np = np.squeeze(yhat_arr[idx])
        yhat_source_only_np = np.squeeze(yhat_source_only_arr[idx]) if yhat_source_only_arr is not None else None
        if mode == 'daps':
            aux_np = np.squeeze(x0y_arr[idx]) if x0y_arr is not None else x0hat_np
            xt_np = np.squeeze(xt_arr[idx]) if xt_arr is not None else x0hat_np
            g1 = np.squeeze(gf_arr[idx]) if gf_arr is not None else np.zeros_like(x0hat_np)
            gl = np.squeeze(gl_arr[idx]) if gl_arr is not None else np.zeros_like(x0hat_np)
        elif mode == 'pnpdm':
            aux_np = np.squeeze(z_arr[idx]) if z_arr is not None else x0hat_np
            g1 = np.squeeze(gf_arr[idx]) if gf_arr is not None else np.zeros_like(x0hat_np)
            gl = np.squeeze(gl_arr[idx]) if gl_arr is not None else np.zeros_like(x0hat_np)
        else:
            aux_np = np.squeeze(xt_arr[idx]) if xt_arr is not None else x0hat_np
            g = np.squeeze(g_arr[idx]) if g_arr is not None else np.zeros_like(x0hat_np)

        rows = []
        resid_conv = np.nan_to_num(x0hat_np - conv_np, copy=False)
        # Convergence trajectory panels use per-timestep ranges for x0hat,
        # x0y/xt/z so the movie is not locked to the first/noisiest frame.
        conv_x0hat_norm_kwargs_i = _video_convergence_norm_kwargs(x0hat_np, conv_np)
        conv_aux_norm_kwargs_i = _video_convergence_norm_kwargs(aux_np, x0hat_np)
        if mode == 'daps':
            conv_xt_norm_kwargs_i = _video_convergence_norm_kwargs(xt_np, x0hat_np)
        elif mode == 'pnpdm':
            conv_z_norm_kwargs_i = conv_aux_norm_kwargs_i
        else:
            conv_xt_norm_kwargs_i = conv_aux_norm_kwargs_i
        if mode == 'daps':
            rows.append([
                _plot_array_to_image(src_np, 'gray', 'GT src', 'Light Intensity', **src_norm_kwargs),
                _plot_array_to_image(x0hat_np, 'hot', 'x0hat κ', 'Convergence', **conv_x0hat_norm_kwargs_i),
                _plot_array_to_image(aux_np, 'hot', 'x0y κ', 'Convergence', **conv_aux_norm_kwargs_i),
                _plot_array_to_image(xt_np, 'hot', 'xt κ', 'Convergence', **conv_xt_norm_kwargs_i),
                _plot_array_to_image(resid_conv, 'bwr', 'Residual κ', 'bwr_a'),
                _plot_array_to_image(g1, 'bwr', 'κ grad(1st)', 'bwr'),
                _plot_array_to_image(gl, 'bwr', 'κ grad(last)', 'bwr'),
            ])
        elif mode == 'pnpdm':
            rows.append([
                _plot_array_to_image(src_np, 'gray', 'GT src', 'Light Intensity', **src_norm_kwargs),
                _plot_array_to_image(x0hat_np, 'hot', 'x0hat κ', 'Convergence', **conv_x0hat_norm_kwargs_i),
                _plot_array_to_image(aux_np, 'hot', 'z κ', 'Convergence', **conv_z_norm_kwargs_i),
                _plot_array_to_image(resid_conv, 'bwr', 'Residual κ', 'bwr_a'),
                _plot_array_to_image(g1, 'bwr', 'κ grad(1st)', 'bwr'),
                _plot_array_to_image(gl, 'bwr', 'κ grad(last)', 'bwr'),
            ])
        else:
            rows.append([
                _plot_array_to_image(src_np, 'gray', 'GT src', 'Light Intensity', **src_norm_kwargs),
                _plot_array_to_image(x0hat_np, 'hot', 'x0hat κ', 'Convergence', **conv_x0hat_norm_kwargs_i),
                _plot_array_to_image(aux_np, 'hot', 'xt κ', 'Convergence', **conv_xt_norm_kwargs_i),
                _plot_array_to_image(resid_conv, 'bwr', 'Residual κ', 'bwr_a'),
                _plot_array_to_image(g, 'bwr', 'κ grad', 'bwr'),
            ])

        if light_np is not None and light_x0hat_arr is not None:
            amp_b = _amp(idx)
            light_ref_np = _video_reference_lightlike_for_display(light_np)
            light_x0hat_np = np.squeeze(light_x0hat_arr[idx]) * amp_b
            light_ref_norm_kwargs_i = _video_lightlike_norm_kwargs(light_ref_np)
            light_x0hat_norm_kwargs_i = _video_lightlike_norm_kwargs(light_x0hat_np)
            if mode == 'daps':
                light_aux = (np.squeeze(light_x0y_arr[idx]) if light_x0y_arr is not None else np.squeeze(light_x0hat_arr[idx])) * amp_b
                light_xt = (np.squeeze(light_xt_arr[idx]) if light_xt_arr is not None else np.squeeze(light_x0hat_arr[idx])) * amp_b
                light_aux_norm_kwargs_i = _video_lightlike_norm_kwargs(light_aux)
                light_xt_norm_kwargs_i = _video_lightlike_norm_kwargs(light_xt)
                light_g1 = np.squeeze(light_gf_arr[idx]) if light_gf_arr is not None else np.zeros_like(light_x0hat_np)
                light_gl = np.squeeze(light_gl_arr[idx]) if light_gl_arr is not None else np.zeros_like(light_x0hat_np)
                rows.append([
                    _plot_array_to_image(light_ref_np, 'gray', 'GT lens light', 'Light Intensity', **light_ref_norm_kwargs_i),
                    _plot_array_to_image(light_x0hat_np, 'gray', 'x0hat light', 'Light Intensity', **light_x0hat_norm_kwargs_i),
                    _plot_array_to_image(light_aux, 'gray', 'x0y light', 'Light Intensity', **light_aux_norm_kwargs_i),
                    _plot_array_to_image(light_xt, 'gray', 'xt light', 'Light Intensity', **light_xt_norm_kwargs_i),
                    _plot_array_to_image(np.nan_to_num(light_x0hat_np-light_ref_np, copy=False), 'bwr', 'Residual light', 'bwr_a'),
                    _plot_array_to_image(light_g1, 'bwr', 'light grad(1st)', 'bwr'),
                    _plot_array_to_image(light_gl, 'bwr', 'light grad(last)', 'bwr'),
                ])
            elif mode == 'pnpdm':
                light_aux = (np.squeeze(light_z_arr[idx]) if light_z_arr is not None else np.squeeze(light_x0hat_arr[idx])) * amp_b
                light_aux_norm_kwargs_i = _video_lightlike_norm_kwargs(light_aux)
                light_g1 = np.squeeze(light_gf_arr[idx]) if light_gf_arr is not None else np.zeros_like(light_x0hat_np)
                light_gl = np.squeeze(light_gl_arr[idx]) if light_gl_arr is not None else np.zeros_like(light_x0hat_np)
                rows.append([
                    _plot_array_to_image(light_ref_np, 'gray', 'GT lens light', 'Light Intensity', **light_ref_norm_kwargs_i),
                    _plot_array_to_image(light_x0hat_np, 'gray', 'x0hat light', 'Light Intensity', **light_x0hat_norm_kwargs_i),
                    _plot_array_to_image(light_aux, 'gray', 'z light', 'Light Intensity', **light_aux_norm_kwargs_i),
                    _plot_array_to_image(np.nan_to_num(light_x0hat_np-light_ref_np, copy=False), 'bwr', 'Residual light', 'bwr_a'),
                    _plot_array_to_image(light_g1, 'bwr', 'light grad(1st)', 'bwr'),
                    _plot_array_to_image(light_gl, 'bwr', 'light grad(last)', 'bwr'),
                ])
            else:
                light_aux = (np.squeeze(light_xt_arr[idx]) if light_xt_arr is not None else np.squeeze(light_x0hat_arr[idx])) * amp_b
                light_aux_norm_kwargs_i = _video_lightlike_norm_kwargs(light_aux)
                light_g = np.squeeze(light_g_arr[idx]) if light_g_arr is not None else np.zeros_like(light_x0hat_np)
                rows.append([
                    _plot_array_to_image(light_ref_np, 'gray', 'GT lens light', 'Light Intensity', **light_ref_norm_kwargs_i),
                    _plot_array_to_image(light_x0hat_np, 'gray', 'x0hat light', 'Light Intensity', **light_x0hat_norm_kwargs_i),
                    _plot_array_to_image(light_aux, 'gray', 'xt light', 'Light Intensity', **light_aux_norm_kwargs_i),
                    _plot_array_to_image(np.nan_to_num(light_x0hat_np-light_ref_np, copy=False), 'bwr', 'Residual light', 'bwr_a'),
                    _plot_array_to_image(light_g, 'bwr', 'light grad', 'bwr'),
                ])

        resid_yn, _, _ = _sigma_normalize_image(yhat_np - yn_np, sigma)
        y_ref_frame = yn_np if bool(observation_mode) else ygt_np
        resid_y = np.nan_to_num(yhat_np - y_ref_frame, copy=False)
        raw_resid_title = "ŷ-obs" if bool(observation_mode) else "(ŷ-y)"
        y_ref_title = "obs y" if bool(observation_mode) else "GT y"
        has_yhat_minus_light_panel_i = _video_has_yhat_minus_light_panel(yhat_source_only_np, light_x0hat_arr)
        yhat_source_only_norm_kwargs_i = _video_lightlike_norm_kwargs(yhat_source_only_np) if has_yhat_minus_light_panel_i else y_source_only_norm_kwargs
        if has_source_only_panels and yhat_source_only_np is not None:
            resid_y_source_only = np.nan_to_num(yhat_source_only_np - ygt_source_only_np, copy=False)
            rows.append([
                _plot_array_to_image(ygt_np, 'gray', 'GT y', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yn_np, 'gray', 'yₙ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yn_source_only_np, 'gray', 'yₙ - light', 'Light Intensity', **y_source_only_norm_kwargs),
                _plot_array_to_image(yhat_np, 'gray', 'ŷ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yhat_source_only_np, 'gray', 'ŷ - light̂', 'Light Intensity', **y_source_only_norm_kwargs),
                _plot_array_to_image(resid_yn, 'bwr', '(ŷ-yₙ)/σ', 'bwr_norm', **resid_norm_kwargs),
                _plot_array_to_image(resid_y_source_only, 'bwr', '(ŷ-light̂)-(y-light)', 'bwr_a'),
            ])
        elif has_yhat_minus_light_panel_i:
            rows.append([
                _plot_array_to_image(y_ref_frame, 'gray', y_ref_title, 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yn_np, 'gray', 'yₙ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yhat_np, 'gray', 'ŷ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yhat_source_only_np, 'gray', 'ŷ - light̂', 'Light Intensity', **yhat_source_only_norm_kwargs_i),
                _plot_array_to_image(resid_yn, 'bwr', '(ŷ-yₙ)/σ', 'bwr_norm', **resid_norm_kwargs),
                _plot_array_to_image(resid_y, 'bwr', raw_resid_title, 'bwr_a'),
            ])
        else:
            rows.append([
                _plot_array_to_image(y_ref_frame, 'gray', y_ref_title, 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yn_np, 'gray', 'yₙ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yhat_np, 'gray', 'ŷ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(resid_yn, 'bwr', '(ŷ-yₙ)/σ', 'bwr_norm', **resid_norm_kwargs),
                _plot_array_to_image(resid_y, 'bwr', raw_resid_title, 'bwr_a'),
            ])

        canvas = PILImage.new('RGB', (grid_w, grid_h), 'white')
        draw = ImageDraw.Draw(canvas)
        title = f'Iteration: {idx + 1}'
        try:
            tw = draw.textlength(title, font=font) if font else draw.textlength(title)
        except Exception:
            tw = len(title) * 7
        draw.text(((grid_w - tw)//2, 10), title, fill='black', font=font)
        yoff = title_height
        for row in rows:
            xoff = 0
            for j in range(n_cols):
                img = row[j] if j < len(row) else blank
                canvas.paste(img, (xoff, yoff))
                xoff += width + space
            yoff += height + space
        arr = np.array(canvas)
        _append_video_frame(writer, arr)
        last_frame = arr
    writer.close()
    if last_frame is not None:
        PILImage.fromarray(last_frame).save((output_path[:-4] + '_last.png') if output_path.lower().endswith('.mp4') else (output_path + '_last.png'))

def save_mp4_video_lens(*args, **kwargs):
    """Lens-focused movie helper.

    The multi-component movie already has the correct lens layout: source context,
    convergence trajectory, optional lens-light trajectory, and measurement/residual row.
    This named wrapper lets lens-only inference request a lens-specific movie without
    duplicating the renderer logic.
    """
    return save_mp4_video_multi(*args, **kwargs)



def save_mp4_video_source(
    mode,
    gt_source,
    gt_conv,
    y_n,
    y_gt,
    x0hat_traj,
    y_hat_traj,
    sigma,
    output_path,
    fps=10,
    space=4,
    font=None,
    *,
    quasar_coords=None,
    qso_beta_traj=None,
    x0y_traj=None,
    xt_traj=None,
    grad_first_traj=None,
    grad_last_traj=None,
    z_traj=None,
    grad_traj=None,
    gt_lens_light=None,
    light_x0hat_traj=None,
    amp_a_traj=None,
    amp_b_traj=None,
    y_gt_source_only=None,
    y_n_source_only=None,
    y_hat_source_only_traj=None,
    observation_mode=False,
):
    import numpy as np, imageio
    from PIL import Image as PILImage, ImageDraw

    assert mode in {"daps", "pnpdm", "dps"}

    def _to_np_single(t):
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy().squeeze()
        return np.squeeze(np.array(t))

    def _to_np_traj(t):
        if t is None:
            return None
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy()
        return np.array(t)

    src_np = _to_np_single(gt_source)
    conv_np = _to_np_single(gt_conv)
    ygt_np = _to_np_single(y_gt)
    yn_np = _to_np_single(y_n)
    light_np = _to_np_single(gt_lens_light) if gt_lens_light is not None else None
    ygt_source_only_np = _to_np_single(y_gt_source_only) if y_gt_source_only is not None else None
    yn_source_only_np = _to_np_single(y_n_source_only) if y_n_source_only is not None else None
    has_source_only_panels = (not bool(observation_mode)) and (ygt_source_only_np is not None) and (yn_source_only_np is not None)

    src_spot = quasar_coords.get("src_spot", None) if isinstance(quasar_coords, dict) else None

    x0hat_arr = _to_np_traj(x0hat_traj)
    yhat_arr = _to_np_traj(y_hat_traj)
    if yhat_arr is None:
        raise ValueError("save_mp4_video_multi requires y_hat_traj; measurement panels must show reconstructed y_hat.")
    yhat_source_only_arr = _to_np_traj(y_hat_source_only_traj) if y_hat_source_only_traj is not None else None
    x0y_arr = _to_np_traj(x0y_traj) if x0y_traj is not None else None
    xt_arr = _to_np_traj(xt_traj) if xt_traj is not None else None
    gf_arr = _to_np_traj(grad_first_traj) if grad_first_traj is not None else None
    gl_arr = _to_np_traj(grad_last_traj) if grad_last_traj is not None else None
    z_arr = _to_np_traj(z_traj) if z_traj is not None else None
    g_arr = _to_np_traj(grad_traj) if grad_traj is not None else None
    light_arr = _to_np_traj(light_x0hat_traj) if light_x0hat_traj is not None else None
    amp_a_arr = _to_np_traj(amp_a_traj) if amp_a_traj is not None else None
    amp_b_arr = _to_np_traj(amp_b_traj) if amp_b_traj is not None else None

    conv_norm_kwargs = _video_norm_kwargs(_video_norm_from_gt(conv_np, "Convergence"))
    # Source-focused videos plot reconstructed source/lens-light components in
    # current amplitude-scaled physical units.  GT/reference panels are already
    # passed in display/physical units and are not multiplied by amp_a/amp_b here.
    y_norm_kwargs = _video_norm_kwargs(_video_norm_from_gt(ygt_np, "Light Intensity"))
    y_source_only_norm_kwargs = (
        _video_norm_kwargs(_video_norm_from_gt(ygt_source_only_np, "Light Intensity"))
        if ygt_source_only_np is not None else y_norm_kwargs
    )
    resid_norm_kwargs = _video_norm_kwargs(_video_residual_norm())

    width, height = _plot_array_to_image(src_np, 'gray', 'GT src', 'Light Intensity', **_video_lightlike_norm_kwargs(src_np)).size
    title_height = 40
    n_cols = 7
    n_rows = 3 if (light_np is not None and light_arr is not None) else 2
    grid_w = width * n_cols + space * (n_cols - 1)
    grid_h = title_height + n_rows * height + (n_rows - 1) * space
    blank = PILImage.new('RGB', (width, height), 'white')
    writer = _make_mp4_writer(output_path, fps=fps)
    last_frame = None

    def _amp(arr, idx, default=1.0):
        if arr is None:
            return default
        a = np.asarray(arr[idx]).reshape(-1)
        return float(a[0]) if a.size else default

    T = x0hat_arr.shape[0]
    for idx in range(T):
        amp_a = _amp(amp_a_arr, idx, 1.0)
        amp_b = _amp(amp_b_arr, idx, 1.0)

        x0hat_np = np.squeeze(x0hat_arr[idx]) * amp_a
        yhat_np = np.squeeze(yhat_arr[idx])
        yhat_source_only_np = np.squeeze(yhat_source_only_arr[idx]) if yhat_source_only_arr is not None else None
        beta_now = np.squeeze(_to_np_traj(qso_beta_traj)[idx]) if qso_beta_traj is not None else None

        if mode == 'daps':
            aux_np = (np.squeeze(x0y_arr[idx]) if x0y_arr is not None else np.squeeze(x0hat_arr[idx])) * amp_a
            xt_np = (np.squeeze(xt_arr[idx]) if xt_arr is not None else np.squeeze(x0hat_arr[idx])) * amp_a
            g1 = np.squeeze(gf_arr[idx]) if gf_arr is not None else np.zeros_like(x0hat_np)
            gl = np.squeeze(gl_arr[idx]) if gl_arr is not None else np.zeros_like(x0hat_np)
        elif mode == 'pnpdm':
            aux_np = (np.squeeze(z_arr[idx]) if z_arr is not None else np.squeeze(x0hat_arr[idx])) * amp_a
            g1 = np.squeeze(gf_arr[idx]) if gf_arr is not None else np.zeros_like(x0hat_np)
            gl = np.squeeze(gl_arr[idx]) if gl_arr is not None else np.zeros_like(x0hat_np)
        else:
            aux_np = (np.squeeze(xt_arr[idx]) if xt_arr is not None else np.squeeze(x0hat_arr[idx])) * amp_a
            g = np.squeeze(g_arr[idx]) if g_arr is not None else np.zeros_like(x0hat_np)

        rows = []
        src_ref_np = _video_reference_lightlike_for_display(src_np)
        resid_src = np.nan_to_num(x0hat_np - src_ref_np, copy=False)
        src_ref_norm_kwargs_i = _video_lightlike_norm_kwargs(src_ref_np)
        src_x0hat_norm_kwargs_i = _video_lightlike_norm_kwargs(x0hat_np)
        src_aux_norm_kwargs_i = _video_lightlike_norm_kwargs(aux_np)
        if mode == 'daps':
            src_xt_norm_kwargs_i = _video_lightlike_norm_kwargs(xt_np)
            rows.append([
                _plot_array_to_image(src_ref_np, 'gray', 'GT src', 'Light Intensity', coords=src_spot, coords2=None, **src_ref_norm_kwargs_i),
                _plot_array_to_image(x0hat_np, 'gray', 'x0hat src', 'Light Intensity', coords=src_spot, coords2=beta_now, **src_x0hat_norm_kwargs_i),
                _plot_array_to_image(aux_np, 'gray', 'x0y src', 'Light Intensity', **src_aux_norm_kwargs_i),
                _plot_array_to_image(xt_np, 'gray', 'xt src', 'Light Intensity', **src_xt_norm_kwargs_i),
                _plot_array_to_image(resid_src, 'bwr', 'Residual src', 'bwr_a'),
                _plot_array_to_image(g1, 'bwr', 'src grad(1st)', 'bwr'),
                _plot_array_to_image(gl, 'bwr', 'src grad(last)', 'bwr'),
            ])
        elif mode == 'pnpdm':
            rows.append([
                _plot_array_to_image(src_ref_np, 'gray', 'GT src', 'Light Intensity', coords=src_spot, coords2=None, **src_ref_norm_kwargs_i),
                _plot_array_to_image(x0hat_np, 'gray', 'x0hat src', 'Light Intensity', coords=src_spot, coords2=beta_now, **src_x0hat_norm_kwargs_i),
                _plot_array_to_image(aux_np, 'gray', 'z src', 'Light Intensity', **src_aux_norm_kwargs_i),
                _plot_array_to_image(resid_src, 'bwr', 'Residual src', 'bwr_a'),
                _plot_array_to_image(g1, 'bwr', 'src grad(1st)', 'bwr'),
                _plot_array_to_image(gl, 'bwr', 'src grad(last)', 'bwr'),
            ])
        else:
            rows.append([
                _plot_array_to_image(src_ref_np, 'gray', 'GT src', 'Light Intensity', coords=src_spot, coords2=None, **src_ref_norm_kwargs_i),
                _plot_array_to_image(x0hat_np, 'gray', 'x0hat src', 'Light Intensity', coords=src_spot, coords2=beta_now, **src_x0hat_norm_kwargs_i),
                _plot_array_to_image(aux_np, 'gray', 'xt src', 'Light Intensity', **src_aux_norm_kwargs_i),
                _plot_array_to_image(resid_src, 'bwr', 'Residual src', 'bwr_a'),
                _plot_array_to_image(g, 'bwr', 'src grad', 'bwr'),
            ])

        if light_np is not None and light_arr is not None:
            light_ref_np = _video_reference_lightlike_for_display(light_np)
            light_now = np.squeeze(light_arr[idx]) * amp_b
            rows.append([
                _plot_array_to_image(light_ref_np, 'gray', 'GT lens light', 'Light Intensity', **_video_lightlike_norm_kwargs(light_ref_np)),
                _plot_array_to_image(light_now, 'gray', 'recon lens light', 'Light Intensity', **_video_lightlike_norm_kwargs(light_now)),
                _plot_array_to_image(np.nan_to_num(light_now - light_ref_np, copy=False), 'bwr', 'Residual light', 'bwr_a'),
            ])

        resid_yn, _, _ = _sigma_normalize_image(yhat_np - yn_np, sigma)
        y_ref_frame = yn_np if bool(observation_mode) else ygt_np
        resid_y = np.nan_to_num(yhat_np - y_ref_frame, copy=False)
        raw_resid_title = "ŷ-obs" if bool(observation_mode) else "(ŷ-y)"
        y_ref_title = "obs y" if bool(observation_mode) else "GT y"
        has_yhat_minus_light_panel_i = _video_has_yhat_minus_light_panel(yhat_source_only_np, light_arr)
        yhat_source_only_norm_kwargs_i = _video_lightlike_norm_kwargs(yhat_source_only_np) if has_yhat_minus_light_panel_i else y_source_only_norm_kwargs
        if has_source_only_panels and yhat_source_only_np is not None:
            resid_y_source_only = np.nan_to_num(yhat_source_only_np - ygt_source_only_np, copy=False)
            rows.append([
                _plot_array_to_image(conv_np, 'hot', 'GT κ', 'Convergence', **conv_norm_kwargs),
                _plot_array_to_image(yn_np, 'gray', 'yₙ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yn_source_only_np, 'gray', 'yₙ - light', 'Light Intensity', **y_source_only_norm_kwargs),
                _plot_array_to_image(yhat_np, 'gray', 'ŷ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yhat_source_only_np, 'gray', 'ŷ - light̂', 'Light Intensity', **y_source_only_norm_kwargs),
                _plot_array_to_image(resid_yn, 'bwr', '(ŷ-yₙ)/σ', 'bwr_norm', **resid_norm_kwargs),
                _plot_array_to_image(resid_y_source_only, 'bwr', '(ŷ-light̂)-(y-light)', 'bwr_a'),
            ])
        elif has_yhat_minus_light_panel_i:
            rows.append([
                _plot_array_to_image(conv_np, 'hot', 'GT κ', 'Convergence', **conv_norm_kwargs),
                _plot_array_to_image(y_ref_frame, 'gray', y_ref_title, 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yhat_np, 'gray', 'ŷ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yhat_source_only_np, 'gray', 'ŷ - light̂', 'Light Intensity', **yhat_source_only_norm_kwargs_i),
                _plot_array_to_image(resid_yn, 'bwr', '(ŷ-yₙ)/σ', 'bwr_norm', **resid_norm_kwargs),
                _plot_array_to_image(resid_y, 'bwr', raw_resid_title, 'bwr_a'),
            ])
        else:
            rows.append([
                _plot_array_to_image(conv_np, 'hot', 'GT κ', 'Convergence', **conv_norm_kwargs),
                _plot_array_to_image(yn_np, 'gray', 'yₙ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(yhat_np, 'gray', 'ŷ', 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(resid_yn, 'bwr', '(ŷ-yₙ)/σ', 'bwr_norm', **resid_norm_kwargs),
                _plot_array_to_image(y_ref_frame, 'gray', y_ref_title, 'Light Intensity', **y_norm_kwargs),
                _plot_array_to_image(resid_y, 'bwr', raw_resid_title, 'bwr_a'),
            ])

        canvas = PILImage.new('RGB', (grid_w, grid_h), 'white')
        draw = ImageDraw.Draw(canvas)
        title = f'Iteration: {idx + 1} | amp_a={amp_a:.3g} | amp_b={amp_b:.3g}'
        try:
            tw = draw.textlength(title, font=font) if font else draw.textlength(title)
        except Exception:
            tw = len(title) * 7
        draw.text(((grid_w - tw)//2, 10), title, fill='black', font=font)
        yoff = title_height
        for row in rows:
            xoff = 0
            for j in range(n_cols):
                img = row[j] if j < len(row) else blank
                canvas.paste(img, (xoff, yoff))
                xoff += width + space
            yoff += height + space
        arr = np.array(canvas)
        _append_video_frame(writer, arr)
        last_frame = arr
    writer.close()
    if last_frame is not None:
        PILImage.fromarray(last_frame).save((output_path[:-4] + '_last.png') if output_path.lower().endswith('.mp4') else (output_path + '_last.png'))

@publication_context
def plot_chi2_ranked_grid(
    *,
    root,
    source,
    convergence,
    y_gt,
    y_n,
    full_y_samples,
    sigma,
    full_y_source_only_samples=None,
    gt_y_source_only=None,
    best_run_per_sample,
    chi2_per_sample,
    n_samples,
    chi2_per_valid_sample=None,
    valid_pixel_count_per_sample=None,
    full_src_samples=None,
    full_conv_samples=None,
    gt_lens_light=None,
    full_lens_light_samples=None,
    sample_indices=None,
    row_labels=None,
    rank_column_title=None,
    rank_column_width_ratio=1.0,
    rank_text_fontsize=None,
    rank_text_ha="center",
    rank_text_x=0.5,
    rank_text_linespacing=1.2,
    rank_text_clip_on=False,
    rank_column_title_fontsize=None,
    separate_format_dirs=False,
    sample_indices_txt=None,
    sort_selected_by_rank=True,
    rank_jitter=0,
    rank_jitter_seed=42,
    indices_out_name=None,
    ascending=True,
    sampler_label="Sampler",
    panel_mode="joint",
    out_name="chi2_ranked_grid.png",
    rank_mode="percentile",
    pctl_start=0.02,
    pctl_end=0.95,
    rank_by="abs_chi2_minus_nu",
    fov_source_arcsec,
    source_grid_center=None,
    fov_conv_arcsec,
    fov_light_arcsec,
    fov_meas_arcsec,
    show_psnr=True,
    psnr_fontsize=22,
    psnr_xy=(0.5, 0.97),
    band_index=None,
    band_name=None,
    include_gt_columns=True,
    include_measurement_decomposition=True,
    eval_mask=None,
    source_plane_labels=None,
    display_y_n=None,
    full_y_display_samples=None,
    display_valid_mask=None,
    light_display_mode="fixed_unit",
    invalid_pixel_color="0.65",
    publication_title=None,
    publication_slots=None,
    publication_group_break=None,
):
    """
    Lens-light-aware ranked grid. Panel-mode semantics:
      joint         -> infer source + convergence + lens_light
      source        -> infer source, keep convergence and lens_light fixed
      convergence   -> infer convergence + lens_light, keep source fixed
      lens_light    -> infer lens_light only, keep source and convergence fixed
      lens          -> infer convergence + lens_light while keeping source fixed

    Fixed variables are displayed as GT-only panels even if repeated fixed trajectories
    are passed in by the caller. Measurement panels are always shown. Colormap
    semantics are owned by ``utils.plot_style``; this renderer keeps its existing
    comparison normalizations while sharing the maintained quantity colors.
    """
    import re
    from pathlib import Path
    import numpy as np, torch, matplotlib.pyplot as plt
    from utils.image_metrics import gt_peak_psnr
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.cm import ScalarMappable

    root = Path(root)
    rank_column_width_ratio = float(rank_column_width_ratio)
    if not np.isfinite(rank_column_width_ratio) or rank_column_width_ratio <= 0.0:
        raise ValueError("rank_column_width_ratio must be finite and > 0")
    light_display_mode = str(light_display_mode).strip().lower()
    if light_display_mode not in {"fixed_unit", "shared_pair_peak"}:
        raise ValueError("light_display_mode must be 'fixed_unit' or 'shared_pair_peak'")
    panel_mode = str(panel_mode).lower()
    if panel_mode not in {"joint", "source", "convergence", "lens_light", "lens"}:
        raise ValueError("panel_mode must be one of: joint, source, convergence, lens_light, lens")

    def _to_np(x):
        return None if x is None else (x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x))
    src_gt_np = _to_np(source)
    kap_gt_np = _to_np(convergence)
    light_gt_np = _to_np(gt_lens_light)
    full_src_np = _to_np(full_src_samples)
    full_kap_np = _to_np(full_conv_samples)
    full_light_np = _to_np(full_lens_light_samples)
    y_gt_np = _to_np(y_gt)
    y_n_np = _to_np(y_n)
    full_y_np = _to_np(full_y_samples)
    display_y_n_np = y_n_np if display_y_n is None else _to_np(display_y_n)
    full_y_display_np = full_y_np if full_y_display_samples is None else _to_np(full_y_display_samples)
    display_valid_mask_np = None if display_valid_mask is None else _to_np(display_valid_mask)
    source_plane_labels = None if source_plane_labels is None else [str(v) for v in source_plane_labels]
    full_y_source_only_np = _to_np(full_y_source_only_samples)
    gt_y_source_only_np = _to_np(gt_y_source_only)
    valid_mask_np = None
    if eval_mask is not None:
        from utils.pixel_validity import broadcast_valid_pixel_mask

        valid_mask_np = broadcast_valid_pixel_mask(
            eval_mask,
            torch.as_tensor(y_n_np),
            name="eval_mask",
        ).detach().cpu().numpy()

    if band_index is not None:
        bidx = int(band_index)

        def _slice_channel_np(arr, *, name, force=False):
            if arr is None:
                return None
            a = np.asarray(arr)
            if a.ndim >= 3 and a.shape[-3] > 1:
                if bidx < 0 or bidx >= a.shape[-3]:
                    raise IndexError(f"band_index={bidx} out of range for {name} with shape {a.shape}.")
                sl = [slice(None)] * a.ndim
                sl[-3] = slice(bidx, bidx + 1)
                return a[tuple(sl)]
            return a

        if source_plane_labels is None:
            src_gt_np = _slice_channel_np(src_gt_np, name="source")
            full_src_np = _slice_channel_np(full_src_np, name="full_src_samples")
        light_gt_np = _slice_channel_np(light_gt_np, name="gt_lens_light")
        full_light_np = _slice_channel_np(full_light_np, name="full_lens_light_samples")
        y_gt_np = _slice_channel_np(y_gt_np, name="y_gt")
        y_n_np = _slice_channel_np(y_n_np, name="y_n")
        full_y_np = _slice_channel_np(full_y_np, name="full_y_samples")
        display_y_n_np = _slice_channel_np(display_y_n_np, name="display_y_n")
        full_y_display_np = _slice_channel_np(full_y_display_np, name="full_y_display_samples")
        display_valid_mask_np = _slice_channel_np(display_valid_mask_np, name="display_valid_mask")
        full_y_source_only_np = _slice_channel_np(full_y_source_only_np, name="full_y_source_only_samples")
        gt_y_source_only_np = _slice_channel_np(gt_y_source_only_np, name="gt_y_source_only")
        valid_mask_np = _slice_channel_np(valid_mask_np, name="eval_mask")
        # The ranked grid works with one displayed band at a time.  If sigma is
        # supplied per band, slice it to the same band so residual panels use
        # the correct noise scale instead of a [C] array that cannot be resolved
        # against a 2D image.
        try:
            sigma = _slice_channel_np(sigma, name="sigma")
        except Exception:
            # Keep scalar or otherwise already-broadcast-compatible sigma as is.
            pass

    def _compute_psnr(gt_img, pred_img, *, mask=None):
        return float(gt_peak_psnr(gt_img, pred_img, mask=mask, image_ndim=np.ndim(gt_img)))

    def _fmt_psnr(v):
        if np.isnan(v):
            return "N/A"
        if np.isinf(v):
            return r"$\infty$" if v > 0 else r"$-\infty$"
        return f"{v:.2f}"

    def _annotate_psnr(ax, v):
        label = fr"$\mathrm{{PSNR}} =$ {_fmt_psnr(v)}" + (" dB" if not np.isnan(v) else "")
        ax.annotate(label, xy=psnr_xy, xycoords='axes fraction', ha='center', va='top', size=psnr_fontsize,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})

    C, H, W = y_gt_np.shape[1:]
    nu = float(C*H*W)
    chi2_np = np.asarray(chi2_per_sample, dtype=float)
    valid_count_np = None if valid_pixel_count_per_sample is None else np.asarray(valid_pixel_count_per_sample, dtype=float)
    nu_for_rank = nu if valid_count_np is None else valid_count_np
    rank_metric = (
        np.abs(chi2_np - nu_for_rank)
        if str(rank_by).lower() in {'abs_chi2_minus_nu','abs','|chi2-nu|','delta'}
        else chi2_np
    )
    asc_order = np.argsort(rank_metric)
    inv_rank = np.empty_like(asc_order)
    inv_rank[asc_order] = np.arange(len(asc_order))

    def _rank_to_percentile_int(r, n):
        return int(np.clip(int(np.round(100.0 * (float(r)+1.0)/float(max(n,1)))), 1, 100))

    def _read_indices_from_txt(path, n_total):
        p = Path(path)
        if not p.is_absolute(): p = root / p
        out=[]
        for line in p.read_text().splitlines():
            line = line.split('#',1)[0].strip()
            if not line: continue
            ints = re.findall(r'-?\d+', line)
            if ints: out.append(int(ints[0]))
        out = [i for i in out if 0 <= i < n_total]
        seen=set(); uniq=[]
        for i in out:
            if i not in seen:
                seen.add(i); uniq.append(i)
        return np.asarray(uniq, dtype=int)

    def _sort_indices_by_rank(idxs):
        r = inv_rank[idxs]
        o = np.argsort(r)
        if not ascending: o = o[::-1]
        return idxs[o]

    n_total = len(chi2_np)
    if sample_indices_txt is not None:
        try: sample_indices = _read_indices_from_txt(sample_indices_txt, n_total)
        except Exception: sample_indices = None
    if sample_indices is not None:
        sample_indices = np.asarray(sample_indices, dtype=int)
        sample_indices = sample_indices[(sample_indices>=0)&(sample_indices<n_total)]
        if sample_indices.size:
            if sort_selected_by_rank: sample_indices = _sort_indices_by_rank(sample_indices)
            if (n_samples is not None) and (len(sample_indices) > int(n_samples)): sample_indices = sample_indices[:int(n_samples)]
        else:
            sample_indices = None
    if sample_indices is None:
        n = len(asc_order)
        n_samples = min(int(n_samples), n)
        if str(rank_mode).lower() == 'top':
            ranks = np.arange(n_samples) if ascending else np.arange(n-1, max(-1, n-1-n_samples), -1)
        else:
            start = int(np.clip(np.floor(float(pctl_start) * n), 0, max(n-1,0)))
            end = int(np.clip(np.ceil(float(pctl_end) * n) - 1, 0, max(n-1,0)))
            if n_samples == 1:
                ranks = np.asarray([(start+end)//2], dtype=int)
            else:
                ranks = np.round(np.linspace(start, end, n_samples)).astype(int)
            if not ascending: ranks = ranks[::-1]
        sample_indices = asc_order[np.asarray(ranks, dtype=int)]

    publication = publication_title is not None
    slots = list(sample_indices) if publication_slots is None else list(publication_slots)
    N = len(slots)
    if publication and not 1 <= N <= 6:
        raise ValueError("Publication QC pages require one to six rows")
    # dynamic targets
    def _latent_kind(name):
        if name == "convergence":
            return "conv"
        if name == "lens_light":
            return "light"
        return "source"

    target_specs = []
    if source_plane_labels is not None:
        if full_src_np is None or np.asarray(full_src_np).ndim < 5:
            raise ValueError("source-plane ranked grid requires full_src_samples [R,N,P,H,W]")
        if int(np.asarray(full_src_np).shape[2]) != len(source_plane_labels):
            raise ValueError(
                f"source-plane labels P={len(source_plane_labels)} do not match source samples {np.asarray(full_src_np).shape}"
            )
        for plane_index, plane_label in enumerate(source_plane_labels):
            pred_plane = np.asarray(full_src_np)[:, :, plane_index : plane_index + 1]
            gt_plane = None
            if src_gt_np is not None and np.asarray(src_gt_np).ndim >= 4 and int(np.asarray(src_gt_np).shape[1]) == len(source_plane_labels):
                gt_plane = np.asarray(src_gt_np)[:, plane_index : plane_index + 1]
            target_specs.append((
                f"source_plane_{plane_index}", gt_plane, pred_plane, fov_source_arcsec, None,
                cmap_for_quantity("source"), LogNorm(vmin=1e-3, vmax=1.0), False, "Light Intensity"
            ))
    else:
        target_specs.append(("source", src_gt_np, full_src_np, fov_source_arcsec, None, cmap_for_quantity("source"), LogNorm(vmin=1e-3, vmax=1.0), False, "Light Intensity"))
    target_specs.extend([
        ("convergence", kap_gt_np, full_kap_np, fov_conv_arcsec, None, cmap_for_quantity("convergence"), LogNorm(vmin=0.1, vmax=100.0, clip=True), True, "Convergence"),
        ("lens_light", light_gt_np, full_light_np, fov_light_arcsec, None, cmap_for_quantity("lens_light"), LogNorm(vmin=1e-3, vmax=1.0), False, "Light Intensity"),
    ])
    mode_spec = {
        'joint':       {'pred': {'source','convergence','lens_light'}, 'fixed': set()},
        'source':      {'pred': {'source'},                            'fixed': {'convergence','lens_light'}},
        'convergence': {'pred': {'convergence','lens_light'},          'fixed': {'source'}},
        'lens_light':  {'pred': {'lens_light'},                        'fixed': {'source','convergence'}},
        'lens':        {'pred': {'convergence','lens_light'},          'fixed': {'source'}},
    }[panel_mode]
    pred_targets = mode_spec['pred']
    fixed_targets = mode_spec['fixed']
    cols = []
    for name, gt_np, pred_np, fov, half_tick, cmap, norm, is_conv, label in target_specs:
        semantic_name = "source" if name.startswith("source_plane_") else name
        if not include_gt_columns:
            if semantic_name in pred_targets and pred_np is not None:
                cols.append((name, 'pred', None, pred_np, fov, half_tick, cmap, norm, is_conv, label))
            continue
        optional_lens_light_missing = (name == "lens_light") and (gt_np is None or pred_np is None)
        if semantic_name in pred_targets:
            if gt_np is None or pred_np is None:
                # Lens light is optional: no-light runs and source-only runs should not fail.
                if name == "lens_light":
                    if gt_np is not None and pred_np is None:
                        cols.append((name, 'gt_only', gt_np, None, fov, half_tick, cmap, norm, is_conv, label))
                    continue
                raise ValueError(f"panel_mode requests {name} but gt/samples are missing")
            cols.append((name, 'gt', gt_np, pred_np, fov, half_tick, cmap, norm, is_conv, label))
            cols.append((name, 'pred', gt_np, pred_np, fov, half_tick, cmap, norm, is_conv, label))
        elif semantic_name in fixed_targets:
            if gt_np is None:
                if name == "lens_light":
                    continue
                raise ValueError(f"panel_mode requests fixed GT for {name} but gt is missing")
            cols.append((name, 'gt_only', gt_np, None, fov, half_tick, cmap, norm, is_conv, label))
        elif (gt_np is not None) and (pred_np is None):
            cols.append((name, 'gt_only', gt_np, None, fov, half_tick, cmap, norm, is_conv, label))
    def _make_observed_deflected_source():
        if gt_y_source_only_np is not None:
            return gt_y_source_only_np
        if light_gt_np is None:
            return None
        try:
            if y_n_np.shape[-2:] != light_gt_np.shape[-2:]:
                return None
            # Backward-compatible fallback for callers without a persisted clean
            # GT source-only render.  Maintained mock post_eval passes
            # gt_y_source_only explicitly and never uses this approximation.
            return y_n_np - light_gt_np
        except Exception:
            return None

    obs_deflected_source_np = _make_observed_deflected_source() if include_measurement_decomposition else None

    def _make_recon_deflected_source():
        if full_y_source_only_np is None:
            return None
        try:
            if full_y_np.shape[-2:] != full_y_source_only_np.shape[-2:]:
                raise ValueError(
                    "full_y_source_only_samples must be rendered on the same "
                    "measurement grid as full_y_samples"
                )
            return full_y_source_only_np
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                "Could not use the explicitly rendered source-only measurement component"
            ) from exc

    recon_deflected_source_np = _make_recon_deflected_source() if include_measurement_decomposition else None
    measurement_cmap = cmap_for_quantity('measurement')
    source_image_cmap = cmap_for_quantity('source')
    light_norm = LogNorm(vmin=1e-3, vmax=1.0)
    measurement_cols = [
        ('measurement', 'gt_noisy', display_y_n_np, None, fov_meas_arcsec, None, measurement_cmap, light_norm, False, 'Light Intensity'),
        ('measurement', 'pred', display_y_n_np, full_y_display_np, fov_meas_arcsec, None, measurement_cmap, light_norm, False, 'Light Intensity'),
    ]
    deflected_cols = []
    if obs_deflected_source_np is not None:
        deflected_cols.append(
            ('deflected_source', 'gt_source_only', obs_deflected_source_np, None, fov_meas_arcsec, None, source_image_cmap, light_norm, False, 'Light Intensity')
        )
    if recon_deflected_source_np is not None:
        deflected_cols.append(
            ('deflected_source', 'recon_source_only', obs_deflected_source_np, recon_deflected_source_np, fov_meas_arcsec, None, source_image_cmap, light_norm, False, 'Light Intensity')
        )
    residual_col = [
        ('residual', 'resid', y_n_np, full_y_np, fov_meas_arcsec, None, cmap_for_quantity('residual'), Normalize(vmin=-5, vmax=5), False, 'Residuals')
    ]
    cols.extend(measurement_cols)
    cols.extend(deflected_cols)
    cols.extend(residual_col)
    n_img_cols = len(cols)
    n_cols = 1 + n_img_cols
    width_ratios = [rank_column_width_ratio] + [1.0] * n_img_cols
    fig_width = max(10.0, (34.0/9.0) * (n_img_cols + rank_column_width_ratio))
    fig, axs = plt.subplots(N, n_cols, figsize=(fig_width, 4 * N), gridspec_kw={'width_ratios': width_ratios})
    axs = np.atleast_2d(axs)
    if publication:
        # Tie both dimensions to the square image tiles. A free subplot aspect
        # ratio shrinks the images inside their slots and creates false gutters.
        width_in = 9.6457  # 245 mm; the existing publication export width.
        # The page-level heading is absent. Keep enough room for the two
        # tiers of column/group headings, but not the former title band.
        margin_in, header_in, footer_in = .08, .38, .67
        panel_in = (width_in - 2*margin_in)/(n_img_cols + rank_column_width_ratio)
        group_gap_in = .08 if publication_group_break is not None else 0.
        height_in = header_in + N*panel_in + group_gap_in + footer_in
        fig.set_size_inches(width_in, height_in)
        column_edges = margin_in + panel_in*np.cumsum([0.] + width_ratios)
        for row in range(N):
            group_offset = group_gap_in if publication_group_break is not None and row >= int(publication_group_break) else 0.
            bottom_in = height_in - header_in - (row+1)*panel_in - group_offset
            for column, ratio in enumerate(width_ratios):
                axs[row, column].set_position([column_edges[column]/width_in,
                    bottom_in/height_in, ratio*panel_in/width_in, panel_in/height_in])
    else:
        fig.subplots_adjust(right=0.95, top=0.88, wspace=0.0, hspace=-0.04)
    half_fov_map = {}

    source_center_xy = (0.0, 0.0) if source_grid_center is None else (
        float(source_grid_center[0]), float(source_grid_center[1])
    )

    def _extent_from_fov(fov_arcsec, *, center_xy=(0.0, 0.0)):
        if fov_arcsec is None:
            return None, None, None
        half = 0.5 * float(fov_arcsec)
        cx, cy = float(center_xy[0]), float(center_xy[1])
        return (cx - half, cx + half, cy - half, cy + half), half, cx

    def _positive_peak(*images, valid_mask=None):
        peak = 0.0
        mask2d = None if valid_mask is None else np.asarray(valid_mask, dtype=bool).squeeze()
        for image in images:
            if image is None:
                continue
            arr = np.asarray(image, dtype=float).squeeze()
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D light-like image for display scaling, got {arr.shape}")
            if mask2d is not None:
                if mask2d.shape != arr.shape:
                    raise ValueError(
                        f"Display validity mask shape {mask2d.shape} does not match image {arr.shape}."
                    )
                arr = np.where(mask2d, arr, np.nan)
            finite_positive = arr[np.isfinite(arr) & (arr > 0.0)]
            if finite_positive.size:
                peak = max(peak, float(np.max(finite_positive)))
        return peak if np.isfinite(peak) and peak > 0.0 else 1.0

    def _imshow_record(
        ax, img2d, *, cmap, norm, fov_arcsec, key, kind, valid_mask=None,
        light_pair_peak=None,
    ):
        import copy

        img2d = np.asarray(img2d, dtype=float).squeeze()
        if img2d.ndim != 2:
            raise ValueError(
                f"plot_chi2_ranked_grid expected a 2D image after band selection, got shape {img2d.shape}. "
                "Pass band_index for multiband light/measurement tensors."
            )
        mask2d = None
        if valid_mask is not None:
            mask2d = np.asarray(valid_mask, dtype=bool).squeeze()
            if mask2d.shape != img2d.shape:
                raise ValueError(
                    f"Display validity mask shape {mask2d.shape} does not match image {img2d.shape}."
                )
        if kind == 'conv':
            norm = LogNorm(vmin=0.1, vmax=100.0, clip=True)
        elif light_display_mode == "shared_pair_peak" and kind in {'source', 'light', 'meas'}:
            peak = float(light_pair_peak if light_pair_peak is not None else _positive_peak(img2d, valid_mask=mask2d))
            img2d = img2d / max(peak, np.nextafter(0.0, 1.0))
            norm = LogNorm(vmin=1.0e-3, vmax=1.0, clip=True)
            # Keep physical zero/negative finite pixels at the black floor of
            # the grayscale transfer function.  Only truly invalid/masked
            # pixels remain bad values.
            finite = np.isfinite(img2d)
            img2d = np.where(finite & (img2d <= 0.0), float(norm.vmin), img2d)
        if mask2d is not None:
            img2d = np.where(mask2d, img2d, np.nan)
        cmap_obj = copy.copy(plt.get_cmap(cmap))
        if invalid_pixel_color is None:
            cmap_obj.set_bad(alpha=0.0)
        else:
            cmap_obj.set_bad(color=invalid_pixel_color)
        center_xy = source_center_xy if kind == 'source' else (0.0, 0.0)
        extent, half, center_x = _extent_from_fov(fov_arcsec, center_xy=center_xy)
        if extent is None:
            imshow_tensor(ax, img2d, cmap=cmap_obj, norm=norm)
        else:
            imshow_tensor(ax, img2d, cmap=cmap_obj, norm=norm, physical_extent=extent)
            half_fov_map[key] = (half, center_x)

    for row, idx in enumerate(slots):
        if idx is None:
            axs[row, 0].text(.5, .5, "No example", ha="center", va="center", fontsize=7)
            continue
        run = int(best_run_per_sample[idx])
        y_noisy_likelihood = y_n_np[idx].squeeze()
        yhat_likelihood = full_y_np[run, idx].squeeze()
        y_noisy = display_y_n_np[idx].squeeze()
        yhat = full_y_display_np[run, idx].squeeze()
        valid_mask_this = None if valid_mask_np is None else valid_mask_np[idx].squeeze()
        display_mask_this = None if display_valid_mask_np is None else display_valid_mask_np[idx].squeeze()
        resid, sigma_is_scalar, sigma_this = _sigma_normalize_image(y_noisy_likelihood - yhat_likelihood, sigma, sample_index=idx)
        chi2 = float(chi2_np[idx])
        nu_this = float(valid_count_np[idx]) if valid_count_np is not None else nu
        axp = axs[row,0]; axp.set_axis_off();
        r = int(inv_rank[idx]); pctl = _rank_to_percentile_int(r, len(asc_order))
        if row_labels is None:
            row_label = f"#{r + 1:d}" if str(rank_mode).lower() == "top" else f"{pctl:d}"
        elif isinstance(row_labels, dict):
            row_label = str(row_labels.get(int(idx), pctl))
        else:
            row_label = str(row_labels[int(idx)])
        label_fontsize = (20 if "\n" in row_label else 28) if rank_text_fontsize is None else float(rank_text_fontsize)
        axp.text(
            float(rank_text_x), 0.5, row_label, transform=axp.transAxes,
            ha=str(rank_text_ha), va='center', fontsize=label_fontsize,
            linespacing=float(rank_text_linespacing), clip_on=bool(rank_text_clip_on),
        )

        light_pair_peaks = {}
        if light_display_mode == "shared_pair_peak":
            for target_name, _role, gt_target, pred_target, *_rest in cols:
                if target_name in {'convergence', 'residual', 'measurement', 'deflected_source'}:
                    continue
                if target_name in light_pair_peaks:
                    continue
                gt_img = None if gt_target is None else gt_target[idx].squeeze()
                pred_img = None if pred_target is None else pred_target[run, idx].squeeze()
                light_pair_peaks[target_name] = _positive_peak(gt_img, pred_img)
            light_pair_peaks['measurement'] = _positive_peak(
                y_noisy, yhat, valid_mask=display_mask_this
            )
            light_pair_peaks['deflected_source'] = _positive_peak(
                None if obs_deflected_source_np is None else obs_deflected_source_np[idx].squeeze(),
                None if recon_deflected_source_np is None else recon_deflected_source_np[run, idx].squeeze(),
                valid_mask=valid_mask_this,
            )

        col_idx = 1
        for name, role, gt_np, pred_np, fov, half_tick, cmap, norm, is_conv, label in cols:
            ax = axs[row, col_idx]
            if name == 'measurement' and role == 'gt_noisy':
                _imshow_record(ax, y_noisy, cmap=cmap, norm=norm, fov_arcsec=fov, key=(row,col_idx), kind='meas', valid_mask=display_mask_this, light_pair_peak=light_pair_peaks.get(name))
                if row == 0 and sigma_is_scalar:
                    ax.annotate(fr"$\sigma =$ {float(sigma_this):.3f}", xy=(0.5,0.97), xycoords='axes fraction', ha='center', va='top', size=(5 if publication else 25), backgroundcolor='w')
            elif name == 'deflected_source' and role == 'gt_source_only':
                _imshow_record(ax, gt_np[idx].squeeze(), cmap=cmap, norm=norm, fov_arcsec=fov, key=(row,col_idx), kind='meas', valid_mask=valid_mask_this, light_pair_peak=light_pair_peaks.get(name))
            elif name == 'deflected_source' and role == 'recon_source_only':
                pred_img = pred_np[run, idx].squeeze()
                _imshow_record(ax, pred_img, cmap=cmap, norm=norm, fov_arcsec=fov, key=(row,col_idx), kind='meas', valid_mask=valid_mask_this, light_pair_peak=light_pair_peaks.get(name))
                if show_psnr:
                    value = np.nan if gt_y_source_only_np is None else _compute_psnr(gt_y_source_only_np[idx].squeeze(), pred_img, mask=valid_mask_this)
                    _annotate_psnr(ax, value)
            elif name == 'measurement' and role == 'pred':
                _imshow_record(ax, yhat, cmap=cmap, norm=norm, fov_arcsec=fov, key=(row,col_idx), kind='meas', valid_mask=display_mask_this, light_pair_peak=light_pair_peaks.get(name))
                if show_psnr:
                    _annotate_psnr(ax, _compute_psnr(y_gt_np[idx].squeeze(), yhat_likelihood, mask=valid_mask_this))
            elif name == 'residual' and role == 'resid':
                _imshow_record(ax, resid, cmap=cmap, norm=norm, fov_arcsec=fov, key=(row,col_idx), kind='residual', valid_mask=valid_mask_this)
                ax.annotate(
                    rf"$|\chi^2-\nu| = {abs(chi2 - nu_this):.0f}$",
                    xy=(0.5, 0.97),
                    xycoords='axes fraction',
                    ha='center',
                    va='top',
                    size=(5 if publication else 18),
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                )
            elif role == 'gt_only':
                _imshow_record(ax, gt_np[idx].squeeze(), cmap=cmap, norm=norm, fov_arcsec=fov, key=(row,col_idx), kind=_latent_kind(name), light_pair_peak=light_pair_peaks.get(name))
            elif role == 'gt':
                _imshow_record(ax, gt_np[idx].squeeze(), cmap=cmap, norm=norm, fov_arcsec=fov, key=(row,col_idx), kind=_latent_kind(name), light_pair_peak=light_pair_peaks.get(name))
            elif role == 'pred':
                pred_img = pred_np[run, idx].squeeze()
                _imshow_record(ax, pred_img, cmap=cmap, norm=norm, fov_arcsec=fov, key=(row,col_idx), kind=_latent_kind(name), light_pair_peak=light_pair_peaks.get(name))
                if show_psnr:
                    _annotate_psnr(ax, _compute_psnr(gt_np[idx].squeeze(), pred_img))
            col_idx += 1
    for i in range(N):
        for j in range(n_cols):
            axs[i, j].axis('off')

    def _draw_bottom_arcsec_labels(ax, *, half, half_tick, center_x=0.0):
        """Add arcsec tick labels without enabling the Matplotlib axis.

        Ranked grids use ``axis('off')`` for all image panels.  Earlier versions
        turned the bottom-row axes back on only to draw tick labels.  That made
        Matplotlib resize/crop only the last row in some observation-mode plots,
        especially when GT placeholders were blank.  Drawing labels in axes
        coordinates keeps every image panel geometry identical in mock and
        observation modes.
        """
        half = float(half)
        half_tick = float(half_tick)
        if half <= 0:
            return
        offsets = [-half_tick, 0.0, half_tick] if half_tick > 0 else [0.0]
        labels = [f"{center_x + off:g}″" for off in offsets]
        for off, lab in zip(offsets, labels):
            frac = (float(off) + half) / (2.0 * half)
            frac = max(0.0, min(1.0, frac))
            ax.plot([frac, frac], [0.0, -0.035], transform=ax.transAxes,
                    color='black', lw=1.0, clip_on=False)
            # Keep endpoint text within its tile when adjacent panels touch.
            tick_ha = ('left' if off < 0 else 'right' if off > 0 else 'center') if publication else 'center'
            ax.text(frac, -0.07, lab, transform=ax.transAxes,
                    ha=tick_ha, va='top', fontsize=(7 if publication else 18), color='black', clip_on=False)

    last_row = N - 1
    resid_col = n_cols - 1
    for j in range(1, n_cols):
        if j == resid_col:
            continue
        key = (last_row, j)
        if key not in half_fov_map:
            continue
        half, center_x = half_fov_map[key]
        half = float(half)
        half_tick = choose_interior_half_tick(2.0 * half)
        _draw_bottom_arcsec_labels(
            axs[last_row, j], half=half, half_tick=half_tick, center_x=float(center_x)
        )

    # titles
    pretty = {'source':'Source', 'convergence':'Convergence', 'lens_light':'Lens light', 'measurement':'Measurement', 'deflected_source':'Deflected source', 'residual':('Norm. residual' if publication else 'Residual')}
    if source_plane_labels is not None:
        for plane_index, plane_label in enumerate(source_plane_labels):
            pretty[f"source_plane_{plane_index}"] = str(plane_label)
    if source_grid_center is not None:
        cx, cy = source_center_xy
        center_suffix = f"\ncenter=({cx:+.3f}, {cy:+.3f}) arcsec"
        pretty["source"] += center_suffix
        if source_plane_labels is not None:
            for plane_index in range(len(source_plane_labels)):
                pretty[f"source_plane_{plane_index}"] += center_suffix
    role_title = {'gt':'GT', 'pred': sampler_label, 'gt_only':'GT', 'gt_noisy':'Observation', 'gt_source_only':'GT', 'recon_source_only':sampler_label, 'resid':'Residuals'}
    rank_heading = (
        str(rank_column_title)
        if rank_column_title is not None
        else ('Rank' if (row_labels is not None or str(rank_mode).lower() == 'top') else 'Percentile')
    )
    rank_title_size = (7 if publication else 28) if rank_column_title_fontsize is None else float(rank_column_title_fontsize)
    axs[0,0].set_title(rank_heading if band_name is None else f"{rank_heading}\nBand {band_name}", fontsize=rank_title_size, pad=(3 if publication else 16))
    for j, spec in enumerate(cols, start=1):
        name, role, *_ = spec
        title = role_title[role] if role.startswith('gt') or role == 'pred' or role == 'resid' else role
        if name == 'measurement':
            axs[0,j].set_title('Observation' if role == 'gt_noisy' else sampler_label, fontsize=(7 if publication else 28), pad=(3 if publication else 16))
        elif name == 'deflected_source':
            axs[0,j].set_title('GT' if role == 'gt_source_only' else sampler_label, fontsize=(7 if publication else 28), pad=(3 if publication else 16))
        elif name == 'residual':
            axs[0,j].set_title('' if publication else 'Residuals', fontsize=(7 if publication else 28), pad=(3 if publication else 16))
        else:
            if role == 'pred': title = sampler_label
            elif role in {'gt', 'gt_only'}: title = 'GT'
            axs[0,j].set_title(title, fontsize=(7 if publication else 28), pad=(3 if publication else 16))

    # The manuscript caption describes the gallery; the JSON caption metadata
    # retains publication_title for provenance and figure mapping.

    # group labels above first row
    fig.canvas.draw(); renderer = fig.canvas.get_renderer()
    def _title_top_y(ax):
        t=ax.title; bb=t.get_window_extent(renderer=renderer); return float(fig.transFigure.inverted().transform((bb.x1, bb.y1))[1])
    def _center_x(ax_left, ax_right):
        pL = ax_left.get_position(); pR=ax_right.get_position(); return 0.5*(pL.x0+pR.x1)
    def _center_single(ax):
        p=ax.get_position(); return 0.5*(p.x0+p.x1)
    title_top = max(_title_top_y(axs[0,j]) for j in range(1,n_cols)) if n_cols>1 else 0.9
    y_group = min(0.99, title_top + (2/(72*height_in) if publication else .006))
    cur = 1
    for name, gt_np, pred_np, fov, half_tick, cmap, norm, is_conv, label in target_specs:
        if not any(c[0]==name for c in cols): continue
        js = [j for j,c in enumerate(cols, start=1) if c[0]==name]
        if len(js)==1:
            fig.text(_center_single(axs[0, js[0]]), y_group, pretty[name], ha='center', va='bottom', fontsize=(8 if publication else 30))
        else:
            fig.text(_center_x(axs[0, js[0]], axs[0, js[-1]]), y_group, pretty[name], ha='center', va='bottom', fontsize=(8 if publication else 30))
    for group_name in ('measurement', 'deflected_source', 'residual'):
        js = [j for j,c in enumerate(cols, start=1) if c[0] == group_name]
        if not js:
            continue
        x_group = _center_single(axs[0, js[0]]) if len(js) == 1 else _center_x(axs[0, js[0]], axs[0, js[-1]])
        fig.text(x_group, y_group, pretty[group_name], ha='center', va='bottom', fontsize=(8 if publication else 30))

    def _convergence_cbar_norm_and_ticks():
        return (
            LogNorm(vmin=0.1, vmax=100.0, clip=True),
            [0.1, 1.0, 10.0, 100.0],
            [r'$\leq 0.1$', '1', '10', r'$\geq 100$'],
        )

    conv_cbar_norm, conv_cbar_ticks, conv_cbar_labels = _convergence_cbar_norm_and_ticks()

    # colorbars
    fig.canvas.draw()
    top_pos = axs[0,0].get_position(); bot_pos = axs[-1,0].get_position(); total_height = top_pos.y1 - bot_pos.y0
    cbar_width = 0.01; cbar_x = axs[0,-1].get_position().x1 + 0.01
    have_conv = any(c[0]=='convergence' for c in cols)
    have_light = any(c[0] in {'source','lens_light','measurement','deflected_source'} for c in cols)
    if light_display_mode == "shared_pair_peak":
        light_cbar_norm = LogNorm(vmin=1.0e-3, vmax=1.0, clip=True)
        light_cbar_label = "Relative intensity"
    else:
        light_cbar_norm = LogNorm(vmin=1.0e-3, vmax=1.0)
        light_cbar_label = "Light Intensity"
    if publication:
        bars = [(cmap_for_quantity('convergence'), conv_cbar_norm,
                 conv_cbar_ticks, conv_cbar_labels, "Convergence"),
                (cmap_for_quantity('measurement'), light_cbar_norm,
                 [.001,.01,.1,1], [r'$\leq 0.001$','0.01','0.1','1'], light_cbar_label),
                (cmap_for_quantity('residual'), Normalize(vmin=-5,vmax=5),
                 [-5,-2.5,0,2.5,5], [r'$\leq -5\sigma$',r'$-2.5\sigma$','0',r'$2.5\sigma$',r'$\geq 5\sigma$'], "Norm. residual")]
        # Measure the bottom-row scale labels, then leave six physical points
        # before the horizontal bars, independent of page height or row count.
        bottom_artists = [text for ax in axs[-1] for text in ax.texts if text.get_visible()]
        content_bottom = min([ax.get_position().y0 for ax in axs[-1]] + [
            text.get_window_extent(fig.canvas.get_renderer()).y0/fig.bbox.height
            for text in bottom_artists])
        bar_height = 4/(72*height_in)
        bar_bottom = content_bottom - 6/(72*height_in) - bar_height
        for k, (cmap, norm, ticks, labels, title) in enumerate(bars):
            cax = fig.add_axes([.08+k*.32, bar_bottom, .24, bar_height])
            cb = fig.colorbar(ScalarMappable(cmap=cmap,norm=norm), cax=cax,
                              orientation='horizontal', ticks=ticks)
            cb.ax.set_xticklabels(labels, fontsize=7)
            cb.ax.tick_params(length=2, pad=2)
            cb.set_label(title, fontsize=8, labelpad=3)
    elif have_conv and have_light:
        gap = 0.05 * total_height; bar_height = (total_height - 2*gap) / 3.0
        conv_bottom = top_pos.y1 - bar_height; int_bottom = conv_bottom - gap - bar_height; resid_bottom = int_bottom - gap - bar_height
        cax = fig.add_axes([cbar_x, conv_bottom, cbar_width, bar_height]); fig.colorbar(ScalarMappable(cmap=cmap_for_quantity('convergence'), norm=conv_cbar_norm), cax=cax, ticks=conv_cbar_ticks); cax.set_yticklabels(conv_cbar_labels, fontsize=(8 if publication else 30)); cax.set_ylabel('Convergence', rotation=270, labelpad=50, fontsize=40)
        cax = fig.add_axes([cbar_x, int_bottom, cbar_width, bar_height]); fig.colorbar(ScalarMappable(cmap=cmap_for_quantity('measurement'), norm=light_cbar_norm), cax=cax, ticks=[0.001,0.01,0.1,1.0]); cax.set_yticklabels([r'$\leq 0.001$','0.01','0.1','1'], fontsize=(8 if publication else 30)); cax.set_ylabel(light_cbar_label, rotation=270, labelpad=45, fontsize=34)
        cax = fig.add_axes([cbar_x, resid_bottom, cbar_width, bar_height]); fig.colorbar(ScalarMappable(cmap=cmap_for_quantity('residual'), norm=Normalize(vmin=-5, vmax=5)), cax=cax, ticks=[-5,-2.5,0,2.5,5]); cax.set_yticklabels([r'$\leq -5\sigma$',r'$-2.5\sigma$','0',r'$2.5\sigma$',r'$\geq 5\sigma$'], fontsize=(8 if publication else 30)); cax.set_ylabel('Residuals', rotation=270, labelpad=40, fontsize=40)
    elif have_light:
        gap = 0.05 * total_height; bar_height = (total_height - gap)/2.0; resid_bottom = bot_pos.y0; int_bottom = resid_bottom + bar_height + gap
        cax = fig.add_axes([cbar_x, int_bottom, cbar_width, bar_height]); fig.colorbar(ScalarMappable(cmap=cmap_for_quantity('measurement'), norm=light_cbar_norm), cax=cax, ticks=[0.001,0.01,0.1,1.0]); cax.set_yticklabels([r'$\leq 0.001$','0.01','0.1','1'], fontsize=(8 if publication else 30)); cax.set_ylabel(light_cbar_label, rotation=270, labelpad=45, fontsize=34)
        cax = fig.add_axes([cbar_x, resid_bottom, cbar_width, bar_height]); fig.colorbar(ScalarMappable(cmap=cmap_for_quantity('residual'), norm=Normalize(vmin=-5, vmax=5)), cax=cax, ticks=[-5,-2.5,0,2.5,5]); cax.set_yticklabels([r'$\leq -5\sigma$',r'$-2.5\sigma$','0',r'$2.5\sigma$',r'$\geq 5\sigma$'], fontsize=(8 if publication else 30)); cax.set_ylabel('Residuals', rotation=270, labelpad=40, fontsize=40)
    elif have_conv:
        gap = 0.05 * total_height; bar_height = (total_height - gap)/2.0; resid_bottom = bot_pos.y0; conv_bottom = resid_bottom + bar_height + gap
        cax = fig.add_axes([cbar_x, conv_bottom, cbar_width, bar_height]); fig.colorbar(ScalarMappable(cmap=cmap_for_quantity('convergence'), norm=conv_cbar_norm), cax=cax, ticks=conv_cbar_ticks); cax.set_yticklabels(conv_cbar_labels, fontsize=(8 if publication else 30)); cax.set_ylabel('Convergence', rotation=270, labelpad=50, fontsize=40)
        cax = fig.add_axes([cbar_x, resid_bottom, cbar_width, bar_height]); fig.colorbar(ScalarMappable(cmap=cmap_for_quantity('residual'), norm=Normalize(vmin=-5, vmax=5)), cax=cax, ticks=[-5,-2.5,0,2.5,5]); cax.set_yticklabels([r'$\leq -5\sigma$',r'$-2.5\sigma$','0',r'$2.5\sigma$',r'$\geq 5\sigma$'], fontsize=(8 if publication else 30)); cax.set_ylabel('Residuals', rotation=270, labelpad=40, fontsize=40)

    out_path = root / out_name
    from utils.post_eval_figure_io import save_qc_figure
    png_path, _ = save_qc_figure(
        fig, out_path, bbox_inches=(None if publication else 'tight'), separate_format_dirs=bool(separate_format_dirs)
    )
    plt.close(fig)
    return png_path


def ranked_grid_band_specs(base_name, bands, channel_count):
    """Return deterministic ranked-grid output metadata for displayed bands.

    Single-band inference uses the unsuffixed filename and no band subtitle.
    Multiband inference retains one band-suffixed file and subtitle per channel.
    """

    channel_count = int(channel_count)
    if channel_count < 1:
        raise ValueError(f"channel_count must be >= 1, got {channel_count}")
    labels = [str(x) for x in (bands or [])]
    if len(labels) < channel_count:
        labels.extend(str(i) for i in range(len(labels), channel_count))
    specs = []
    for band_index in range(channel_count):
        label = labels[band_index]
        if channel_count == 1:
            out_name = f"{base_name}.png"
            display_name = None
        else:
            out_name = f"{base_name}_band-{label}.png"
            display_name = label
        specs.append((band_index, display_name, out_name))
    return specs


def plot_observation_chi2_ranked_grid(
    *,
    root,
    y_n,
    full_y_samples,
    sigma,
    full_y_source_only_samples=None,
    best_run_per_sample,
    chi2_per_sample,
    n_samples,
    chi2_per_valid_sample=None,
    valid_pixel_count_per_sample=None,
    full_src_samples=None,
    full_conv_samples=None,
    full_lens_light_samples=None,
    sample_indices=None,
    row_labels=None,
    rank_column_title=None,
    sample_indices_txt=None,
    sort_selected_by_rank=True,
    rank_jitter=0,
    rank_jitter_seed=42,
    indices_out_name=None,
    ascending=True,
    sampler_label="Sampler",
    panel_mode="joint",
    out_name="observation_chi2_ranked_grid.png",
    rank_mode="percentile",
    pctl_start=0.02,
    pctl_end=0.95,
    rank_by="abs_chi2_minus_nu",
    fov_source_arcsec,
    source_grid_center=None,
    fov_conv_arcsec,
    fov_light_arcsec,
    fov_meas_arcsec,
    band_index=None,
    band_name=None,
    eval_mask=None,
    source_plane_labels=None,
    display_y_n=None,
    full_y_display_samples=None,
    display_valid_mask=None,
):
    """Plot an observation ranked grid without GT columns or PSNR labels."""

    return plot_chi2_ranked_grid(
        root=root,
        source=None,
        convergence=None,
        gt_lens_light=None,
        y_gt=y_n,
        y_n=y_n,
        full_src_samples=full_src_samples,
        full_conv_samples=full_conv_samples,
        full_lens_light_samples=full_lens_light_samples,
        full_y_samples=full_y_samples,
        full_y_source_only_samples=full_y_source_only_samples,
        sigma=sigma,
        best_run_per_sample=best_run_per_sample,
        chi2_per_sample=chi2_per_sample,
        chi2_per_valid_sample=chi2_per_valid_sample,
        valid_pixel_count_per_sample=valid_pixel_count_per_sample,
        n_samples=n_samples,
        sample_indices=sample_indices,
        row_labels=row_labels,
        rank_column_title=rank_column_title,
        sample_indices_txt=sample_indices_txt,
        sort_selected_by_rank=sort_selected_by_rank,
        rank_jitter=rank_jitter,
        rank_jitter_seed=rank_jitter_seed,
        indices_out_name=indices_out_name,
        ascending=ascending,
        sampler_label=sampler_label,
        panel_mode=panel_mode,
        out_name=out_name,
        rank_mode=rank_mode,
        pctl_start=pctl_start,
        pctl_end=pctl_end,
        rank_by=rank_by,
        fov_source_arcsec=fov_source_arcsec,
        source_grid_center=source_grid_center,
        fov_conv_arcsec=fov_conv_arcsec,
        fov_light_arcsec=fov_light_arcsec,
        fov_meas_arcsec=fov_meas_arcsec,
        show_psnr=False,
        band_index=band_index,
        band_name=band_name,
        include_gt_columns=False,
        include_measurement_decomposition=(full_y_source_only_samples is not None),
        eval_mask=eval_mask,
        source_plane_labels=source_plane_labels,
        display_y_n=display_y_n,
        full_y_display_samples=full_y_display_samples,
        display_valid_mask=display_valid_mask,
    )
