from abc import ABC, abstractmethod
from PIL import Image
try:
    import torchvision.transforms as transforms
except Exception:
    transforms = None
import torch
from pathlib import Path
from torch.utils.data import Dataset
import warnings
from typing import Optional, Callable, Tuple, Union
import h5py
import numpy as np
import torch.nn.functional as F
import math
import ast
from collections.abc import Mapping
try:
    from omegaconf import OmegaConf, DictConfig, ListConfig
except Exception:
    OmegaConf = DictConfig = ListConfig = None
try:
    from astropy.io import fits
except Exception:
    fits = None

from utils.pixel_validity import resolve_observation_validity
from utils.spatial import apply_observation_spatial_crop, resolve_observation_spatial_context


__DATASET__ = {}


def register_dataset(name: str):
    def wrapper(cls):
        if __DATASET__.get(name, None):
            if __DATASET__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __DATASET__[name] = cls
        cls.name = name
        return cls

    return wrapper


def get_dataset(name: str, **kwargs):
    if __DATASET__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __DATASET__[name](**kwargs)


class DiffusionData(ABC, Dataset):
    @abstractmethod
    def get_shape(self):
        pass

    @abstractmethod
    def __getitem__(self, item):
        pass

    @abstractmethod
    def __len__(self):
        pass

    def get_data(self, size=16, sigma=0):
        samples = [self.__getitem__(i) for i in range(size)]

        # Case A: dataset returns a single tensor per item
        if torch.is_tensor(samples):
            data = torch.stack(samples, dim=0)
            if sigma:
                data = data + torch.randn_like(data) * sigma
            return data

        # Case B: dataset returns a tuple/list per item (e.g., (source, kappa, lens))
        if isinstance(samples, (tuple, list)):
            cols = list(zip(*samples))  # transpose to group each field
            outputs = []
            for j, col in enumerate(cols):
                # If this component is None (e.g., lens=None in two-file mode), keep None
                if col[0] is None:
                    outputs.append(None)
                    continue
                t = torch.stack(col, dim=0)
                # By convention add noise only to the first component (source)
                if sigma and j == 0:
                    t = t + torch.randn_like(t) * sigma
                outputs.append(t)
            return tuple(outputs)

    def get_random(self, size=16, sigma=0):
        shape = (size, *self.get_shape())
        return torch.randn(shape) * sigma


@register_dataset('image')
class ImageDataset(DiffusionData):
    """
        A concrete class for handling image datasets, inherits from DiffusionData.

        This class is responsible for loading images from a specified directory,
        applying transformations to center crop the squared images of given resolution.

        Supported extension : ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
        Output data range   : [-1, 1]
    """

    def __init__(self, root='dataset/demo', resolution=256, device='cuda', start_id=None, end_id=None):
        # Define the file extensions to search for
        extensions = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
        self.data = [file for ext in extensions for file in Path(root).rglob(ext)]
        self.data = sorted(self.data)

        # Subset the dataset
        self.data = self.data[start_id: end_id]
        self.trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(resolution),
            transforms.CenterCrop(resolution)
        ])
        self.res = resolution
        self.device = device

    def __getitem__(self, i):
        img = (self.trans(Image.open(self.data[i])) * 2 - 1).to(self.device)
        if img.shape[0] == 1:
            img = torch.cat([img] * 3, dim=0)
        return img
    def get_shape(self):
        return (3, self.res, self.res)

    def __len__(self):
        return len(self.data)


@register_dataset('empty')
class Empty(DiffusionData):
    """
        A concrete class for unknown ground truth images.

        Output data range   : [-1, 1]
    """

    def __init__(self, shape, device='cuda'):
        self.shape = shape
        self.device = device

    def __getitem__(self, i):
        return torch.zeros(self.shape).cuda()

    def get_shape(self):
        return self.shape

    def __len__(self):
        return 1

SOURCE_KEY = "source"
KAPPA_KEY = "kappa"
LENS_LIGHT_KEY = "lens_light"
REDSHIFT_KEY = "redshift"
SOURCE_REDSHIFT_KEY = "source_redshift"
LENS_REDSHIFT_KEY = "lens_redshift"


def _require_key(h5: h5py.File, key: str, ctx: str) -> None:
    if key not in h5:
        raise KeyError(f"Dataset '{key}' not found in {ctx}.")


def _to_chw_float(arr: np.ndarray) -> torch.Tensor:
    """(H,W) or (H,W,C) -> (C,H,W) float32"""
    if arr.ndim == 2:
        arr = arr[..., None]
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


def _is_null_like(x) -> bool:
    return x is None or (isinstance(x, str) and x.strip().lower() in {"", "none", "null"})


def _plain_config_value(value):
    """Convert OmegaConf containers to regular Python containers for dataset fields."""
    if OmegaConf is not None and isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _strip_hydra_list_string(s):
    """Parse Hydra/OmegaConf list/dict values used by shell-script overrides.

    Hydra may deliver values such as ``[g,r,i]`` either as a Python/OmegaConf
    list or as a literal string.  HDF5 keys must be normalized before validation;
    otherwise a whole list can be treated as one key, e.g.
    ``"['lens_light_g', 'lens_light_r']"``.
    """
    s = _plain_config_value(s)
    if not isinstance(s, str):
        return s
    text = s.strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(item).strip().strip('"\'') for item in parsed]
        except Exception:
            pass
        body = text[1:-1].strip()
        if not body:
            return []
        return [item.strip().strip('"\'') for item in body.split(",")]
    return s


def _normalize_bands(bands) -> list:
    bands = _strip_hydra_list_string(bands)
    if _is_null_like(bands):
        return ["i"]
    if isinstance(bands, str):
        return [bands]
    return [str(b) for b in list(bands)]


def _resolve_band_aligned(value, bands, *, default=None, field_name="value"):
    """Return a list aligned with ``bands`` from a scalar/list/dict config value."""
    value = _strip_hydra_list_string(default if _is_null_like(value) else value)
    if isinstance(value, Mapping):
        value = dict(value)
        missing = [b for b in bands if b not in value]
        if missing:
            raise KeyError(f"{field_name} is missing band(s) {missing}; bands={bands}.")
        return [value[b] for b in bands]
    if isinstance(value, (list, tuple)):
        if len(value) == 1 and len(bands) > 1:
            return list(value) * len(bands)
        if len(value) != len(bands):
            raise ValueError(f"{field_name} has length {len(value)} but bands has length {len(bands)}.")
        return list(value)
    return [value for _ in bands]


def _single_key(value, *, default, field_name):
    value = _strip_hydra_list_string(default if _is_null_like(value) else value)
    if isinstance(value, Mapping):
        value = dict(value)
        if len(value) != 1:
            raise ValueError(f"{field_name} in stacked/repeat_single mode must be a single key, got dict keys {list(value)}.")
        return next(iter(value.values()))
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{field_name} in stacked/repeat_single mode must be a single key, got {value}.")
        return value[0]
    return value


def _sample_to_chw(arr: np.ndarray, *, channel_axis="last") -> torch.Tensor:
    """Convert one HDF5 sample to [C,H,W]. Supports [H,W], [1,H,W], [C,H,W], [H,W,C]."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return torch.from_numpy(arr[None, :, :].copy()).float()
    if arr.ndim != 3:
        raise ValueError(f"Expected one sample with 2D/3D shape, got {arr.shape}.")
    axis = str(channel_axis or "last").lower()
    if axis == "first":
        chw = arr
    elif axis == "last":
        chw = arr.transpose(2, 0, 1)
    else:
        raise ValueError("channel_axis must be 'first' or 'last'.")
    return torch.from_numpy(np.ascontiguousarray(chw)).float()


def _scalar_sample_to_hw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[0] == 1:
        return arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        return arr[..., 0]
    raise ValueError(f"Expected a single-channel 2D sample, got shape {arr.shape}.")




def _kappa_sample_to_chw(arr: np.ndarray) -> torch.Tensor:
    """Convert a convergence sample to [1,H,W] from common scalar layouts."""
    hw = _scalar_sample_to_hw(arr)
    return torch.from_numpy(np.asarray(hw).copy()).float().unsqueeze(0)


def _kappa_block_to_nchw(arr: np.ndarray) -> torch.Tensor:
    """Convert a convergence block to [N,1,H,W] from [N,H,W], [N,1,H,W], or [N,H,W,1]."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return torch.from_numpy(arr[None, None, :, :].copy()).float()
    if arr.ndim == 3:
        return torch.from_numpy(arr[:, None, :, :].copy()).float()
    if arr.ndim == 4 and arr.shape[1] == 1:
        return torch.from_numpy(arr.copy()).float()
    if arr.ndim == 4 and arr.shape[-1] == 1:
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).float()
    raise ValueError(f"Convergence block must be scalar-channel [N,H,W], [N,1,H,W], or [N,H,W,1], got {arr.shape}.")

def _stack_key_samples(samples, *, channel_axis="last") -> torch.Tensor:
    """Stack per-band HDF5 samples to [C,H,W] without treating C as batch."""
    chans = []
    for arr in samples:
        hw = _scalar_sample_to_hw(arr)
        chans.append(torch.from_numpy(np.asarray(hw).copy()).float())
    return torch.stack(chans, dim=0)


def _repeat_channels(t: torch.Tensor, repeat_channels: int, *, field_name="tensor") -> torch.Tensor:
    if int(t.shape[0]) == repeat_channels:
        return t
    if int(t.shape[0]) != 1:
        raise ValueError(f"{field_name} repeat_single requires a single input channel or already C channels; got {tuple(t.shape)}.")
    return t.repeat(int(repeat_channels), 1, 1)


def _block_to_nchw(arr: np.ndarray, *, channel_axis="last") -> torch.Tensor:
    """Convert a block to [N,C,H,W]. Supports [N,H,W], [N,C,H,W], [N,H,W,C]."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return torch.from_numpy(arr[None, None, :, :].copy()).float()
    if arr.ndim == 3:
        return torch.from_numpy(arr[:, None, :, :].copy()).float()
    if arr.ndim != 4:
        raise ValueError(f"Unexpected block shape {arr.shape}; expected 2D/3D/4D.")
    axis = str(channel_axis or "last").lower()
    if axis == "first":
        nchw = arr
    elif axis == "last":
        nchw = arr.transpose(0, 3, 1, 2)
    else:
        raise ValueError("channel_axis must be 'first' or 'last'.")
    return torch.from_numpy(np.ascontiguousarray(nchw)).float()


def _stack_key_blocks(blocks) -> torch.Tensor:
    chans = []
    for arr in blocks:
        arr = np.asarray(arr)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.ndim == 4 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.ndim != 3:
            raise ValueError(f"Per-band block must have [N,H,W] or singleton-channel shape, got {arr.shape}.")
        chans.append(torch.from_numpy(np.asarray(arr).copy()).float())
    return torch.stack(chans, dim=1)


def _to_redshift_tensor(arr) -> torch.Tensor:
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Empty redshift value encountered.")
    return torch.from_numpy(arr[:1].copy()).float()


@register_dataset(name="hdf5_lens")
class HDF5LensDataset(DiffusionData):
    """
    Lensing dataset loader.

    Modes
    -----
    1) Single-file mode:
         `root` contains:
             'source', 'kappa'
         and optionally:
             'lens_light'  (if load_lens_light="together")

       -> returns (source, kappa, lens_light_or_None, redshift_or_None)

    2) Two-file mode:
         `source_root` contains 'galaxies'
         `kappa_root`  contains 'kappa'
         and optionally:
             'lens_light'  (if load_lens_light="together")

       -> returns (source, kappa, lens_light_or_None, redshift_or_None)

    3) Separate lens-light mode:
         Same as above, but `lens_light_root` contains 'lens_light'
         and load_lens_light="separate"

       -> returns (source, kappa, lens_light, redshift_or_None)

    Index Offsets
    -------------
    *_start are starting offsets. For sample i:
        (i + *_start) % len(stream)
    """

    def __init__(
        self,
        root: Optional[str] = None,             # single-file mode
        *,
        source_root: Optional[str] = None,      # two-file: must have 'galaxies'
        kappa_root: Optional[str] = None,       # two-file: must have 'kappa'
        lens_light_root: Optional[str] = None,  # used when load_lens_light="separate"
        load_lens_light: Union[bool, str] = False,
        bands=None,
        source_key=None,
        source_keys=None,
        kappa_key=None,
        lens_light_key=None,
        lens_light_keys=None,
        source_multiband_mode: str = "stacked",
        lens_light_multiband_mode: str = "stacked",
        source_channel_axis: str = "last",
        lens_light_channel_axis: str = "last",
        source_repeat_channels: Optional[int] = None,
        lens_light_repeat_channels: Optional[int] = None,
        rgb: bool = False,
        transforms: Optional[Callable] = None,  # applied to lens_light only
        upsample: bool = False,                 # applies to lens_light only if present
        upsample_to: Tuple[int, int] = (256, 256),
        in_memory: bool = False,
        source_start: Optional[int] = None,
        kappa_start: Optional[int] = None,
        lens_light_start: Optional[int] = None,
        source_sigma: Optional[float] = None,   # Gaussian noise std for source
        load_source_redshift: Optional[bool] = None,
        load_lens_redshift: Optional[bool] = None,
        source_redshift_key: str = SOURCE_REDSHIFT_KEY,
        lens_redshift_key: str = LENS_REDSHIFT_KEY,
        **kwargs,
    ):
        # --- reject unknown data-config keys instead of silently swallowing typos ---
        # ``psf_path`` is intentionally read by the inference scripts after dataset
        # construction, not by the dataset itself.  Keeping it as a whitelisted
        # metadata key avoids warnings while still catching misspelled dataset keys.
        allowed_metadata_keys = {"psf_path"}
        unknown_keys = sorted(set(kwargs) - allowed_metadata_keys)
        if unknown_keys:
            raise ValueError(f"Unused HDF5LensDataset data config keys: {unknown_keys}")
        self.psf_path = kwargs.get("psf_path", None)

        # --- normalize singular/plural dataset key aliases ---
        if source_key is not None:
            if source_keys is not None:
                raise ValueError("Use either data.source_key or data.source_keys, not both.")
            source_keys = source_key
        if lens_light_key is not None:
            if lens_light_keys is not None:
                raise ValueError("Use either data.lens_light_key or data.lens_light_keys, not both.")
            lens_light_keys = lens_light_key
        self.kappa_key = str(kappa_key) if kappa_key is not None else KAPPA_KEY

        # --- normalize load_lens_light ---
        # Valid values are False/None, 'together', or 'separate'. Boolean True
        # is intentionally rejected so the dataset layout is explicit.
        if load_lens_light in (False, None):
            load_lens_light = False
        elif isinstance(load_lens_light, str):
            s = load_lens_light.strip().lower()
            if s == "false":
                load_lens_light = False
            elif s in ("together", "separate"):
                load_lens_light = s

        if load_lens_light not in (False, "together", "separate"):
            raise ValueError(
                "`load_lens_light` must be one of: False, 'together', 'separate'."
            )

        # --- mode selection ---
        two_file_mode = (source_root is not None or kappa_root is not None)
        if two_file_mode:
            if source_root is None or kappa_root is None:
                raise ValueError(
                    "Two-file mode requires both `source_root` (with 'galaxies') "
                    "and `kappa_root` (with 'kappa')."
                )
            if root is not None:
                raise ValueError(
                    "Provide either `root` (single-file) OR "
                    "(`source_root`, `kappa_root`) (two-file)."
                )
        else:
            if root is None:
                raise ValueError(
                    "Provide `root` for single-file mode, or both "
                    "`source_root` and `kappa_root` for two-file mode."
                )

        if load_lens_light == "separate" and lens_light_root is None:
            raise ValueError(
                "`lens_light_root` must be provided when load_lens_light='separate'."
            )

        if load_lens_light != "separate" and lens_light_root is not None:
            raise ValueError(
                "`lens_light_root` should only be provided when "
                "`load_lens_light='separate'`."
            )

        # decide dataset name for source based on mode
        default_source_key = "galaxies" if two_file_mode else SOURCE_KEY
        self.bands = _normalize_bands(bands)
        self.num_bands = len(self.bands)
        self.source_multiband_mode = str(source_multiband_mode or "stacked").lower()
        self.lens_light_multiband_mode = str(lens_light_multiband_mode or "stacked").lower()
        if self.source_multiband_mode not in {"stacked", "keys", "repeat_single"}:
            raise ValueError("source_multiband_mode must be one of: stacked, keys, repeat_single")
        if self.lens_light_multiband_mode not in {"stacked", "keys", "repeat_single", "absent"}:
            raise ValueError("lens_light_multiband_mode must be one of: stacked, keys, repeat_single, absent")
        if self.lens_light_multiband_mode == "absent":
            load_lens_light = False
            self._has_lens_light = False
        self.source_channel_axis = str(source_channel_axis or "last").lower()
        self.lens_light_channel_axis = str(lens_light_channel_axis or "last").lower()
        self.source_repeat_channels = int(source_repeat_channels) if source_repeat_channels is not None else self.num_bands
        self.lens_light_repeat_channels = int(lens_light_repeat_channels) if lens_light_repeat_channels is not None else self.num_bands
        if self.source_multiband_mode == "repeat_single" and self.source_repeat_channels != self.num_bands:
            raise ValueError(f"source_repeat_channels={self.source_repeat_channels} does not match len(bands)={self.num_bands}.")
        if self.lens_light_multiband_mode == "repeat_single" and self.lens_light_repeat_channels != self.num_bands:
            raise ValueError(f"lens_light_repeat_channels={self.lens_light_repeat_channels} does not match len(bands)={self.num_bands}.")
        self.source_key = str(_single_key(source_keys, default=default_source_key, field_name="source_keys")) if self.source_multiband_mode in {"stacked", "repeat_single"} else None
        self.source_keys = [str(k) for k in _resolve_band_aligned(source_keys, self.bands, default=default_source_key, field_name="source_keys")] if self.source_multiband_mode == "keys" else [self.source_key]
        self.lens_light_key = str(_single_key(lens_light_keys, default=LENS_LIGHT_KEY, field_name="lens_light_keys")) if self.lens_light_multiband_mode in {"stacked", "repeat_single"} else None
        self.lens_light_keys = [str(k) for k in _resolve_band_aligned(lens_light_keys, self.bands, default=LENS_LIGHT_KEY, field_name="lens_light_keys")] if self.lens_light_multiband_mode == "keys" else ([self.lens_light_key] if self.lens_light_key is not None else [])

        # --- store config ---
        self.single_path = root
        self.source_path = source_root
        self.kappa_path = kappa_root
        self.lens_light_path = lens_light_root

        self.h5_single: Optional[h5py.File] = None
        self.h5_source: Optional[h5py.File] = None
        self.h5_kappa: Optional[h5py.File] = None
        self.h5_lens_light: Optional[h5py.File] = None

        self.transforms = transforms
        self.rgb = rgb
        self.upsample = upsample
        self.upsample_to = tuple(map(int, upsample_to))
        self.in_memory = in_memory
        self.source_sigma = source_sigma

        self.load_lens_light = load_lens_light
        self._has_lens_light = load_lens_light in ("together", "separate")

        # Redshift loading is branch-specific.
        if load_source_redshift is None:
            load_source_redshift = False
        if load_lens_redshift is None:
            load_lens_redshift = False
        self.load_source_redshift = bool(load_source_redshift)
        self.load_lens_redshift = bool(load_lens_redshift)
        self.load_redshift = self.load_source_redshift and self.load_lens_redshift
        self.source_redshift_key = str(source_redshift_key)
        self.lens_redshift_key = str(lens_redshift_key)
        self._has_source_redshift = self.load_source_redshift
        self._has_lens_redshift = self.load_lens_redshift
        self._has_redshift = self._has_source_redshift or self._has_lens_redshift
        self.source_redshift_data = None
        self.lens_redshift_data = None
        self._source_redshift_h5_attr = None
        self._lens_redshift_h5_attr = None
        self._source_redshift_dataset_key = None
        self._lens_redshift_dataset_key = None

        self.source_start = int(source_start) if source_start is not None else 0
        self.kappa_start = int(kappa_start) if kappa_start is not None else 0
        self.lens_light_start = int(lens_light_start) if lens_light_start is not None else 0

        # placeholders for preloaded arrays
        self.source_data = None
        self.kappa_data = None
        self.lens_light_data = None

        # --- read metadata / preload ---
        if not two_file_mode:
            # ---------- single-file mode ----------
            with h5py.File(self.single_path, "r") as f:
                for _k in self.source_keys:
                    _require_key(f, _k, self.single_path)
                _require_key(f, self.kappa_key, self.single_path)

                self._len_source = len(f[self.source_keys[0]])
                self._len_kappa = len(f[self.kappa_key])

                if self.in_memory:
                    self.source_data = ({_k: f[_k][:] for _k in self.source_keys} if self.source_multiband_mode == "keys" else f[self.source_key][:])
                    self.kappa_data = f[self.kappa_key][:]

                if self.load_lens_light == "together":
                    for _k in self.lens_light_keys:
                        _require_key(f, _k, self.single_path)
                    self._len_lens_light = len(f[self.lens_light_keys[0]])
                    if self.in_memory:
                        self.lens_light_data = ({_k: f[_k][:] for _k in self.lens_light_keys} if self.lens_light_multiband_mode == "keys" else f[self.lens_light_key][:])

                elif self.load_lens_light == "separate":
                    with h5py.File(self.lens_light_path, "r") as fl:
                        for _k in self.lens_light_keys:
                            _require_key(fl, _k, self.lens_light_path)
                        self._len_lens_light = len(fl[self.lens_light_keys[0]])
                        if self.in_memory:
                            self.lens_light_data = ({_k: fl[_k][:] for _k in self.lens_light_keys} if self.lens_light_multiband_mode == "keys" else fl[self.lens_light_key][:])

                else:
                    self._len_lens_light = 0

                self._len_source_redshift = 0
                self._len_lens_redshift = 0
                if self._has_source_redshift:
                    _require_key(f, self.source_redshift_key, self.single_path)
                    self._len_source_redshift = len(f[self.source_redshift_key])
                    self._source_redshift_h5_attr = "single"
                    self._source_redshift_dataset_key = self.source_redshift_key
                    if self.in_memory:
                        self.source_redshift_data = f[self.source_redshift_key][:]
                if self._has_lens_redshift:
                    _require_key(f, self.lens_redshift_key, self.single_path)
                    self._len_lens_redshift = len(f[self.lens_redshift_key])
                    self._lens_redshift_h5_attr = "single"
                    self._lens_redshift_dataset_key = self.lens_redshift_key
                    if self.in_memory:
                        self.lens_redshift_data = f[self.lens_redshift_key][:]

        else:
            # ---------- two-file mode ----------
            with h5py.File(self.source_path, "r") as fs:
                for _k in self.source_keys:
                    _require_key(fs, _k, self.source_path)
                self._len_source = len(fs[self.source_keys[0]])
                if self.in_memory:
                    self.source_data = ({_k: fs[_k][:] for _k in self.source_keys} if self.source_multiband_mode == "keys" else fs[self.source_key][:])

            with h5py.File(self.kappa_path, "r") as fk:
                _require_key(fk, self.kappa_key, self.kappa_path)
                self._len_kappa = len(fk[self.kappa_key])
                if self.in_memory:
                    self.kappa_data = fk[self.kappa_key][:]

                if self.load_lens_light == "together":
                    for _k in self.lens_light_keys:
                        _require_key(fk, _k, self.kappa_path)
                    self._len_lens_light = len(fk[self.lens_light_keys[0]])
                    if self.in_memory:
                        self.lens_light_data = ({_k: fk[_k][:] for _k in self.lens_light_keys} if self.lens_light_multiband_mode == "keys" else fk[self.lens_light_key][:])

            if self.load_lens_light == "separate":
                with h5py.File(self.lens_light_path, "r") as fl:
                    for _k in self.lens_light_keys:
                        _require_key(fl, _k, self.lens_light_path)
                    self._len_lens_light = len(fl[self.lens_light_keys[0]])
                    if self.in_memory:
                        self.lens_light_data = ({_k: fl[_k][:] for _k in self.lens_light_keys} if self.lens_light_multiband_mode == "keys" else fl[self.lens_light_key][:])

            if not self._has_lens_light:
                self._len_lens_light = 0

            self._len_source_redshift = 0
            self._len_lens_redshift = 0
            if self._has_source_redshift:
                with h5py.File(self.source_path, "r") as fs:
                    _require_key(fs, self.source_redshift_key, self.source_path)
                    self._len_source_redshift = len(fs[self.source_redshift_key])
                    self._source_redshift_h5_attr = "source"
                    self._source_redshift_dataset_key = self.source_redshift_key
                    if self.in_memory:
                        self.source_redshift_data = fs[self.source_redshift_key][:]

            if self._has_lens_redshift:
                with h5py.File(self.kappa_path, "r") as fk:
                    _require_key(fk, self.lens_redshift_key, self.kappa_path)
                    self._len_lens_redshift = len(fk[self.lens_redshift_key])
                    self._lens_redshift_h5_attr = "kappa"
                    self._lens_redshift_dataset_key = self.lens_redshift_key
                    if self.in_memory:
                        self.lens_redshift_data = fk[self.lens_redshift_key][:]

        # Optional lens-row provenance used by mock curation/audit.  These
        # one-dimensional arrays are tiny relative to the image tensors, so load
        # them eagerly when present even if the main dataset is disk-backed.
        # Their absence is explicitly supported by the generic fallback path.
        self.lens_subhalo_id_data = None
        self.lens_camera_data = None
        lens_metadata_path = self.single_path if self.single_path is not None else self.kappa_path
        if lens_metadata_path is not None:
            with h5py.File(lens_metadata_path, "r") as _lens_meta_h5:
                if "subhalo_id" in _lens_meta_h5:
                    if len(_lens_meta_h5["subhalo_id"]) != self._len_kappa:
                        raise ValueError("lens subhalo_id length does not match kappa stream length")
                    self.lens_subhalo_id_data = np.asarray(_lens_meta_h5["subhalo_id"][:]).reshape(-1)
                if "camera" in _lens_meta_h5:
                    if len(_lens_meta_h5["camera"]) != self._len_kappa:
                        raise ValueError("lens camera length does not match kappa stream length")
                    self.lens_camera_data = np.asarray(_lens_meta_h5["camera"][:]).reshape(-1)

        # ---------- aligned usable length ----------
        lengths = [self._len_source, self._len_kappa]
        if self._has_lens_light:
            lengths.append(self._len_lens_light)
        if self._has_source_redshift:
            lengths.append(self._len_source_redshift)
        if self._has_lens_redshift:
            lengths.append(self._len_lens_redshift)

        self._length = min(lengths)
        if self._length <= 0:
            raise ValueError("Dataset has no samples after alignment.")

    def __len__(self) -> int:
        return self._length

    @property
    def display_name(self):
        return "hdf5_lens"

    # ---------- IO / handles ----------
    def _open_handles_if_needed(self):
        if self.single_path is not None and self.h5_single is None:
            self.h5_single = h5py.File(self.single_path, "r")
        if self.source_path is not None and self.h5_source is None:
            self.h5_source = h5py.File(self.source_path, "r")
        if self.kappa_path is not None and self.h5_kappa is None:
            self.h5_kappa = h5py.File(self.kappa_path, "r")
        if self.load_lens_light == "separate" and self.h5_lens_light is None:
            self.h5_lens_light = h5py.File(self.lens_light_path, "r")

    def close(self):
        for attr in ("h5_single", "h5_source", "h5_kappa", "h5_lens_light"):
            fh = getattr(self, attr)
            if fh is not None:
                try:
                    fh.close()
                finally:
                    setattr(self, attr, None)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _tensor_from_sample(self, arr, *, mode, channel_axis, repeat_channels, field_name):
        t = _sample_to_chw(arr, channel_axis=channel_axis)
        if mode == "repeat_single":
            t = _repeat_channels(t, int(repeat_channels), field_name=field_name)
        return t

    def _tensor_from_memory_or_h5(self, data, h5_group, keys, idx, *, mode, channel_axis, repeat_channels, field_name):
        if mode == "keys":
            if data is not None:
                samples = [data[k][idx] for k in keys]
            else:
                samples = [h5_group[k][idx] for k in keys]
            return _stack_key_samples(samples, channel_axis=channel_axis)
        key = keys[0]
        arr = data[idx] if data is not None else h5_group[key][idx]
        return self._tensor_from_sample(arr, mode=mode, channel_axis=channel_axis, repeat_channels=repeat_channels, field_name=field_name)

    def _block_from_h5(self, h5_group, keys, length: int, start_idx: int, n: int, *, mode, channel_axis, repeat_channels, field_name):
        if mode == "keys":
            blocks = [self._slice_with_wrap(h5_group, key, length, start_idx, n) for key in keys]
            return _stack_key_blocks(blocks)
        arr = self._slice_with_wrap(h5_group, keys[0], length, start_idx, n)
        t = _block_to_nchw(arr, channel_axis=channel_axis)
        if mode == "repeat_single":
            if t.shape[1] == int(repeat_channels):
                return t
            if t.shape[1] != 1:
                raise ValueError(f"{field_name} repeat_single requires input C=1 or C={repeat_channels}, got {tuple(t.shape)}")
            t = t.repeat(1, int(repeat_channels), 1, 1)
        return t

    @staticmethod
    def _slice_with_wrap(h5_group, key, length: int, start_idx: int, n: int):
        ds = h5_group[key]
        if n <= 0:
            arr0 = ds[0] if ds.ndim >= 3 else ds[...]
            return np.empty((0,) + arr0.shape, dtype=arr0.dtype)
        if ds.ndim == 2:  # one static (H,W) map
            arr = ds[...]
            return np.repeat(arr[None, ...], n, axis=0)
        if ds.ndim == 3 and ds.shape[-1] in (1, 3, 4) and length == 1:
            arr = ds[...]
            return np.repeat(arr[None, ...], n, axis=0)
        s = start_idx % length
        remaining = n
        parts = []
        while remaining > 0:
            take = min(length - s, remaining)
            parts.append(ds[s:s + take])
            remaining -= take
            s = 0
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    # ---------- core ----------
    def _get_by_logical_stream_indices(
        self,
        source_index: int,
        lens_index: int,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Load one source stream item paired with one lens stream item.

        ``source_index`` and ``lens_index`` are logical indices before the
        configured per-stream offsets.  Kappa, lens light, and lens redshift
        move together with ``lens_index``; source and source redshift move
        together with ``source_index``.
        """
        source_index = int(source_index)
        lens_index = int(lens_index)
        si = (source_index + self.source_start) % self._len_source
        ki = (lens_index + self.kappa_start) % self._len_kappa
        li = (
            (lens_index + self.lens_light_start) % self._len_lens_light
            if self._has_lens_light else None
        )
        rs_i = (si % self._len_source_redshift) if self._has_source_redshift else None
        rl_i = (ki % self._len_lens_redshift) if self._has_lens_redshift else None

        source_redshift_np = None
        lens_redshift_np = None
        if self.in_memory:
            source_tensor = self._tensor_from_memory_or_h5(
                self.source_data, None, self.source_keys, si,
                mode=self.source_multiband_mode,
                channel_axis=self.source_channel_axis,
                repeat_channels=self.source_repeat_channels,
                field_name="source",
            )
            kap_np = self.kappa_data[ki]
            kappa_tensor = _kappa_sample_to_chw(kap_np)
            if self._has_lens_light and self.lens_light_data is not None:
                lens_light_tensor = self._tensor_from_memory_or_h5(
                    self.lens_light_data, None, self.lens_light_keys, li,
                    mode=self.lens_light_multiband_mode,
                    channel_axis=self.lens_light_channel_axis,
                    repeat_channels=self.lens_light_repeat_channels,
                    field_name="lens_light",
                )
            else:
                lens_light_tensor = None
            source_redshift_np = self.source_redshift_data[rs_i] if (self._has_source_redshift and self.source_redshift_data is not None) else None
            lens_redshift_np = self.lens_redshift_data[rl_i] if (self._has_lens_redshift and self.lens_redshift_data is not None) else None
        else:
            self._open_handles_if_needed()
            if self.single_path is not None:
                src_fh = self.h5_single
                kap_fh = self.h5_single
            else:
                src_fh = self.h5_source
                kap_fh = self.h5_kappa
            source_tensor = self._tensor_from_memory_or_h5(
                None, src_fh, self.source_keys, si,
                mode=self.source_multiband_mode,
                channel_axis=self.source_channel_axis,
                repeat_channels=self.source_repeat_channels,
                field_name="source",
            )
            kappa_tensor = _kappa_sample_to_chw(kap_fh[self.kappa_key][ki])
            if not self._has_lens_light:
                lens_light_tensor = None
            else:
                lens_fh = self.h5_single if (self.load_lens_light == "together" and self.single_path is not None) else (
                    self.h5_kappa if self.load_lens_light == "together" else self.h5_lens_light
                )
                lens_light_tensor = self._tensor_from_memory_or_h5(
                    None, lens_fh, self.lens_light_keys, li,
                    mode=self.lens_light_multiband_mode,
                    channel_axis=self.lens_light_channel_axis,
                    repeat_channels=self.lens_light_repeat_channels,
                    field_name="lens_light",
                )

            if self._has_source_redshift:
                if self._source_redshift_h5_attr == "single":
                    source_redshift_np = self.h5_single[self._source_redshift_dataset_key][rs_i]
                else:
                    source_redshift_np = self.h5_source[self._source_redshift_dataset_key][rs_i]
            if self._has_lens_redshift:
                if self._lens_redshift_h5_attr == "single":
                    lens_redshift_np = self.h5_single[self._lens_redshift_dataset_key][rl_i]
                else:
                    lens_redshift_np = self.h5_kappa[self._lens_redshift_dataset_key][rl_i]

        # Optional Gaussian noise on source
        if self.source_sigma is not None and self.source_sigma > 0:
            noise = torch.randn_like(source_tensor) * self.source_sigma
            source_tensor = torch.clamp(source_tensor + noise, 0.0, 1.0)

        # lens light post-processing (optional)
        if lens_light_tensor is not None:
            if self.rgb and lens_light_tensor.shape[0] == 1:
                lens_light_tensor = lens_light_tensor.repeat(3, 1, 1)
            if self.upsample:
                lens_light_tensor = F.interpolate(
                    lens_light_tensor.unsqueeze(0),
                    size=self.upsample_to,
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            if self.transforms is not None:
                lens_light_tensor = self.transforms(lens_light_tensor)

        source_redshift_tensor = None if source_redshift_np is None else _to_redshift_tensor(source_redshift_np)
        lens_redshift_tensor = None if lens_redshift_np is None else _to_redshift_tensor(lens_redshift_np)
        return source_tensor, kappa_tensor, lens_light_tensor, source_redshift_tensor, lens_redshift_tensor

    def __getitem__(self, index: int) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        return self._get_by_logical_stream_indices(index, index)

    def resolve_stream_indices(self, source_indices, lens_indices):
        """Return physical HDF5 stream indices for logical source/lens IDs."""
        source_indices = [int(value) for value in source_indices]
        lens_indices = [int(value) for value in lens_indices]
        if len(source_indices) != len(lens_indices):
            raise ValueError(
                "source_indices and lens_indices must have the same length, got "
                f"{len(source_indices)} and {len(lens_indices)}"
            )
        return {
            "source": [
                (value + self.source_start) % self._len_source for value in source_indices
            ],
            "kappa": [
                (value + self.kappa_start) % self._len_kappa for value in lens_indices
            ],
            "lens_light": (
                None
                if not self._has_lens_light
                else [
                    (value + self.lens_light_start) % self._len_lens_light
                    for value in lens_indices
                ]
            ),
        }

    @staticmethod
    def _decode_lens_metadata_scalar(value):
        if isinstance(value, (bytes, np.bytes_)):
            return value.decode("utf-8")
        if isinstance(value, np.generic):
            return value.item()
        return value

    def resolve_lens_metadata(self, lens_indices):
        """Return optional physical-lens metadata for logical lens indices.

        ``subhalo_id`` and ``camera`` are optional HDF5 provenance fields.  The
        returned lists always match the requested length and contain ``None``
        when a field is unavailable, so generic mock workflows do not require
        dataset-specific metadata.
        """

        logical = [int(value) for value in lens_indices]
        physical = [(value + self.kappa_start) % self._len_kappa for value in logical]
        subhalos = [None] * len(physical)
        cameras = [None] * len(physical)
        if self.lens_subhalo_id_data is not None:
            subhalos = [
                int(self._decode_lens_metadata_scalar(self.lens_subhalo_id_data[index]))
                for index in physical
            ]
        if self.lens_camera_data is not None:
            cameras = [
                str(self._decode_lens_metadata_scalar(self.lens_camera_data[index]))
                for index in physical
            ]
        return {
            "kappa_stream_index": physical,
            "subhalo_id": subhalos,
            "camera": cameras,
            "available": {
                "subhalo_id": self.lens_subhalo_id_data is not None,
                "camera": self.lens_camera_data is not None,
            },
        }

    def get_by_stream_indices(self, source_indices, lens_indices):
        """Load arbitrary source/lens pairings while preserving stream ownership.

        This narrow API is used by ordinary-mock measurement selection.  It
        deliberately keeps kappa/lens-light/lens-redshift together while a
        source retry changes only source/source-redshift.
        """
        source_indices = [int(value) for value in source_indices]
        lens_indices = [int(value) for value in lens_indices]
        if len(source_indices) != len(lens_indices):
            raise ValueError(
                "source_indices and lens_indices must have the same length, got "
                f"{len(source_indices)} and {len(lens_indices)}"
            )
        if not source_indices:
            raise ValueError("get_by_stream_indices requires at least one pairing")
        samples = [
            self._get_by_logical_stream_indices(source_index, lens_index)
            for source_index, lens_index in zip(source_indices, lens_indices)
        ]
        cols = list(zip(*samples))
        source = torch.stack(cols[0], dim=0)
        kappa = torch.stack(cols[1], dim=0)
        lens_light = None if cols[2][0] is None else torch.stack(cols[2], dim=0)
        source_redshift = None if cols[3][0] is None else torch.stack(cols[3], dim=0)
        lens_redshift = None if cols[4][0] is None else torch.stack(cols[4], dim=0)
        return source, kappa, lens_light, source_redshift, lens_redshift

    def get_shape(self) -> Tuple[int, int, int]:
        """Return the (C,H,W) shape of the source tensor in semantic state order."""
        if getattr(self, "source_data", None) is not None and self.source_data is not None:
            if self.source_multiband_mode == "keys":
                arr = self.source_data[self.source_keys[0]][0]
                h, w = _scalar_sample_to_hw(arr).shape
                c = self.num_bands
            else:
                t = self._tensor_from_sample(
                    self.source_data[0],
                    mode=self.source_multiband_mode,
                    channel_axis=self.source_channel_axis,
                    repeat_channels=self.source_repeat_channels,
                    field_name="source",
                )
                c, h, w = t.shape
        else:
            with h5py.File(self.single_path if self.single_path is not None else self.source_path, "r") as f:
                if self.source_multiband_mode == "keys":
                    arr = f[self.source_keys[0]][0]
                    h, w = _scalar_sample_to_hw(arr).shape
                    c = self.num_bands
                else:
                    t = self._tensor_from_sample(
                        f[self.source_keys[0]][0],
                        mode=self.source_multiband_mode,
                        channel_axis=self.source_channel_axis,
                        repeat_channels=self.source_repeat_channels,
                        field_name="source",
                    )
                    c, h, w = t.shape
        return (int(c), int(h), int(w))

    def get_block(self, start: int, count: int, sigma: float = 0.0):
        """
        Return a contiguous block of `count` samples starting at logical index `start`,
        honoring per-stream start offsets and modulo-wrapping.

        Works in streaming mode (in_memory=False) for:
        - Single-file mode: reads from self.h5_single[source/kappa/(lens_light if together)]
        - Two-file mode   : reads from self.h5_source[galaxies], self.h5_kappa[kappa]
        - Separate lens-light mode: reads from self.h5_lens_light[lens_light]

        Returns:
            (source, kappa, lens_light_or_None, source_redshift_or_None, lens_redshift_or_None)
            with tensors shaped:
                source:           (N, C, H, W)
                kappa:            (N, C, H, W)
                lens_light:       (N, C, H, W) or None
                source_redshift:  (N, 1) or None
                lens_redshift:    (N, 1) or None
        """
        if not self.in_memory:
            self._open_handles_if_needed()

        s0_src = (start + self.source_start) % self._len_source
        s0_kap = (start + self.kappa_start) % self._len_kappa
        s0_ll = (
            (start + self.lens_light_start) % self._len_lens_light
            if self._has_lens_light else 0
        )
        s0_rz_src = 0 if not self._has_source_redshift else (s0_src % self._len_source_redshift)
        s0_rz_lens = 0 if not self._has_lens_redshift else (s0_kap % self._len_lens_redshift)

        if self.in_memory:
            # Keep in-memory block access simple and semantic by reusing __getitem__.
            samples = [self.__getitem__((start + j) % self._length) for j in range(count)]
            cols = list(zip(*samples))
            source = torch.stack(cols[0], dim=0)
            kappa = torch.stack(cols[1], dim=0)
            lens_light = None if cols[2][0] is None else torch.stack(cols[2], dim=0)
            source_redshift = None if cols[3][0] is None else torch.stack(cols[3], dim=0)
            lens_redshift = None if cols[4][0] is None else torch.stack(cols[4], dim=0)
            if sigma or (self.source_sigma is not None and self.source_sigma > 0):
                eff_sigma = float(sigma) if sigma else float(self.source_sigma)
                source = torch.clamp(source + torch.randn_like(source) * eff_sigma, 0.0, 1.0)
            return source, kappa, lens_light, source_redshift, lens_redshift

        # source/kappa
        if self.single_path is not None:
            src_fh = self.h5_single
            kap_fh = self.h5_single
        else:
            src_fh = self.h5_source
            kap_fh = self.h5_kappa
        source = self._block_from_h5(
            src_fh, self.source_keys, self._len_source, s0_src, count,
            mode=self.source_multiband_mode,
            channel_axis=self.source_channel_axis,
            repeat_channels=self.source_repeat_channels,
            field_name="source",
        )
        kappa_arr = self._slice_with_wrap(kap_fh, self.kappa_key, self._len_kappa, s0_kap, count)
        kappa = _kappa_block_to_nchw(kappa_arr)

        # lens light
        if not self._has_lens_light:
            lens_light = None
        else:
            lens_fh = self.h5_single if (self.load_lens_light == "together" and self.single_path is not None) else (
                self.h5_kappa if self.load_lens_light == "together" else self.h5_lens_light
            )
            lens_light = self._block_from_h5(
                lens_fh, self.lens_light_keys, self._len_lens_light, s0_ll, count,
                mode=self.lens_light_multiband_mode,
                channel_axis=self.lens_light_channel_axis,
                repeat_channels=self.lens_light_repeat_channels,
                field_name="lens_light",
            )

        source_redshift = None
        lens_redshift = None
        if self._has_redshift:
            if self.in_memory:
                def _slice_mem(arr, start_idx, length, n):
                    rz_np = arr[start_idx:(start_idx + n)] if (start_idx + n) <= length else None
                    if rz_np is None:
                        parts = []
                        rem = n
                        s = start_idx
                        while rem > 0:
                            take = min(length - s, rem)
                            parts.append(arr[s:s + take])
                            rem -= take
                            s = 0
                        rz_np = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                    return rz_np

                if self._has_source_redshift:
                    rz_src_np = _slice_mem(self.source_redshift_data, s0_rz_src, self._len_source_redshift, count)
                    rz_src_np = np.asarray(rz_src_np, dtype=np.float32).reshape(count, -1)
                    source_redshift = torch.from_numpy(rz_src_np[:, :1].copy()).float()
                if self._has_lens_redshift:
                    rz_lens_np = _slice_mem(self.lens_redshift_data, s0_rz_lens, self._len_lens_redshift, count)
                    rz_lens_np = np.asarray(rz_lens_np, dtype=np.float32).reshape(count, -1)
                    lens_redshift = torch.from_numpy(rz_lens_np[:, :1].copy()).float()
            else:
                if self._has_source_redshift:
                    rz_src_fh = self.h5_single if self._source_redshift_h5_attr == "single" else self.h5_source
                    rz_src_np = self._slice_with_wrap(rz_src_fh, self._source_redshift_dataset_key, self._len_source_redshift, s0_rz_src, count)
                    rz_src_np = np.asarray(rz_src_np, dtype=np.float32).reshape(count, -1)
                    source_redshift = torch.from_numpy(rz_src_np[:, :1].copy()).float()
                if self._has_lens_redshift:
                    rz_lens_fh = self.h5_single if self._lens_redshift_h5_attr == "single" else self.h5_kappa
                    rz_lens_np = self._slice_with_wrap(rz_lens_fh, self._lens_redshift_dataset_key, self._len_lens_redshift, s0_rz_lens, count)
                    rz_lens_np = np.asarray(rz_lens_np, dtype=np.float32).reshape(count, -1)
                    lens_redshift = torch.from_numpy(rz_lens_np[:, :1].copy()).float()

        if sigma or (self.source_sigma is not None and self.source_sigma > 0):
            eff_sigma = float(sigma) if sigma else float(self.source_sigma)
            source = torch.clamp(source + torch.randn_like(source) * eff_sigma, 0.0, 1.0)

        return source, kappa, lens_light, source_redshift, lens_redshift

def _read_fits_2d(path: str) -> np.ndarray:
    """
    Read a simple 2D FITS image as float32.
    """
    if fits is None:
        raise ImportError("astropy is required to read FITS files; install astropy or provide .npy/.npz/.pt maps.")
    arr = fits.getdata(path)
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D FITS image at {path}, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values found in FITS image: {path}")
    return arr


def _read_fits_2d_allow_nonfinite(path: str) -> np.ndarray:
    """
    Read a 2D FITS image as float32 while preserving NaN/Inf values.
    Used for observation-mode inputs where invalid pixels may be masked explicitly.
    """
    if fits is None:
        raise ImportError("astropy is required to read FITS files; install astropy or provide .npy/.npz/.pt maps.")
    arr = fits.getdata(path)
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D FITS image at {path}, got shape {arr.shape}")
    return arr


def _resize_2d_np(arr: np.ndarray, size: Optional[Tuple[int, int]]) -> np.ndarray:
    if size is None:
        return arr.astype(np.float32, copy=False)
    t = torch.from_numpy(arr)[None, None].float()
    t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
    return t[0, 0].cpu().numpy().astype(np.float32)


def _resize_mask_2d_np(arr: np.ndarray, size: Optional[Tuple[int, int]]) -> np.ndarray:
    if size is None:
        return arr.astype(np.float32, copy=False)
    t = torch.from_numpy(arr)[None, None].float()
    t = F.interpolate(t, size=size, mode="nearest")
    return t[0, 0].cpu().numpy().astype(np.float32)


def _normalize_center_search_radius_pixels(
    value, *, center_mode: str, center_yx, context: str
) -> Optional[float]:
    if value is None:
        return None
    radius = float(value)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(f"{context}.center_search_radius_pixels must be finite and non-negative")
    if center_yx is not None:
        raise ValueError(
            f"{context}.center_search_radius_pixels is incompatible with explicit center_yx; "
            "the explicit center already owns observation centering"
        )
    if str(center_mode).strip().lower() != "brightest":
        raise ValueError(
            f"{context}.center_search_radius_pixels is only valid with center_mode='brightest'"
        )
    return radius


def _brightest_pixel_yx(
    arr: np.ndarray,
    *,
    search_center_yx: Optional[Tuple[float, float]] = None,
    search_radius_pixels: Optional[float] = None,
) -> Tuple[float, float]:
    """Return the brightest finite pixel, optionally inside one bounded native-pixel aperture."""
    values = np.asarray(arr)
    if values.ndim != 2:
        raise ValueError(f"brightest-pixel center resolver expects a 2D array, got {values.shape}")
    if (search_center_yx is None) != (search_radius_pixels is None):
        raise ValueError(
            "brightest-pixel bounded search requires both search_center_yx and search_radius_pixels"
        )
    candidates = np.isfinite(values)
    if search_center_yx is not None:
        radius = float(search_radius_pixels)
        if not math.isfinite(radius) or radius < 0.0:
            raise ValueError("brightest-pixel search radius must be finite and non-negative")
        cy, cx = float(search_center_yx[0]), float(search_center_yx[1])
        yy, xx = np.ogrid[: values.shape[0], : values.shape[1]]
        candidates &= (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
    if not bool(candidates.any()):
        scope = "bounded center-search aperture" if search_center_yx is not None else "image"
        raise ValueError(f"brightest-pixel center resolver found no finite valid candidates in {scope}")
    masked = np.where(candidates, values, -np.inf)
    y, x = np.unravel_index(np.argmax(masked), masked.shape)
    return float(y), float(x)


def _read_map_any(path: str) -> np.ndarray:
    return _read_map_any_base(path, allow_nonfinite=False)


def _read_map_any_allow_nonfinite(path: str) -> np.ndarray:
    return _read_map_any_base(path, allow_nonfinite=True)


def _read_map_any_base(path: str, *, allow_nonfinite: bool = False) -> np.ndarray:
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix in {".fits", ".fit", ".fts"}:
        arr = _read_fits_2d_allow_nonfinite(str(p)) if allow_nonfinite else _read_fits_2d(str(p))
    elif suffix == ".npy":
        arr = np.load(p)
    elif suffix == ".npz":
        data = np.load(p)
        if len(data.files) != 1:
            raise ValueError(
                f"NPZ file {p} has multiple arrays {data.files}; provide a single-array file."
            )
        arr = data[data.files[0]]
    elif suffix in {".pt", ".pth"}:
        arr = torch.load(p, map_location="cpu")
        arr = arr.detach().cpu().numpy() if torch.is_tensor(arr) else np.asarray(arr)
    else:
        raise ValueError(
            f"Unsupported map format for {p}. Use one of .fits/.fit/.fts, .npy, .npz, .pt, .pth."
        )

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        pass
    elif arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    else:
        raise ValueError(f"Expected a 2D map from {p}, got shape {arr.shape}")
    if not allow_nonfinite and not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values found in custom map: {p}")
    return arr


def _merged_fits_header(path):
    """Return one merged FITS header, preferring values from earlier HDUs."""
    p = Path(path)
    if p.suffix.lower() not in {".fits", ".fit", ".fts"}:
        return None
    if fits is None:
        raise ImportError("astropy is required to inspect FITS observation metadata")
    with fits.open(str(p)) as hdul:
        merged = fits.Header()
        for hdu in hdul:
            for key, value in hdu.header.items():
                if key not in merged:
                    try:
                        merged[key] = value
                    except Exception:
                        pass
    return merged


def _observation_fits_calibration(image_paths, noise_paths, bands):
    image_resolved = _resolve_band_aligned(image_paths, bands, field_name="image_paths")
    noise_resolved = (
        [None for _ in bands]
        if noise_paths is None
        else _resolve_band_aligned(noise_paths, bands, field_name="noise_paths")
    )
    image_meta = []
    noise_meta = []
    for band, image_path, noise_path in zip(bands, image_resolved, noise_resolved):
        image_header = _merged_fits_header(image_path)
        noise_header = None if noise_path is None else _merged_fits_header(noise_path)
        image_meta.append(
            {
                "band": str(band),
                "path": str(image_path),
                "BUNIT": None if image_header is None else image_header.get("BUNIT"),
                "EXPTIME": None if image_header is None else image_header.get("EXPTIME"),
                "INSTRUME": None if image_header is None else image_header.get("INSTRUME"),
                "DETECTOR": None if image_header is None else image_header.get("DETECTOR"),
                "FILTER": None if image_header is None else image_header.get("FILTER"),
            }
        )
        noise_meta.append(
            {
                "band": str(band),
                "path": None if noise_path is None else str(noise_path),
                "NOISEK": None if noise_header is None else noise_header.get("NOISEK"),
                "NOISECOR": None if noise_header is None else noise_header.get("NOISECOR"),
                "PSFERRAP": None if noise_header is None else noise_header.get("PSFERRAP"),
                "IVMMODEL": None if noise_header is None else noise_header.get("IVMMODEL"),
            }
        )
    return {"image": image_meta, "noise": noise_meta}


def _read_multiband_maps(paths, bands, *, allow_nonfinite=False, channel_axis="first") -> torch.Tensor:
    resolved = _resolve_band_aligned(paths, bands, field_name="paths")
    if len(set(map(str, resolved))) == 1:
        p = str(resolved[0])
        arr = np.load(p) if Path(p).suffix.lower() in {".npy", ".npz"} else None
        if Path(p).suffix.lower() == ".npz":
            data = np.load(p)
            if len(data.files) != 1:
                raise ValueError(f"NPZ file {p} has multiple arrays {data.files}; provide a single-array file.")
            arr = data[data.files[0]]
        if arr is not None and np.asarray(arr).ndim == 3:
            return _sample_to_chw(np.asarray(arr), channel_axis=channel_axis)
    reader = _read_map_any_allow_nonfinite if allow_nonfinite else _read_map_any
    return torch.stack([torch.from_numpy(reader(path).copy()).float() for path in resolved], dim=0)


@register_dataset(name="fits_observation")
class FITSObservationDataset(DiffusionData):
    """
    Dataset for a single observed FITS image and optional noise FITS.

    This dataset is intentionally lightweight:
    - reads the observation image
    - converts the noise map into a per-pixel 1-sigma map according to `noise_kind`
    - optionally loads custom source / convergence maps so the existing evaluation
      pipeline remains shape-compatible
    - repeats the single observation along the batch dimension via get_observation_block()

    Optional native-pixel observation cropping is resolved here so the science image,
    noise map, and hard-validity mask share one explicit spatial transform before they
    enter inference. Annulus/source-support masks and normalization remain owned by their
    existing operator/main-script paths.
    """
    is_observation_dataset = True
    has_ground_truth = False

    def __init__(
        self,
        image_paths=None,
        noise_paths=None,
        mask_paths=None,
        pixel_mask_paths=None,
        pixel_mask_semantics: str = "invalid_is_nonzero",
        fixed_variance_paths=None,
        fixed_variance_kind: str = "variance",
        *,
        bands=None,
        image_channel_axis: str = "first",
        noise_channel_axis: str = "first",
        mask_channel_axis: str = "first",
        fixed_variance_channel_axis: str = "first",
        image_path: Optional[str] = None,
        noise_path: Optional[str] = None,
        mask_path: Optional[str] = None,
        pixel_mask_path: Optional[str] = None,
        resize_to: Optional[Tuple[int, int]] = None,
        pixel_scale_arcsec: Optional[float] = None,
        spatial_crop=None,
        center_mode: str = "brightest",
        center_yx: Optional[Tuple[float, float]] = None,
        center_search_radius_pixels: Optional[float] = None,
        center_search_radius_arcsec: Optional[float] = None,
        center_exclude_arcs: bool = False,
        center_arc_mask_path: Optional[str] = None,
        arc_mask_correction=None,
        noise_kind: str = "std",   # raw noise convention: "std", "variance", "ivar"
        default_sigma: float = 0.01,
        source_plane_recover_invalid_mask_path: Optional[str] = None,
        likelihood_exclude_mask_path: Optional[str] = None,
        source_plane_forbidden_mask_paths=None,
        source_redshift: Optional[float] = None,
        lens_redshift: Optional[float] = None,
        source_shape: Optional[Tuple[int, int, int]] = None,
        convergence_shape: Optional[Tuple[int, int, int]] = None,
        lens_light_shape: Optional[Tuple[int, int, int]] = None,
        load_lens_light: Union[bool, str] = False,
        custom_source_path: Optional[str] = None,
        custom_convergence_path: Optional[str] = None,
        redshift: Optional[float] = None,
        **kwargs,
    ):
        allowed_metadata_keys = {"psf_path"}
        unknown_keys = sorted(set(kwargs) - allowed_metadata_keys)
        if unknown_keys:
            raise ValueError(f"Unused FitsObservationDataset data config keys: {unknown_keys}")
        self.psf_path = kwargs.get("psf_path", None)

        self.bands = _normalize_bands(bands)
        self.num_bands = len(self.bands)

        if image_paths is None:
            image_paths = image_path
        if noise_paths is None:
            noise_paths = noise_path
        if mask_paths is None:
            mask_paths = mask_path
        if pixel_mask_paths is None:
            pixel_mask_paths = pixel_mask_path
        if pixel_mask_paths is not None and mask_paths is not None:
            raise ValueError(
                "Configure only one observation mask interface: pixel_mask_paths (new) or "
                "mask_paths/mask_path (legacy)."
            )
        legacy_mask_interface = pixel_mask_paths is None and mask_paths is not None
        resolved_mask_paths = mask_paths if legacy_mask_interface else pixel_mask_paths
        resolved_mask_semantics = "valid_is_nonzero" if legacy_mask_interface else pixel_mask_semantics
        if image_paths is None:
            raise ValueError("Observation dataset requires data.image_paths aligned with task.operator.bands.")

        fits_calibration = _observation_fits_calibration(image_paths, noise_paths, self.bands)
        img_t = _read_multiband_maps(image_paths, self.bands, allow_nonfinite=True, channel_axis=image_channel_axis)
        noise_t = None if noise_paths is None else _read_multiband_maps(noise_paths, self.bands, allow_nonfinite=True, channel_axis=noise_channel_axis)
        mask_t = None if resolved_mask_paths is None else _read_multiband_maps(resolved_mask_paths, self.bands, allow_nonfinite=False, channel_axis=mask_channel_axis)
        image_native_raw = img_t.clone()
        noise_native_raw = None if noise_t is None else noise_t.clone()
        fixed_variance_t = None
        if fixed_variance_paths is not None:
            if str(fixed_variance_kind or "variance").strip().lower() != "variance":
                raise ValueError("fixed_variance_kind must be 'variance'; fixed additive noise is supplied as variance")
            fixed_variance_t = _read_multiband_maps(
                fixed_variance_paths,
                self.bands,
                allow_nonfinite=True,
                channel_axis=fixed_variance_channel_axis,
            )

        if (
            source_plane_recover_invalid_mask_path is not None
            or likelihood_exclude_mask_path is not None
            or source_plane_forbidden_mask_paths is not None
        ) and resize_to is not None:
            raise ValueError(
                "source-plane observation masks currently require native-pixel geometry; "
                "use data.spatial_crop instead of resize_to"
            )

        if resize_to is not None:
            resize_to = tuple(map(int, resize_to))
            img_t = F.interpolate(img_t[None].float(), size=resize_to, mode="bilinear", align_corners=False)[0]
            if noise_t is not None:
                noise_t = F.interpolate(noise_t[None].float(), size=resize_to, mode="bilinear", align_corners=False)[0]
            if mask_t is not None:
                mask_t = F.interpolate(mask_t[None].float(), size=resize_to, mode="nearest")[0]
            if fixed_variance_t is not None:
                fixed_variance_t = F.interpolate(
                    fixed_variance_t[None].float(),
                    size=resize_to,
                    mode="bilinear",
                    align_corners=False,
                )[0]

        C, h, w = img_t.shape
        if C != self.num_bands:
            raise ValueError(f"Observation image channels C={C} do not match bands={self.bands}.")
        if noise_t is not None and noise_t.shape != img_t.shape:
            raise ValueError(f"noise_paths resolved to shape {tuple(noise_t.shape)}, expected {tuple(img_t.shape)}.")
        if mask_t is not None and mask_t.shape != img_t.shape:
            if mask_t.shape[0] == 1:
                mask_t = mask_t.expand(C, h, w).clone()
            else:
                raise ValueError(f"mask_paths resolved to shape {tuple(mask_t.shape)}, expected {tuple(img_t.shape)} or [1,H,W].")
        if fixed_variance_t is not None and fixed_variance_t.shape != img_t.shape:
            if fixed_variance_t.shape[0] == 1:
                fixed_variance_t = fixed_variance_t.expand(C, h, w).clone()
            else:
                raise ValueError(
                    f"fixed_variance_paths resolved to shape {tuple(fixed_variance_t.shape)}, "
                    f"expected {tuple(img_t.shape)} or [1,H,W]."
                )

        if resize_to is not None and spatial_crop is not None:
            crop_mode = str(getattr(spatial_crop, "mode", None) or (spatial_crop.get("mode") if hasattr(spatial_crop, "get") else "none")).lower()
            if crop_mode != "none":
                raise ValueError("Configure either resize_to or spatial_crop, not both.")

        center_mode_l = str(center_mode).strip().lower()
        center_source = "explicit_center_yx" if center_yx is not None else center_mode_l
        if center_search_radius_arcsec is not None:
            if center_search_radius_pixels is not None:
                raise ValueError("Specify only one observation centre search radius unit")
            if pixel_scale_arcsec is None or float(pixel_scale_arcsec) <= 0:
                raise ValueError("Angular centre search radius requires positive native pixel scale")
            center_search_radius_pixels = float(center_search_radius_arcsec) / float(pixel_scale_arcsec)
        center_search_radius_pixels = _normalize_center_search_radius_pixels(
            center_search_radius_pixels,
            center_mode=center_mode_l,
            center_yx=center_yx,
            context="FITS observation data",
        )
        center_search_anchor_yx = None
        global_brightest_valid_yx = None
        if center_yx is not None:
            center_yx_pixel = (float(center_yx[0]), float(center_yx[1]))
        else:
            if center_mode_l == "brightest":
                center_yx_pixel = None
            elif center_mode_l == "image_center":
                center_yx_pixel = ((h - 1) / 2.0, (w - 1) / 2.0)
            else:
                raise ValueError(f"Unknown center_mode={center_mode!r}")

        validity = resolve_observation_validity(
            img_t,
            noise_raw=noise_t,
            noise_kind=noise_kind,
            default_sigma=default_sigma,
            external_mask=mask_t,
            external_mask_semantics=resolved_mask_semantics,
        )
        img_t = validity.measurement
        sigma_obs = validity.sigma
        valid_mask = validity.valid_pixel_mask
        noise_kind_used = validity.diagnostics["noise_kind_in"]
        center_eligible = valid_mask.any(dim=0)
        if center_exclude_arcs:
            if center_arc_mask_path is None:
                raise ValueError("Arc-excluded observation centre requires data.center_arc_mask_path")
            center_arc = np.load(str(center_arc_mask_path))
            if center_arc.ndim == 3 and center_arc.shape[0] == 1:
                center_arc = center_arc[0]
            if center_arc.shape != (h, w) or not np.isfinite(center_arc).all():
                raise ValueError("Observation centre arc mask must be finite and match the native image")
            center_eligible &= ~torch.from_numpy(np.asarray(center_arc != 0))
        if center_yx_pixel is None:
            valid_center_img = torch.where(
                center_eligible,
                img_t.sum(dim=0),
                torch.full((h, w), -float("inf"), dtype=img_t.dtype),
            )
            valid_center_np = valid_center_img.cpu().numpy()
            global_brightest_valid_yx = _brightest_pixel_yx(valid_center_np)
            if center_search_radius_pixels is None:
                center_yx_pixel = global_brightest_valid_yx
            else:
                center_search_anchor_yx = ((h - 1) / 2.0, (w - 1) / 2.0)
                center_yx_pixel = _brightest_pixel_yx(
                    valid_center_np,
                    search_center_yx=center_search_anchor_yx,
                    search_radius_pixels=center_search_radius_pixels,
                )
                shift = math.hypot(
                    center_yx_pixel[0] - global_brightest_valid_yx[0],
                    center_yx_pixel[1] - global_brightest_valid_yx[1],
                )
                print(
                    "[observation center] mode=brightest bounded=true "
                    f"anchor_yx={center_search_anchor_yx} radius_pixels={center_search_radius_pixels:g} "
                    f"selected_yx={center_yx_pixel} global_brightest_valid_yx={global_brightest_valid_yx} "
                    f"selected_to_global_pixels={shift:.3f}",
                    flush=True,
                )

        self.observation_arc_mask_correction = None
        if arc_mask_correction is not None:
            from utils.observation_arc_mask import prepare_arc_mask_correction
            self.observation_arc_mask_correction = prepare_arc_mask_correction(
                arc_mask_correction, shape_hw=(h, w), observation_center_yx=center_yx_pixel,
                pixel_scale_arcsec=pixel_scale_arcsec,
            )

        # Preserve the validated native observation inputs before any optional
        # spatial crop. Full-map lens-light reference fitting is an observation-
        # data preprocessing step and must use this authoritative native field
        # rather than reconstructing it from a cropped inference tensor.
        self.native_y_obs_raw = img_t.float().clone()
        self.native_sigma_obs = sigma_obs.float().clone()
        self.native_valid_pixel_mask = valid_mask.bool().clone()
        self.native_center_yx_pixel = (float(center_yx_pixel[0]), float(center_yx_pixel[1]))
        self.native_global_brightest_valid_yx_pixel = (
            None
            if global_brightest_valid_yx is None
            else (float(global_brightest_valid_yx[0]), float(global_brightest_valid_yx[1]))
        )

        # Display validity is detector/data validity, not scientific likelihood support.
        # Source-plane experiments may explicitly rehabilitate known-good pixels that
        # were masked only to exclude another Einstein ring from an older single-ring
        # analysis. Keep this display context separate from y_obs_raw/valid_pixel_mask,
        # which remain likelihood-owned.
        display_img_t = img_t.float().clone()
        display_sigma_obs = sigma_obs.float().clone()
        display_valid_mask = valid_mask.bool().clone()

        self.source_plane_recover_invalid_mask = None
        self.likelihood_exclude_mask = None
        self.source_plane_forbidden_masks = None

        def _load_native_bool_mask(path, *, context):
            arr = np.load(str(path))
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 2 or tuple(arr.shape) != (h, w):
                raise ValueError(
                    f"{context} must be a native [H,W] mask; got {tuple(arr.shape)}, "
                    f"expected {(h, w)}"
                )
            return torch.from_numpy(np.asarray(arr != 0)).bool()

        original_valid = self.native_valid_pixel_mask.any(dim=0)
        recover_mask = torch.zeros((h, w), dtype=torch.bool)
        if source_plane_recover_invalid_mask_path is not None:
            if self.num_bands != 1:
                raise ValueError(
                    "source_plane_recover_invalid_mask_path currently requires exactly one physical observation band"
                )
            recover_mask = _load_native_bool_mask(
                source_plane_recover_invalid_mask_path,
                context="source_plane_recover_invalid_mask_path",
            )
            if bool((recover_mask & original_valid).any()):
                raise ValueError(
                    "source-plane recovery mask contains pixels that were already valid in the native observation"
                )

        display_allowed = (original_valid | recover_mask).unsqueeze(0).to(dtype=torch.float32)
        display_validity = resolve_observation_validity(
            image_native_raw,
            noise_raw=noise_native_raw,
            noise_kind=noise_kind,
            default_sigma=default_sigma,
            external_mask=display_allowed,
            external_mask_semantics="valid_is_nonzero",
        )
        if not torch.equal(display_validity.valid_pixel_mask, display_allowed.bool()):
            rejected = display_allowed.bool() & (~display_validity.valid_pixel_mask)
            raise ValueError(
                "display-valid pixels include non-finite science/noise or non-positive noise: "
                f"{int(rejected.sum().item())} rejected pixels"
            )
        display_img_t = display_validity.measurement
        display_sigma_obs = display_validity.sigma
        display_valid_mask = display_validity.valid_pixel_mask
        self.source_plane_recover_invalid_mask = recover_mask

        likelihood_exclude_mask = torch.zeros((h, w), dtype=torch.bool)
        if likelihood_exclude_mask_path is not None:
            if self.num_bands != 1:
                raise ValueError(
                    "likelihood_exclude_mask_path currently requires exactly one physical observation band"
                )
            likelihood_exclude_mask = _load_native_bool_mask(
                likelihood_exclude_mask_path,
                context="likelihood_exclude_mask_path",
            )
        likelihood_allowed = display_valid_mask.any(dim=0) & (~likelihood_exclude_mask)
        likelihood_validity = resolve_observation_validity(
            image_native_raw,
            noise_raw=noise_native_raw,
            noise_kind=noise_kind,
            default_sigma=default_sigma,
            external_mask=likelihood_allowed.unsqueeze(0).to(dtype=torch.float32),
            external_mask_semantics="valid_is_nonzero",
        )
        requested_likelihood_valid = likelihood_allowed.unsqueeze(0)
        if not torch.equal(likelihood_validity.valid_pixel_mask, requested_likelihood_valid):
            rejected = requested_likelihood_valid & (~likelihood_validity.valid_pixel_mask)
            raise ValueError(
                "likelihood support includes non-finite science/noise or non-positive noise: "
                f"{int(rejected.sum().item())} rejected pixels"
            )
        img_t = likelihood_validity.measurement
        sigma_obs = likelihood_validity.sigma
        valid_mask = likelihood_validity.valid_pixel_mask
        self.likelihood_exclude_mask = likelihood_exclude_mask

        if source_plane_forbidden_mask_paths is not None:
            if self.num_bands != 1:
                raise ValueError(
                    "source_plane_forbidden_mask_paths currently requires exactly one physical observation band"
                )
            paths = _plain_config_value(source_plane_forbidden_mask_paths)
            if isinstance(paths, (str, Path)):
                paths = [paths]
            if not isinstance(paths, (list, tuple)) or len(paths) < 1:
                raise ValueError(
                    "source_plane_forbidden_mask_paths must be a non-empty path list"
                )
            parts = [
                _load_native_bool_mask(path, context=f"source_plane_forbidden_mask_paths[{idx}]")
                for idx, path in enumerate(paths)
            ]
            configured_forbidden = torch.stack(parts, dim=0)
            detector_invalid = (~display_valid_mask.any(dim=0)).unsqueeze(0)
            forbidden_masks = configured_forbidden | detector_invalid
            likelihood_valid_single = valid_mask.any(dim=0).unsqueeze(0)
            allowed_in_likelihood = (~forbidden_masks) & likelihood_valid_single
            counts = allowed_in_likelihood.flatten(1).sum(dim=1)
            if bool((counts <= 0).any()):
                raise ValueError(
                    "every source plane must retain at least one allowed likelihood pixel; "
                    f"counts={counts.tolist()}"
                )
            self.source_plane_forbidden_masks = forbidden_masks

        self.observation_spatial_context = None
        crop_mode = "none"
        spatial_arc_mask = None
        if spatial_crop is not None:
            if hasattr(spatial_crop, "get"):
                crop_mode = str(spatial_crop.get("mode", "none")).strip().lower()
                spatial_arc_mask_path = spatial_crop.get("arc_mask_path", None)
            else:
                crop_cfg = dict(spatial_crop)
                crop_mode = str(crop_cfg.get("mode", "none")).strip().lower()
                spatial_arc_mask_path = crop_cfg.get("arc_mask_path", None)
            if crop_mode == "arc_mask_extent":
                if spatial_arc_mask_path is None:
                    raise ValueError(
                        "data.spatial_crop.mode='arc_mask_extent' requires arc_mask_path"
                    )
                spatial_arc_mask = _load_native_bool_mask(
                    spatial_arc_mask_path,
                    context="data.spatial_crop.arc_mask_path",
                ).cpu().numpy()
                from utils.observation_arc_mask import corrected_native_arc_mask
                corrected = corrected_native_arc_mask(self, spatial_arc_mask_path)
                if corrected is not None:
                    spatial_arc_mask = corrected
        if pixel_scale_arcsec is not None or crop_mode != "none":
            if pixel_scale_arcsec is None:
                raise ValueError("data.pixel_scale_arcsec is required when spatial_crop is enabled.")
            self.observation_spatial_context = resolve_observation_spatial_context(
                shape_hw=(h, w),
                pixel_scale_arcsec=float(pixel_scale_arcsec),
                center_yx=center_yx_pixel,
                spatial_crop=spatial_crop,
                arc_mask=spatial_arc_mask,
            )
            img_t = apply_observation_spatial_crop(img_t, self.observation_spatial_context)
            sigma_obs = apply_observation_spatial_crop(sigma_obs, self.observation_spatial_context)
            valid_mask = apply_observation_spatial_crop(valid_mask, self.observation_spatial_context)
            display_img_t = apply_observation_spatial_crop(display_img_t, self.observation_spatial_context)
            display_sigma_obs = apply_observation_spatial_crop(display_sigma_obs, self.observation_spatial_context)
            display_valid_mask = apply_observation_spatial_crop(display_valid_mask, self.observation_spatial_context)
            if self.source_plane_recover_invalid_mask is not None:
                self.source_plane_recover_invalid_mask = apply_observation_spatial_crop(
                    self.source_plane_recover_invalid_mask.unsqueeze(0), self.observation_spatial_context
                )[0].bool()
            if self.likelihood_exclude_mask is not None:
                self.likelihood_exclude_mask = apply_observation_spatial_crop(
                    self.likelihood_exclude_mask.unsqueeze(0), self.observation_spatial_context
                )[0].bool()
            if self.source_plane_forbidden_masks is not None:
                self.source_plane_forbidden_masks = apply_observation_spatial_crop(
                    self.source_plane_forbidden_masks, self.observation_spatial_context
                ).bool()
            if fixed_variance_t is not None:
                fixed_variance_t = apply_observation_spatial_crop(
                    fixed_variance_t, self.observation_spatial_context
                )
            center_yx_pixel = (
                self.observation_spatial_context.cropped_center_y,
                self.observation_spatial_context.cropped_center_x,
            )
            C, h, w = img_t.shape

        eval_mask = valid_mask.float()  # compatibility alias for existing evaluation call sites

        if fixed_variance_t is not None:
            fixed_valid = torch.isfinite(fixed_variance_t) & (fixed_variance_t >= 0)
            if not bool(fixed_valid[valid_mask].all()):
                raise ValueError(
                    "Explicit fixed variance must be finite and non-negative on all valid observation pixels"
                )
            fixed_variance_t = torch.where(
                valid_mask,
                fixed_variance_t.float(),
                torch.zeros_like(fixed_variance_t, dtype=torch.float32),
            )

        if self.source_plane_forbidden_masks is not None:
            source_channels = int(self.source_plane_forbidden_masks.shape[0])
        elif source_shape is not None:
            source_channels = int(source_shape[0])
        else:
            source_channels = C
        if custom_source_path is not None:
            if self.source_plane_forbidden_masks is not None:
                raise ValueError("custom_source_path is not supported with source-plane forbidden masks")
            src_np = _resize_2d_np(_read_map_any(custom_source_path), (h, w))
            source_tensor = torch.from_numpy(src_np)[None].float().repeat(C, 1, 1)
        else:
            if source_shape is None:
                source_shape = (source_channels, h, w)
            source_tensor = torch.zeros(tuple(map(int, source_shape)), dtype=torch.float32)
        if source_tensor.shape[0] != source_channels:
            semantic = "source planes" if self.source_plane_forbidden_masks is not None else "bands"
            raise ValueError(
                f"source placeholder has C={source_tensor.shape[0]}, expected {source_channels} {semantic}."
            )

        if custom_convergence_path is not None:
            kap_np = _resize_2d_np(_read_map_any(custom_convergence_path), (h, w))
            convergence_tensor = torch.from_numpy(kap_np)[None].float()
        else:
            if convergence_shape is None:
                convergence_shape = (1, h, w)
            convergence_tensor = torch.zeros(tuple(map(int, convergence_shape)), dtype=torch.float32)
        if convergence_tensor.shape[0] != 1:
            raise ValueError(f"convergence placeholder must be [1,H,W], got {tuple(convergence_tensor.shape)}.")

        light_enabled = load_lens_light not in (False, None, "false", "False", "absent")
        if lens_light_shape is None:
            lens_light_shape = (C, h, w)
        self.lens_light_tensor = torch.zeros(tuple(map(int, lens_light_shape)), dtype=torch.float32) if light_enabled else None
        if self.lens_light_tensor is not None and self.lens_light_tensor.shape[0] != C:
            raise ValueError(f"lens-light placeholder has C={self.lens_light_tensor.shape[0]}, expected {C} bands.")

        self.source_tensor = source_tensor
        self.convergence_tensor = convergence_tensor
        self.y_obs_raw = img_t.float()          # [C,H,W], likelihood-owned finite values
        self.sigma_obs = sigma_obs.float()      # [C,H,W], likelihood-owned finite positive noise
        self.valid_pixel_mask = valid_mask.bool()  # [C,H,W], hard likelihood support
        self.display_y_obs_raw = display_img_t.float()
        self.display_sigma_obs = display_sigma_obs.float()
        self.display_valid_pixel_mask = display_valid_mask.bool()
        self.eval_mask = eval_mask.float()      # legacy compatibility alias
        self.fixed_variance = None if fixed_variance_t is None else fixed_variance_t.float()
        if source_redshift is None and redshift is not None:
            source_redshift = redshift
        if lens_redshift is None and redshift is not None:
            lens_redshift = redshift
        self.source_redshift = None if source_redshift is None else torch.tensor([float(source_redshift)], dtype=torch.float32)
        self.lens_redshift = None if lens_redshift is None else torch.tensor([float(lens_redshift)], dtype=torch.float32)
        self.redshift_tensor = None if redshift is None else torch.tensor([float(redshift)], dtype=torch.float32)

        # The dataset outputs a 1-sigma map, so the operator should treat noise_err as std, not variance.
        self.noise_err_is_variance = False

        self.meta = {
            "bands": list(self.bands),
            "image_paths": image_paths,
            "noise_paths": noise_paths,
            "fixed_variance_paths": fixed_variance_paths,
            "fixed_variance_kind": None if fixed_variance_paths is None else "variance",
            "pixel_mask_paths": resolved_mask_paths,
            "pixel_mask_semantics": resolved_mask_semantics if resolved_mask_paths is not None else None,
            "source_plane_recover_invalid_mask_path": source_plane_recover_invalid_mask_path,
            "likelihood_exclude_mask_path": likelihood_exclude_mask_path,
            "source_plane_forbidden_mask_paths": _plain_config_value(source_plane_forbidden_mask_paths),
            "source_plane_count": None if self.source_plane_forbidden_masks is None else int(self.source_plane_forbidden_masks.shape[0]),
            "source_plane_forbidden_pixel_counts": None if self.source_plane_forbidden_masks is None else [
                int(v) for v in self.source_plane_forbidden_masks.flatten(1).sum(dim=1).tolist()
            ],
            "source_plane_allowed_likelihood_pixel_counts": None if self.source_plane_forbidden_masks is None else [
                int(v) for v in ((~self.source_plane_forbidden_masks) & self.valid_pixel_mask.any(dim=0).unsqueeze(0)).flatten(1).sum(dim=1).tolist()
            ],
            "legacy_mask_paths_used": bool(legacy_mask_interface),
            "mask_paths": mask_paths,
            "noise_kind_in": noise_kind_used,
            "noise_err_is_variance": bool(self.noise_err_is_variance),
            "fits_calibration": fits_calibration,
            "default_sigma": float(default_sigma),
            "center_mode": str(center_mode),
            "center_source": center_source,
            "center_search_radius_pixels": center_search_radius_pixels,
            "center_search_radius_arcsec": center_search_radius_arcsec,
            "center_exclude_arcs": bool(center_exclude_arcs),
            "center_arc_mask_path": center_arc_mask_path,
            "center_search_anchor": "image_center" if center_search_anchor_yx is not None else None,
            "center_search_anchor_yx_pixel": center_search_anchor_yx,
            "global_brightest_valid_yx_pixel": self.native_global_brightest_valid_yx_pixel,
            "native_center_yx_pixel": self.native_center_yx_pixel,
            "center_yx_pixel": center_yx_pixel,
            "pixel_scale_arcsec": None if pixel_scale_arcsec is None else float(pixel_scale_arcsec),
            "spatial_crop": None if self.observation_spatial_context is None else self.observation_spatial_context.to_dict(),
            "image_shape_chw": (int(C), int(h), int(w)),
            "custom_source_path": custom_source_path,
            "custom_convergence_path": custom_convergence_path,
            "has_ground_truth": False,
            "has_eval_mask": bool(resolved_mask_paths is not None or not bool(torch.all(valid_mask))),
            "valid_pixel_count": int(valid_mask.sum().item()),
            "invalid_pixel_count": int((~valid_mask).sum().item()),
            "valid_pixel_fraction": float(valid_mask.float().mean().item()),
            "display_valid_pixel_count": int(display_valid_mask.sum().item()),
            "display_invalid_pixel_count": int((~display_valid_mask).sum().item()),
            "validity_diagnostics": dict(validity.diagnostics),
            "redshift": None if redshift is None else float(redshift),
            "source_redshift": None if source_redshift is None else float(source_redshift),
            "lens_redshift": None if lens_redshift is None else float(lens_redshift),
            "lens_light_placeholder_shape": None if self.lens_light_tensor is None else tuple(self.lens_light_tensor.shape),
        }
        if self.observation_arc_mask_correction is not None:
            self.meta["arc_mask_correction"] = self.observation_arc_mask_correction["metadata"]

    def __len__(self):
        return 1

    def get_shape(self):
        return tuple(self.source_tensor.shape)

    def __getitem__(self, idx):
        return (
            self.source_tensor.clone(),
            self.convergence_tensor.clone(),
            None if self.lens_light_tensor is None else self.lens_light_tensor.clone(),
            self.y_obs_raw.clone(),
            self.sigma_obs.clone(),
            self.valid_pixel_mask.clone(),
            None if self.source_redshift is None else self.source_redshift.clone(),
            None if self.lens_redshift is None else self.lens_redshift.clone(),
        )

    def get_observation_block(self, start: int, count: int):
        source = self.source_tensor.unsqueeze(0).repeat(count, 1, 1, 1)
        convergence = self.convergence_tensor.unsqueeze(0).repeat(count, 1, 1, 1)
        y_obs_raw = self.y_obs_raw.unsqueeze(0).repeat(count, 1, 1, 1)
        sigma_obs = self.sigma_obs.unsqueeze(0).repeat(count, 1, 1, 1)
        eval_mask = self.valid_pixel_mask.unsqueeze(0).repeat(count, 1, 1, 1)
        source_redshift = None if self.source_redshift is None else self.source_redshift.unsqueeze(0).repeat(count, 1)
        lens_redshift = None if self.lens_redshift is None else self.lens_redshift.unsqueeze(0).repeat(count, 1)
        lens_light = None if self.lens_light_tensor is None else self.lens_light_tensor.unsqueeze(0).repeat(count, 1, 1, 1)
        return source, convergence, lens_light, y_obs_raw, sigma_obs, eval_mask, source_redshift, lens_redshift, dict(self.meta)


def _normalize_replay_sample_indices(value):
    value = _plain_config_value(value)
    if _is_null_like(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            parsed = ast.literal_eval(text)
            value = parsed
        else:
            value = [int(text)]
    if not isinstance(value, (list, tuple)):
        value = [value]
    out = [int(v) for v in value]
    if len(set(out)) != len(out):
        raise ValueError(f"reference_sample_indices contains duplicates: {out}")
    return out


def _replay_array_to_chw(path: Path, *, scalar: bool, channel_axis: str = "first") -> torch.Tensor:
    arr = np.asarray(np.load(str(path)))
    arr = np.squeeze(arr)
    if scalar:
        if arr.ndim == 2:
            tensor = torch.from_numpy(np.ascontiguousarray(arr[None])).float()
        elif arr.ndim == 3 and arr.shape[0] == 1:
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).float()
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()
        else:
            raise ValueError(
                f"Replay convergence artifact must be [H,W], [1,H,W], or [H,W,1], got {arr.shape} from {path}."
            )
    else:
        if arr.ndim == 2:
            tensor = torch.from_numpy(np.ascontiguousarray(arr[None])).float()
        elif arr.ndim == 3:
            if str(channel_axis).lower() == "first":
                tensor = torch.from_numpy(np.ascontiguousarray(arr)).float()
            elif str(channel_axis).lower() == "last":
                tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()
            else:
                raise ValueError("reference_channel_axis must be 'first' or 'last'.")
        else:
            raise ValueError(f"Replay light artifact must be [H,W] or 3D, got {arr.shape} from {path}.")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Non-finite values found in replay artifact: {path}")
    return tensor


def _canonical_replay_state_for_mode(mode: str) -> str:
    mode_l = str(mode).strip().lower()
    if mode_l == "daps":
        return "x0y"
    if mode_l in {"pnpdm", "both"}:
        # BOTH stores its final PnP-DM prior-side state under the historical x0hat filename.
        return "x0hat"
    if mode_l == "dps":
        return "xt"
    raise ValueError(f"Unsupported replay sampler mode {mode!r}; expected daps, pnpdm, both, or dps.")


def _normalize_replay_reference_amplitude(value, *, num_bands: int, name: str):
    """Normalize an optional saved scalar/per-band amplitude to [C,1,1].

    Replay generation still uses unit amplitudes because the saved final maps are
    already amplitude-scaled physical fields.  These optional values are only the
    original inference scalar amplitudes used as trajectory-plot references.
    """
    if value is None:
        return None
    tensor = torch.as_tensor(value, dtype=torch.float32).detach().cpu().reshape(-1)
    if tensor.numel() == 1 and int(num_bands) > 1:
        tensor = tensor.repeat(int(num_bands))
    if tensor.numel() != int(num_bands):
        raise ValueError(
            f"{name} must contain one scalar or exactly {num_bands} band values, "
            f"got shape {tuple(torch.as_tensor(value).shape)}."
        )
    if not bool(torch.isfinite(tensor).all()) or bool((tensor <= 0).any()):
        raise ValueError(f"{name} must contain positive finite values, got {tensor.tolist()}.")
    return tensor.view(int(num_bands), 1, 1)


def _load_legacy_replay_reference_amplitudes(
    result_root: Path,
    *,
    records,
    run_id: int,
    num_bands: int,
    load_lens_light: bool,
):
    """Load original fitted amplitudes from a completed legacy result when present.

    ``amplitudes.pt`` stores raw morphology samples separately from their fitted
    source/lens-light scalar amplitudes as [run,batch,band,1,1].  Absence is a
    supported legacy case and means the replay amplitude plot has no GT baseline;
    it must never substitute the unit generation amplitude as physical GT.
    """
    amplitude_path = Path(result_root) / "amplitudes.pt"
    if not amplitude_path.is_file():
        return None, None, None
    payload = torch.load(str(amplitude_path), map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError(f"Legacy replay amplitude artifact must be a mapping: {amplitude_path}")

    def select(key: str, *, required: bool):
        value = payload.get(key)
        if value is None:
            if required:
                raise ValueError(f"Legacy replay amplitude artifact {amplitude_path} has no {key!r} tensor.")
            return None
        tensor = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
        if tensor.ndim == 4:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 5 or tuple(tensor.shape[-2:]) != (1, 1):
            raise ValueError(
                f"Legacy replay {key} must be [R,B,C,1,1] or [B,C,1,1], "
                f"got {tuple(tensor.shape)} from {amplitude_path}."
            )
        if not (0 <= int(run_id) < int(tensor.shape[0])):
            raise IndexError(
                f"reference_run_id={run_id} is outside {key} run axis [0,{tensor.shape[0]}) "
                f"in {amplitude_path}."
            )
        selected = []
        for record in records:
            sample_id = int(record["sample_id"])
            if not (0 <= sample_id < int(tensor.shape[1])):
                raise IndexError(
                    f"Replay sample_id={sample_id} is outside {key} batch axis [0,{tensor.shape[1]}) "
                    f"in {amplitude_path}."
                )
            selected.append(
                _normalize_replay_reference_amplitude(
                    tensor[int(run_id), sample_id],
                    num_bands=num_bands,
                    name=f"{amplitude_path}:{key}[run={run_id},sample={sample_id}]",
                )
            )
        return torch.stack(selected, dim=0)

    source = select("amp_a", required=True)
    lens = select("amp_b", required=bool(load_lens_light))
    return source, lens, amplitude_path


def _discover_replay_result_root(reference_root: Path, experiment_name: Optional[str]) -> Path:
    root = reference_root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Replay reference_root does not exist: {root}")

    if (root / "final").is_dir() or root.name == "recon":
        return root

    if experiment_name:
        matches = sorted(
            {
                p.parent.resolve()
                for p in root.rglob("final")
                if p.is_dir() and p.parent.name == str(experiment_name)
            }
        )
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one legacy result root named {experiment_name!r} under {root}, "
                f"found {len(matches)}: {[str(p) for p in matches]}"
            )
        return matches[0]

    final_parents = sorted({p.parent.resolve() for p in root.rglob("final") if p.is_dir()})
    if len(final_parents) == 1:
        return final_parents[0]
    raise RuntimeError(
        f"Replay reference_root {root} is not a direct result root and contains {len(final_parents)} "
        "candidate result roots. Set reference_experiment_name or point reference_root at one completed result root."
    )


def _resolve_legacy_replay_records(
    *,
    reference_root: Path,
    experiment_name: Optional[str],
    run_id: int,
    sampler_mode: str,
    state: str,
    sample_indices,
    load_lens_light: bool,
):
    result_root = _discover_replay_result_root(reference_root, experiment_name)
    if result_root.name == "recon":
        recon_dirs = [result_root]
        mode_used = str(sampler_mode).lower() if str(sampler_mode).lower() != "auto" else "pnpdm"
        sample_ids = [0]
    else:
        final_root = result_root / "final"
        if not final_root.is_dir():
            raise FileNotFoundError(f"Legacy replay result has no final directory: {final_root}")
        requested_mode = str(sampler_mode).strip().lower()
        mode_candidates = [requested_mode] if requested_mode != "auto" else ["pnpdm", "daps", "dps"]
        selected = None
        for candidate in mode_candidates:
            found = sorted(final_root.glob(f"*/run{int(run_id):04d}/{candidate}/recon"))
            if found:
                selected = (candidate, found)
                break
        if selected is None:
            raise FileNotFoundError(
                f"No replay recon directories found under {final_root} for run{int(run_id):04d} "
                f"and sampler_mode={sampler_mode!r}."
            )
        mode_used, recon_dirs = selected
        sample_ids = [int(p.parents[2].name) for p in recon_dirs]

    requested_samples = _normalize_replay_sample_indices(sample_indices)
    if requested_samples is not None:
        record_by_id = {sample_id: path for sample_id, path in zip(sample_ids, recon_dirs)}
        missing = [idx for idx in requested_samples if idx not in record_by_id]
        if missing:
            raise FileNotFoundError(
                f"Replay sample(s) {missing} were not found in {result_root}; available={sorted(record_by_id)}."
            )
        sample_ids = list(requested_samples)
        recon_dirs = [record_by_id[idx] for idx in sample_ids]

    state_used = _canonical_replay_state_for_mode(mode_used) if str(state).lower() == "canonical" else str(state).lower()
    records = []
    for sample_id, recon_dir in zip(sample_ids, recon_dirs):
        source_path = recon_dir / f"source_{state_used}_final.npy"
        convergence_path = recon_dir / f"conv_{state_used}_final.npy"
        lens_light_path = recon_dir / f"lens_light_{state_used}_final.npy"
        required = [source_path, convergence_path]
        if load_lens_light:
            required.append(lens_light_path)
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Legacy replay sample {sample_id} is missing canonical artifact(s): {missing}. "
                f"Resolved sampler_mode={mode_used}, state={state_used}."
            )
        records.append(
            {
                "sample_id": int(sample_id),
                "source_path": source_path,
                "convergence_path": convergence_path,
                "lens_light_path": lens_light_path if load_lens_light else None,
                "sampler_mode": mode_used,
                "state": state_used,
                "recon_dir": recon_dir,
                "reference_source_amplitude": None,
                "reference_lens_light_amplitude": None,
            }
        )
    if not records:
        raise RuntimeError(f"No replay reference samples resolved from {result_root}.")
    return result_root, records


def _resolve_bundle_replay_records(reference_root: Path, sample_indices, load_lens_light: bool):
    root = reference_root.expanduser().resolve()
    manifest_candidates = [
        root / "reconstruction_replay" / "manifest.yaml",
        root / "reconstruction_replay" / "manifest.yml",
        root / "manifest.yaml",
        root / "manifest.yml",
    ]
    manifest_path = next((p for p in manifest_candidates if p.is_file()), None)
    if manifest_path is None:
        return None
    try:
        import yaml
    except Exception as exc:
        raise ImportError("PyYAML is required to load reconstruction replay manifests.") from exc
    manifest = yaml.safe_load(manifest_path.read_text())
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Replay manifest must be a mapping: {manifest_path}")
    if int(manifest.get("schema_version", 0)) != 1:
        raise ValueError(f"Unsupported replay manifest schema_version in {manifest_path}: {manifest.get('schema_version')}")
    convention = str(manifest.get("artifact_convention", "")).strip().lower()
    if convention != "amplitude_scaled_physical":
        raise ValueError(
            f"Replay manifest {manifest_path} must use artifact_convention='amplitude_scaled_physical', got {convention!r}."
        )
    raw_samples = manifest.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError(f"Replay manifest {manifest_path} must contain a non-empty samples list.")
    base = manifest_path.parent
    records_by_id = {}
    for entry in raw_samples:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Replay manifest sample entries must be mappings: {entry!r}")
        sample_id = int(entry["sample_id"])
        if sample_id in records_by_id:
            raise ValueError(f"Duplicate sample_id={sample_id} in {manifest_path}")
        source_path = (base / str(entry["source"])).resolve()
        convergence_path = (base / str(entry["convergence"])).resolve()
        lens_value = entry.get("lens_light")
        lens_path = None if lens_value is None else (base / str(lens_value)).resolve()
        required = [source_path, convergence_path]
        if load_lens_light:
            if lens_path is None:
                raise ValueError(f"Replay manifest sample {sample_id} has no lens_light path.")
            required.append(lens_path)
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Replay manifest sample {sample_id} is missing artifact(s): {missing}")
        records_by_id[sample_id] = {
            "sample_id": sample_id,
            "source_path": source_path,
            "convergence_path": convergence_path,
            "lens_light_path": lens_path if load_lens_light else None,
            "sampler_mode": str(entry.get("sampler_mode", "bundle")),
            "state": str(entry.get("state", "canonical")),
            "recon_dir": base,
            "reference_source_amplitude": entry.get("source_amplitude"),
            "reference_lens_light_amplitude": entry.get("lens_light_amplitude"),
        }
    requested = _normalize_replay_sample_indices(sample_indices)
    selected_ids = sorted(records_by_id) if requested is None else requested
    missing = [idx for idx in selected_ids if idx not in records_by_id]
    if missing:
        raise FileNotFoundError(f"Replay manifest does not contain requested sample(s) {missing}.")
    return manifest_path, [records_by_id[idx] for idx in selected_ids]


@register_dataset(name="reconstruction_replay")
class ReconstructionReplayDataset(DiffusionData):
    """Load saved physical reconstruction artifacts as reference truth for a new inference.

    The current final per-sample ``*.npy`` artifacts already include the fitted source and
    lens-light amplitudes. Replay therefore treats them as amplitude-scaled physical maps
    and synthetic measurement generation must use unit ground-truth amplitudes.
    """

    is_reconstruction_replay_dataset = True
    has_ground_truth = True
    noise_err_is_variance = False

    def __init__(
        self,
        reference_root: str,
        *,
        reference_origin: str,
        reference_format: str = "auto",
        reference_experiment_name: Optional[str] = None,
        reference_run_id: int = 0,
        reference_sampler_mode: str = "auto",
        reference_state: str = "canonical",
        reference_sample_indices=None,
        reference_batch_policy: str = "selected",
        reference_channel_axis: str = "first",
        artifact_convention: str = "amplitude_scaled_physical",
        bands=None,
        image_paths=None,
        noise_paths=None,
        mask_paths=None,
        pixel_mask_paths=None,
        pixel_mask_semantics: str = "invalid_is_nonzero",
        calibration_pixel_mask_paths=None,
        calibration_pixel_mask_semantics: str = "invalid_is_nonzero",
        replay_validity_mode: str = "reference",
        image_channel_axis: str = "first",
        noise_channel_axis: str = "first",
        mask_channel_axis: str = "first",
        resize_to: Optional[Tuple[int, int]] = None,
        pixel_scale_arcsec: Optional[float] = None,
        spatial_crop=None,
        noise_kind: str = "std",
        default_sigma: float = 0.01,
        noise_mode: str = "resample",
        replay_noise_model: str = "reference_fixed",
        noise_seed: Optional[int] = None,
        noise_realization_policy: str = "auto",
        noise_sigma_scale: float = 1.0,
        center_mode: str = "image_center",
        center_yx: Optional[Tuple[float, float]] = None,
        center_search_radius_pixels: Optional[float] = None,
        source_redshift: Optional[float] = None,
        lens_redshift: Optional[float] = None,
        redshift: Optional[float] = None,
        load_lens_light: Union[bool, str] = True,
        psf_path: Optional[str] = None,
        **kwargs,
    ):
        if kwargs:
            raise ValueError(f"Unused ReconstructionReplayDataset data config keys: {sorted(kwargs)}")
        reference_origin_l = str(reference_origin).strip().lower()
        if reference_origin_l not in {"observation", "mock"}:
            raise ValueError("reconstruction replay reference_origin must be 'observation' or 'mock'.")
        self.reference_origin = reference_origin_l
        if str(artifact_convention).strip().lower() != "amplitude_scaled_physical":
            raise ValueError(
                "Reconstruction replay currently requires artifact_convention='amplitude_scaled_physical' "
                "because current final *.npy files already include fitted light amplitudes."
            )
        self.psf_path = psf_path
        self.bands = _normalize_bands(bands)
        self.num_bands = len(self.bands)
        self.reference_channel_axis = str(reference_channel_axis).lower()
        self.load_lens_light = load_lens_light
        light_enabled = load_lens_light not in (False, None, "false", "False", "absent")
        reference_batch_policy_l = str(reference_batch_policy).strip().lower()
        if reference_batch_policy_l not in {"selected", "repeat_single"}:
            raise ValueError(
                "reconstruction replay reference_batch_policy must be 'selected' or 'repeat_single'."
            )
        self.reference_batch_policy = reference_batch_policy_l

        reference_root_path = Path(str(reference_root))
        fmt = str(reference_format).strip().lower()
        if fmt not in {"auto", "bundle", "legacy_result"}:
            raise ValueError("reference_format must be auto, bundle, or legacy_result.")
        bundle_result = None
        if fmt in {"auto", "bundle"}:
            bundle_result = _resolve_bundle_replay_records(
                reference_root_path, reference_sample_indices, light_enabled
            )
            if fmt == "bundle" and bundle_result is None:
                raise FileNotFoundError(f"No replay manifest found under {reference_root_path}.")
        if bundle_result is not None:
            resolved_root, records = bundle_result
            format_used = "bundle"
        else:
            resolved_root, records = _resolve_legacy_replay_records(
                reference_root=reference_root_path,
                experiment_name=reference_experiment_name,
                run_id=int(reference_run_id),
                sampler_mode=reference_sampler_mode,
                state=reference_state,
                sample_indices=reference_sample_indices,
                load_lens_light=light_enabled,
            )
            format_used = "legacy_result"

        reference_amplitude_path = None
        if format_used == "legacy_result":
            (
                reference_source_amplitudes,
                reference_lens_light_amplitudes,
                reference_amplitude_path,
            ) = _load_legacy_replay_reference_amplitudes(
                Path(resolved_root),
                records=records,
                run_id=int(reference_run_id),
                num_bands=self.num_bands,
                load_lens_light=light_enabled,
            )
            if reference_source_amplitudes is not None:
                for record, value in zip(records, reference_source_amplitudes):
                    record["reference_source_amplitude"] = value.reshape(-1).tolist()
            if reference_lens_light_amplitudes is not None:
                for record, value in zip(records, reference_lens_light_amplitudes):
                    record["reference_lens_light_amplitude"] = value.reshape(-1).tolist()
        else:
            source_values = [record.get("reference_source_amplitude") for record in records]
            lens_values = [record.get("reference_lens_light_amplitude") for record in records]
            if any(value is not None for value in source_values) and not all(value is not None for value in source_values):
                raise ValueError("Replay manifest must provide source_amplitude for every selected sample or none.")
            if any(value is not None for value in lens_values) and not all(value is not None for value in lens_values):
                raise ValueError("Replay manifest must provide lens_light_amplitude for every selected sample or none.")
            reference_source_amplitudes = (
                None
                if not source_values or source_values[0] is None
                else torch.stack([
                    _normalize_replay_reference_amplitude(
                        value, num_bands=self.num_bands, name="manifest source_amplitude"
                    )
                    for value in source_values
                ], dim=0)
            )
            reference_lens_light_amplitudes = (
                None
                if not lens_values or lens_values[0] is None
                else torch.stack([
                    _normalize_replay_reference_amplitude(
                        value, num_bands=self.num_bands, name="manifest lens_light_amplitude"
                    )
                    for value in lens_values
                ], dim=0)
            )

        sources = []
        convergences = []
        lens_lights = []
        record_meta = []
        for record in records:
            source = _replay_array_to_chw(
                record["source_path"], scalar=False, channel_axis=self.reference_channel_axis
            )
            convergence = _replay_array_to_chw(record["convergence_path"], scalar=True)
            lens_light = None
            if light_enabled:
                lens_light = _replay_array_to_chw(
                    record["lens_light_path"], scalar=False, channel_axis=self.reference_channel_axis
                )
            if source.shape[0] != self.num_bands:
                raise ValueError(
                    f"Replay source channels C={source.shape[0]} do not match bands={self.bands}: {record['source_path']}"
                )
            if lens_light is not None and lens_light.shape[0] != self.num_bands:
                raise ValueError(
                    f"Replay lens-light channels C={lens_light.shape[0]} do not match bands={self.bands}: {record['lens_light_path']}"
                )
            sources.append(source)
            convergences.append(convergence)
            if light_enabled:
                lens_lights.append(lens_light)
            record_meta.append(
                {
                    "sample_id": int(record["sample_id"]),
                    "source_path": str(record["source_path"]),
                    "convergence_path": str(record["convergence_path"]),
                    "lens_light_path": None if record["lens_light_path"] is None else str(record["lens_light_path"]),
                    "sampler_mode": record["sampler_mode"],
                    "state": record["state"],
                    "reference_source_amplitude": record.get("reference_source_amplitude"),
                    "reference_lens_light_amplitude": record.get("reference_lens_light_amplitude"),
                }
            )
        source_shapes = {tuple(t.shape) for t in sources}
        convergence_shapes = {tuple(t.shape) for t in convergences}
        lens_shapes = {tuple(t.shape) for t in lens_lights}
        if len(source_shapes) != 1 or len(convergence_shapes) != 1 or (light_enabled and len(lens_shapes) != 1):
            raise ValueError(
                f"Replay reference samples must have consistent shapes; source={source_shapes}, "
                f"convergence={convergence_shapes}, lens_light={lens_shapes}."
            )
        self.source_data = torch.stack(sources, dim=0)
        self.convergence_data = torch.stack(convergences, dim=0)
        self.lens_light_data = torch.stack(lens_lights, dim=0) if light_enabled else None
        self.sample_ids = [int(item["sample_id"]) for item in record_meta]
        self.reference_source_amplitudes = reference_source_amplitudes
        self.reference_lens_light_amplitudes = reference_lens_light_amplitudes
        if self.reference_batch_policy == "repeat_single" and len(self.sample_ids) != 1:
            raise ValueError(
                "reference_batch_policy='repeat_single' requires exactly one resolved reference sample; "
                f"resolved sample_ids={self.sample_ids}. Set reference_sample_indices to one sample ID."
            )

        if pixel_mask_paths is not None and mask_paths is not None:
            raise ValueError(
                "Configure only one reconstruction-replay mask interface: pixel_mask_paths "
                "or legacy mask_paths."
            )
        legacy_mask_interface = pixel_mask_paths is None and mask_paths is not None
        resolved_mask_paths = mask_paths if legacy_mask_interface else pixel_mask_paths
        resolved_mask_semantics = (
            "valid_is_nonzero" if legacy_mask_interface else str(pixel_mask_semantics)
        )
        calibration_mask_semantics = str(calibration_pixel_mask_semantics)

        image_t = None if image_paths is None else _read_multiband_maps(
            image_paths, self.bands, allow_nonfinite=True, channel_axis=image_channel_axis
        )
        noise_t = None if noise_paths is None else _read_multiband_maps(
            noise_paths, self.bands, allow_nonfinite=True, channel_axis=noise_channel_axis
        )
        mask_t = None if resolved_mask_paths is None else _read_multiband_maps(
            resolved_mask_paths, self.bands, allow_nonfinite=False, channel_axis=mask_channel_axis
        )
        calibration_mask_t = (
            None
            if calibration_pixel_mask_paths is None
            else _read_multiband_maps(
                calibration_pixel_mask_paths,
                self.bands,
                allow_nonfinite=False,
                channel_axis=mask_channel_axis,
            )
        )
        if image_t is None and noise_t is None and mask_t is None and calibration_mask_t is None:
            raise ValueError(
                "Reconstruction replay requires at least one of image_paths, noise_paths, "
                "pixel_mask_paths, calibration_pixel_mask_paths, or legacy mask_paths "
                "to define the measurement grid."
            )
        reference_measurement = (
            image_t
            if image_t is not None
            else noise_t
            if noise_t is not None
            else mask_t
            if mask_t is not None
            else calibration_mask_t
        )
        crop_mode = "none"
        if spatial_crop is not None:
            if hasattr(spatial_crop, "get"):
                crop_mode = str(spatial_crop.get("mode", "none")).strip().lower()
            else:
                crop_mode = str(dict(spatial_crop).get("mode", "none")).strip().lower()
        if resize_to is not None and crop_mode != "none":
            raise ValueError("Configure either resize_to or spatial_crop for reconstruction replay, not both.")
        if crop_mode != "none" and pixel_scale_arcsec is None:
            raise ValueError("reconstruction replay data.pixel_scale_arcsec is required when spatial_crop is enabled.")

        if resize_to is not None:
            resize_to = tuple(map(int, resize_to))
            if image_t is not None:
                image_t = F.interpolate(image_t[None].float(), size=resize_to, mode="bilinear", align_corners=False)[0]
            if noise_t is not None:
                noise_t = F.interpolate(noise_t[None].float(), size=resize_to, mode="bilinear", align_corners=False)[0]
            if mask_t is not None:
                mask_t = F.interpolate(mask_t[None].float(), size=resize_to, mode="nearest")[0]
            if calibration_mask_t is not None:
                calibration_mask_t = F.interpolate(
                    calibration_mask_t[None].float(), size=resize_to, mode="nearest"
                )[0]
            reference_measurement = (
                image_t
                if image_t is not None
                else noise_t
                if noise_t is not None
                else mask_t
                if mask_t is not None
                else calibration_mask_t
            )
        C, h, w = reference_measurement.shape
        if C != self.num_bands:
            raise ValueError(f"Replay measurement channels C={C} do not match bands={self.bands}.")
        for name, tensor in (
            ("image", image_t),
            ("noise", noise_t),
            ("mask", mask_t),
            ("calibration_mask", calibration_mask_t),
        ):
            if tensor is not None and tuple(tensor.shape) != (C, h, w):
                if name in {"mask", "calibration_mask"} and tensor.shape[0] == 1:
                    expanded = tensor.expand(C, h, w).clone()
                    if name == "mask":
                        mask_t = expanded
                    else:
                        calibration_mask_t = expanded
                else:
                    raise ValueError(f"Replay {name} map shape {tuple(tensor.shape)} does not match {(C, h, w)}.")

        replay_validity_measurement = (
            image_t
            if image_t is not None
            else torch.zeros((C, h, w), dtype=torch.float32)
        )
        replay_reference_validity = resolve_observation_validity(
            replay_validity_measurement,
            noise_raw=noise_t,
            noise_kind=noise_kind,
            default_sigma=default_sigma,
            external_mask=mask_t,
            external_mask_semantics=resolved_mask_semantics,
        )
        calibration_validity = resolve_observation_validity(
            replay_validity_measurement,
            noise_raw=noise_t,
            noise_kind=noise_kind,
            default_sigma=default_sigma,
            external_mask=(calibration_mask_t if calibration_mask_t is not None else mask_t),
            external_mask_semantics=(
                calibration_mask_semantics
                if calibration_mask_t is not None
                else resolved_mask_semantics
            ),
        )
        replay_validity_mode_l = str(replay_validity_mode).strip().lower()
        if replay_validity_mode_l not in {"reference", "rendered_full"}:
            raise ValueError(
                "reconstruction replay replay_validity_mode must be 'reference' or "
                f"'rendered_full', got {replay_validity_mode!r}."
            )
        valid_mask = (
            replay_reference_validity.valid_pixel_mask
            if replay_validity_mode_l == "reference"
            else torch.ones_like(replay_reference_validity.valid_pixel_mask, dtype=torch.bool)
        )
        calibration_valid_mask = calibration_validity.valid_pixel_mask
        sigma_obs = calibration_validity.sigma
        noise_kind_used = calibration_validity.diagnostics["noise_kind_in"]
        self.sigma_obs = sigma_obs
        self.valid_pixel_mask = valid_mask.bool()
        self.calibration_valid_pixel_mask = calibration_valid_mask.bool()
        self.eval_mask = valid_mask.float()
        self.replay_validity_mode = replay_validity_mode_l

        replay_noise_model_l = str(replay_noise_model).strip().lower()
        from utils.replay_noise import (
            EMPIRICAL_SIGNAL_GAUSSIAN,
            REFERENCE_FIXED,
            REPLAY_NOISE_MODELS,
            calibrate_empirical_signal_gaussian,
        )
        if replay_noise_model_l not in REPLAY_NOISE_MODELS:
            raise ValueError(
                "reconstruction replay replay_noise_model must be one of "
                f"{sorted(REPLAY_NOISE_MODELS)}, got {replay_noise_model!r}."
            )
        self.replay_noise_model = replay_noise_model_l
        if self.replay_validity_mode == "rendered_full" and self.replay_noise_model != EMPIRICAL_SIGNAL_GAUSSIAN:
            raise ValueError(
                "replay_validity_mode='rendered_full' requires "
                "replay_noise_model='empirical_signal_gaussian' so every replay pixel "
                "receives a newly generated finite sigma."
            )
        if self.replay_noise_model == REFERENCE_FIXED:
            # A reference-fixed replay keeps the likelihood-side reference
            # sigma map. Calibration validity is independent and must not
            # replace sigma values selected by the replay pixel mask.
            sigma_obs = replay_reference_validity.sigma
            self.sigma_obs = sigma_obs
        self.replay_noise_calibration = None
        if self.replay_noise_model == EMPIRICAL_SIGNAL_GAUSSIAN:
            if self.reference_origin != "observation":
                raise ValueError(
                    "replay_noise_model='empirical_signal_gaussian' currently requires "
                    "reference_origin='observation'."
                )
            if image_t is None or noise_t is None:
                raise ValueError(
                    "replay_noise_model='empirical_signal_gaussian' requires both image_paths "
                    "and noise_paths for observation/noise calibration."
                )
            self.replay_noise_calibration = calibrate_empirical_signal_gaussian(
                image_t,
                calibration_validity.sigma,
                calibration_valid_mask,
            )
        elif self.replay_noise_model != REFERENCE_FIXED:
            raise AssertionError(f"Unhandled replay noise model {self.replay_noise_model!r}")

        center_mode_l = str(center_mode).strip().lower()
        center_source = "explicit_center_yx" if center_yx is not None else center_mode_l
        center_search_radius_pixels = _normalize_center_search_radius_pixels(
            center_search_radius_pixels,
            center_mode=center_mode_l,
            center_yx=center_yx,
            context="reconstruction replay data",
        )
        center_search_anchor_yx = None
        global_brightest_valid_yx = None
        if center_yx is not None:
            center_yx_pixel = (float(center_yx[0]), float(center_yx[1]))
        else:
            if center_mode_l == "image_center":
                center_yx_pixel = ((h - 1) / 2.0, (w - 1) / 2.0)
            elif center_mode_l == "brightest":
                if image_t is None:
                    raise ValueError("center_mode='brightest' requires image_paths in reconstruction replay mode.")
                image_for_center = torch.where(
                    calibration_valid_mask.any(dim=0),
                    torch.nan_to_num(image_t, nan=-float("inf")).sum(dim=0),
                    torch.full((h, w), -float("inf")),
                )
                center_values = image_for_center.cpu().numpy()
                global_brightest_valid_yx = _brightest_pixel_yx(center_values)
                if center_search_radius_pixels is None:
                    center_yx_pixel = global_brightest_valid_yx
                else:
                    center_search_anchor_yx = ((h - 1) / 2.0, (w - 1) / 2.0)
                    center_yx_pixel = _brightest_pixel_yx(
                        center_values,
                        search_center_yx=center_search_anchor_yx,
                        search_radius_pixels=center_search_radius_pixels,
                    )
            else:
                raise ValueError(f"Unknown replay center_mode={center_mode!r}")

        self.native_center_yx_pixel = (float(center_yx_pixel[0]), float(center_yx_pixel[1]))
        self.native_global_brightest_valid_yx_pixel = (
            None
            if global_brightest_valid_yx is None
            else (float(global_brightest_valid_yx[0]), float(global_brightest_valid_yx[1]))
        )
        self.observation_spatial_context = None
        if pixel_scale_arcsec is not None or crop_mode != "none":
            if pixel_scale_arcsec is None:
                raise ValueError("reconstruction replay data.pixel_scale_arcsec is required for spatial geometry.")
            self.observation_spatial_context = resolve_observation_spatial_context(
                shape_hw=(h, w),
                pixel_scale_arcsec=float(pixel_scale_arcsec),
                center_yx=center_yx_pixel,
                spatial_crop=spatial_crop,
            )
            if image_t is not None:
                image_t = apply_observation_spatial_crop(image_t, self.observation_spatial_context)
            sigma_obs = apply_observation_spatial_crop(sigma_obs, self.observation_spatial_context)
            valid_mask = apply_observation_spatial_crop(valid_mask, self.observation_spatial_context)
            calibration_valid_mask = apply_observation_spatial_crop(
                calibration_valid_mask, self.observation_spatial_context
            )
            self.sigma_obs = sigma_obs
            self.valid_pixel_mask = valid_mask.bool()
            self.calibration_valid_pixel_mask = calibration_valid_mask.bool()
            self.eval_mask = valid_mask.float()
            center_yx_pixel = (
                self.observation_spatial_context.cropped_center_y,
                self.observation_spatial_context.cropped_center_x,
            )
            C, h, w = sigma_obs.shape

        if source_redshift is None and redshift is not None:
            source_redshift = redshift
        if lens_redshift is None and redshift is not None:
            lens_redshift = redshift
        self.source_redshift = None if source_redshift is None else torch.tensor([float(source_redshift)], dtype=torch.float32)
        self.lens_redshift = None if lens_redshift is None else torch.tensor([float(lens_redshift)], dtype=torch.float32)
        noise_mode_l = str(noise_mode).strip().lower()
        if noise_mode_l not in {"resample", "none"}:
            raise ValueError("reconstruction replay noise_mode must be 'resample' or 'none'.")
        self.noise_mode = noise_mode_l
        self.noise_seed = None if noise_seed is None else int(noise_seed)
        noise_sigma_scale_f = float(noise_sigma_scale)
        if not math.isfinite(noise_sigma_scale_f) or noise_sigma_scale_f <= 0.0:
            raise ValueError(
                "reconstruction replay noise_sigma_scale must be finite and > 0; "
                f"got {noise_sigma_scale!r}."
            )
        self.noise_sigma_scale = noise_sigma_scale_f
        noise_realization_policy_l = str(noise_realization_policy).strip().lower()
        if noise_realization_policy_l not in {"auto", "legacy_batch", "per_replica", "shared"}:
            raise ValueError(
                "reconstruction replay noise_realization_policy must be auto, legacy_batch, "
                "per_replica, or shared."
            )
        if noise_realization_policy_l == "auto":
            noise_realization_policy_l = (
                "per_replica" if self.reference_batch_policy == "repeat_single" else "legacy_batch"
            )
        self.noise_realization_policy = noise_realization_policy_l
        self.meta = {
            "reference_format": format_used,
            "reference_origin": self.reference_origin,
            "reference_root": str(resolved_root),
            "reference_experiment_name": reference_experiment_name,
            "reference_run_id": int(reference_run_id),
            "reference_batch_policy": self.reference_batch_policy,
            "resolved_reference_sample_ids": list(self.sample_ids),
            "resolved_reference_sample_count": int(len(self.sample_ids)),
            "artifact_convention": "amplitude_scaled_physical",
            "generation_amplitudes": {"source": 1.0, "lens_light": 1.0 if light_enabled else 0.0},
            "reference_amplitude_path": None if reference_amplitude_path is None else str(reference_amplitude_path),
            "reference_amplitudes_available": {
                "source": reference_source_amplitudes is not None,
                "lens_light": reference_lens_light_amplitudes is not None,
            },
            "records": record_meta,
            "bands": list(self.bands),
            "image_paths": image_paths,
            "noise_paths": noise_paths,
            "pixel_mask_paths": resolved_mask_paths,
            "pixel_mask_semantics": (
                resolved_mask_semantics if resolved_mask_paths is not None else None
            ),
            "calibration_pixel_mask_paths": calibration_pixel_mask_paths,
            "calibration_pixel_mask_semantics": (
                calibration_mask_semantics
                if calibration_pixel_mask_paths is not None
                else None
            ),
            "replay_validity_mode": self.replay_validity_mode,
            "legacy_mask_paths_used": bool(legacy_mask_interface),
            "mask_paths": mask_paths,
            "noise_kind_in": noise_kind_used,
            "valid_pixel_count": int(valid_mask.sum().item()),
            "invalid_pixel_count": int((~valid_mask).sum().item()),
            "valid_pixel_fraction": float(valid_mask.float().mean().item()),
            "validity_diagnostics": dict(replay_reference_validity.diagnostics),
            "calibration_valid_pixel_count": int(calibration_valid_mask.sum().item()),
            "calibration_invalid_pixel_count": int((~calibration_valid_mask).sum().item()),
            "calibration_valid_pixel_fraction": float(calibration_valid_mask.float().mean().item()),
            "calibration_validity_diagnostics": dict(calibration_validity.diagnostics),
            "noise_mode": self.noise_mode,
            "replay_noise_model": self.replay_noise_model,
            "replay_noise_calibration": (
                None
                if self.replay_noise_calibration is None
                else self.replay_noise_calibration.to_metadata()
            ),
            "noise_seed": self.noise_seed,
            "noise_realization_policy": self.noise_realization_policy,
            "noise_sigma_scale": self.noise_sigma_scale,
            "center_mode": str(center_mode),
            "center_source": center_source,
            "center_search_radius_pixels": center_search_radius_pixels,
            "center_search_anchor": "image_center" if center_search_anchor_yx is not None else None,
            "center_search_anchor_yx_pixel": center_search_anchor_yx,
            "global_brightest_valid_yx_pixel": self.native_global_brightest_valid_yx_pixel,
            "native_center_yx_pixel": self.native_center_yx_pixel,
            "center_yx_pixel": center_yx_pixel,
            "spatial_crop": (
                None
                if self.observation_spatial_context is None
                else self.observation_spatial_context.to_dict()
            ),
            "measurement_shape_chw": (int(C), int(h), int(w)),
            "source_redshift": None if source_redshift is None else float(source_redshift),
            "lens_redshift": None if lens_redshift is None else float(lens_redshift),
            "has_ground_truth": True,
            "reference_kind": "reconstruction_reference",
        }

    def __len__(self):
        return int(self.source_data.shape[0])

    def get_shape(self):
        return tuple(self.source_data.shape[1:])

    def __getitem__(self, idx):
        idx = int(idx)
        return (
            self.source_data[idx].clone(),
            self.convergence_data[idx].clone(),
            None if self.lens_light_data is None else self.lens_light_data[idx].clone(),
            None if self.source_redshift is None else self.source_redshift.clone(),
            None if self.lens_redshift is None else self.lens_redshift.clone(),
        )

    def _block_reference_indices(self, start: int, count: int):
        start = int(start)
        count = int(count)
        if start < 0 or count < 1:
            raise IndexError(
                "Replay block requires start >= 0 and count >= 1, "
                f"got start={start}, count={count}."
            )
        if self.reference_batch_policy == "repeat_single":
            return [0] * count, list(range(start, start + count))
        if start + count > len(self):
            raise IndexError(
                f"Replay block [{start}:{start + count}) exceeds {len(self)} resolved reference samples."
            )
        return list(range(start, start + count)), list(range(start, start + count))

    @staticmethod
    def _index_block(tensor, reference_indices):
        if tensor is None:
            return None
        index = torch.as_tensor(reference_indices, dtype=torch.long, device=tensor.device)
        return tensor.index_select(0, index).clone()

    def get_block(self, start: int, count: int, sigma: float = 0.0):
        if sigma:
            raise ValueError("ReconstructionReplayDataset.get_block does not add latent noise.")
        reference_indices, _ = self._block_reference_indices(start, count)
        source = self._index_block(self.source_data, reference_indices)
        convergence = self._index_block(self.convergence_data, reference_indices)
        lens_light = self._index_block(self.lens_light_data, reference_indices)
        source_redshift = None if self.source_redshift is None else self.source_redshift.unsqueeze(0).repeat(count, 1)
        lens_redshift = None if self.lens_redshift is None else self.lens_redshift.unsqueeze(0).repeat(count, 1)
        return source, convergence, lens_light, source_redshift, lens_redshift

    def get_reference_amplitude_block(self, start: int, count: int):
        reference_indices, _ = self._block_reference_indices(start, count)
        return (
            self._index_block(self.reference_source_amplitudes, reference_indices),
            self._index_block(self.reference_lens_light_amplitudes, reference_indices),
        )

    def get_replay_block(self, start: int, count: int):
        reference_indices, replay_instance_ids = self._block_reference_indices(start, count)
        source, convergence, lens_light, source_redshift, lens_redshift = self.get_block(start, count)
        # Return the unscaled reference sigma. Replay preparation owns the final
        # measurement sigma because signal-dependent modes require the rendered
        # clean control/injected measurement before sigma can be constructed.
        sigma = self.sigma_obs.unsqueeze(0).repeat(count, 1, 1, 1)
        eval_mask = self.valid_pixel_mask.unsqueeze(0).repeat(count, 1, 1, 1)
        meta = dict(self.meta)
        reference_sample_ids = [self.sample_ids[index] for index in reference_indices]
        reference_run_id = int(self.meta["reference_run_id"])
        replay_sample_ids = []
        for sample_id, replay_instance_id in zip(reference_sample_ids, replay_instance_ids):
            if self.reference_batch_policy == "repeat_single":
                replay_sample_ids.append(
                    f"run{reference_run_id:03d}_sample{int(sample_id):03d}_rep{int(replay_instance_id):04d}"
                )
            else:
                replay_sample_ids.append(
                    f"run{reference_run_id:03d}_sample{int(sample_id):03d}"
                )
        meta["selected_sample_ids"] = reference_sample_ids
        meta["reference_sample_ids_by_instance"] = reference_sample_ids
        meta["replay_instance_ids"] = replay_instance_ids
        meta["replay_sample_ids"] = replay_sample_ids
        meta["replay_instance_count"] = int(count)
        meta["repeated_reference"] = bool(self.reference_batch_policy == "repeat_single")
        meta["noise_realization_policy"] = self.noise_realization_policy
        return source, convergence, lens_light, sigma, eval_mask, source_redshift, lens_redshift, meta
