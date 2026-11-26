import torch
import torch.nn as nn
import numpy as np

_VALID_GRADIENT_STORAGE_MODES = frozenset({"off", "summary", "full"})
_GRADIENT_SUMMARY_STATS = ("rms", "mean_abs", "max_abs")


def _normalize_gradient_storage_mode(mode):
    mode = str(mode if mode is not None else "full").strip().lower()
    if mode not in _VALID_GRADIENT_STORAGE_MODES:
        raise ValueError(
            f"trajectory gradient storage mode must be one of "
            f"{sorted(_VALID_GRADIENT_STORAGE_MODES)}, got {mode!r}"
        )
    return mode


class Trajectory(nn.Module):
    """
    Records per-step tensors (e.g., xt/x0hat/x0y) and per-step values
    (e.g., sigma, per-image metric vectors like PSNR/SSIM).

    After compile():
      - tensor_data[name] -> [T, ...]  (time stacked)
      - value_data[name]  -> [T, ...]  (time stacked if shapes agree; else list)
    """
    def __init__(self, *, gradient_storage_mode="full", gradient_outer_sampling="all"):
        super().__init__()
        self.tensor_data = {}  # name -> list[Tensor_on_CPU]  (one per time step)
        self.value_data  = {}  # name -> list[Any]            (one per time step)
        # Static, run-level diagnostic context. Unlike tensor_data/value_data,
        # these entries are written once and are not indexed by trajectory time.
        self.static_data = {}  # name -> CPU tensor / scalar / small metadata value
        self._compile = False
        self.gradient_storage_mode = _normalize_gradient_storage_mode(gradient_storage_mode)
        if str(gradient_outer_sampling).strip().lower() != "all":
            raise ValueError("only trajectory gradient outer_sampling='all' is currently supported")
        self.gradient_outer_sampling = "all"
        self.static_data["trajectory_schema_version"] = 2
        self.static_data["gradient_storage_mode"] = self.gradient_storage_mode
        self.static_data["gradient_outer_sampling"] = self.gradient_outer_sampling

    # ---------- writers ----------
    def add_tensor(self, name, tensor):
        if name in self.value_data:
            raise ValueError(
                f"trajectory key {name!r} is already owned by value_data; "
                "a trajectory series must have exactly one storage class"
            )
        if name not in self.tensor_data:
            self.tensor_data[name] = []
        self.tensor_data[name].append(tensor.detach().cpu())

    def add_value(self, name, value):
        if name in self.tensor_data:
            raise ValueError(
                f"trajectory key {name!r} is already owned by tensor_data; "
                "a trajectory series must have exactly one storage class"
            )
        if name not in self.value_data:
            self.value_data[name] = []
        # Coerce scalar tensors to Python numbers early
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            value = value.item()
        self.value_data[name].append(value)

    def add_static_tensor(self, name, tensor):
        """Store one run/batch-level tensor without a trajectory-time axis."""
        if name in self.static_data:
            raise ValueError(f"static trajectory key already exists: {name}")
        if tensor is None or not torch.is_tensor(tensor):
            raise TypeError(f"static trajectory tensor {name!r} must be a torch.Tensor")
        self.static_data[name] = tensor.detach().cpu()

    def add_static_value(self, name, value):
        """Store one small run/batch-level metadata value."""
        if name in self.static_data:
            raise ValueError(f"static trajectory key already exists: {name}")
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise TypeError(
                    f"static trajectory value {name!r} is tensor-valued; "
                    "use add_static_tensor instead"
                )
            value = value.detach().cpu().item()
        if isinstance(value, np.generic):
            value = value.item()
        self.static_data[name] = value

    def add_static_context(self, context):
        """Add a validated static context mapping to the trajectory."""
        if context is None:
            return
        if not isinstance(context, dict):
            raise TypeError("trajectory static context must be a dict")
        for name, value in context.items():
            if torch.is_tensor(value):
                self.add_static_tensor(name, value)
            else:
                self.add_static_value(name, value)

    def add_daps_outer_context(
        self,
        *,
        sigma_source,
        sigma_convergence,
        sigma_lens_light=None,
        outer_iter,
        outer_fraction,
    ):
        """Record compact DAPS outer-step coordinates for offline analysis."""
        for name, value in (
            ("sigma_source", sigma_source),
            ("sigma_convergence", sigma_convergence),
            ("sigma_lens_light", sigma_lens_light),
            ("outer_iter", outer_iter),
            ("outer_fraction", outer_fraction),
        ):
            if value is not None:
                self.add_value(name, float(value))

    def add_inactive_mcmc_diagnostics(self, var_name, reference_state):
        """Record one explicit zero-update frame for a skipped MCMC variable.

        Frozen variables are absent from the MCMC ``which`` list, so the MCMC
        sampler has no gradient frame to record for them.  Their applied update
        is nevertheless exactly zero.  Recording that zero preserves trajectory
        time alignment without repeating a stale nonzero gradient.
        """
        if reference_state is None or not torch.is_tensor(reference_state):
            raise ValueError(
                f"Cannot record inactive MCMC diagnostics for {var_name!r} "
                "without a tensor reference state"
            )
        zero = torch.zeros_like(reference_state)
        zero_loss = torch.zeros(
            reference_state.shape[0],
            dtype=reference_state.dtype,
            device=reference_state.device,
        )
        self.add_mcmc_gradient_pair(var_name, zero, zero)
        self.add_value(f"{var_name}_loss", zero_loss)

    def _gradient_summary(self, tensor):
        if tensor is None or not torch.is_tensor(tensor):
            raise TypeError("trajectory gradient summary requires a torch.Tensor")
        if tensor.ndim < 2:
            raise ValueError(
                "trajectory gradient summary requires at least batch and channel/spatial dimensions, "
                f"got shape {tuple(tensor.shape)}"
            )
        grad = tensor.detach()
        if grad.ndim == 2:
            reduce_dims = (1,)
        else:
            reduce_dims = tuple(range(2, grad.ndim))
        grad_f = grad.float()
        mean_sq = torch.mean(grad_f * grad_f, dim=reduce_dims)
        return {
            "rms": torch.sqrt(mean_sq),
            "mean_abs": torch.mean(torch.abs(grad_f), dim=reduce_dims),
            "max_abs": torch.amax(torch.abs(grad_f), dim=reduce_dims),
        }

    def add_mcmc_gradient_summary(self, name, tensor):
        """Store compact per-frame gradient statistics without spatial maps."""
        summary = self._gradient_summary(tensor)
        for stat in _GRADIENT_SUMMARY_STATS:
            self.add_value(f"{name}_{stat}", summary[stat])

    def add_mcmc_gradient_pair(self, var_name, grad_first, grad_last):
        """Record first/last MCMC gradients according to the trajectory mode.

        ``full`` preserves the historical dense tensor keys.  ``summary`` stores
        numerically explicit compact keys under different names so downstream
        image renderers never mistake summaries for spatial maps.  ``off`` keeps
        the ordinary state/scalar trajectory but omits gradient representation.
        """
        if self.gradient_storage_mode == "off":
            return
        if self.gradient_storage_mode == "summary":
            self.add_mcmc_gradient_summary(f"{var_name}_grad_f", grad_first)
            self.add_mcmc_gradient_summary(f"{var_name}_grad_l", grad_last)
            return
        self.add_tensor(f"{var_name}_grad_f", grad_first)
        self.add_tensor(f"{var_name}_grad_l", grad_last)

    def validate_time_alignment(self, names, *, group_name="trajectory"):
        """Require every present named series to have the same frame count.

        This method works before or after ``compile()`` and is intended for
        production trajectory contracts such as the DAPS/PnP-DM full-forward,
        source-component, chi-square, and amplitude records.  Missing required
        names and mismatched lengths raise immediately at the recording step.
        """
        lengths = {}
        missing = []
        for name in names:
            if name in self.tensor_data:
                value = self.tensor_data[name]
            elif name in self.value_data:
                value = self.value_data[name]
            else:
                missing.append(name)
                continue
            if isinstance(value, list):
                lengths[name] = len(value)
            elif isinstance(value, torch.Tensor):
                lengths[name] = int(value.shape[0]) if value.ndim > 0 else 1
            else:
                try:
                    lengths[name] = len(value)
                except TypeError:
                    lengths[name] = 1
        if missing:
            raise ValueError(f"{group_name} is missing required series: {missing}")
        unique = sorted(set(lengths.values()))
        if len(unique) != 1:
            details = ", ".join(f"{name}={length}" for name, length in sorted(lengths.items()))
            raise ValueError(f"{group_name} frame-count mismatch: {details}")
        return unique[0]

    # ---------- compile ----------
    def compile(self):
        """
        Stack time dimension where possible.
        tensor_data[name] : list[Tensor] -> Tensor [T, ...]
        value_data[name]  : list[tensor/number] -> Tensor [T, ...] if shapes agree;
                            else a list of CPU tensors/values.
        """
        if self._compile:
            return self

        # tensors: straightforward stack along time
        for name, seq in list(self.tensor_data.items()):
            if not seq:
                continue
            shapes = [tuple(t.shape) for t in seq]
            if any(shape != shapes[0] for shape in shapes[1:]):
                raise ValueError(
                    f"trajectory tensor_data[{name}] shape mismatch across frames: {shapes}"
                )
            self.tensor_data[name] = torch.stack(
                [t.detach().cpu() for t in seq], dim=0
            )  # [T, ...]

        # values: handle numbers, scalar tensors, and vector tensors
        compiled_vals = {}
        for name, seq in self.value_data.items():
            if not seq:
                compiled_vals[name] = seq
                continue

            # Case 1: all tensors
            if all(isinstance(x, torch.Tensor) for x in seq):
                if all(x.numel() == 1 for x in seq):
                    # scalar tensors per step -> [T]
                    compiled_vals[name] = torch.tensor([float(x.item()) for x in seq], dtype=torch.float32)
                else:
                    # vector/matrix tensors per step, e.g. [B] metrics
                    try:
                        compiled_vals[name] = torch.stack([x.detach().cpu() for x in seq], dim=0)  # [T, ...]
                    except RuntimeError:
                        compiled_vals[name] = [x.detach().cpu() for x in seq]

            # Case 2: all numeric (ints/floats/numpy)
            elif all(isinstance(x, (int, float, np.number)) for x in seq):
                compiled_vals[name] = torch.tensor([float(x) for x in seq], dtype=torch.float32)

            # Case 3: mixed content (rare): try best-effort via numpy, else list
            else:
                def _to_arr(x):
                    if isinstance(x, torch.Tensor):
                        return x.detach().cpu().numpy()
                    return np.asarray(x)
                arrs = [_to_arr(x) for x in seq]
                try:
                    compiled_vals[name] = torch.as_tensor(np.stack(arrs, axis=0))
                except Exception:
                    # last resort: keep as list of CPU tensors/arrays
                    compiled_vals[name] = [torch.as_tensor(a) for a in arrs]

        self.value_data = compiled_vals
        self._compile = True
        return self

    # ---------- merge ----------
    @classmethod
    def merge(cls, trajs):
        """
        Merge a list of **compiled** trajectories that come from slicing the same run
        into batches. Assumes:
          - all entries have the same time length T,
          - shapes match except for the batch dimension (dim=1), which will be concatenated.

        Returns:
          A new compiled Trajectory with tensors/values concatenated along dim=1.
        """
        if not trajs:
            return cls()

        # Ensure all inputs are compiled
        for t in trajs:
            if not getattr(t, "_compile", False):
                raise ValueError("All trajectories must be compiled before merge().")

        merged = cls()
        merged._compile = True  # will populate with compiled tensors directly

        # --- merge tensor_data ---
        tensor_key_sets = [set(t.tensor_data.keys()) for t in trajs]
        if not all(keys == tensor_key_sets[0] for keys in tensor_key_sets[1:]):
            missing_extra = []
            reference = tensor_key_sets[0]
            for index, keys in enumerate(tensor_key_sets):
                missing_extra.append({
                    "slice": index,
                    "missing": sorted(reference - keys),
                    "extra": sorted(keys - reference),
                })
            raise ValueError(
                f"trajectory slices have inconsistent tensor_data schema: {missing_extra}"
            )
        tensor_keys = tensor_key_sets[0]
        for name in tensor_keys:
            parts = [t.tensor_data[name] for t in trajs]
            # Expect each part: Tensor [T, B_i, ...]  → concat along dim=1 (batch)
            if not all(isinstance(p, torch.Tensor) for p in parts):
                raise ValueError(f"tensor_data[{name}] must be tensors in all trajs to merge.")
            # Validate same time length T
            T0 = parts[0].shape[0]
            if not all(p.shape[0] == T0 for p in parts):
                raise ValueError(f"tensor_data[{name}] time dimension mismatch: {[p.shape for p in parts]}")
            try:
                merged.tensor_data[name] = torch.cat(parts, dim=1)
            except Exception as e:
                raise ValueError(f"Failed to merge tensor_data[{name}] along batch dim: {e}")

        # --- merge value_data ---
        value_key_sets = [set(t.value_data.keys()) for t in trajs]
        if not all(keys == value_key_sets[0] for keys in value_key_sets[1:]):
            missing_extra = []
            reference = value_key_sets[0]
            for index, keys in enumerate(value_key_sets):
                missing_extra.append({
                    "slice": index,
                    "missing": sorted(reference - keys),
                    "extra": sorted(keys - reference),
                })
            raise ValueError(
                f"trajectory slices have inconsistent value_data schema: {missing_extra}"
            )
        value_keys = value_key_sets[0]
        for name in value_keys:
            parts = [t.value_data[name] for t in trajs]
            # Three main cases:
            #  A) tensors [T, B_i, ...] -> concat dim=1
            #  B) 1D tensors [T] (e.g. sigma) -> they do NOT have batch dim; take the first (and validate equal)
            #  C) lists (shape-mismatch): concatenate lists elementwise if possible, else keep first
            if all(isinstance(p, torch.Tensor) for p in parts):
                # [T] or [T, ...]
                if parts[0].dim() >= 2:
                    # has a batch-like dimension -> concat along dim=1
                    T0 = parts[0].shape[0]
                    if not all(p.shape[0] == T0 for p in parts):
                        raise ValueError(f"value_data[{name}] time dimension mismatch: {[p.shape for p in parts]}")
                    try:
                        merged.value_data[name] = torch.cat(parts, dim=1)
                    except Exception as e:
                        raise ValueError(f"Failed to merge value_data[{name}] along batch dim: {e}")
                else:
                    # 1D [T] (e.g., sigma over time). Just keep the first, but validate equality.
                    if not all(torch.equal(parts[0], p) for p in parts[1:]):
                        # If they differ, stack as columns to preserve info
                        merged.value_data[name] = torch.stack(parts, dim=1)  # [T, num_parts]
                    else:
                        merged.value_data[name] = parts[0]
            elif all(isinstance(p, list) for p in parts):
                raise ValueError(
                    f"value_data[{name}] remained heterogeneous after compile(); "
                    "production trajectory batches require a mergeable tensor schema"
                )
            else:
                raise ValueError(
                    f"value_data[{name}] has mixed compiled types across trajectory slices: "
                    f"{[type(p).__name__ for p in parts]}"
                )

        # --- merge static_data ---
        # Static tensor context is batch-shaped [B,...] and concatenates along
        # dim=0. Scalar metadata must agree across slices. This keeps raw
        # trajectory analysis self-contained without repeating static masks and
        # geometry at every outer iteration.
        static_key_sets = [set(getattr(t, "static_data", {}).keys()) for t in trajs]
        if any(static_key_sets) and not all(keys == static_key_sets[0] for keys in static_key_sets[1:]):
            raise ValueError(
                "trajectory slices have inconsistent static_data keys: "
                f"{[sorted(keys) for keys in static_key_sets]}"
            )
        common_static_keys = static_key_sets[0] if static_key_sets else set()
        for name in common_static_keys:
            parts = [t.static_data[name] for t in trajs]
            if all(isinstance(p, torch.Tensor) for p in parts):
                if any(p.ndim == 0 for p in parts):
                    if not all(torch.equal(parts[0], p) for p in parts[1:]):
                        raise ValueError(f"static_data[{name}] scalar tensor mismatch across trajectory slices")
                    merged.static_data[name] = parts[0].detach().cpu()
                else:
                    shape_tail = tuple(parts[0].shape[1:])
                    if not all(tuple(p.shape[1:]) == shape_tail for p in parts):
                        raise ValueError(
                            f"static_data[{name}] shape mismatch across trajectory slices: "
                            f"{[tuple(p.shape) for p in parts]}"
                        )
                    merged.static_data[name] = torch.cat([p.detach().cpu() for p in parts], dim=0)
            else:
                if not all(p == parts[0] for p in parts[1:]):
                    raise ValueError(f"static_data[{name}] metadata mismatch across trajectory slices")
                merged.static_data[name] = parts[0]

        return merged

