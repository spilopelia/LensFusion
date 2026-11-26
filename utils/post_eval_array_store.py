"""Temporary file-backed population tensors for large mock post-evaluation.

This is a memory-layout adapter, not an alternative numerical implementation:
consumers receive ordinary CPU torch.Tensor objects backed by NumPy memmaps.
The caller owns a disposable work directory under the exclusive evaluation lock.
"""

from pathlib import Path
import numpy as np
import torch


class PostEvalArrayStore:
    def __init__(self, work_dir, *, enabled):
        self.directory = Path(work_dir)
        self.enabled = bool(enabled)
        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def _write_array(self, name, dtype, shape, sections):
        path = self.directory / (name + '.npy')
        view = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=tuple(shape))
        for where, tensor in sections:
            value = tensor.detach().cpu().numpy()
            view[where] = value
        view.flush()
        # Torch retains the writable mapping through the returned tensor.
        # Do not open the same scratch file a second time.
        return torch.from_numpy(view)

    def concatenate(self, name, pieces, axis):
        if not pieces:
            return None
        if not self.enabled:
            return torch.cat(pieces, dim=axis)
        shape = list(pieces[0].shape)
        shape[axis] = sum(int(p.shape[axis]) for p in pieces)
        cursor = 0
        sections = []
        for value in pieces:
            end = cursor + int(value.shape[axis])
            index = [slice(None)] * value.ndim
            index[axis] = slice(cursor, end)
            sections.append((tuple(index), value))
            cursor = end
        return self._write_array(name, pieces[0].detach().cpu().numpy().dtype, shape, sections)

    def reordered(self, name, value, order, axis):
        if value is None:
            return None
        if not self.enabled:
            return value.index_select(axis, torch.as_tensor(order, dtype=torch.int64))
        # Write ordered subsets; no full image-map index-select allocation.
        shape = list(value.shape)
        order = np.asarray(order, dtype=np.int64)
        def sections():
            for start in range(0, len(order), 100):
                stop = min(len(order), start + 100)
                index = [slice(None)] * value.ndim
                index[axis] = slice(start, stop)
                selected = value.index_select(axis, torch.as_tensor(order[start:stop], dtype=torch.int64))
                yield tuple(index), selected
        return self._write_array(name + '_sorted', value.detach().cpu().numpy().dtype, shape, sections())
