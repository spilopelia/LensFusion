"""Additional post-eval products, without changing the existing metric codec.

The legacy cache stores only numerical return values; report writers always run.
Endpoint images use a separate, versioned binary namespace, not JSON lists.
"""
from pathlib import Path
import ast
import fcntl
import hashlib
import inspect
import json
import os
import tempfile
import textwrap
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import torch

from utils.numerical_cache import NumericalCache, _identity, numerical_function_policy
from utils.mass_fit_cache import _bytes


def _arrays(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, dict):
        return {k: _arrays(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_arrays(v) for v in value)
    return value


def cpu_policy():
    return dict(torch=str(torch.__version__), numpy=np.__version__,
                cpu_capability=torch.backends.cpu.get_cpu_capability(),
                threads=torch.get_num_threads(), default_dtype=str(torch.get_default_dtype()),
                mkldnn=torch.backends.mkldnn.enabled,
                deterministic=torch.are_deterministic_algorithms_enabled())


def legacy_numerical_cache(directory):
    cache = NumericalCache(directory, owners=(
        'utils/lensing_quantities.py', 'utils/measurement_metrics.py'))
    cache.policy['legacy_call'] = numerical_function_policy(legacy_cached_call)
    cache.policy['execution'] = cpu_policy()
    return cache


def legacy_cached_call(cache, function, *args, tensor_device=None, **kwargs):
    """Cache pure CPU measurements, never exceptions or report paths."""
    if cache is None or (tensor_device is not None and torch.device(tensor_device).type != 'cpu'):
        return function(*args, **kwargs)
    # The legacy radial aggregator is a nested, pure NumPy function. Hash its
    # own AST rather than the surrounding plotting/writing function or closure.
    source = ast.dump(ast.parse(textwrap.dedent(inspect.getsource(function))),
                      include_attributes=False)
    inputs = _arrays((args, kwargs))

    def has_empty_array(value):
        if isinstance(value, np.ndarray):
            return value.size == 0
        if isinstance(value, dict):
            return any(has_empty_array(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return any(has_empty_array(v) for v in value)
        return False

    # The existing array identity codec cannot hash every zero-sized shape.
    # Preserve the original empty-cohort behaviour without changing that codec.
    if has_empty_array(inputs):
        return function(*args, **kwargs)
    result = cache.get_or_compute(function.__name__, inputs=inputs,
        settings={'function_sha256': hashlib.sha256(source.encode()).hexdigest()},
        compute=lambda: _arrays(function(*args, **kwargs)))
    if tensor_device is None:
        return result
    def restore(value):
        if isinstance(value, tuple):
            return tuple(restore(v) for v in value)
        return torch.from_numpy(value).to(tensor_device)
    return restore(result)


class DapsEndpointCache:
    """Exact-input CPU binary cache; incompatible versions occupy new keys.

    One entry contains only the two run-major measurement components. Atomic
    rename under a shard lock publishes both or neither. A matching-key corrupt
    entry is an explicit error, never silently overwritten.
    """
    SCHEMA_VERSION = 1

    def __init__(self, directory):
        self.directory = Path(directory)
        repo = Path(__file__).resolve().parents[1]
        # Conservative dependency boundary for forward modelling. No reporting
        # or plotting modules enter this identity.
        owners = sorted((repo/'forward_operator').glob('*.py')) + [
            repo/'utils/inference_endpoint.py', repo/'utils/numerical_cache.py',
            repo/'utils/mass_fit_cache.py']
        from utils.helpers import _forward_measurement_components_with_explicit_amplitudes
        self.policy = dict(schema=self.SCHEMA_VERSION, execution=cpu_policy(),
            cache_implementation=numerical_function_policy(DapsEndpointCache),
            explicit_forward=numerical_function_policy(_forward_measurement_components_with_explicit_amplitudes),
            owners={str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in owners})
        self.hits = self.misses = 0
        self.identity_seconds = self.lookup_seconds = self.compute_seconds = self.write_seconds = 0.0

    def get_or_compute(self, *, inputs, expected_shape, compute):
        started = perf_counter()
        identity = dict(policy=self.policy, inputs=_identity(_arrays(inputs)),
                        shape=list(expected_shape))
        identity = json.loads(_bytes(identity))
        digest = hashlib.sha256(_bytes(identity)).hexdigest()
        self.identity_seconds += perf_counter() - started
        shard = self.directory/digest[:2]
        shard.mkdir(parents=True, exist_ok=True)
        path = shard/(digest+'.npz')

        def validate(arrays):
            if set(arrays) != {'total', 'source'}:
                raise ValueError('Unexpected DAPS endpoint components')
            for value in arrays.values():
                if tuple(value.shape) != tuple(expected_shape) or value.dtype.kind != 'f':
                    raise ValueError('Invalid DAPS endpoint shape or dtype')

        with (shard/'.lock').open('a+b') as lock:
            started = perf_counter()
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                try:
                    with np.load(path, allow_pickle=False) as saved:
                        if set(saved.files) != {'metadata', 'total', 'source'}:
                            raise ValueError('Unexpected endpoint cache fields')
                        meta = json.loads(str(saved['metadata'].item()))
                        arrays = {key: saved[key] for key in ('total', 'source')}
                    validate(arrays)
                    if meta != dict(identity=identity, input_sha256=digest, payload=_identity(arrays)):
                        raise ValueError('Endpoint identity or payload checksum mismatch')
                except (ValueError, KeyError, TypeError, OSError, EOFError, BadZipFile) as exc:
                    raise ValueError(f'Invalid DAPS endpoint cache {path}; remove this entry and rerun: {exc}') from exc
                self.hits += 1
                self.lookup_seconds += perf_counter()-started
            else:
                self.lookup_seconds += perf_counter()-started
                started = perf_counter()
                result = compute()
                arrays = {key: _arrays(result[key]) for key in ('total', 'source')}
                validate(arrays)
                self.compute_seconds += perf_counter()-started
                started = perf_counter()
                meta = dict(identity=identity, input_sha256=digest, payload=_identity(arrays))
                pending = None
                try:
                    with tempfile.NamedTemporaryFile(dir=shard, prefix='.pending-', delete=False) as stream:
                        pending = Path(stream.name)
                        np.savez(stream, metadata=np.array(_bytes(meta).decode()), **arrays)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(pending, path)
                finally:
                    if pending is not None:
                        pending.unlink(missing_ok=True)
                self.misses += 1
                self.write_seconds += perf_counter()-started
        return {key: torch.from_numpy(value) for key, value in arrays.items()}

    def summary(self):
        return {key: getattr(self, key) for key in ('hits', 'misses', 'identity_seconds',
            'lookup_seconds', 'compute_seconds', 'write_seconds')}
