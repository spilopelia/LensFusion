"""Content-addressed numerical products, independent of selection and rendering.

Only numeric arrays, explicit dataclasses and JSON containers are accepted. No
pickle/import-by-name, timestamp identities or silent corruption recovery.
"""
from dataclasses import fields, is_dataclass
import ast
import inspect
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import scipy
import contourpy
import matplotlib

from utils.mass_fit_cache import _bytes, _json, _restore


def _pack(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('Object arrays cannot be cached')
        return {'kind': 'array', 'dtype': value.dtype.str, 'shape': list(value.shape),
                'value': _json(value.tolist())}
    if isinstance(value, np.generic):
        return _pack(value.item())
    if is_dataclass(value):
        return {'kind': 'dataclass', 'type': type(value).__name__,
                'value': {f.name: _pack(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise TypeError('Numerical cache requires string dictionary keys')
        return {'kind': 'dict', 'value': {k: _pack(v) for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return {'kind': 'tuple' if isinstance(value, tuple) else 'list', 'value': [_pack(v) for v in value]}
    if value is None or type(value) in (str, bool, int, float):
        return {'kind': 'scalar', 'value': _json(value)}
    raise TypeError(f'Unsupported numerical cache value: {type(value).__name__}')


def _unpack(node, types):
    kind, value = node['kind'], node['value']
    if kind == 'scalar':
        value = _restore(value)
        if value is not None and type(value) not in (str, bool, int, float):
            raise ValueError('Invalid cached scalar')
        return value
    if kind == 'array':
        dtype = np.dtype(node['dtype'])
        if dtype.hasobject:
            raise ValueError('Object arrays cannot be loaded')
        result = np.asarray(_restore(value), dtype=dtype).reshape(node['shape'])
        return result
    if kind == 'dataclass':
        cls = types[node['type']]
        if set(value) != {f.name for f in fields(cls)}:
            raise ValueError('Cached dataclass fields changed')
        return cls(**{k: _unpack(v, types) for k, v in value.items()})
    if kind == 'dict':
        return {k: _unpack(v, types) for k, v in value.items()}
    if kind in ('list', 'tuple'):
        result = [_unpack(v, types) for v in value]
        return tuple(result) if kind == 'tuple' else result
    raise ValueError(f'Unknown numerical payload kind: {kind}')


def _identity(value):
    """Hash array bytes without converting large input maps to JSON lists."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('Object arrays cannot identify numerical inputs')
        hasher = hashlib.sha256()
        if value.flags.c_contiguous:
            # Hash contiguous input without allocating another complete map.
            hasher.update(memoryview(value).cast('B'))
        else:
            # Equivalent to np.ascontiguousarray(value).tobytes(), but without
            # a full-sized temporary for strided run-major subarrays.
            iterator = np.nditer(value, flags=['external_loop', 'buffered'],
                                 op_flags=['readonly'], order='C', buffersize=1 << 18)
            for block in iterator:
                hasher.update(block.tobytes())
        return dict(array_sha256=hasher.hexdigest(),
                    shape=list(value.shape), dtype=value.dtype.str)
    if is_dataclass(value):
        return {f.name: _identity(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _identity(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_identity(v) for v in value]
    return _json(value)


class NumericalCache:
    """One cache namespace with explicit numerical source dependencies.

    Owners must include every helper used by the numerical calculation; plot
    owners must not be included. Exact inputs/settings and library versions are
    always part of identity. Failed/NaN measurements are valid stored results.
    """
    def __init__(self, directory, *, owners, types=()):
        self.directory = Path(directory)
        self.types = {cls.__name__: cls for cls in types}
        repo = Path(__file__).resolve().parents[1]
        self.policy = dict(schema=1, codec_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           numpy=np.__version__, scipy=scipy.__version__,
                           contourpy=contourpy.__version__, matplotlib=matplotlib.__version__,
                           owners={name: hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in owners})
        self.stages = {}

    def get_or_compute(self, stage, *, inputs, settings, compute):
        started = perf_counter()
        identity = dict(policy=self.policy, stage=stage, inputs=_identity(inputs), settings=_identity(settings))
        digest = hashlib.sha256(_bytes(identity)).hexdigest()
        shard = self.directory/digest[:2]
        shard.mkdir(parents=True, exist_ok=True)
        path = shard/(digest+'.json')
        stats = self.stages.setdefault(stage, dict(hits=0, misses=0, seconds=0.0))
        with (shard/'.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                try:
                    record = json.loads(path.read_bytes())
                    if record['identity'] != _json(identity) or record['input_sha256'] != digest:
                        raise ValueError('Identity mismatch')
                    if hashlib.sha256(_bytes(record['payload'])).hexdigest() != record['payload_sha256']:
                        raise ValueError('Payload checksum mismatch')
                    result = _unpack(record['payload'], self.types)
                except (ValueError, KeyError, TypeError, UnicodeError) as exc:
                    raise ValueError(f'Invalid numerical cache {path}; remove this entry and rerun: {exc}') from exc
                stats['hits'] += 1
            else:
                result = compute()
                payload = _pack(result)
                # Exercise the same schema on publication and reuse.
                _unpack(payload, self.types)
                record = dict(identity=_json(identity), input_sha256=digest, payload=payload,
                              payload_sha256=hashlib.sha256(_bytes(payload)).hexdigest())
                pending = None
                try:
                    with tempfile.NamedTemporaryFile(dir=shard, prefix='.pending-', delete=False) as stream:
                        pending = Path(stream.name)
                        stream.write(_bytes(record)); stream.flush(); os.fsync(stream.fileno())
                    os.replace(pending, path)
                finally:
                    if pending is not None:
                        pending.unlink(missing_ok=True)
                stats['misses'] += 1
        stats['seconds'] += perf_counter()-started
        return result

    def summary(self):
        return dict(directory=str(self.directory), stages=self.stages,
                    miss_policy='new exact input/settings/numerical-owner/library identity, or absent entry')


@lru_cache(maxsize=None)
def numerical_function_policy(function):
    """Hash a function and its module-local dependencies, excluding plot siblings."""
    function = inspect.unwrap(function)
    source = Path(inspect.getsourcefile(function)).read_text()
    nodes = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nodes[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for item in ast.walk(target):
                    if isinstance(item, ast.Name):
                        nodes[item.id] = node
    if function.__name__ not in nodes:
        nodes.update({n.name: n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)})
    pending, selected = [function.__name__], {}
    while pending:
        name = pending.pop()
        if name not in nodes or name in selected:
            continue
        node = nodes[name]
        selected[name] = ast.dump(node, include_attributes=False)
        pending.extend(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
    return hashlib.sha256(_bytes(selected)).hexdigest()


def cached_numeric_call(cache, function, *, settings=None, **kwargs):
    def arrays(value):
        if hasattr(value, 'detach'):
            return value.detach().cpu().numpy()
        if isinstance(value, dict):
            return {k: arrays(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [arrays(v) for v in value]
        return value
    return cache.get_or_compute(function.__name__, inputs=arrays(kwargs),
        settings=dict(function_policy=numerical_function_policy(function), **(settings or {})),
        compute=lambda: function(**kwargs))


def production_numerical_cache(result_root):
    from utils.effective_epl import RadialMassStructureProfile, IsodensityStructureProfile
    from utils.critical_curves import CriticalCurveResult
    cache = NumericalCache(Path(result_root)/'evaluation'/'production_cache'/'measurements',
        owners=('utils/effective_epl.py', 'utils/radial_morphology.py',
                'utils/critical_curves.py', 'utils/lensing_quantities.py',
                'forward_operator/lensing_discretization.py'),
        types=(RadialMassStructureProfile, IsodensityStructureProfile, CriticalCurveResult))
    import torch
    cache.policy['torch'] = torch.__version__
    return cache


def cached_profile(cache, function, image, **kwargs):
    if cache is None:
        return function(image, **kwargs)
    return cache.get_or_compute(function.__name__, inputs=np.asarray(image), settings=kwargs,
                                compute=lambda: function(image, **kwargs))


def cached_epl_pair(cache, function, image, **kwargs):
    def compute():
        fixed = function(image, center_free=False, **kwargs)
        free = function(image, center_free=True, initial_fit=fixed if fixed.success else None, **kwargs)
        return fixed, free
    if cache is None:
        return compute()
    return cache.get_or_compute(np.asarray(image),
        dict(call='production_fixed_then_free_v1', function_policy=numerical_function_policy(function), **kwargs), compute)
