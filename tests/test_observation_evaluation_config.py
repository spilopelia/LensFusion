from types import SimpleNamespace

import pytest

from utils.observation_evaluation import resolve_source_init_values_from_config


def _args(*, init, bounds=None, sweep=None):
    source = SimpleNamespace(init=SimpleNamespace(**init))
    if bounds is not None:
        source.bounds = SimpleNamespace(**bounds)
    if sweep is None:
        sweep = {"enabled": False, "mode": "cycle", "values": []}
    return SimpleNamespace(
        task=SimpleNamespace(
            operator=SimpleNamespace(
                amplitudes=SimpleNamespace(source=source)
            )
        ),
        amplitude_init_sweeps=SimpleNamespace(
            source=SimpleNamespace(**sweep)
        ),
    )


def test_source_init_resolver_repeats_constant_initializer():
    args = _args(init={"mode": "constant", "value": 0.42})
    assert resolve_source_init_values_from_config(args, 3) == [0.42, 0.42, 0.42]


def test_source_init_resolver_uses_absolute_lower_bound_when_value_is_null():
    args = _args(
        init={"mode": "lower_bound", "value": None},
        bounds={"mode": "absolute", "min": 0.3, "max": 2.0},
    )
    assert resolve_source_init_values_from_config(args, 3) == [0.3, 0.3, 0.3]


def test_source_init_resolver_uses_reference_plane_for_per_plane_lower_bound():
    args = _args(
        init={"mode": "lower_bound", "value": None},
        bounds={"mode": "absolute", "min": [0.9, 0.05], "max": [1.5, 0.2]},
    )
    assert resolve_source_init_values_from_config(args, 2) == [0.9, 0.9]


def test_source_init_resolver_uses_reference_plane_for_explicit_per_plane_initializer():
    args = _args(init={"mode": "per_source_plane", "values": [0.9, 0.03]})
    assert resolve_source_init_values_from_config(args, 2) == [0.9, 0.9]


def test_source_init_sweep_overrides_lower_bound_and_cycles_by_run():
    args = _args(
        init={"mode": "lower_bound", "value": None},
        bounds={"mode": "absolute", "min": 0.3, "max": 2.0},
        sweep={"enabled": True, "mode": "cycle", "values": [0.2, 0.4]},
    )
    assert resolve_source_init_values_from_config(args, 5) == [0.2, 0.4, 0.2, 0.4, 0.2]


def test_source_init_resolver_rejects_lower_bound_without_absolute_bounds():
    args = _args(
        init={"mode": "lower_bound", "value": None},
        bounds={"mode": "init_relative", "min": 0.3, "max": 2.0},
    )
    with pytest.raises(ValueError, match="lower_bound.*bounds.mode='absolute'"):
        resolve_source_init_values_from_config(args, 1)


def test_source_init_resolver_rejects_explicit_null_constant_value():
    args = _args(init={"mode": "constant", "value": None})
    with pytest.raises(ValueError, match="init.value.*null"):
        resolve_source_init_values_from_config(args, 1)
