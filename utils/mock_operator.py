"""Explicit mock-generation operator construction for simulation experiments."""

from omegaconf import OmegaConf

from forward_operator import get_operator


_ALLOWED_MOCK_GEOMETRY_KEYS = frozenset(
    {
        "pixels",
        "src_pixels",
        "kappa_pixels",
        "lens_light_pixels",
        "image_fov",
        "source_fov",
        "kappa_fov",
        "lens_light_fov",
        "geometry_mode",
        "render_grid_mode",
    }
)


def _to_plain_dict(config):
    if OmegaConf.is_config(config):
        return OmegaConf.to_container(config, resolve=True)
    return dict(config)


def build_mock_operator_from_task_config(task_config, inference_operator):
    """Build the operator used only to generate synthetic observations.

    ``task_config.operator`` remains the inference operator configuration.
    ``task_config.mock_operator`` may override only explicit geometry fields.
    All non-geometry physics, PSF construction settings, amplitudes, and noise
    settings are inherited from the inference operator config.
    """

    mock_config = getattr(task_config, "mock_operator", None)
    if mock_config is None:
        return inference_operator, False

    mock_config = _to_plain_dict(mock_config)
    enabled = bool(mock_config.pop("enabled", False))
    if not enabled:
        if mock_config:
            raise ValueError(
                "task.mock_operator has geometry overrides but enabled=false"
            )
        return inference_operator, False

    unknown = sorted(key for key in mock_config if key not in _ALLOWED_MOCK_GEOMETRY_KEYS)
    if unknown:
        raise ValueError(
            "task.mock_operator only supports explicit mock-generation geometry "
            f"overrides {sorted(_ALLOWED_MOCK_GEOMETRY_KEYS)} plus enabled; "
            f"got unknown keys {unknown}"
        )

    operator_config = _to_plain_dict(task_config.operator)
    operator_config.update(mock_config)
    mock_operator = get_operator(**operator_config)
    print(
        "Using separate mock-generation operator: "
        f"pixels={mock_operator.pixels}, src_pixels={mock_operator.src_pixels}, "
        f"kappa_pixels={mock_operator.kappa_pixels}, "
        f"lens_light_pixels={mock_operator.lens_light_pixels}, "
        f"image_fov={mock_operator.image_fov}, "
        f"source_fov={mock_operator.source_fov}, "
        f"kappa_fov={mock_operator.kappa_fov}, "
        f"lens_light_fov={mock_operator.lens_light_fov}, "
        f"geometry_mode={mock_operator.geometry_mode}, "
        f"render_grid_mode={mock_operator.render_grid_mode}. "
        "Inference operator: "
        f"pixels={inference_operator.pixels}, "
        f"src_pixels={inference_operator.src_pixels}, "
        f"kappa_pixels={inference_operator.kappa_pixels}, "
        f"lens_light_pixels={inference_operator.lens_light_pixels}, "
        f"image_fov={inference_operator.image_fov}, "
        f"source_fov={inference_operator.source_fov}, "
        f"kappa_fov={inference_operator.kappa_fov}, "
        f"lens_light_fov={inference_operator.lens_light_fov}, "
        f"geometry_mode={inference_operator.geometry_mode}, "
        f"render_grid_mode={inference_operator.render_grid_mode}",
        flush=True,
    )
    return mock_operator, True
