import math
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Optional, Tuple


@dataclass(frozen=True)
class SourceGridCenter:
    """Physical centre of the finite source-plane grid, in arcseconds."""

    x_arcsec: float = 0.0
    y_arcsec: float = 0.0

    def __post_init__(self):
        for name in ("x_arcsec", "y_arcsec"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"source_grid_center.{name} must be finite, got {value!r}")
            object.__setattr__(self, name, value)

    @classmethod
    def parse(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            unknown = set(value.keys()) - {"x_arcsec", "y_arcsec"}
            if unknown:
                raise ValueError(f"unknown source_grid_center fields: {sorted(unknown)}")
            return cls(
                x_arcsec=value.get("x_arcsec", 0.0),
                y_arcsec=value.get("y_arcsec", 0.0),
            )
        if hasattr(value, "x_arcsec") or hasattr(value, "y_arcsec"):
            return cls(
                x_arcsec=getattr(value, "x_arcsec", 0.0),
                y_arcsec=getattr(value, "y_arcsec", 0.0),
            )
        raise TypeError(
            "source_grid_center must be a mapping/object with x_arcsec/y_arcsec; "
            f"got {type(value).__name__}"
        )


@dataclass(frozen=True)
class FieldGridGeometry:
    """Physical geometry of one square sampled field.

    ``pixel_scale_arcsec`` is the canonical physical primitive.  The distance
    between the first and last sample centres is ``(N-1)*pixel_scale`` while
    the complete pixel footprint is ``N*pixel_scale``.  These two extents are
    intentionally exposed separately so physical operators never need to infer
    a pixel scale from an ambiguous FOV convention.
    """

    pixels: int
    pixel_scale_arcsec: float
    center_x_arcsec: float = 0.0
    center_y_arcsec: float = 0.0

    def __post_init__(self):
        if isinstance(self.pixels, bool) or int(self.pixels) != self.pixels or int(self.pixels) < 2:
            raise ValueError(f"pixels must be an integer >= 2, got {self.pixels!r}")
        object.__setattr__(self, "pixels", int(self.pixels))
        for name in ("pixel_scale_arcsec", "center_x_arcsec", "center_y_arcsec"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
            if name == "pixel_scale_arcsec" and value <= 0.0:
                raise ValueError("pixel_scale_arcsec must be > 0")
            object.__setattr__(self, name, value)

    @property
    def center_span_arcsec(self) -> float:
        return float(self.pixels - 1) * self.pixel_scale_arcsec

    @property
    def footprint_span_arcsec(self) -> float:
        return float(self.pixels) * self.pixel_scale_arcsec

    @property
    def pixel_area_arcsec2(self) -> float:
        return self.pixel_scale_arcsec ** 2

    @property
    def center_extent_xy(self) -> Tuple[float, float, float, float]:
        half = 0.5 * self.center_span_arcsec
        return (
            self.center_x_arcsec - half,
            self.center_x_arcsec + half,
            self.center_y_arcsec - half,
            self.center_y_arcsec + half,
        )

    @property
    def footprint_extent_xy(self) -> Tuple[float, float, float, float]:
        half = 0.5 * self.footprint_span_arcsec
        return (
            self.center_x_arcsec - half,
            self.center_x_arcsec + half,
            self.center_y_arcsec - half,
            self.center_y_arcsec + half,
        )

    def coordinate_from_index(self, index: float, *, axis: str) -> float:
        center = self.center_x_arcsec if axis == "x" else self.center_y_arcsec
        return center + (float(index) - 0.5 * float(self.pixels - 1)) * self.pixel_scale_arcsec

    def pixel_from_coordinate(self, coordinate: float, *, axis: str) -> float:
        center = self.center_x_arcsec if axis == "x" else self.center_y_arcsec
        return (float(coordinate) - center) / self.pixel_scale_arcsec + 0.5 * float(self.pixels - 1)

    def as_dict(self) -> dict:
        return {
            "pixels": int(self.pixels),
            "pixel_scale_arcsec": float(self.pixel_scale_arcsec),
            "center_x_arcsec": float(self.center_x_arcsec),
            "center_y_arcsec": float(self.center_y_arcsec),
            "center_span_arcsec": float(self.center_span_arcsec),
            "footprint_span_arcsec": float(self.footprint_span_arcsec),
        }


@dataclass(frozen=True)
class StrongLensingGeometry:
    """Immutable physical geometry for image/source/kappa/lens-light fields.

    Legacy configs specify a centre-to-centre ``*_fov``.  New configs may set
    ``grid_spacing_mode='explicit_pixel_scale'`` and provide field pixel scales
    directly.  In explicit mode the legacy FOVs remain accepted only as strict
    consistency metadata and must equal ``(N-1)*pixel_scale``.
    """

    image_pixels: int
    source_pixels: int
    kappa_pixels: int
    lens_light_pixels: int
    image_fov: float
    source_fov: float
    kappa_fov: float
    lens_light_fov: float
    source_grid_center: SourceGridCenter = field(default_factory=SourceGridCenter)
    grid_spacing_mode: str = "legacy_center_span"
    image_pixel_scale_arcsec: Optional[float] = None
    source_pixel_scale_arcsec: Optional[float] = None
    kappa_pixel_scale_arcsec: Optional[float] = None
    lens_light_pixel_scale_arcsec: Optional[float] = None

    def __post_init__(self):
        pixel_fields = {
            "image_pixels": self.image_pixels,
            "source_pixels": self.source_pixels,
            "kappa_pixels": self.kappa_pixels,
            "lens_light_pixels": self.lens_light_pixels,
        }
        for name, value in pixel_fields.items():
            if isinstance(value, bool) or int(value) != value or int(value) < 2:
                raise ValueError(f"{name} must be an integer >= 2, got {value!r}")
            object.__setattr__(self, name, int(value))

        object.__setattr__(self, "source_grid_center", SourceGridCenter.parse(self.source_grid_center))
        mode = str(self.grid_spacing_mode or "legacy_center_span").strip().lower()
        if mode not in {"legacy_center_span", "explicit_pixel_scale"}:
            raise ValueError(
                "grid_spacing_mode must be 'legacy_center_span' or 'explicit_pixel_scale', "
                f"got {self.grid_spacing_mode!r}"
            )
        object.__setattr__(self, "grid_spacing_mode", mode)

        fov_fields = {
            "image_fov": self.image_fov,
            "source_fov": self.source_fov,
            "kappa_fov": self.kappa_fov,
            "lens_light_fov": self.lens_light_fov,
        }
        for name, value in fov_fields.items():
            value = float(value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
            object.__setattr__(self, name, value)

        scale_names = {
            "image": "image_pixel_scale_arcsec",
            "source": "source_pixel_scale_arcsec",
            "kappa": "kappa_pixel_scale_arcsec",
            "lens_light": "lens_light_pixel_scale_arcsec",
        }
        if mode == "legacy_center_span":
            for field_name, attr in scale_names.items():
                value = getattr(self, attr)
                if value is not None:
                    raise ValueError(
                        f"{attr} must be null in legacy_center_span mode; use explicit_pixel_scale mode"
                    )
                pixels = getattr(self, f"{field_name}_pixels")
                fov = getattr(self, f"{field_name}_fov")
                object.__setattr__(self, attr, float(fov) / float(pixels - 1))
        else:
            for field_name, attr in scale_names.items():
                value = getattr(self, attr)
                if value is None:
                    raise ValueError(f"{attr} is required in explicit_pixel_scale mode")
                value = float(value)
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(f"{attr} must be finite and > 0")
                pixels = getattr(self, f"{field_name}_pixels")
                fov = getattr(self, f"{field_name}_fov")
                expected = float(pixels - 1) * value
                tolerance = max(1.0e-9, 1.0e-9 * max(abs(expected), abs(fov), 1.0))
                if abs(expected - fov) > tolerance:
                    raise ValueError(
                        f"{field_name}_fov={fov:.12g} is inconsistent with {attr}={value:.12g} "
                        f"for {pixels} pixels; explicit mode requires center-span FOV={(pixels - 1)}*scale={expected:.12g}"
                    )
                object.__setattr__(self, attr, value)

    @property
    def image_grid(self) -> FieldGridGeometry:
        return FieldGridGeometry(self.image_pixels, self.image_pixel_scale_arcsec)

    @property
    def source_grid(self) -> FieldGridGeometry:
        return FieldGridGeometry(
            self.source_pixels,
            self.source_pixel_scale_arcsec,
            self.source_grid_center.x_arcsec,
            self.source_grid_center.y_arcsec,
        )

    @property
    def kappa_grid(self) -> FieldGridGeometry:
        return FieldGridGeometry(self.kappa_pixels, self.kappa_pixel_scale_arcsec)

    @property
    def lens_light_grid(self) -> FieldGridGeometry:
        return FieldGridGeometry(self.lens_light_pixels, self.lens_light_pixel_scale_arcsec)

    @property
    def image_pixel_scale(self):
        return self.image_pixel_scale_arcsec

    @property
    def source_pixel_scale(self):
        return self.source_pixel_scale_arcsec

    @property
    def kappa_pixel_scale(self):
        return self.kappa_pixel_scale_arcsec

    @property
    def lens_light_pixel_scale(self):
        return self.lens_light_pixel_scale_arcsec

    @property
    def source_center_x(self):
        return self.source_grid_center.x_arcsec

    @property
    def source_center_y(self):
        return self.source_grid_center.y_arcsec

    @property
    def source_extent(self):
        return self.source_grid.center_extent_xy

    def as_dict(self) -> dict:
        return {
            "schema_version": 1,
            "semantics": self.grid_spacing_mode,
            "image": self.image_grid.as_dict(),
            "source": self.source_grid.as_dict(),
            "convergence": self.kappa_grid.as_dict(),
            "lens_light": self.lens_light_grid.as_dict(),
        }
