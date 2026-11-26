"""Capability-aware physical metadata resolution for production reports.

The production backend consumes :class:`SystemInfo`; it does not contain
SLACS-specific science branches.  Metadata providers are composable and any
conflicting non-null values fail explicitly.
"""
from __future__ import annotations

import csv
import json
import re
import warnings
import math

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import yaml

try:
    from astropy.io import fits
    from astropy.wcs import WCS
except Exception:  # pragma: no cover - production environment supplies astropy
    fits = None
    WCS = None


_SLACS_SHORT_RE = re.compile(r"slacs(?P<short>\d{4})", re.IGNORECASE)
_SDSS_RE = re.compile(r"J(?P<hhmm>\d{4})(?P<sign>[+-])(?P<ddmm>\d{4})", re.IGNORECASE)


@dataclass(frozen=True)
class SystemInfo:
    system_id: str
    lens_redshift: Optional[float] = None
    source_redshifts: Tuple[float, ...] = ()
    has_celestial_wcs: bool = False
    has_absolute_radec: bool = False
    has_sky_orientation: bool = False
    photometric_metadata: Dict[str, Any] = field(default_factory=dict)
    image_path: Optional[str] = None
    wcs_header: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)

    @property
    def primary_source_redshift(self) -> Optional[float]:
        return None if not self.source_redshifts else float(self.source_redshifts[0])

    @property
    def has_photometric_calibration(self) -> bool:
        keys = {"PHOTFLAM", "PHOTZPT", "PHOTPLAM", "PHOTBW"}
        return any(self.photometric_metadata.get(key) is not None for key in keys)

    @property
    def has_physical_kappa_conversion(self) -> bool:
        z_s = self.primary_source_redshift
        return (
            self.lens_redshift is not None
            and z_s is not None
            and 0.0 < float(self.lens_redshift) < float(z_s)
        )


def _plain(value: Any) -> Any:
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    return value


def normalize_system_id(value: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError("system_id must be non-empty")
    match = _SLACS_SHORT_RE.search(text)
    if match:
        return f"slacs{match.group('short')}".lower()
    match = _SDSS_RE.search(text.replace("−", "-").replace("–", "-"))
    if match:
        # Production filenames use the four-digit RA shorthand while the full
        # SDSS designation remains available as catalogue provenance.
        return f"slacs{match.group('hhmm')}".lower()
    return text.lower()


def _known_system_id_from_text(value: Any) -> Optional[str]:
    """Return a canonical maintained identifier only when *value* is recognizable.

    This deliberately does not normalize arbitrary text into a system id: callers
    use it while searching provenance strings such as FITS paths and result roots.
    """
    text = str(value).strip()
    if not text:
        return None
    match = _SLACS_SHORT_RE.search(text)
    if match:
        return f"slacs{match.group('short')}".lower()
    match = _SDSS_RE.search(text.replace("−", "-").replace("–", "-"))
    if match:
        return f"slacs{match.group('hhmm')}".lower()
    return None


def _observation_identity_candidates(observation_meta: Optional[Mapping[str, Any]]) -> Sequence[Any]:
    if not observation_meta:
        return ()
    paths = observation_meta.get("image_paths")
    if isinstance(paths, Mapping):
        return tuple(paths.values())
    if isinstance(paths, (list, tuple)):
        return tuple(paths)
    if paths is None:
        return ()
    return (paths,)


def _infer_system_id_with_provenance(
    observation_meta: Optional[Mapping[str, Any]],
    explicit: Optional[str] = None,
    *,
    identity_candidates: Optional[Iterable[Any]] = None,
    fallback_system_id: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Resolve system identity without making optional physical metadata mandatory.

    Older result roots may predate production metadata entirely.  Their cached
    reconstructions remain authoritative, so identity recovery searches stable
    provenance strings before falling back to a local result identifier.  A
    fallback never fabricates redshifts; catalogue providers simply contribute no
    physical capability when the identifier has no matching row.
    """
    if explicit:
        value = normalize_system_id(explicit)
        return value, {"source": "explicit", "value": str(explicit)}

    for candidate in _observation_identity_candidates(observation_meta):
        value = _known_system_id_from_text(candidate)
        if value is not None:
            return value, {"source": "observation_image_path", "value": str(candidate)}

    for candidate in (() if identity_candidates is None else identity_candidates):
        value = _known_system_id_from_text(candidate)
        if value is not None:
            return value, {"source": "identity_candidate", "value": str(candidate)}

    if fallback_system_id:
        value = normalize_system_id(fallback_system_id)
        return value, {"source": "fallback", "value": str(fallback_system_id)}

    raise ValueError(
        "Production system metadata could not infer system_id from maintained provenance. "
        "Set production.system_info.system_id explicitly, or provide a stable fallback identifier."
    )


def infer_system_id(
    observation_meta: Optional[Mapping[str, Any]],
    explicit: Optional[str] = None,
    *,
    identity_candidates: Optional[Iterable[Any]] = None,
    fallback_system_id: Optional[str] = None,
) -> str:
    value, _ = _infer_system_id_with_provenance(
        observation_meta, explicit, identity_candidates=identity_candidates, fallback_system_id=fallback_system_id
    )
    return value


def _first_image_path(observation_meta: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not observation_meta:
        return None
    paths = observation_meta.get("image_paths")
    if isinstance(paths, Mapping):
        values = list(paths.values())
        return None if not values else str(values[0])
    if isinstance(paths, (list, tuple)):
        return None if not paths else str(paths[0])
    return None if paths is None else str(paths)


def _fits_payload(path: Optional[str], observation_meta: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "has_celestial_wcs": False,
        "has_absolute_radec": False,
        "has_sky_orientation": False,
        "photometric_metadata": {},
        "image_path": path,
        "wcs_header": {},
    }
    calibration = {} if observation_meta is None else observation_meta.get("fits_calibration", {}) or {}
    image_rows = calibration.get("image", []) if isinstance(calibration, Mapping) else []
    if image_rows:
        first = dict(image_rows[0])
        payload["photometric_metadata"].update(
            {key: first.get(key) for key in ("BUNIT", "EXPTIME", "INSTRUME", "DETECTOR", "FILTER")}
        )
    if path is None or Path(path).suffix.lower() not in {".fits", ".fit", ".fts"}:
        return payload
    # Historical result roots may be reviewed on a different machine after the
    # original observation filesystem has disappeared.  Missing FITS metadata is
    # a capability loss, not a reason to reject cached angular reconstruction QC.
    if not Path(path).is_file():
        return payload
    if fits is None or WCS is None:
        return payload
    with fits.open(path) as hdul:
        header = None
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None and getattr(hdu.data, "ndim", 0) >= 2:
                header = hdu.header.copy()
                break
        if header is None:
            header = hdul[0].header.copy()
    for key in ("BUNIT", "FILTER", "FILTER1", "FILTER2", "PHOTFLAM", "PHOTZPT", "PHOTPLAM", "PHOTBW"):
        if key in header:
            payload["photometric_metadata"][key] = header.get(key)
    wcs = WCS(header)
    celestial = bool(getattr(wcs, "has_celestial", False))
    payload["has_celestial_wcs"] = celestial
    payload["has_absolute_radec"] = celestial and header.get("CRVAL1") is not None and header.get("CRVAL2") is not None
    payload["has_sky_orientation"] = celestial
    keep = (
        "RADESYS", "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
        "CD1_1", "CD1_2", "CD2_1", "CD2_2", "PC1_1", "PC1_2", "PC2_1", "PC2_2",
        "CDELT1", "CDELT2", "WCSAXES",
    )
    payload["wcs_header"] = {key: header.get(key) for key in keep if header.get(key) is not None}
    return payload


def read_redshift_catalog(path: str | Path) -> Dict[str, Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Physical-redshift catalogue does not exist: {path}")
    rows: Dict[str, Dict[str, Any]] = {}
    data_lines = [line for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not data_lines:
        raise ValueError(f"Physical-redshift catalogue is empty: {path}")
    reader = csv.DictReader(data_lines, delimiter="\t")
    required = {"system", "z_l", "z_s_primary", "z_s_secondary", "reference", "notes"}
    if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
        raise ValueError(f"Catalogue {path} must contain columns {sorted(required)}")
    for row in reader:
        system = normalize_system_id(row["system"])
        if system in rows:
            raise ValueError(f"Duplicate physical-redshift entry for {system} in {path}")
        def parse_optional(value):
            text = "" if value is None else str(value).strip()
            if text.lower() in {"", "na", "none", "nan", "null"}:
                return None
            number = float(text)
            if not (number > 0.0):
                raise ValueError(f"Redshift must be positive for {system}, got {number}")
            return number
        z_l = parse_optional(row["z_l"])
        z_s1 = parse_optional(row["z_s_primary"])
        z_s2 = parse_optional(row["z_s_secondary"])
        if z_l is not None and z_s1 is not None and not z_l < z_s1:
            raise ValueError(f"Require z_l < z_s_primary for {system}, got {z_l}, {z_s1}")
        if z_l is not None and z_s2 is not None and not z_l < z_s2:
            raise ValueError(f"Require z_l < z_s_secondary for {system}, got {z_l}, {z_s2}")
        rows[system] = {
            "lens_redshift": z_l,
            "source_redshifts": tuple(v for v in (z_s1, z_s2) if v is not None),
            "reference": str(row.get("reference", "")).strip(),
            "notes": str(row.get("notes", "")).strip(),
            "catalog_path": str(path),
        }
    return rows


def _load_structured_metadata(path: Path, system_id: str) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(path.read_text())
    elif suffix == ".json":
        data = json.loads(path.read_text())
    else:
        raise ValueError(f"Unsupported system metadata file {path}; use YAML or JSON")
    if not isinstance(data, Mapping):
        raise ValueError(f"System metadata {path} must contain a mapping")
    if system_id in data and isinstance(data[system_id], Mapping):
        data = data[system_id]
    return dict(data)


def _merge_scalar(target: Dict[str, Any], key: str, value: Any, provider: str) -> None:
    if value is None:
        return
    if key in target and target[key] is not None and target[key] != value:
        raise ValueError(
            f"Conflicting production metadata for {key}: {target[key]!r} vs {value!r} from {provider}"
        )
    target[key] = value


def resolve_system_info(
    *,
    config: Optional[Mapping[str, Any]],
    observation_meta: Optional[Mapping[str, Any]],
    repo_root: Optional[Path] = None,
    identity_candidates: Optional[Iterable[Any]] = None,
    fallback_system_id: Optional[str] = None,
) -> SystemInfo:
    """Resolve one system from configured metadata providers.

    ``identity_candidates`` and ``fallback_system_id`` are provenance-only
    compatibility inputs.  They can recover a stable label for old/external
    results but never create physical redshift or WCS capabilities.
    """
    cfg = _plain(config) or {}
    if not isinstance(cfg, Mapping):
        raise ValueError("production.system_info must be a mapping")
    system_id, identity_provenance = _infer_system_id_with_provenance(
        observation_meta, cfg.get("system_id"),
        identity_candidates=identity_candidates, fallback_system_id=fallback_system_id,
    )
    sources = cfg.get("sources") or []
    sources = _plain(sources)
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)):
        raise ValueError("production.system_info.sources must be a sequence")
    root = Path(repo_root or Path.cwd())
    merged: Dict[str, Any] = {}
    provenance: Dict[str, Any] = {"system_identity": identity_provenance}
    image_path = _first_image_path(observation_meta)

    for index, source in enumerate(sources):
        source = _plain(source)
        if not isinstance(source, Mapping):
            raise ValueError(f"system_info source {index} must be a mapping")
        source_type = str(source.get("type", "")).strip().lower()
        provider_name = f"{source_type}[{index}]"
        if source_type == "observation_fits":
            payload = _fits_payload(image_path, observation_meta)
            for key in ("has_celestial_wcs", "has_absolute_radec", "has_sky_orientation", "image_path"):
                _merge_scalar(merged, key, payload.get(key), provider_name)
            merged.setdefault("photometric_metadata", {}).update(payload.get("photometric_metadata", {}))
            merged.setdefault("wcs_header", {}).update(payload.get("wcs_header", {}))
            provenance["observation_fits"] = {
                "path": image_path,
                "available": bool(image_path and Path(image_path).is_file()),
            }
        elif source_type == "catalog":
            raw_path = source.get("path")
            if not raw_path:
                raise ValueError("catalog system-info provider requires path")
            path = Path(str(raw_path))
            if not path.is_absolute():
                path = root / path
            if not path.is_file():
                # Physical redshifts are optional production capabilities.  Old
                # results are often reviewed on machines that do not carry the
                # auxiliary catalogue used by the original run; preserve the
                # angular/QC report and make the capability loss explicit.
                provenance["physical_redshift"] = {
                    "type": "catalog", "path": str(path), "available": False, "reason": "catalog_missing"
                }
                warnings.warn(
                    f"Production redshift catalogue is unavailable at {path}; "
                    "continuing without redshift-dependent physical conversions.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            rows = read_redshift_catalog(path)
            row = rows.get(system_id)
            if row is None:
                # An external/non-SLACS result can legitimately lack a row; the
                # provider then contributes no physical redshift capability.
                provenance["physical_redshift"] = {
                    "type": "catalog", "path": str(path), "available": True, "matched": False
                }
                continue
            _merge_scalar(merged, "lens_redshift", row.get("lens_redshift"), provider_name)
            _merge_scalar(merged, "source_redshifts", tuple(row.get("source_redshifts", ())), provider_name)
            provenance["physical_redshift"] = {
                "type": "catalog",
                "path": str(path),
                "available": True,
                "matched": True,
                "reference": row.get("reference"),
                "notes": row.get("notes"),
            }
        elif source_type in {"yaml", "json"}:
            raw_path = source.get("path")
            if not raw_path:
                raise ValueError(f"{source_type} system-info provider requires path")
            path = Path(str(raw_path))
            if not path.is_absolute():
                path = root / path
            row = _load_structured_metadata(path, system_id)
            _merge_scalar(merged, "lens_redshift", row.get("lens_redshift"), provider_name)
            src_z = row.get("source_redshifts")
            if src_z is None and row.get("source_redshift") is not None:
                src_z = [row.get("source_redshift")]
            if src_z is not None:
                _merge_scalar(merged, "source_redshifts", tuple(float(v) for v in src_z), provider_name)
            provenance["physical_redshift"] = {"type": source_type, "path": str(path)}
        elif source_type == "explicit":
            _merge_scalar(merged, "lens_redshift", source.get("lens_redshift"), provider_name)
            src_z = source.get("source_redshifts")
            if src_z is None and source.get("source_redshift") is not None:
                src_z = [source.get("source_redshift")]
            if src_z is not None:
                _merge_scalar(merged, "source_redshifts", tuple(float(v) for v in src_z), provider_name)
            provenance["physical_redshift"] = {"type": "explicit"}
        else:
            raise ValueError(
                f"Unknown system-info provider type {source_type!r}; supported: observation_fits, catalog, yaml/json, explicit"
            )

    lens_redshift = merged.get("lens_redshift")
    source_redshifts = tuple(float(v) for v in merged.get("source_redshifts", ()))
    if lens_redshift is not None:
        lens_redshift = float(lens_redshift)
    for z_s in source_redshifts:
        if lens_redshift is not None and not lens_redshift < z_s:
            raise ValueError(f"Require physical z_l < z_s for {system_id}, got {lens_redshift}, {z_s}")
    return SystemInfo(
        system_id=system_id,
        lens_redshift=lens_redshift,
        source_redshifts=source_redshifts,
        has_celestial_wcs=bool(merged.get("has_celestial_wcs", False)),
        has_absolute_radec=bool(merged.get("has_absolute_radec", False)),
        has_sky_orientation=bool(merged.get("has_sky_orientation", False)),
        photometric_metadata=dict(merged.get("photometric_metadata", {})),
        image_path=merged.get("image_path", image_path),
        wcs_header=dict(merged.get("wcs_header", {})),
        provenance=provenance,
    )


def _celestial_wcs_reference(system_info: SystemInfo):
    """Return the celestial WCS and zero-indexed reference pixel when available.

    The persisted linear WCS header is sufficient for orientation/offset
    conversion when a historical result is reviewed away from the original FITS.
    The source FITS is preferred when it still exists so any richer WCS metadata
    remains available.
    """
    if not system_info.has_celestial_wcs or WCS is None:
        return None

    header = None
    if fits is not None and system_info.image_path and Path(system_info.image_path).is_file():
        with fits.open(system_info.image_path) as hdul:
            for hdu in hdul:
                if getattr(hdu, "data", None) is not None and getattr(hdu.data, "ndim", 0) >= 2:
                    header = hdu.header.copy()
                    break
            if header is None:
                header = hdul[0].header.copy()

    if header is None and system_info.wcs_header and fits is not None:
        header = fits.Header()
        for key, value in system_info.wcs_header.items():
            if value is not None:
                header[str(key)] = value

    if header is None:
        return None
    try:
        wcs = WCS(header).celestial
        x0 = float(header.get("CRPIX1", 1.0)) - 1.0
        y0 = float(header.get("CRPIX2", 1.0)) - 1.0
    except Exception:
        return None
    return wcs, x0, y0


def _wrapped_ra_difference_deg(ra1: float, ra0: float) -> float:
    """Shortest signed RA difference, robust across the 0/360-degree seam."""
    return float((float(ra1) - float(ra0) + 180.0) % 360.0 - 180.0)


def _linear_wcs_orientation_matrix_from_header(header: Mapping[str, Any]) -> Optional[np.ndarray]:
    """Return the local image->sky orientation from linear FITS WCS terms."""
    values = dict(header or {})
    if all(values.get(key) is not None for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")):
        jac = np.asarray([
            [float(values["CD1_1"]), float(values["CD1_2"])],
            [float(values["CD2_1"]), float(values["CD2_2"])],
        ], dtype=float) * 3600.0
    elif values.get("CDELT1") is not None and values.get("CDELT2") is not None:
        pc11 = float(values.get("PC1_1", 1.0)); pc12 = float(values.get("PC1_2", 0.0))
        pc21 = float(values.get("PC2_1", 0.0)); pc22 = float(values.get("PC2_2", 1.0))
        jac = np.asarray([
            [float(values["CDELT1"]) * pc11, float(values["CDELT1"]) * pc12],
            [float(values["CDELT2"]) * pc21, float(values["CDELT2"]) * pc22],
        ], dtype=float) * 3600.0
    else:
        return None
    if not np.all(np.isfinite(jac)) or abs(float(np.linalg.det(jac))) < 1.0e-12:
        return None
    try:
        u, _, vt = np.linalg.svd(jac)
    except np.linalg.LinAlgError:
        return None
    orientation = u @ vt
    return orientation if np.all(np.isfinite(orientation)) else None


def _image_to_sky_orientation_matrix(system_info: SystemInfo) -> Optional[np.ndarray]:
    """Return the local orthogonal image-(x,y) -> sky-(east,north) transform.

    WCS pixel scales and small numerical skew are removed with the polar factor
    of the local Jacobian.  Production x/y offsets are already angular lengths,
    so only this orientation/reflection transform should be applied to them.
    """
    linear = _linear_wcs_orientation_matrix_from_header(system_info.wcs_header)
    if linear is not None:
        return linear
    resolved = _celestial_wcs_reference(system_info)
    if resolved is None:
        return None
    wcs, x0, y0 = resolved
    try:
        ra0, dec0 = map(float, wcs.pixel_to_world_values(x0, y0))
        rax, decx = map(float, wcs.pixel_to_world_values(x0 + 10.0, y0))
        ray, decy = map(float, wcs.pixel_to_world_values(x0, y0 + 10.0))
    except Exception:
        return None

    cos_dec = math.cos(math.radians(dec0))
    jac = np.asarray([
        [_wrapped_ra_difference_deg(rax, ra0) * cos_dec, _wrapped_ra_difference_deg(ray, ra0) * cos_dec],
        [decx - dec0, decy - dec0],
    ], dtype=float) * 3600.0 / 10.0
    if not np.all(np.isfinite(jac)) or abs(float(np.linalg.det(jac))) < 1.0e-12:
        return None
    try:
        u, _, vt = np.linalg.svd(jac)
    except np.linalg.LinAlgError:
        return None
    orientation = u @ vt
    return orientation if np.all(np.isfinite(orientation)) else None


def image_offset_to_sky_offsets_arcsec(
    offset_x_arcsec: float,
    offset_y_arcsec: float,
    system_info: SystemInfo,
) -> Optional[Tuple[float, float]]:
    """Convert model/image-frame angular offsets to (east, north) arcsec."""
    dx = float(offset_x_arcsec)
    dy = float(offset_y_arcsec)
    if not np.isfinite(dx) or not np.isfinite(dy):
        return None
    orientation = _image_to_sky_orientation_matrix(system_info)
    if orientation is None:
        return None
    east, north = orientation @ np.asarray([dx, dy], dtype=float)
    return float(east), float(north)


def image_pa_to_sky_pa_deg(pa_image_deg: float, system_info: SystemInfo) -> Optional[float]:
    """Convert image-frame major-axis PA (+x right, +y row-down) to east-of-north PA."""
    phi = math.radians(float(pa_image_deg))
    transformed = image_offset_to_sky_offsets_arcsec(math.cos(phi), math.sin(phi), system_info)
    if transformed is None:
        return None
    east, north = transformed
    return float(math.degrees(math.atan2(east, north)) % 180.0)
