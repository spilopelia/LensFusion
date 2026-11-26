"""Contour validity and sampling for radial mass morphology.

Density slopes remain circular-profile measurements in effective_epl.py. These
helpers never impose that slope on the free-contour ellipse shape.
"""
import numpy as np

# Guard contours bracket the displayed 0.3–2.0 R_E support on actual area radii.
ISODENSITY_TARGET_RADII_RE = (.2,.3,.4,.6,.8,1.,1.2,1.4,1.6,1.8,2.,2.2)
CONTOUR_MIN_RADIUS_PIXELS = 3.
PUBLICATION_SHAPE_RADII_RE = (.3,.4,.6,.8,1.,1.2,1.4,1.6,1.8,2.)


def extended_contour_targets(requested=None):
    """Preserve requested levels while adding required publication support guards."""
    requested=np.asarray(ISODENSITY_TARGET_RADII_RE if requested is None else requested,dtype=float)
    if requested.ndim!=1 or not requested.size or not np.isfinite(requested).all() or np.any(requested<=0) or np.any(np.diff(requested)<=0):
        raise ValueError('Requested contour targets must be positive, finite and increasing')
    return tuple(np.unique(np.r_[requested,ISODENSITY_TARGET_RADII_RE]))


def contour_sequence_status(vertices, level, area, previous):
    """Check an outward central-contour sequence without sorting or repairing it.

    ``previous`` is the last accepted (vertices, level, area), so a rejected
    requested level does not prevent a later genuinely enclosing contour.
    """
    if previous is None:
        return 'valid'
    inner, inner_level, inner_area = previous
    if not level < inner_level:
        return 'nondecreasing_kappa_level'
    if not area > inner_area:
        return 'nonincreasing_contour_area'
    # At distinct scalar-field levels the contours cannot cross. Check that
    # the preceding polygon's vertices lie inside this outer closed polygon.
    pts = np.asarray(inner, dtype=float)
    poly = np.asarray(vertices, dtype=float)
    x, y = pts[:, 0, None], pts[:, 1, None]
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    crosses_y = (y0 > y) != (y1 > y)
    safe_dy = np.where(y1 != y0, y1-y0, 1.)
    crosses = crosses_y & (x < x0 + (y-y0)*(x1-x0)/safe_dy)
    if not np.all(np.count_nonzero(crosses, axis=1) % 2):
        return 'non_nested_contour'
    return 'valid'


def sample_contour_shape(radius, q, pa, valid, pa_reliable, target):
    """Sample shape on actual area-radius support; never sort, bridge or extrapolate.

    Failed requested contours break interpolation support. PA is axial with
    period 180 degrees; it is interpolated on a continuous doubled-angle branch.
    """
    radius, q, pa = [np.asarray(v, dtype=float) for v in (radius, q, pa)]
    valid, pa_reliable = [np.asarray(v, dtype=bool) for v in (valid, pa_reliable)]
    target = np.asarray(target, dtype=float)
    if radius.ndim != 1 or any(v.shape != radius.shape for v in (q, pa, valid, pa_reliable)):
        raise ValueError('Contour shape arrays must share a one-dimensional shape')
    if target.ndim != 1 or not np.isfinite(target).all() or np.any(target <= 0) or np.any(np.diff(target) <= 0):
        raise ValueError('Reporting radii must be positive, finite and strictly increasing')
    out = []
    for values, mask, axial in ((q, valid, False), (pa, valid & pa_reliable, True)):
        good = np.flatnonzero(mask & np.isfinite(radius) & (radius > 0) & np.isfinite(values))
        sampled = np.full(target.shape, np.nan)
        for group in np.split(good, np.flatnonzero(np.diff(good) > 1)+1):
            if not group.size:
                continue
            x, y = radius[group], values[group]
            if np.any(np.diff(x) <= 0):
                raise ValueError('Valid contour radii must increase; rebuild contour validity')
            if axial:
                y = np.degrees(np.unwrap(np.radians(2*y))) / 2
            if group.size == 1:
                sampled[np.isclose(target, x[0], rtol=0, atol=1e-10)] = y[0]
            else:
                inside = (target >= x[0]) & (target <= x[-1])
                sampled[inside] = np.interp(target[inside], x, y)
        out.append(sampled % 180 if axial else sampled)
    return tuple(out)


def reporting_shape(profile, target=None):
    """Return producer-owned q/PA sampled on a common area-equivalent R/R_E grid."""
    if target is None:
        target = PUBLICATION_SHAPE_RADII_RE
    valid = np.asarray(profile.contour_profile_valid) & np.asarray(profile.free_fit_success)
    return sample_contour_shape(profile.radius_re, profile.free_q,
        profile.free_pa_image_deg, valid, valid, target)


def radial_support_minimum(sample_count, *, min_finite=2):
    """Common visual support threshold for q, PA and slope; never a data mask."""
    return max(min_finite, int(np.ceil(.5 * sample_count)))


def radial_summary(values, radius, *, axial=False, min_finite=2):
    """Shared publication quantiles and PA branch, with explicit finite support.

    Rows are the complete reviewed primary ensemble, including unavailable rows.
    Every quantity uses finite contributors in its own bin. Any finite median is
    retained; an interval requires two measurements. Low support is styled by
    the renderer, never converted into a missing measurement. Individual-fit
    Invalid contour fits are excluded before this summary.
    """
    values = np.asarray(values, dtype=float)
    radius = np.asarray(radius, dtype=float)
    if values.ndim != 2 or radius.shape != (values.shape[1],):
        raise ValueError('Radial summary requires [sample, radius] values and matching grid')
    if min_finite < 2:
        raise ValueError('Normal-support minimum must be at least two contributors')
    counts = np.isfinite(values).sum(axis=0)
    result = np.full((3, values.shape[1]), np.nan)
    for j in np.flatnonzero(counts > 0):
        if axial:
            from utils.lens_mass_scalars import axial_angle_statistics_deg
            stats = axial_angle_statistics_deg(values[:, j])
            result[:, j] = [stats.p16, stats.p50, stats.p84]
        else:
            result[:, j] = np.percentile(values[np.isfinite(values[:, j]), j], [16,50,84])
    result[[0,2]] = np.where(counts[None,:] >= 2, result[[0,2]], np.nan)
    if axial:
        result = align_radial_pa_bounds(result, radius)
    return result, counts


def align_radial_pa_bounds(bounds, radius):
    """Display an axial radial curve on the same branch, without changing support."""
    result = np.asarray(bounds,dtype=float).copy()
    radius = np.asarray(radius,dtype=float)
    good = np.flatnonzero(np.isfinite(result[1]))
    for part in np.split(good, np.flatnonzero(np.diff(good) > 1)+1):
        if not part.size:
            continue
        median = result[1, part].copy()
        continuous = np.degrees(np.unwrap(np.radians(2*median)))/2
        anchor = np.argmin(abs(radius[part]-1))
        continuous += 180*np.round(((median[anchor] % 180)-continuous[anchor])/180)
        continuous = np.where(continuous < -60, continuous+180, continuous)
        continuous = np.where(continuous > 240, continuous-180, continuous)
        result[:, part] += continuous-median
    return result


def radial_pa_twist(values, radius):
    """Reference every PA profile to its own reliable saved value at R/R_E=1.

    The producer already interpolated that value between consecutive reliable
    contours on their actual area radii. Require this saved reference point:
    never infer it across a reporting-grid gap or extrapolate. Missing reference
    PA masks the whole twist profile, without changing q or slope support.
    Accept one profile or [sample, radius]; output is in [-90, 90) degrees.
    """
    values = np.asarray(values, dtype=float)
    radius = np.asarray(radius, dtype=float)
    if values.ndim not in (1, 2) or radius.shape != (values.shape[-1],):
        raise ValueError('PA twist requires profiles with a matching radial grid')
    if not np.isfinite(radius).all() or np.any(radius <= 0) or np.any(np.diff(radius) <= 0):
        raise ValueError('PA twist radii must be positive, finite and increasing')
    anchor = np.flatnonzero(np.isclose(radius, 1., rtol=0, atol=1e-10))
    if anchor.size != 1:
        raise ValueError('PA twist requires the saved reporting grid to include R/R_E=1; rebuild with that target')
    reference = values[..., anchor[0], None]
    return (values - reference + 90.) % 180. - 90.


def radial_pa_twist_summary(values, radius, *, min_finite=2):
    """Axial p16/p50/p84 of already referenced twists on a zero-centred branch.

    Retain finite medians and per-bin counts for the common support styling.
    Translate all three quantiles together, preserving their axial interval.
    """
    bounds, counts = radial_summary(values, radius, axial=True, min_finite=min_finite)
    median = bounds[1].copy()
    bounds += ((median + 90.) % 180. - 90. - median)[None, :]
    return bounds, counts
