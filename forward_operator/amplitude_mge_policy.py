"""Amplitude aperture selection over immutable, independently reusable fit records.

The operator owns masks and peak diagnostics; the existing fitter owns all MGE
numerics. This module orders attempts and persists their outcomes, never GT.
"""
from dataclasses import replace
import hashlib
import json
from numpy.linalg import LinAlgError

from .mge_cache_integrity import result_sha256
from .lens_light_mge import (
    AmplitudeMGERejected, MGE_OPTIMIZER_MAXITER, fit_elliptical_lens_light_mge,
    load_persistent_lens_light_mge_result, save_persistent_lens_light_mge_result,
    persistent_lens_light_mge_result,
)


def accepted(result):
    return (result is not None and bool(result.get('success', False))
            and bool(result.get('is_mge_result', True))
            and result.get('mge_rejection_reason') in (None, '')
            and result.get('amplitude_init_method') != 'measurement_peak_fallback')


def selection_cache_key(primary_key, config):
    if config.recovery_radius_pixels is None:
        return primary_key
    payload = dict(policy='primary_then_larger_aperture_v1', primary_key=primary_key,
                   recovery_radius_pixels=float(config.recovery_radius_pixels), fallback_peak_support='primary')
    return hashlib.blake2b(json.dumps(payload,sort_keys=True).encode(),digest_size=20).hexdigest()


def resolve_apertures(config, *, prepare, decorate, raw_key, cache_dir, use_cache=True, fitter=fit_elliptical_lens_light_mge):
    """Return selected compact result. prepare updates operator-owned fit context.

    An aperture record contains normal/extended attempts under one exact recipe.
    Existing v4 records are valid primary evidence when their content key matches;
    absent restart candidates remain absent rather than fabricated.
    """
    import math
    if config.recovery_radius_pixels is not None and (
            config.failure_policy != 'robust' or not math.isfinite(config.recovery_radius_pixels)
            or config.recovery_radius_pixels <= config.fit_radius_pixels):
        raise ValueError('Recovery aperture requires robust policy and a finite radius larger than primary')
    radii=[float(config.fit_radius_pixels)]
    if config.recovery_radius_pixels is not None:
        radii.append(float(config.recovery_radius_pixels))
    chain=[]
    fit_evaluations=0
    primary=None
    for radius in radii:
        stage_config=replace(config,fit_radius_pixels=radius,recovery_radius_pixels=None)
        context=prepare(stage_config)
        key=raw_key(stage_config,context)
        result=load_persistent_lens_light_mge_result(cache_dir,key) if use_cache else None
        reused=result is not None
        if result is None:
            attempts=[]
            budgets=[None]
            if stage_config.failure_policy=='robust':
                budgets.append(stage_config.extended_retry_maxiter)
            for label,budget in zip(('normal','extended'),budgets):
                try:
                    fit_evaluations += 1
                    fit=fitter(
                        measurement=context['image'],noise_sigma=context['sigma'],
                        psf_kernel=context['psf'],center_yx=context['center'],
                        valid_mask=context['valid'],mge_config=stage_config,
                        fit_mask_override=context['mask'],amplitude_only=True,
                        optimizer_maxiter=budget)
                    method=('mge_extended_retry' if label=='extended' else
                            'mge_stable_nonconverged' if fit.get('optimizer_status')=='stable_nonconverged' else 'mge_converged')
                    result,_=decorate(fit,method=method)
                    if 'restart_candidates' in fit:
                        result['restart_candidates']=fit['restart_candidates']
                    attempts.append(dict(stage=label,radius_pixels=radius,optimizer_maxiter=MGE_OPTIMIZER_MAXITER if budget is None else budget,candidate=dict(result)))
                    break
                except (RuntimeError, ValueError, LinAlgError) as error:
                    attempt=dict(stage=label,radius_pixels=radius,optimizer_maxiter=MGE_OPTIMIZER_MAXITER if budget is None else budget,error=str(error))
                    if isinstance(error,AmplitudeMGERejected):
                        attempt['restart_candidates']=error.restart_candidates
                    attempts.append(attempt)
            if result is None:
                if stage_config.failure_policy!='robust':
                    raise RuntimeError('Amplitude MGE failed: '+attempts[-1]['error'])
                if stage_config.fallback_mode != 'measurement_peak':
                    raise RuntimeError('Unsupported robust amplitude fallback mode: '+str(stage_config.fallback_mode))
                if not math.isfinite(context['peak']) or context['peak'] <= 0:
                    raise RuntimeError('Measurement-peak fallback requires a finite positive peak')
                result=dict(success=True,is_mge_result=False,amplitude_init_method='measurement_peak_fallback',
                    amplitude_peak=context['peak'],measurement_peak=context['peak'],
                    measurement_peak_yx=context['peak_yx'],mge_rejection_reason='fit_failed',
                    fallback_reason='; '.join(a['stage']+'='+a['error'] for a in attempts),
                    optimizer_status='failed_fallback',optimizer_success=False,
                    optimizer_message=attempts[-1]['error'],optimizer_maxiter=stage_config.extended_retry_maxiter)
            result.update(fit_attempts=attempts,foreground_support=context['support'],
                fit_support_indices=context['indices'],fit_support_shape_hw=list(context['mask'].shape))
            if use_cache:
                save_persistent_lens_light_mge_result(cache_dir,key,result)
                if cache_dir is not None:
                    result=load_persistent_lens_light_mge_result(cache_dir,key)
        if not reused and (cache_dir is None or not use_cache):
            result=persistent_lens_light_mge_result(result)
        if primary is None:
            primary=result
        chain.append(dict(radius_pixels=radius,fit_cache_key=key,reused=reused,
                          raw_result_sha256=result_sha256(result),
                          accepted=accepted(result),method=result.get('amplitude_init_method'),
                          restart_evidence_available=bool(result.get('restart_candidates')) or
                          any(a.get('restart_candidates') for a in result.get('fit_attempts', []))))
        if accepted(result):
            selected=dict(result)
            break
    else:
        # Retain established primary-aperture measurement-peak semantics.
        prepare(replace(config,recovery_radius_pixels=None))
        selected=dict(primary)
        key=chain[0]['fit_cache_key']
        radius=radii[0]
    if config.recovery_radius_pixels is not None:
        selected.update(aperture_policy='primary_then_larger_aperture_v1',
            selected_fit_cache_key=key,selected_fit_radius_pixels=radius,aperture_attempts=chain)
    selected["_new_fit_evaluations"]=fit_evaluations
    return selected
