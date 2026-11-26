"""Content-addressed fixed/free EPL fit pairs; presentation-independent, no pickle."""
from dataclasses import fields
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import scipy
from utils.effective_epl import EffectiveEPLFit, MASS_SCALAR_VERSION, EPL_NUMERICAL_VERSION

MASS_FIT_CACHE_VERSION = 'fixed_free_epl_pair_v1'


def _json(value):
    """Canonical private JSON, retaining IEEE nonfinite diagnostics explicitly."""
    if isinstance(value, dict):
        return {str(k):_json(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value,float) and not np.isfinite(value):
        return {'__ieee_float__': 'nan' if np.isnan(value) else ('inf' if value>0 else '-inf')}
    return value


def _restore(value):
    if isinstance(value,dict):
        if set(value)=={'__ieee_float__'}:
            return float(value['__ieee_float__'])
        return {k:_restore(v) for k,v in value.items()}
    if isinstance(value,list):
        return [_restore(v) for v in value]
    return value


def _bytes(value):
    return json.dumps(_json(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def _fit(value):
    value=_restore(value)
    if not isinstance(value,dict) or set(value)!={f.name for f in fields(EffectiveEPLFit)}:
        raise ValueError('Unexpected EPL fit fields')
    if type(value['success']) is not bool or type(value['fit_pixel_count']) is not int or value['fit_pixel_count']<0:
        raise ValueError('Invalid fit status/count')
    if not isinstance(value['parameter_diagnostics'],dict) or value['mass_scalar_version']!=MASS_SCALAR_VERSION:
        raise ValueError('Invalid diagnostics or scalar version')
    for field in fields(EffectiveEPLFit):
        if field.name not in {'success','fit_pixel_count','message','parameter_diagnostics','mass_scalar_version'}:
            if type(value[field.name]) not in (int,float):
                raise ValueError('Invalid numerical fit field: '+field.name)
    if value['success']:
        for key in ('center_y_pix','center_x_pix','q','pa_image_deg','t','gamma_prime','normalization_at_re'):
            if not np.isfinite(value[key]):raise ValueError('Nonfinite successful fit: '+key)
    return EffectiveEPLFit(**value)


class MassFitCache:
    def __init__(self, directory):
        self.directory=Path(directory)
        self.hits=0;self.misses=0

    def get_or_compute(self, image, specification, compute):
        image=np.ascontiguousarray(image)
        policy=dict(cache_version=MASS_FIT_CACHE_VERSION,numerical_version=EPL_NUMERICAL_VERSION,
                    mass_scalar_version=MASS_SCALAR_VERSION,numpy=np.__version__,scipy=scipy.__version__)
        identity=dict(policy=policy,specification=specification,shape=list(image.shape),dtype=image.dtype.str)
        digest=hashlib.sha256(_bytes(identity)+b'\0'+image.tobytes()).hexdigest()
        shard=self.directory/digest[:2];shard.mkdir(parents=True,exist_ok=True)
        path=shard/(digest+'.json')
        # Stable shard locks bound lock-file count and serialize identical-key writers.
        with (shard/'.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if path.is_file():
                try:
                    record=json.loads(path.read_bytes())
                    if record['schema_version']!=1 or record['input_sha256']!=digest or record['identity']!=_json(identity):
                        raise ValueError('Identity/schema mismatch')
                    payload=record['fits']
                    if hashlib.sha256(_bytes(payload)).hexdigest()!=record['payload_sha256']:
                        raise ValueError('Payload checksum mismatch')
                    if set(payload)!={'fixed','free'}:raise ValueError('Missing fit pair')
                    pair=(_fit(payload['fixed']),_fit(payload['free']))
                except (ValueError,KeyError,TypeError,UnicodeError) as error:
                    raise ValueError(f'Invalid EPL fit cache {path}; remove this entry and rerun: {error}') from error
                self.hits+=1
                return pair
            self.misses+=1
            fixed,free=compute() # Exceptions never publish an entry.
            payload=_json(dict(fixed=fixed.to_dict(),free=free.to_dict()))
            pair=(_fit(payload['fixed']),_fit(payload['free']))
            record=dict(schema_version=1,input_sha256=digest,identity=_json(identity),fits=payload,
                        payload_sha256=hashlib.sha256(_bytes(payload)).hexdigest())
            temporary=None
            try:
                with tempfile.NamedTemporaryFile(dir=shard,prefix='.pending-',delete=False) as stream:
                    temporary=Path(stream.name)
                    stream.write(_bytes(record));stream.flush();os.fsync(stream.fileno())
                os.replace(temporary,path)
            finally:
                if temporary is not None:temporary.unlink(missing_ok=True)
            return pair

    def summary(self):
        return dict(directory=str(self.directory),version=MASS_FIT_CACHE_VERSION,
                    numerical_version=EPL_NUMERICAL_VERSION,hits=self.hits,misses=self.misses)
