"""Explicit saved-analysis radius override; no Torch/inference installation."""
import argparse
import ast
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import yaml
from test_radial_morphology_reporting import owner_function


class Tensor(np.ndarray):
    """Only the tensor-axis transport used before the production-builder boundary."""
    def unsqueeze(self, axis):
        return np.expand_dims(self,axis).view(Tensor)
    def expand(self,*shape):
        shape=tuple(self.shape[i] if v == -1 else v for i,v in enumerate(shape))
        return np.broadcast_to(self,shape).view(Tensor)


class RadialRebuildControls(unittest.TestCase):
    def test_cli_accepts_explicit_radius_grid(self):
        script=Path(__file__).resolve().parents[1]/'scripts/production/rebuild_existing_production.py'
        node=next(n for n in ast.parse(script.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_parse_args')
        ns=dict(argparse=argparse,Path=Path,DEFAULT_SEARCH_ROOT=Path('/unused'))
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(script),'exec'),ns)
        with patch.object(sys,'argv',[str(script),'--isodensity-radii-re','.2','.3','1','2','2.2']):
            args=ns['_parse_args']()
        self.assertEqual(args.isodensity_radii_re,[.2,.3,1.,2.,2.2])

    def test_override_reuse_and_failed_build_preserve_review_controls(self):
        image=np.zeros((1,1,4,4)).view(Tensor)
        cache=dict(y_n=image,full_y_samples=image[None],full_source_samples=image[None],
            full_convergence_samples=image[None],pixel_scales=dict(source=.1,convergence=.1,lens_light=.1),
            production_candidate_rows=[{}],production_source_geometry_rows=[{}],
            production_config={},observation_meta={})
        original=dict(isodensity_structure=dict(target_radii_re=[.4,.6,.8,1.,1.2,1.5]))
        captured=[]
        def build(**kwargs):
            captured.append(kwargs['production_config'])
            return {}
        ns=dict(tempfile=tempfile,yaml=yaml,
            _load_production_rebuild_cache_context=lambda root:(cache,original,{}),
            validate_production_mass_windows=lambda config:None,
            _require_production_evaluation_cache=lambda *args:None,
            _resolve_rebuild_component_ownership=lambda *args:{},
            _refresh_cached_scalar_rows=lambda cache,rows,**kwargs:rows,build_production_report=build)
        fn=owner_function('utils/production_report.py','rebuild_production_report_from_cache',ns)
        with tempfile.TemporaryDirectory() as tmp, patch("utils.numerical_cache.production_numerical_cache", return_value=None):
            root=Path(tmp);prod=root/'production';prod.mkdir()
            review=prod/'review.yaml';review.write_text('representative: reviewed\n')
            radii=[.2,.3,1.,2.,2.2]
            fn(root,isodensity_radii_re=radii)
            path=prod/'radial_profile_config.yaml';before=path.read_bytes()
            self.assertEqual(captured[-1]['isodensity_structure']['target_radii_re'],radii)
            self.assertEqual(original['isodensity_structure']['target_radii_re'],[.4,.6,.8,1.,1.2,1.5])
            fn.__globals__["_load_production_rebuild_cache_context"] = lambda root: (_ for _ in ()).throw(AssertionError("duplicate load"))
            fn(root, cache_context=(cache, original, {}))
            fn.__globals__["_load_production_rebuild_cache_context"] = lambda root:(cache, original, {})
            self.assertEqual(captured[-1]['isodensity_structure']['target_radii_re'],radii)
            def fail(**kwargs):raise RuntimeError('builder boundary failure')
            fn.__globals__['build_production_report']=fail
            with self.assertRaisesRegex(RuntimeError,'builder boundary'):
                fn(root,isodensity_radii_re=[.3,1.,2.])
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(review.read_text(),'representative: reviewed\n')
            with self.assertRaisesRegex(ValueError,'positive, finite and increasing'):
                fn(root,isodensity_radii_re=[1.,.3])


if __name__=='__main__':unittest.main()
