"""Bounded contour producer/NPZ and HLR-boundary tests, without Torch.

Heavy-module functions are loaded verbatim from their source AST; this tests
those exact functions and persisted NPZs, not full production/inference.
"""
import ast
from pathlib import Path
import tempfile
import typing
import unittest
import numpy as np
from utils.effective_epl import (EffectiveEPLFit, evaluate_effective_epl_map,
    isodensity_structure_profile, radial_mass_structure_profile, IsodensityStructureProfile)
from utils.radial_morphology import contour_sequence_status, sample_contour_shape, reporting_shape
ROOT=Path(__file__).resolve().parents[1]


def owner_function(relative,name,namespace):
    tree=ast.parse((ROOT/relative).read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    context=dict(vars(typing),np=np,Path=Path,**namespace)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(ROOT/relative),'exec'),context)
    return context[name]


def circle(radius,cx=0):
    phi=np.linspace(0,2*np.pi,65)
    return np.column_stack((cx+radius*np.cos(phi),radius*np.sin(phi)))


class RadialMorphologyContracts(unittest.TestCase):
    def test_invalid_contour_sequences(self):
        previous=(circle(1),2.,np.pi)
        self.assertEqual(contour_sequence_status(circle(2),1.,4*np.pi,previous),'valid')
        self.assertEqual(contour_sequence_status(circle(2),2.,4*np.pi,previous),'nondecreasing_kappa_level')
        self.assertEqual(contour_sequence_status(circle(.9),1.,.81*np.pi,previous),'nonincreasing_contour_area')
        self.assertEqual(contour_sequence_status(circle(1.1,1),1.,1.21*np.pi,previous),'non_nested_contour')

    def test_sampling_preserves_gaps_axial_branch_and_coverage(self):
        q,p=sample_contour_shape([.4,.6,.8,1.],[.7]*4,[179.,1.,3.,5.],
            [True,True,False,True],[True]*4,[.3,.4,.5,.6,.7,.8,.9,1.,1.1])
        self.assertTrue(np.isnan(q[[0,4,5,6,8]]).all())
        self.assertAlmostEqual(p[2]%180,0.,places=8)
        with self.assertRaises(ValueError):
            sample_contour_shape([.4,.3],[.7,.7],[1.,2.],[True]*2,[True]*2,[.35])

    def test_pa_failures_are_local_and_summary_uses_remaining_reliable_fits(self):
        from utils.radial_morphology import radial_summary, radial_pa_twist_summary
        radius=np.array([.8,1.,1.2,1.4])
        values=np.array([[179.,179.,1.,3.],[1.,1.,3.,np.nan],
                         [np.nan]*4,[np.nan]*4,[np.nan]*4])
        bounds,counts=radial_summary(values,radius,axial=True)
        np.testing.assert_equal(counts,[2,2,2,1])
        self.assertTrue(np.isfinite(bounds[:,:3]).all())
        self.assertTrue(np.isnan(bounds[[0,2],3]).all())
        self.assertAlmostEqual(bounds[1,3],3.)
        np.testing.assert_allclose(bounds[1,:3]%180,[0.,0.,2.],atol=1e-10)
        twist,twist_counts=radial_pa_twist_summary(values,radius)
        self.assertTrue(np.isfinite(twist[:,:3]).all())
        np.testing.assert_equal(twist_counts,counts)
        # A failed PA at one contour breaks only that support interval; q is kept.
        q,pa=sample_contour_shape([.3,.6,1.,1.4,1.8,2.2],[.7]*6,[20.]*6,
            [True]*6,[True,True,False,True,True,True],[.4,.8,1.2,1.6,2.])
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.isnan(pa[[1,2]]).all())
        np.testing.assert_allclose(pa[[0,3,4]],20.)

    def test_reporting_does_not_use_legacy_pa_reliability_flag(self):
        from dataclasses import replace
        fit = EffectiveEPLFit(True, 63.5, 63.5, 0., 0., .98, 30., 1., 2., .5, 0., 15., 45., 1)
        image = evaluate_effective_epl_map((128, 128), fit=fit, pixel_scale=1., einstein_radius_arcsec=30.)
        profile = isodensity_structure_profile(image, pixel_scale=1., einstein_radius_arcsec=30.,
            center_yx=(63.5, 63.5), initial_q=.98, initial_pa_image_deg=30.,
            target_radii_re=(.4,.6,.8,1.,1.2,1.5))
        self.assertTrue(profile.free_fit_success.all())
        ignored_flags = replace(profile, free_pa_reliable=np.zeros_like(profile.free_pa_reliable))
        q, pa = reporting_shape(ignored_flags, target=np.asarray(profile.radius_re))
        self.assertTrue(np.isfinite(pa).all())
        self.assertTrue(np.isfinite(q).all())
        failed = replace(profile, free_fit_success=np.zeros_like(profile.free_fit_success))
        q, pa = reporting_shape(failed, target=np.asarray(profile.radius_re))
        self.assertTrue(np.isnan(pa).all())
        self.assertTrue(np.isnan(q).all())

    def test_real_profile_writer_roundtrip(self):
        fit=EffectiveEPLFit(True,63.5,63.5,0.,0.,.75,22.,1.,2.,.5,0.,15.,45.,1)
        image=evaluate_effective_epl_map((128,128),fit=fit,pixel_scale=1.,einstein_radius_arcsec=30.)
        profile=isodensity_structure_profile(image,pixel_scale=1.,einstein_radius_arcsec=30.,
            center_yx=(63.5,63.5),initial_q=.75,initial_pa_image_deg=22.,target_radii_re=(.4,.6,.8,1.,1.2,1.5))
        self.assertTrue(profile.contour_profile_valid.all())
        q,pa=reporting_shape(profile)
        self.assertGreater(np.isfinite(q).sum(),2)
        np.testing.assert_allclose(q[np.isfinite(q)],.75,atol=.02)
        np.testing.assert_allclose(pa[np.isfinite(pa)],22.,atol=1.)
        density=radial_mass_structure_profile(image,pixel_scale=1.,einstein_radius_arcsec=30.,center_yx=(63.5,63.5))
        np.testing.assert_allclose(density.gamma_prime[2:7],2.,atol=.06)
        write=owner_function('utils/production_report.py','_write_isodensity_structure_profiles',
            dict(IsodensityStructureProfile=IsodensityStructureProfile,reporting_shape=reporting_shape))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mass_isodensity_profiles.npz'
            self.assertTrue(write(path,[{'sample_id':'run0000_sample0000'}],[profile],[None]))
            with np.load(path,allow_pickle=False) as saved:
                self.assertEqual(int(saved['schema_version']),3)
                np.testing.assert_allclose(saved['profile_q'][0],q,equal_nan=True)
                np.testing.assert_allclose(saved['profile_pa_image_deg'][0],pa,equal_nan=True)
                self.assertEqual(saved['sample_id'].tolist(),['run0000_sample0000'])
                np.testing.assert_array_equal(saved['profile_q_valid'][0],np.isfinite(q))

    def test_extended_contours_and_native_pixel_floor(self):
        fit=EffectiveEPLFit(True,63.5,63.5,0.,0.,.75,22.,1.,2.,.5,0.,10.,30.,1)
        image=evaluate_effective_epl_map((128,128),fit=fit,pixel_scale=1.,einstein_radius_arcsec=20.)
        profile=isodensity_structure_profile(image,pixel_scale=1.,einstein_radius_arcsec=20.,center_yx=(63.5,63.5))
        from utils.production_mass_windows import _isodensity
        profile=_isodensity(image,fit,20.,1.,{'isodensity_structure':{'target_radii_re':[.4,.6,.8,1.,1.2,1.5]}})
        self.assertIn(2.2,profile.target_radius_re)
        self.assertIn(1.5,profile.target_radius_re)
        from utils.mock_radial_mass import profile_settings
        mock_settings=profile_settings({'production':{'isodensity_structure':{'target_radii_re':[.4,.6,.8,1.,1.2,1.5]}}})
        np.testing.assert_equal(mock_settings['contour']['target_radii_re'],profile.target_radius_re)
        q,pa=reporting_shape(profile)
        from utils.radial_morphology import PUBLICATION_SHAPE_RADII_RE
        outer=np.flatnonzero(np.isclose(PUBLICATION_SHAPE_RADII_RE,2.))[0]
        self.assertTrue(np.isfinite(q[outer]))
        self.assertAlmostEqual(q[outer],.75,delta=.02)
        self.assertAlmostEqual(pa[outer],22.,delta=1.)
        small=isodensity_structure_profile(image,pixel_scale=1.,einstein_radius_arcsec=8.,center_yx=(63.5,63.5),target_radii_re=(.2,.3,.4,1.))
        rejected=small.contour_profile_status=='below_native_resolution_floor'
        self.assertTrue(rejected.any())
        self.assertFalse(small.contour_profile_valid[rejected].any())

    def test_hlr_fractional_ten_percent(self):
        fn=owner_function('utils/mock_evaluation_report.py','_fractional_size_recovery_pass_matrix',{})
        values=np.array([[.9,1.1,1.10001,.89999,1.2,0.,np.nan,-1.]])
        evaluable,passed,eligible,error=fn(values,np.ones(8),np.ones(8,dtype=bool),abs_frac_threshold=.1)
        self.assertEqual(passed.tolist(),[[True,True,False,False,False,False,False,False]])
        self.assertFalse(evaluable[0,5:].any())
        self.assertAlmostEqual(error[0,4],.2)
        from utils.mock_reporting_plotting import RADIUS_DISPLAY
        specs=owner_function('utils/mock_evaluation_report.py','_recovery_column_specifications',
            dict(RADIUS_DISPLAY=RADIUS_DISPLAY,ER_RECOVERY_ABS_FRAC_THRESHOLD=.1,SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD=.1))
        self.assertEqual(specs({})[1]['thresholds'],(-.1,.1))
        with self.assertRaises(ValueError):
            specs({'source_r50_recovery_abs_log10_threshold':.1})


if __name__=='__main__':
    unittest.main()
