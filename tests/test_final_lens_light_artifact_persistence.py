from pathlib import Path

import numpy as np

from utils.spatial import SpatialCrop
from utils.utils import _save_final_artifacts_per_sample_lens_light


def _identity_crop(pixels=5, fov=1.0):
    return SpatialCrop(
        field_name="lens_light",
        native_pixels=pixels,
        native_fov_arcsec=fov,
        measurement_fov_arcsec=fov,
        start=0,
        stop=pixels,
        crop_pixels=pixels,
        crop_fov_arcsec=fov,
        pixel_scale_arcsec=fov / (pixels - 1),
    )


def test_lens_light_final_states_save_without_reference_residual(tmp_path):
    pixels = 5
    x_prior = np.full((pixels, pixels), 2.0, dtype=np.float32)
    z_external = np.full((pixels, pixels), 7.0, dtype=np.float32)
    yhat = np.full((pixels, pixels), 9.0, dtype=np.float32)
    resid_y = np.zeros((pixels, pixels), dtype=np.float32)
    resid_yn = np.zeros((pixels, pixels), dtype=np.float32)

    _save_final_artifacts_per_sample_lens_light(
        tmp_path / "final" / "00000" / "run0000" / "pnpdm",
        measurement_crop=_identity_crop(pixels),
        x0hat_np=x_prior,
        z_np=z_external,
        yhat_np=yhat,
        resid_light_np=None,
        resid_y_np=resid_y,
        resid_yn_np=resid_yn,
    )

    recon = tmp_path / "final" / "00000" / "run0000" / "pnpdm" / "recon"
    residuals = tmp_path / "final" / "00000" / "run0000" / "pnpdm" / "residuals"
    np.testing.assert_allclose(np.load(recon / "lens_light_x0hat_final.npy"), x_prior)
    np.testing.assert_allclose(np.load(recon / "lens_light_z_final.npy"), z_external)
    assert (recon / "lens_light_x0hat_final.png").is_file()
    assert (recon / "lens_light_z_final.png").is_file()
    assert not (residuals / "residual_lens_light.npy").exists()
    assert not (residuals / "residual_lens_light.png").exists()
    assert (residuals / "residual_y.npy").is_file()
    assert (residuals / "residual_y_n_norm.npy").is_file()
