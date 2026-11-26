import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import math
from typing import NamedTuple, Union

from .geometry import StrongLensingGeometry
from .lensing_discretization import (
    deflection_green_kernels_numpy,
    native_center_coordinates,
)

DTYPE = torch.float32


class SourceRaytrace(NamedTuple):
    alpha_x: torch.Tensor
    alpha_y: torch.Tensor
    source_pixel_i: torch.Tensor
    source_pixel_j: torch.Tensor
    sampling_grid: torch.Tensor

# ----- Coefficient helpers -----
def _central_first_coeffs(order):
    if order == 2:
        return torch.tensor([-0.5, 0., 0.5])
    if order == 4:
        return torch.tensor([1/12, -2/3, 0., 2/3, -1/12])
    if order == 6:
        return torch.tensor([-1/60, 3/20, -3/4, 0., 3/4, -3/20, 1/60])
    raise ValueError("order must be 2, 4, or 6")

def _forward_first_coeffs(order):
    if order == 2:
        return torch.tensor([-3/2, 2., -1/2])
    if order == 4:
        return torch.tensor([-25/12, 4., -3., 4/3, -1/4])
    if order == 6:
        return torch.tensor([-49/20, 6., -15/2, 20/3, -15/4, 6/5, -1/6])
    raise ValueError("order must be 2, 4, or 6")

def _backward_first_coeffs(order):
    if order == 2:
        return torch.tensor([3/2, -2., 1/2])
    if order == 4:
        return torch.tensor([25/12, -4., 3., -4/3, 1/4])
    if order == 6:
        return torch.tensor([49/20, -6., 15/2, -20/3, 15/4, -6/5, 1/6])
    raise ValueError("order must be 2, 4, or 6")


# ----- Vectorized high-order gradient -----
def gradient_high_order_like_torch(img: torch.Tensor,
                                   dx: Union[float, torch.Tensor],
                                   dy: Union[float, torch.Tensor] = None,
                                   order: int = 4):
    """
    Compute (d/dx, d/dy) for img [B,C,H,W] using high-order central stencils
    in the interior and one-sided stencils at boundaries.
    """
    assert img.ndim == 4, "img must be [B,C,H,W]"
    B, C, H, W = img.shape
    if dy is None:
        dy = dx
    half = order // 2
    if H < order+1 or W < order+1:
        raise ValueError(f"H,W must be >= {order+1} for order={order}")

    device, dtype = img.device, img.dtype

    # ----- Central kernels -----
    kc = _central_first_coeffs(order).to(device=device, dtype=dtype)
    kx = kc.view(1,1,1,-1).expand(C,-1,-1,-1)
    ky = kc.view(1,1,-1,1).expand(C,-1,-1,-1)

    # Pad interior to keep same size.  These tiny depthwise stencil
    # convolutions can trigger unsupported cuDNN v8 execution plans on some
    # clusters; use PyTorch's native path only for this derivative helper.
    pad = half
    if img.is_cuda:
        with torch.backends.cudnn.flags(enabled=False):
            dimg_dx = F.conv2d(F.pad(img, (pad,pad,0,0)), kx, groups=C) / dx
            dimg_dy = F.conv2d(F.pad(img, (0,0,pad,pad)), ky, groups=C) / dy
    else:
        dimg_dx = F.conv2d(F.pad(img, (pad,pad,0,0)), kx, groups=C) / dx
        dimg_dy = F.conv2d(F.pad(img, (0,0,pad,pad)), ky, groups=C) / dy

    # ----- One-sided coefficients -----
    cfwd = _forward_first_coeffs(order).to(device=device, dtype=dtype)
    cbwd = _backward_first_coeffs(order).to(device=device, dtype=dtype)
    n = order+1  # stencil length

    # ---- X boundaries ----
    # Left
    left_idx = torch.arange(half, device=device)
    k_idx = torch.arange(n, device=device)
    left_vals = img[..., left_idx.unsqueeze(1) + k_idx.unsqueeze(0)]
    dimg_dx[..., :half] = (left_vals * cfwd.view(1,1,-1)).sum(-1) / dx
    # Right
    right_idx = W - half + torch.arange(half, device=device)
    right_vals = img[..., right_idx.unsqueeze(1) - k_idx.unsqueeze(0)]
    dimg_dx[..., -half:] = (right_vals * cbwd.view(1,1,-1)).sum(-1) / dx

    # ---- Y boundaries ----
    # Top
    top_idx = torch.arange(half, device=device)
    top_vals = img[..., top_idx.unsqueeze(1) + k_idx.unsqueeze(0), :]
    dimg_dy[..., :half, :] = (top_vals * cfwd.view(1,1,-1,1)).sum(-2) / dy
    # Bottom
    bottom_idx = H - half + torch.arange(half, device=device)
    bottom_vals = img[..., bottom_idx.unsqueeze(1) - k_idx.unsqueeze(0), :]
    dimg_dy[..., -half:, :] = (bottom_vals * cbwd.view(1,1,-1,1)).sum(-2) / dy

    return dimg_dx, dimg_dy

# Pytorch implementation of ray tracing model from https://github.com/AlexandreAdam/Censai/blob/master/censai/physical_model.py
# https://doi.org/10.3847/1538-4357/accf84
class PhysicalModel(nn.Module):
    def __init__(
            self,
            *,
            geometry: StrongLensingGeometry,
            method="fft",
            raytracer=None,
            kappa_interp_mode="deflection",
    ):
        super().__init__()
        if not isinstance(geometry, StrongLensingGeometry):
            raise TypeError(
                "geometry must be a StrongLensingGeometry instance; "
                f"got {type(geometry).__name__}"
            )
        self.geometry = geometry
        if method not in ["conv2d", "fft"]:  # Original also mentions unet, fft but only conv2d is partly shown
            raise ValueError(f"Method {method} not currently supported in this PyTorch version. Only 'conv2d'.")
        if kappa_interp_mode not in ["kappa", "deflection"]:
            raise ValueError(
                f"kappa_interp_mode must be one of ['kappa', 'deflection'], got {kappa_interp_mode!r}"
            )
        self.method = method
        self.raytracer = raytracer
        self.kappa_interp_mode = kappa_interp_mode

        self.DTYPE = DTYPE

        self.set_deflection_angle_vars()

    @property
    def pixels(self):
        return self.geometry.image_pixels

    @property
    def src_pixels(self):
        return self.geometry.source_pixels

    @property
    def kappa_pixels(self):
        return self.geometry.kappa_pixels

    @property
    def lens_light_pixels(self):
        return self.geometry.lens_light_pixels

    @property
    def image_fov(self):
        return self.geometry.image_fov

    @property
    def src_fov(self):
        return self.geometry.source_fov

    @property
    def source_grid_center(self):
        return self.geometry.source_grid_center

    @property
    def source_center_x(self):
        return self.geometry.source_center_x

    @property
    def source_center_y(self):
        return self.geometry.source_center_y

    @property
    def kappa_fov(self):
        return self.geometry.kappa_fov

    @property
    def lens_light_fov(self):
        return self.geometry.lens_light_fov

    @staticmethod
    def _safe_divide(num, denominator):
        zeros = torch.zeros_like(num, dtype=num.dtype, device=num.device)
        condition = denominator != 0
        return torch.where(condition, num / denominator, zeros)

    def _build_conv_kernels(self, pixel_scale, grid_pixels):
        x_np, y_np = deflection_green_kernels_numpy(
            grid_pixels=int(grid_pixels),
            pixel_scale_arcsec=float(pixel_scale),
        )
        xconv_kernel = torch.from_numpy(x_np).to(dtype=self.DTYPE)
        yconv_kernel = torch.from_numpy(y_np).to(dtype=self.DTYPE)
        return (
            xconv_kernel.unsqueeze(0).unsqueeze(0).to(self.DTYPE),
            yconv_kernel.unsqueeze(0).unsqueeze(0).to(self.DTYPE),
        )

    def set_deflection_angle_vars(self):
        self.dx_image = float(self.geometry.image_pixel_scale)
        self.dx_kap = float(self.geometry.kappa_pixel_scale)

        xconv_kernel_im, yconv_kernel_im = self._build_conv_kernels(self.dx_image, self.pixels)
        self.register_buffer('xconv_kernel_im', xconv_kernel_im)
        self.register_buffer('yconv_kernel_im', yconv_kernel_im)

        xconv_kernel_kap, yconv_kernel_kap = self._build_conv_kernels(self.dx_kap, self.kappa_pixels)
        self.register_buffer('xconv_kernel_kap', xconv_kernel_kap)
        self.register_buffer('yconv_kernel_kap', yconv_kernel_kap)

        _x_im_coords = torch.from_numpy(native_center_coordinates(
            grid_pixels=self.pixels,
            pixel_scale_arcsec=self.dx_image,
        )).to(dtype=self.DTYPE)
        _xx_im, _yy_im = torch.meshgrid(_x_im_coords, _x_im_coords, indexing="xy")

        self.register_buffer('ximage', _xx_im.unsqueeze(0).unsqueeze(0).to(self.DTYPE))
        self.register_buffer('yimage', _yy_im.unsqueeze(0).unsqueeze(0).to(self.DTYPE))

        _x_kap_grid_coords = torch.from_numpy(native_center_coordinates(
            grid_pixels=self.kappa_pixels,
            pixel_scale_arcsec=self.dx_kap,
        )).to(dtype=self.DTYPE)
        _xx_kap_grid, _yy_kap_grid = torch.meshgrid(_x_kap_grid_coords, _x_kap_grid_coords, indexing="xy")

        self.register_buffer('xkappa', _xx_kap_grid.unsqueeze(0).unsqueeze(0).to(self.DTYPE))
        self.register_buffer('ykappa', _yy_kap_grid.unsqueeze(0).unsqueeze(0).to(self.DTYPE))

        self.register_buffer(
            'kappa_to_image_warp',
            self._build_target_warp(
                field_geometry=self.geometry.kappa_grid,
                x_target=self.ximage,
                y_target=self.yimage,
            ),
        )
        self.register_buffer(
            'lens_light_to_image_warp',
            self._build_target_warp(
                field_geometry=self.geometry.lens_light_grid,
                x_target=self.ximage,
                y_target=self.yimage,
            ),
        )

        self._register_fft_kernel_cache(
            prefix='image',
            xconv_kernel=self.xconv_kernel_im,
            yconv_kernel=self.yconv_kernel_im,
            grid_pixels=self.pixels,
        )
        self._register_fft_kernel_cache(
            prefix='kappa',
            xconv_kernel=self.xconv_kernel_kap,
            yconv_kernel=self.yconv_kernel_kap,
            grid_pixels=self.kappa_pixels,
        )

    def _register_fft_kernel_cache(self, *, prefix, xconv_kernel, yconv_kernel, grid_pixels):
        kernel_h, kernel_w = xconv_kernel.shape[-2:]
        full_h = int(grid_pixels) + int(kernel_h) - 1
        full_w = int(grid_pixels) + int(kernel_w) - 1
        complex_dtype = torch.complex64 if xconv_kernel.dtype == torch.float32 else torch.complex128
        x_fft = torch.fft.fft2(xconv_kernel.flip(-2, -1).to(complex_dtype), s=(full_h, full_w))
        y_fft = torch.fft.fft2(yconv_kernel.flip(-2, -1).to(complex_dtype), s=(full_h, full_w))
        self.register_buffer(f'{prefix}_xconv_kernel_fft', x_fft)
        self.register_buffer(f'{prefix}_yconv_kernel_fft', y_fft)

    def _solve_deflection_on_grid(
        self,
        kappa_grid,
        xconv_kernel,
        yconv_kernel,
        xconv_kernel_fft,
        yconv_kernel_fft,
        dx,
        grid_pixels,
    ):
        if tuple(kappa_grid.shape[-2:]) != (int(grid_pixels), int(grid_pixels)):
            raise ValueError(
                f"Deflection input shape {tuple(kappa_grid.shape[-2:])} does not match configured "
                f"grid {(int(grid_pixels), int(grid_pixels))}"
            )
        if self.method == "conv2d":
            alpha_x = F.conv2d(kappa_grid, xconv_kernel, padding='same') * (dx**2 / math.pi)
            alpha_y = F.conv2d(kappa_grid, yconv_kernel, padding='same') * (dx**2 / math.pi)
        elif self.method == "fft":
            if kappa_grid.dtype != xconv_kernel.dtype:
                raise TypeError(
                    f"FFT deflection requires kappa dtype {xconv_kernel.dtype}, got {kappa_grid.dtype}"
                )
            height, width = kappa_grid.shape[-2:]
            kernel_h, kernel_w = xconv_kernel.shape[-2:]
            full_h = height + kernel_h - 1
            full_w = width + kernel_w - 1
            complex_dtype = torch.complex64 if kappa_grid.dtype == torch.float32 else torch.complex128
            kappa_fft = torch.fft.fft2(kappa_grid.to(complex_dtype), s=(full_h, full_w))
            if xconv_kernel_fft.dtype != complex_dtype or yconv_kernel_fft.dtype != complex_dtype:
                raise TypeError(
                    "Cached FFT kernels do not match the convergence dtype; rebuild PhysicalModel "
                    "with the intended runtime dtype."
                )
            full_x = torch.fft.ifft2(kappa_fft * xconv_kernel_fft, s=(full_h, full_w)).real
            full_y = torch.fft.ifft2(kappa_fft * yconv_kernel_fft, s=(full_h, full_w)).real
            crop_h = kernel_h // 2
            crop_w = kernel_w // 2
            alpha_x = full_x[..., crop_h:crop_h + height, crop_w:crop_w + width] * (dx**2 / math.pi)
            alpha_y = full_y[..., crop_h:crop_h + height, crop_w:crop_w + width] * (dx**2 / math.pi)
        else:
            raise ValueError(f"{self.method} is not in [conv2d,fft]")
        return alpha_x, alpha_y

    def deflection_angle(self, kappa):
        # Input kappa: [B, 1, kappa_pixels, kappa_pixels]
        # Output alpha_x, alpha_y: [B, 1, pixels, pixels]
        if self.kappa_interp_mode == "kappa":
            kappa_im_grid = self._kappa_to_image_grid(kappa)
            alpha_x, alpha_y = self._solve_deflection_on_grid(
                kappa_im_grid,
                self.xconv_kernel_im,
                self.yconv_kernel_im,
                self.image_xconv_kernel_fft,
                self.image_yconv_kernel_fft,
                self.dx_image,
                self.pixels,
            )
        elif self.kappa_interp_mode == "deflection":
            alpha_x_kap, alpha_y_kap = self._solve_deflection_on_grid(
                kappa,
                self.xconv_kernel_kap,
                self.yconv_kernel_kap,
                self.kappa_xconv_kernel_fft,
                self.kappa_yconv_kernel_fft,
                self.dx_kap,
                self.kappa_pixels,
            )
            alpha_x = self._field_to_image_grid(alpha_x_kap)
            alpha_y = self._field_to_image_grid(alpha_y_kap)
        else:
            raise ValueError(f"Unknown kappa_interp_mode={self.kappa_interp_mode}")
        return alpha_x, alpha_y

    def src_coord_to_pix(self, x, y):
        # x, y: physical coordinates, shape [B, 1, pixels, pixels]
        # Output: pixel coordinates on source map, shape [B, 1, pixels, pixels]
        dx = float(self.geometry.source_pixel_scale)
        half = 0.5 * float(self.geometry.source_grid.center_span_arcsec)
        xmin = self.source_center_x - half
        ymin = self.source_center_y - half

        i_coord = (x - xmin) / dx
        j_coord = (y - ymin) / dx
        return i_coord, j_coord

    def kap_coord_to_pix(self, x, y):
        # x, y: physical coordinates, shape [1, 1, pixels, pixels] (from self.xkappa, self.ykappa)
        # Output: pixel coordinates on kappa map, shape [1, 1, pixels, pixels]
        return self._coord_to_pix(x, y, field_geometry=self.geometry.kappa_grid)

    @staticmethod
    def _coord_to_pix(x, y, *, field_geometry):
        dx = float(field_geometry.pixel_scale_arcsec)
        xmin = float(field_geometry.center_x_arcsec) - 0.5 * float(field_geometry.center_span_arcsec)
        ymin = float(field_geometry.center_y_arcsec) - 0.5 * float(field_geometry.center_span_arcsec)
        i_coord = (x - xmin) / dx
        j_coord = (y - ymin) / dx
        return i_coord, j_coord

    @classmethod
    def _build_target_warp(cls, *, field_geometry, x_target, y_target):
        x_coord_pix, y_coord_pix = cls._coord_to_pix(
            x_target,
            y_target,
            field_geometry=field_geometry,
        )
        norm_factor = 2.0 / (int(field_geometry.pixels) - 1)
        grid_x_norm = x_coord_pix * norm_factor - 1.0
        grid_y_norm = y_coord_pix * norm_factor - 1.0
        return torch.cat(
            (grid_x_norm.permute(0, 2, 3, 1), grid_y_norm.permute(0, 2, 3, 1)),
            dim=-1,
        )

    @staticmethod
    def _field_to_target_grid(field, *, field_pixels, warp):
        if field.ndim != 4:
            raise ValueError(f"field must be [B,C,H,W], got {tuple(field.shape)}")
        if field.shape[-2] != field.shape[-1]:
            raise ValueError(f"field must be square, got {tuple(field.shape[-2:])}")
        if int(field.shape[-1]) != int(field_pixels):
            raise ValueError(
                f"field_pixels={field_pixels} does not match actual field shape {tuple(field.shape[-2:])}"
            )
        if warp.shape[0] != 1:
            raise ValueError(f"Static resampling warp must have batch size 1, got {tuple(warp.shape)}")
        return F.grid_sample(
            field,
            warp.expand(field.shape[0], -1, -1, -1),
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        )

    def _kappa_to_image_grid(self, kappa):
        return self._field_to_target_grid(
            kappa,
            field_pixels=self.kappa_pixels,
            warp=self.kappa_to_image_warp,
        )

    def _field_to_image_grid(self, field):
        return self._field_to_target_grid(
            field,
            field_pixels=self.kappa_pixels,
            warp=self.kappa_to_image_warp,
        )

    def lens_light_to_image_grid(self, lens_light):
        return self._field_to_target_grid(
            lens_light,
            field_pixels=self.lens_light_pixels,
            warp=self.lens_light_to_image_warp,
        )

    def source_raytrace(self, kappa, *, deflection_scale=1.0):
        if kappa.ndim != 4 or int(kappa.shape[1]) != 1:
            raise ValueError(f"kappa must be [B,1,H,W], got {tuple(kappa.shape)}")
        deflection_scale = float(deflection_scale)
        if not np.isfinite(deflection_scale) or deflection_scale <= 0.0:
            raise ValueError(
                f"deflection_scale must be finite and positive, got {deflection_scale}"
            )
        alpha_x, alpha_y = self.deflection_angle(kappa)
        x_src = self.ximage - deflection_scale * alpha_x
        y_src = self.yimage - deflection_scale * alpha_y
        source_pixel_i, source_pixel_j = self.src_coord_to_pix(x_src, y_src)
        norm_factor = 2.0 / (self.src_pixels - 1)
        grid_x_norm = source_pixel_i * norm_factor - 1.0
        grid_y_norm = source_pixel_j * norm_factor - 1.0
        sampling_grid = torch.cat(
            (grid_x_norm.permute(0, 2, 3, 1), grid_y_norm.permute(0, 2, 3, 1)),
            dim=-1,
        )
        return SourceRaytrace(
            alpha_x=alpha_x,
            alpha_y=alpha_y,
            source_pixel_i=source_pixel_i,
            source_pixel_j=source_pixel_j,
            sampling_grid=sampling_grid,
        )

    def sample_source(self, source, raytrace):
        if not isinstance(raytrace, SourceRaytrace):
            raise TypeError("sample_source requires a SourceRaytrace produced by source_raytrace")
        if source.ndim != 4:
            raise ValueError(f"source must be [B,C,H,W], got {tuple(source.shape)}")
        if tuple(source.shape[-2:]) != (self.src_pixels, self.src_pixels):
            raise ValueError(
                f"source shape {tuple(source.shape[-2:])} does not match configured "
                f"source grid {(self.src_pixels, self.src_pixels)}"
            )
        if source.shape[0] != raytrace.sampling_grid.shape[0]:
            raise ValueError(
                f"source batch {source.shape[0]} does not match raytrace batch "
                f"{raytrace.sampling_grid.shape[0]}"
            )
        return F.grid_sample(
            source,
            raytrace.sampling_grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        )

    def convolve_with_psf(self, images, psf):
        """PSF-convolve image tensors without mixing photometric bands.

        images: [B,C,H,W]
        psf forms supported:
          [1,1,kH,kW]            shared across batch and bands
          [C,1,kH,kW]            shared across batch, per band
          [B,1,kH,kW]            per sample, shared across bands
          [B,C,kH,kW]            per sample and per band
          [B,C,1,kH,kW]          per sample and per band, explicit in-channel dim
        """
        if images.ndim != 4:
            raise ValueError(f"images must be [B,C,H,W], got {tuple(images.shape)}")
        B, C, H, W = images.shape
        psf = torch.as_tensor(psf, dtype=images.dtype, device=images.device)
        if psf.ndim == 2:
            psf = psf[None, None]
        elif psf.ndim == 3:
            # [N,kH,kW] -> [N,1,kH,kW]
            psf = psf[:, None]
        elif psf.ndim == 5:
            if psf.shape[2] != 1:
                raise ValueError(f"5D PSF must be [B,C,1,kH,kW], got {tuple(psf.shape)}")
            psf = psf[:, :, 0]
        elif psf.ndim != 4:
            raise ValueError(f"Unsupported PSF shape {tuple(psf.shape)}")

        if psf.ndim == 4 and psf.shape[1] == 1:
            n = psf.shape[0]
            if n == 1:
                x = images.reshape(B * C, 1, H, W)
                y = F.conv2d(x, psf.view(1, 1, *psf.shape[-2:]), stride=1, padding="same")
                return y.reshape(B, C, H, W)
            elif n == C:
                kernel = psf.view(1, C, 1, *psf.shape[-2:]).expand(B, C, 1, *psf.shape[-2:]).reshape(B * C, 1, *psf.shape[-2:])
            elif n == B:
                kernel = psf.view(B, 1, 1, *psf.shape[-2:]).expand(B, C, 1, *psf.shape[-2:]).reshape(B * C, 1, *psf.shape[-2:])
            elif n == B * C:
                kernel = psf.view(B * C, 1, *psf.shape[-2:])
            else:
                raise ValueError(f"PSF first dimension {n} is not compatible with B={B}, C={C}.")
        elif psf.ndim == 4 and psf.shape[0] == B and psf.shape[1] == C:
            kernel = psf.reshape(B * C, 1, *psf.shape[-2:])
        else:
            raise ValueError(f"Unsupported PSF shape {tuple(psf.shape)} for B={B}, C={C}.")

        x = images.reshape(1, B * C, H, W)
        y = F.conv2d(x, kernel, stride=1, padding="same", groups=B * C)
        return y.reshape(B, C, H, W)

    def forward(self, source, kappa, psf):
        raytrace = self.source_raytrace(kappa)
        im = self.sample_source(source, raytrace)
        return self.convolve_with_psf(im, psf)

    def forward_with_lens_light(self, source, kappa, lens_light, psf):
        raytrace = self.source_raytrace(kappa)
        im = self.sample_source(source, raytrace)
        im = im + self.lens_light_to_image_grid(lens_light)
        return self.convolve_with_psf(im, psf)

    def noisy_forward(self, source, kappa, noise_rms, psf): #deplted
        raytrace = self.source_raytrace(kappa)
        im = self.sample_source(source, raytrace)
        
        _noise_rms_tensor = torch.as_tensor(noise_rms, dtype=im.dtype, device=im.device)
        _noise_rms_b = _noise_rms_tensor.view(-1, 1, 1, 1) 

        noise = torch.randn_like(im) * _noise_rms_b
        
        out = self.convolve_with_psf(im, psf)
        out = out + noise
        return out

    def psf_models(self, psf_fwhm, cutout_size=16):
        # psf_fwhm: scalar or [B]

        _psf_fwhm_tensor = torch.as_tensor(psf_fwhm, dtype=self.ximage.dtype, device=self.ximage.device)
        psf_sigma_val = 2 * math.sqrt(2 * math.log(2.0))
        psf_sigma = _psf_fwhm_tensor.view(-1, 1, 1, 1) / psf_sigma_val

        r_squared = self.ximage**2 + self.yimage**2 
        psf = torch.exp(-0.5 * r_squared / (psf_sigma**2 + 1e-6)) # Add epsilon for stability if sigma is too small

        offset_height = self.pixels // 2 - cutout_size // 2
        offset_width = self.pixels // 2 - cutout_size // 2
        
        psf_cropped = psf[:, :, offset_height : offset_height + cutout_size, offset_width : offset_width + cutout_size]
        
        normalization_sum = psf_cropped.sum(dim=(1, 2, 3), keepdim=True)
        psf_normalized = torch.where(normalization_sum != 0, psf_cropped / normalization_sum, psf_cropped)
        
        return psf_normalized

    # extra functionalities of deriving potential/deflection/convergence map from each other and magnification
    def convergence_from_deflection(self, alphas: torch.Tensor, order: int = 4):
        """
        κ = 0.5 * (∂α_x/∂x + ∂α_y/∂y), using high-order scheme.
        alphas: [B,2,H,W]
        """
        if alphas.ndim != 4 or alphas.shape[1] != 2:
            raise ValueError("alphas must have shape [B,2,H,W]")
        dx = self.dx_kap
        alpha_x = alphas[:, 0:1, :, :]
        alpha_y = alphas[:, 1:1+1, :, :]

        if order is None:
            # Only need partials along their own axis
            da_x_dx = torch.gradient(alpha_x, spacing=dx, dim=3)[0]  # ∂α_x/∂x
            da_y_dy = torch.gradient(alpha_y, spacing=dx, dim=2)[0]  # ∂α_y/∂y
        else:
            da_x_dx, _ = gradient_high_order_like_torch(alpha_x, dx=dx, order=order)
            _, da_y_dy = gradient_high_order_like_torch(alpha_y, dx=dx, order=order)

        kappa = 0.5 * (da_x_dx + da_y_dy)
        return kappa

    def potential_from_convergence(self, kappa, bc="isolated-fft"):
        """
        Solve Poisson equation ∇²ψ = 2κ using FFTs.

        Args:
            kappa (torch.Tensor): [B, 1, H, W] convergence map
            bc (str): boundary condition type
                    "isolated-fft" -> FFT convolution with Green's function + zero padding

        Returns:
            psi (torch.Tensor): [B, 1, H, W] deflection potential
        """
        B, _, H, W = kappa.shape
        dx = self.dx_kap

        # ---------------- Isolated BC (FFT conv) ---------------- #
        if bc == "isolated-fft":
            B, C, H, W = kappa.shape
            assert C == 1, "Only single channel κ is supported"

            # --- choose padded size (2N, ensure odd size like reference) ---
            num_pix = 2 * max(H, W)
            if num_pix % 2 == 0:
                num_pix += 1

            # --- coordinate grid for kernel ---
            y = (torch.arange(num_pix, device=kappa.device, dtype=kappa.dtype) - num_pix // 2) * dx
            x = (torch.arange(num_pix, device=kappa.device, dtype=kappa.dtype) - num_pix // 2) * dx
            yy, xx = torch.meshgrid(y, x, indexing="ij")

            r2 = xx**2 + yy**2
            r2_max = r2.max()
            # avoid singularity
            r2 = torch.clamp(r2, min=(dx/2)**2)

            # kernel = log(r/r_max)
            kernel = torch.log(r2 / r2_max) / 2.0
            kernel = torch.fft.ifftshift(kernel)  # center for FFT

            # --- pad kappa to num_pix size ---
            pad_y = num_pix - H
            pad_x = num_pix - W
            kappa_padded = torch.nn.functional.pad(
                kappa, (0, pad_x, 0, pad_y), mode="constant", value=0.0
            )

            # --- FFT convolution ---
            kappa_ft = torch.fft.fft2(kappa_padded.squeeze(1))
            kernel_ft = torch.fft.fft2(kernel)
            psi_ft = kappa_ft * kernel_ft
            psi_full = torch.fft.ifft2(psi_ft).real

            # --- scale (applied outside kernel, as in reference) ---
            psi_full = psi_full / math.pi * (dx**2)

            # --- crop back to original size ---
            psi = psi_full[..., :H, :W].unsqueeze(1)

            return psi

        else:
            raise ValueError(f"Unknown bc={bc}, choose 'isolated-fft'")

    def deflection_from_potential(self, psi: torch.Tensor, order: int = 4):
        """
        alpha_x, alpha_y = grad(psi) with high-order interior and one-sided edges.
        psi: [B,1,H,W]
        """
        if psi.ndim != 4 or psi.shape[1] != 1:
            raise ValueError("psi must have shape [B,1,H,W]")
        dx = self.dx_kap
        if order is None:
            alpha_y, alpha_x = torch.gradient(psi, spacing=(dx, dx), dim=(2, 3))
        else:
            alpha_x, alpha_y = gradient_high_order_like_torch(psi, dx=dx, order=order)

        return alpha_x, alpha_y

    def convergence_from_potential(self, psi, order: int = 4):
        """
        Compute convergence kappa = 0.5 * Laplacian(psi)
        using high-order central differences.
        
        Args:
            psi: [B,1,H,W] lensing potential
            order: stencil order for finite difference (even integer, e.g., 2, 4, 6)
        """
        if psi.ndim != 4 or psi.shape[1] != 1:
            raise ValueError("psi must have shape [B,1,H,W]")

        dx = self.dx_kap

        if order is None:
            # Laplacian via torch.gradient
            d2psi_dy2 = torch.gradient(torch.gradient(psi, spacing=dx, dim=2)[0],
                                    spacing=dx, dim=2)[0]
            d2psi_dx2 = torch.gradient(torch.gradient(psi, spacing=dx, dim=3)[0],
                                    spacing=dx, dim=3)[0]
        else:
            dpsi_dx, dpsi_dy = gradient_high_order_like_torch(psi, dx=dx, order=order)
            d2psi_dx2, _ = gradient_high_order_like_torch(dpsi_dx, dx=dx, order=order)
            _, d2psi_dy2 = gradient_high_order_like_torch(dpsi_dy, dx=dx, order=order)


        # Laplacian
        laplacian = d2psi_dx2 + d2psi_dy2

        kappa = 0.5 * laplacian
        return kappa

    def magnification(self, input_map: torch.Tensor, input_type: str = "deflection", order: int = 4):
        """
        Compute the magnification map μ(θ) for a lens map.

        Args:
            input_map (torch.Tensor):
                - if input_type == "deflection": [B,2,H,W] tensor (alpha_x, alpha_y)
                - if input_type in {"potential","convergence"}: [B,1,H,W] tensor (psi or kappa)
            input_type (str): one of {"deflection","potential","convergence"}
            order (int or None): stencil order for finite differences (if needed)

        Returns:
            mu (torch.Tensor): [B,1,H,W] magnification map
        """
        dx = self.dx_kap

        if input_type == "deflection":
            if input_map.ndim != 4 or input_map.shape[1] != 2:
                raise ValueError("Deflection input must have shape [B,2,H,W]")
            alpha_x = input_map[:, 0:1]
            alpha_y = input_map[:, 1:2]

            if order is None:
                d2psi_dx2 = torch.gradient(alpha_x, spacing=dx, dim=3)[0]
                d2psi_dy2 = torch.gradient(alpha_y, spacing=dx, dim=2)[0]
                d2psi_dxdy = torch.gradient(alpha_x, spacing=dx, dim=2)[0]
                d2psi_dydx = torch.gradient(alpha_y, spacing=dx, dim=3)[0]
            else:
                d2psi_dx2, d2psi_dxdy = gradient_high_order_like_torch(alpha_x, dx=dx, order=order)
                d2psi_dydx, d2psi_dy2 = gradient_high_order_like_torch(alpha_y, dx=dx, order=order)

        elif input_type in {"potential", "convergence"}:
            if input_map.ndim != 4 or input_map.shape[1] != 1:
                raise ValueError(f"{input_type} input must have shape [B,1,H,W]")

            # Compute potential if input is convergence
            psi = input_map if input_type == "potential" else self.potential_from_convergence(input_map, bc="isolated-fft")

            if order is None:
                d2psi_dx2 = torch.gradient(torch.gradient(psi, spacing=dx, dim=3)[0], spacing=dx, dim=3)[0]
                d2psi_dy2 = torch.gradient(torch.gradient(psi, spacing=dx, dim=2)[0], spacing=dx, dim=2)[0]
                d2psi_dxdy = torch.gradient(torch.gradient(psi, spacing=dx, dim=3)[0], spacing=dx, dim=2)[0]
                d2psi_dydx = torch.gradient(torch.gradient(psi, spacing=dx, dim=2)[0], spacing=dx, dim=3)[0]
            else:
                dpsi_dx, dpsi_dy = gradient_high_order_like_torch(psi, dx=dx, order=order)
                d2psi_dx2, d2psi_dxdy = gradient_high_order_like_torch(dpsi_dx, dx=dx, order=order)
                d2psi_dydx, d2psi_dy2 = gradient_high_order_like_torch(dpsi_dy, dx=dx, order=order)

        else:
            raise ValueError(f"Unknown input_type={input_type}")

        # Convergence and shear
        kappa = 0.5 * (d2psi_dx2 + d2psi_dy2)
        gamma1 = 0.5 * (d2psi_dx2 - d2psi_dy2)
        gamma2 = 0.5 * (d2psi_dxdy + d2psi_dydx)

        # Determinant of Jacobian
        det_A = (1 - d2psi_dx2) * (1 - d2psi_dy2) - d2psi_dxdy * d2psi_dydx

        # Magnification
        mu = 1.0 / det_A
        return mu

    # helpers for the position likelihood functionalities (approximating quasars images) 
    def _splat_delta_source(self, src_ij, amp=1.0):
        """
        Create a [B,1,src_pixels,src_pixels] source image with a subpixel delta at src_ij (i,j) per batch.
        Bilinear weights so it's differentiable (through src_ij if you want).
        """
        B = src_ij.shape[0]
        H = W = self.src_pixels
        device = self.ximage.device
        dtype  = self.ximage.dtype

        src = torch.zeros(B, 1, H, W, device=device, dtype=dtype)

        i = src_ij[:, 0].clamp(0, W-1)
        j = src_ij[:, 1].clamp(0, H-1)

        i0 = torch.floor(i).long()
        j0 = torch.floor(j).long()
        i1 = (i0 + 1).clamp(max=W-1)
        j1 = (j0 + 1).clamp(max=H-1)

        wi1 = (i - i0.float())
        wj1 = (j - j0.float())
        wi0 = 1.0 - wi1
        wj0 = 1.0 - wj1

        w00 = (wi0 * wj0) * amp
        w10 = (wi1 * wj0) * amp
        w01 = (wi0 * wj1) * amp
        w11 = (wi1 * wj1) * amp

        for b in range(B):
            src[b, 0, j0[b], i0[b]] += w00[b]
            src[b, 0, j0[b], i1[b]] += w10[b]
            src[b, 0, j1[b], i0[b]] += w01[b]
            src[b, 0, j1[b], i1[b]] += w11[b]
        return src


    def _merge_close_peaks(self, theta_ij, values, min_dist):
        """
        Merges peaks that are closer than a minimum distance.

        It works by sorting peaks by brightness and iteratively keeping the brightest
        peak while suppressing any other peaks within `min_dist` of it.

        Args:
            theta_ij (torch.Tensor): Tensor of peak coordinates, shape [M, 2].
            values (torch.Tensor): Tensor of peak values, shape [M].
            min_dist (float): The minimum distance in pixels. Peaks closer than
                              this will be merged (i.e., the dimmer one is removed).

        Returns:
            (torch.Tensor, torch.Tensor): The merged peak coordinates and values.
        """
        # If there's one or zero peaks, no merging is needed
        if theta_ij.shape[0] <= 1:
            return theta_ij, values

        # Sort peaks by value in descending order (brightest first)
        order = torch.argsort(values, descending=True)
        theta_ij_sorted = theta_ij[order]
        values_sorted = values[order]

        merged_theta = []
        merged_values = []
        # A mask to keep track of peaks that have been suppressed
        suppressed = torch.zeros_like(values_sorted, dtype=torch.bool)

        for i in range(theta_ij_sorted.shape[0]):
            # If this peak has already been suppressed by a brighter, nearby peak, skip it
            if suppressed[i]:
                continue

            # This is a valid peak, keep it
            current_theta = theta_ij_sorted[i]
            merged_theta.append(current_theta)
            merged_values.append(values_sorted[i])

            # Suppress any subsequent (dimmer) peaks that are too close to this one
            if i + 1 < theta_ij_sorted.shape[0]:
                # Calculate Euclidean distance to all subsequent peaks
                distances = torch.norm(theta_ij_sorted[i+1:] - current_theta, dim=1)
                # Mark peaks for suppression if they are within min_dist
                suppressed[i+1:] = suppressed[i+1:] | (distances < min_dist)

        if not merged_theta:
            return torch.empty(0, 2, device=theta_ij.device), torch.empty(0, device=values.device)

        return torch.stack(merged_theta), torch.stack(merged_values)

    def image_peaks_from_source_spot(
        self,
        src_ij,                  # [B,2] source pixel coords (float)
        kappa,                   # [B,1,kH,kW] ground-truth κ
        *,
        psf=None,                # [B,1,kh,kw] or None (identity)
        peak_rel_thresh=0.1,     # Keep peaks with value >= this * max_value. High value for high confidence.
        window=5,                # Local-max window size. Should be smaller than the expected image separation.
        min_dist=2.0,            # Minimum distance between peaks. Use this to merge detections on the same broad image.
        topk=None,               # Keep up to K peaks
        refine=True,             # Subpixel refine by intensity-weighted centroid
        refine_radius=2          # Patch radius for refinement
    ):
        """
        Render a delta in the source, lens it with κ, and detect all image peaks.

        This version includes logic to merge multiple detections on a single broad peak.

        Returns:
          dict:
            "theta_ij": [B,M,2] image pixel coords (float; NaN-padded)
            "values":   [B,M]   peak intensities (after PSF if provided)
        """
        B = kappa.shape[0]
        H = W = self.pixels
        device = kappa.device
        dtype  = kappa.dtype

        # 1. Create a point source image
        src = self._splat_delta_source(src_ij)

        # 2. Lens the source to create the image, optionally convolving with a PSF
        raytrace = self.source_raytrace(kappa)
        im = self.sample_source(src, raytrace)
        if psf is not None:
            im = self.convolve_with_psf(im, psf)

        # 3. Find candidate peaks using local max pooling
        pad = window // 2
        pooled = F.max_pool2d(im, kernel_size=window, stride=1, padding=pad)
        is_peak = (im == pooled)

        # 4. Filter candidates by relative brightness
        maxval = im.amax(dim=(2,3), keepdim=True).clamp_min(1e-12)
        keep_mask = im >= (peak_rel_thresh * maxval)
        cand_mask = is_peak & keep_mask  # [B,1,H,W]

        # Prepare for batch processing
        peaks_list, vals_list = [], []
        j_grid = torch.arange(H, device=device, dtype=dtype).view(H, 1).expand(H, W)
        i_grid = torch.arange(W, device=device, dtype=dtype).view(1, W).expand(H, W)

        # 5. Process each item in the batch
        for b in range(B):
            # Get integer coordinates [M,2] (row=j, col=i) and values [M] of candidates
            idx = cand_mask[b, 0].nonzero(as_tuple=False)
            if idx.numel() == 0:
                peaks_list.append(torch.empty(0, 2, device=device, dtype=dtype))
                vals_list.append(torch.empty(0, device=device, dtype=dtype))
                continue

            vals = im[b, 0, idx[:,0], idx[:,1]]

            # Sort by brightness and keep the top K if specified
            order = torch.argsort(vals, descending=True)
            idx, vals = idx[order], vals[order]
            if topk is not None:
                idx, vals = idx[:topk], vals[:topk]

            # 6. (Optional) Refine peak locations to sub-pixel accuracy
            if refine:
                refined_coords = []
                refined_vals = []
                r = refine_radius
                for jj, ii in idx:
                    j0, i0 = int(jj), int(ii)
                    # Define a patch around the integer peak
                    j1, j2 = max(0, j0-r), min(H, j0+r+1)
                    i1, i2 = max(0, i0-r), min(W, i0+r+1)

                    patch = im[b, 0, j1:j2, i1:i2]
                    patch_j_grid = j_grid[j1:j2, i1:i2]
                    patch_i_grid = i_grid[j1:j2, i1:i2]

                    # Intensity-weighted centroid calculation
                    w = patch.clamp_min(0)
                    s = w.sum()
                    if s > 0:
                        ci = (w * patch_i_grid).sum() / s
                        cj = (w * patch_j_grid).sum() / s
                        peak_val = patch.max() # Use max value in patch as refined value
                    else: # Fallback for zero-sum patch
                        ci = torch.as_tensor(float(i0), device=device, dtype=dtype)
                        cj = torch.as_tensor(float(j0), device=device, dtype=dtype)
                        peak_val = im[b, 0, j0, i0]
                    refined_coords.append(torch.stack([ci, cj]))
                    refined_vals.append(peak_val)

                if not refined_coords: # Check if list is empty
                    peaks_final = torch.empty(0, 2, device=device, dtype=dtype)
                    vals_final = torch.empty(0, device=device, dtype=dtype)
                else:
                    peaks_final = torch.stack(refined_coords)
                    vals_final = torch.stack(refined_vals)

            else: # Use integer coordinates if not refining
                peaks_final = torch.stack([idx[:,1].float(), idx[:,0].float()], dim=1)
                vals_final = vals

            # 7. (Optional) Merge peaks that are too close
            if min_dist is not None and min_dist > 0:
                peaks_final, vals_final = self._merge_close_peaks(
                    peaks_final, vals_final, min_dist
                )

            peaks_list.append(peaks_final)
            vals_list.append(vals_final)

        # 8. Pad results to create a single tensor for the batch
        # Find the max number of peaks found in any batch item
        M = max(p.shape[0] for p in peaks_list) if peaks_list else 0
        if M == 0: # Handle case where no peaks are found in the entire batch
             return {
                "theta_ij": torch.full((B, 1, 2), float('nan'), device=device, dtype=dtype),
                "values": torch.zeros((B, 1), device=device, dtype=dtype)
             }

        # Pad coordinate and value tensors to have shape [M, 2] and [M] respectively
        def _pad2(t):
            pad_needed = M - t.shape[0]
            return F.pad(t, (0, 0, 0, pad_needed), 'constant', float('nan'))
        def _pad1(t):
            pad_needed = M - t.shape[0]
            return F.pad(t, (0, pad_needed), 'constant', 0.0)

        theta_ij = torch.stack([_pad2(t) for t in peaks_list], dim=0)
        values   = torch.stack([_pad1(v) for v in vals_list],  dim=0)
        return {"theta_ij": theta_ij, "values": values}

    def source_pixel_field(self, kappa):
        raytrace = self.source_raytrace(kappa)
        return raytrace.source_pixel_i, raytrace.source_pixel_j

    def backproject_peaks_to_source_pixels(self, theta_ij, kappa, *, clamp_to_bounds=True):
        """
        theta_ij : [B,N,2] image pixel coords (float; i=col, j=row), may contain NaNs
        kappa    : [B,1,kappa_pixels,kappa_pixels]
        returns  : [B,N,2] source pixel coords (i_s, j_s) for those peaks
        """
        import torch.nn.functional as F

        B, N, _ = theta_ij.shape
        device = kappa.device
        dtype  = kappa.dtype
        H = W  = self.pixels

        # Build source-pixel field β(θ) on the image grid once
        i_s_map, j_s_map = self.source_pixel_field(kappa)         # [B,1,H,W] each (pixel units)
        src_map = torch.cat([i_s_map, j_s_map], dim=1)            # [B,2,H,W]

        # Prepare sampling points (just your peaks)
        i = theta_ij[..., 0].to(device=device, dtype=dtype)       # [B,N]
        j = theta_ij[..., 1].to(device=device, dtype=dtype)       # [B,N]
        valid = torch.isfinite(i) & torch.isfinite(j)

        if clamp_to_bounds:
            i = i.clamp(0, W - 1)
            j = j.clamp(0, H - 1)

        # grid_sample expects normalized coords in [-1,1] for each axis
        gx = (2.0 * i / (W - 1)) - 1.0
        gy = (2.0 * j / (H - 1)) - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(B, N, 1, 2)     # [B,N,1,2]

        sampled = F.grid_sample(src_map, grid, mode="bilinear",
                                padding_mode="zeros", align_corners=True)  # [B,2,N,1]
        beta_ij = sampled.squeeze(-1).transpose(1, 2)             # [B,N,2] in source pixels

        # Preserve NaNs where inputs were invalid
        beta_ij = torch.where(valid.unsqueeze(-1), beta_ij, torch.full_like(beta_ij, float('nan')))
        return beta_ij