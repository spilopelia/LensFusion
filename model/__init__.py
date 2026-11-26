import torch
import torch.nn as nn
from torch.nn import functional as F
import os
import warnings
import importlib
from abc import abstractmethod
from .ddpm.unet import create_model
from .precond import VPPrecond, LatentDMWrapper
from diffusers import StableDiffusionPipeline
from cores.scheduler import VPScheduler


__MODEL__ = {}


def register_model(name: str):
    def wrapper(cls):
        if name in __MODEL__ and __MODEL__[name] != cls:
            warnings.warn(f"Model '{name}' is already registered.", UserWarning)
        __MODEL__[name] = cls
        cls.name = name
        return cls
    return wrapper


def get_model(name: str, **kwargs):
    if name not in __MODEL__:
        raise NameError(f"Model '{name}' is not registered.")
    return __MODEL__[name](**kwargs)


def _pop_label_cfg(model_kwargs):
    cfg = model_kwargs.pop("_label_cfg", None)
    if cfg is None:
        return None
    if not isinstance(cfg, dict):
        raise TypeError(f"_label_cfg must be a dict, got {type(cfg)}")
    return cfg


def _label_cfg_scale(cfg):
    return float(cfg.get("scale", 1.0))


class DiffusionModel(nn.Module):
    """
    Base Diffusion Model class.
    Requires overriding either 'score' or 'tweedie' method.
    """

    def __init__(self):
        super(DiffusionModel, self).__init__()
        self._default_conditioning = {}
        if (self.score.__func__ is DiffusionModel.score and
            self.tweedie.__func__ is DiffusionModel.tweedie):
            raise NotImplementedError("Either 'score' or 'tweedie' method must be overridden.")

    def set_default_conditioning(self, **kwargs):
        self._default_conditioning = {k: v for k, v in kwargs.items() if v is not None}
        return self

    def clear_default_conditioning(self):
        self._default_conditioning = {}
        return self

    def _merge_conditioning_kwargs(self, kwargs):
        merged = dict(getattr(self, '_default_conditioning', {}) or {})
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        return merged

    def score(self, x, sigma):
        """
        Compute the score function \nabla_{x_t} log p(x_t; sigma_t).

        Args:
            x (Tensor): Noisy input tensor at time t, shape [B, *data_shape].
            sigma (float): Noise level at time t.
        """
        d = self.tweedie(x, sigma)
        return (d - x) / sigma ** 2

    def tweedie(self, x, sigma):
        """
        Compute the expected clean data given noisy data.

        Args:
            x (Tensor): Noisy input tensor at time t, shape [B, *data_shape].
            sigma (float): Noise level at time t.
        """
        return x + self.score(x, sigma) * sigma ** 2

    def get_in_shape(self):
        """Return the shape of the model's input data."""
        pass


class LatentDiffusionModel(nn.Module):
    """
    Base Latent Diffusion Model class.
    Requires overriding either 'score' or 'tweedie' method and 'encode', 'decode' methods.
    """

    def __init__(self):
        super(LatentDiffusionModel, self).__init__()
        self._default_conditioning = {}
        if (self.score.__func__ is LatentDiffusionModel.score and
            self.tweedie.__func__ is LatentDiffusionModel.tweedie):
            raise NotImplementedError("Either 'score' or 'tweedie' method must be overridden.")

    @abstractmethod
    def encode(self, x0):
        pass

    @abstractmethod
    def decode(self, z0):
        pass

    def set_default_conditioning(self, **kwargs):
        self._default_conditioning = {k: v for k, v in kwargs.items() if v is not None}
        return self

    def clear_default_conditioning(self):
        self._default_conditioning = {}
        return self

    def _merge_conditioning_kwargs(self, kwargs):
        merged = dict(getattr(self, '_default_conditioning', {}) or {})
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        return merged

    def score(self, z, sigma, **kwargs):
        d = self.tweedie(z, sigma, **kwargs)
        return (d - z) / sigma ** 2

    def tweedie(self, z, sigma, **kwargs):
        return z + self.score(z, sigma, **kwargs) * sigma ** 2

    def get_in_shape(self):
        pass


@register_model(name='ddpm')
class DDPM(DiffusionModel):
    """
    DDPM (Diffusion Denoising Probabilistic Model).
    Attributes:
        model (VPPrecond): The neural network used for denoising.
    """

    def __init__(self, model_config, device='cuda', requires_grad=False, label_cfg_uncond_model_config=None):
        super().__init__()

        # Build backbone (UNet etc.)
        backbone = create_model(**model_config)

        # Optional unconditional companion model for future model-pair label CFG.
        # It is not used unless _label_cfg.mode == 'model_pair'.
        self.uncond_model = None
        if label_cfg_uncond_model_config is not None:
            uncond_backbone = create_model(**label_cfg_uncond_model_config)
            self.uncond_model = VPPrecond(
                model=uncond_backbone,
                learn_sigma=label_cfg_uncond_model_config['learn_sigma'],
                conditional=label_cfg_uncond_model_config['class_cond'],
                predict_xstart=label_cfg_uncond_model_config.get('predict_xstart', False),
            ).to(device)
            self.uncond_model.eval()
            self.uncond_model.requires_grad_(requires_grad)

        # Wrap with VPPrecond
        self.model = VPPrecond(
            model=backbone,
            learn_sigma=model_config['learn_sigma'],
            conditional=model_config['class_cond'],
            predict_xstart=model_config.get('predict_xstart', False),
        ).to(device)

        self.model.eval()
        self.model.requires_grad_(requires_grad)

        self.image_size = model_config['image_size']
        self.grayscale  = model_config.get('grayscale', True)
        self.in_channels = int(model_config.get('in_channels', 1 if self.grayscale else 3))
        self.active_channel_mask_channels = int(
            getattr(backbone, 'active_channel_mask_channels', 0)
        )

    # ---- EDM interface methods used by Denoiser_EDM ----
    def sigma(self, t):
        return self.model.sigma(t)

    def sigma_inv(self, sigma):
        return self.model.sigma_inv(sigma)

    def round_sigma(self, sigma):
        return self.model.round_sigma(sigma)

    @property
    def sigma_min(self):
        return getattr(self.model, "sigma_min", None)

    @property
    def sigma_max(self):
        return getattr(self.model, "sigma_max", None)

    # ---- main denoising call ----
    def tweedie(self, x, sigma, **kwargs):
        sigma = torch.as_tensor(sigma, device=x.device)
        model_kwargs = self._merge_conditioning_kwargs(kwargs)
        label_cfg = _pop_label_cfg(model_kwargs)
        if not label_cfg or not bool(label_cfg.get("enabled", False)):
            return self.model(x, sigma, **model_kwargs)

        mode = str(label_cfg.get("mode", "single_model") or "single_model").strip().lower()
        scale = _label_cfg_scale(label_cfg)

        if mode == "single_model":
            if scale == 1.0:
                return self.model(x, sigma, **model_kwargs)
            uncond_kwargs = dict(model_kwargs)
            if "uncond_scalar_cond" not in label_cfg:
                raise ValueError("single_model label CFG requires uncond_scalar_cond.")
            uncond_kwargs["scalar_cond"] = label_cfg["uncond_scalar_cond"].to(device=x.device, dtype=x.dtype)
            if scale == 0.0:
                return self.model(x, sigma, **uncond_kwargs)
            cond = self.model(x, sigma, **model_kwargs)
            uncond = self.model(x, sigma, **uncond_kwargs)
            return uncond + scale * (cond - uncond)

        if mode == "model_pair":
            if self.uncond_model is None:
                raise ValueError("model_pair label CFG requires label_cfg_uncond_model_config when constructing the model.")
            cond = self.model(x, sigma, **model_kwargs)
            uncond = self.uncond_model(x, sigma)
            if scale == 0.0:
                return uncond
            if scale == 1.0:
                return cond
            return uncond + scale * (cond - uncond)

        raise ValueError(f"Unsupported label CFG mode {mode!r}; use 'single_model' or 'model_pair'.")

    def forward(self, x, sigma, *args, **kwargs):
        return self.tweedie(x, sigma, **kwargs)

    def get_in_shape(self):
        return (self.in_channels, self.image_size, self.image_size)
      
@register_model(name='dps_ddpm')
class DPSDDPM(nn.Module):
    """
    DPS DDPM wrapper using the original DPS/Guided-Diffusion architecture.
    Does NOT use VPPrecond. Expects discrete timesteps (t).
    """

    def __init__(self, model_config, device='cuda', requires_grad=False):
        super().__init__()
        self._default_conditioning = {}

        # 1. Build the model using the original DPS function
        # Ensure your model_config keys match create_model arguments 
        # (e.g., image_size, num_channels, num_res_blocks, etc.)
        self.model = create_model(**model_config)
        self.model.to(device)

        self.model.eval()
        self.model.requires_grad_(requires_grad)

        self.image_size = model_config['image_size']
        self.grayscale = model_config.get('grayscale', True)
        self.in_channels = int(model_config.get('in_channels', 1 if self.grayscale else 3))

    def set_default_conditioning(self, **kwargs):
        self._default_conditioning = {k: v for k, v in kwargs.items() if v is not None}
        return self

    def clear_default_conditioning(self):
        self._default_conditioning = {}
        return self

    def _merge_conditioning_kwargs(self, kwargs):
        merged = dict(getattr(self, '_default_conditioning', {}) or {})
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        return merged

    def forward(self, x, t, y=None, **kwargs):
        """
        Standard forward pass. 
        """
        model_kwargs = self._merge_conditioning_kwargs(kwargs)
        return self.model(x, t, y=y, **model_kwargs)

    def get_in_shape(self):
        """Helper for the sampler to know input dimensions."""
        return (self.in_channels, self.image_size, self.image_size)

@register_model(name='ldm')
class LDM(LatentDiffusionModel):
    """
    Latent Diffusion Model (LDM).

    Attributes:
        net (LatentDMWrapper):
            Wrapper around the latent diffusion model's internal network (encoder/decoder).
        model (VPPrecond):
            Diffusion model wrapped with VP preconditioning.
        is_conditional (bool):
            Indicates whether the model is conditional or unconditional.
    """

    def __init__(self, ldm_config, diffusion_path, device='cuda', requires_grad=False):
        super().__init__()
        self.net = LatentDMWrapper(load_model_from_config(ldm_config, diffusion_path)).to(device)
        self.is_conditional = not (ldm_config.model.params.cond_stage_config == '__is_unconditional__')
        label_dim = 1 if self.is_conditional else 0
        self.model = VPPrecond(label_dim=label_dim, model=self.net, conditional=self.is_conditional).to(device)
        self.image_size = ldm_config.model.params.image_size
        self.latent_channels = ldm_config.model.params.first_stage_config.params.embed_dim
        self.model.eval()
        self.model.requires_grad_(requires_grad)

    def encode(self, x0):
        return self.model.model.encode(x0)

    def decode(self, z0):
        return self.model.model.decode(z0)

    def tweedie(self, x, sigma, **kwargs):
        class_labels = None
        if self.is_conditional:
            # for ImageNet checkpoint
            class_labels = self.net.get_condition(torch.as_tensor([1000]).to(x.device))
        model_kwargs = self._merge_conditioning_kwargs(kwargs)
        return self.model(x, torch.as_tensor(sigma).to(x.device), class_labels=class_labels, **model_kwargs)

    def get_in_shape(self):
        return (self.latent_channels, self.image_size, self.image_size)


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def instantiate_from_config(config):
    if not "target" in config:
        if config == '__is_first_stage__':
            return None
        elif config == "__is_unconditional__":
            return None
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))


def load_model_from_config(config, ckpt, train=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt)  # , map_location="cpu")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    _, _ = model.load_state_dict(sd, strict=False)

    model.cuda()

    if train:
        model.train()
    else:
        model.eval()

    return model


@register_model(name='sdm')
class StableDiffusionModel(LatentDiffusionModel):
    """
    Stable Diffusion Model (SD) with fixed text prompts.

    Attributes:
        pipe (StableDiffusionPipeline): Hugging Face diffusion pipeline.
        vae (nn.Module): Variational Autoencoder for encoding/decoding images.
        unet (nn.Module): U-Net diffusion network for denoising.
        scheduler (VPScheduler): Scheduler for diffusion timesteps.
    """
    def __init__(self, model_id = "stabilityai/stable-diffusion-2-1", inner_resolution=768, target_resolution=256, guidance_scale=7.5, prompt='a natural looking human face', device='cuda', hf_home='checkpoints/.cache/huggingface'):
        super().__init__()
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
        self.pipe = pipe.to(device)
        self.vae = self.pipe.vae
        self.guidance_scale = guidance_scale
        self.prompt = prompt
        self.device = device
        self.unet = self.pipe.unet
        self.latent_scale = self.pipe.vae.config.scaling_factor
        self.dtype = torch.float16
        self.resolution = inner_resolution
        self.target_resolution = target_resolution
        # scheduling
        scheduler = pipe.scheduler
        self.scheduler = VPScheduler(
            num_steps=scheduler.config.num_train_timesteps,
            beta_max=scheduler.config.beta_end * scheduler.config.num_train_timesteps,
            beta_min=scheduler.config.beta_start * scheduler.config.num_train_timesteps,
            epsilon=0,
            beta_type=scheduler.config.beta_schedule,
        )
        self.prediction_type = scheduler.config.prediction_type
        self.unet.requires_grad_(False)
    
    def get_noise_prediction(self, latent_model_input, model_output, sigma):
        alpha = (1 / (sigma ** 2 + 1))
        if self.prediction_type == 'epsilon':
            noise_pred = model_output
        elif self.prediction_type == 'v_prediction':
            noise_pred = alpha.sqrt() * model_output + (1 - alpha).sqrt() * latent_model_input
        else:
            raise NotImplementedError
        return noise_pred
    
    def encode(self, x0):
        source_dtype = x0.dtype
        x0 = x0.to(self.dtype)
        x0 = F.interpolate(x0, size=self.resolution, mode='bilinear')
        latents = (self.vae.encode(x0).latent_dist.sample()*self.latent_scale).to(source_dtype)
        return latents
    
    def decode(self, z0):
        source_dtype = z0.dtype
        z0 = z0.to(self.dtype)
        x0 = self.vae.decode(z0/self.latent_scale).sample.to(source_dtype)
        x0 = F.interpolate(x0, size=self.target_resolution, mode='bilinear')
        return x0
    
    def tweedie(self, z, sigma, c=None):
        if c is None:
            c = self.prompt
        # dtype: torch.float32
        source_dtype = z.dtype
        latent = z.to(self.dtype)

        # compute correct sigma
        sigma = sigma.to(self.dtype).view(-1, *([1] * len(latent.shape[1:])))

        # pre conditioning
        c_skip = 1
        c_out = -sigma
        c_in = 1 / (sigma ** 2 + 1).sqrt()
        c_noise = (self.scheduler.num_steps - 1) * self.scheduler.get_sigma_inv(sigma)

        # get tweedie
        # 1. encode prompt
        prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(
            prompt=c, 
            device=z.device, 
            num_images_per_prompt=1, 
            do_classifier_free_guidance=True, 
        )
        prompt_embeds = torch.cat([negative_prompt_embeds] * z.shape[0]+ [prompt_embeds] * z.shape[0], dim=0)

        # 2. get unet output
        latent_model_input = torch.cat([latent] * 2) * c_in
        t_input = c_noise.flatten()
        model_output = self.unet(latent_model_input, t_input, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        noise_pred = self.get_noise_prediction(latent_model_input, model_output, sigma)

        # 3. classifier free guidance
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)        
        noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

        denoised = c_skip * z + c_out * noise_pred.to(source_dtype)
        return denoised

    def get_in_shape(self):
        num_channels_latents = self.pipe.unet.config.in_channels
        latents = self.pipe.prepare_latents(
            1, num_channels_latents, self.resolution, self.resolution, self.dtype, self.device, None, None
        )
        return latents.shape[1:]
    

class HybridLensPrior(nn.Module):
    """
    Packed 2-channel lens prior wrapper that mixes:
      - a coupled 2-channel prior over [kappa, lens_light]
      - separate marginal priors for kappa and lens_light

    CFG-like mixing in score/output space:
        out = marginal + w * (coupled - marginal)

    where w = guidance_scale.
    """
    def __init__(self, coupled_model, convergence_model, lens_light_model, guidance_scale=1.0):
        super().__init__()
        self.coupled_model = coupled_model
        self.convergence_model = convergence_model
        self.lens_light_model = lens_light_model
        self.guidance_scale = float(guidance_scale)
        self._default_conditioning = {}

    def set_default_conditioning(self, **kwargs):
        self._default_conditioning = {k: v for k, v in kwargs.items() if v is not None}
        if hasattr(self.coupled_model, 'set_default_conditioning'):
            self.coupled_model.set_default_conditioning(**self._default_conditioning)
        if hasattr(self.convergence_model, 'set_default_conditioning'):
            self.convergence_model.set_default_conditioning(**self._default_conditioning)
        if hasattr(self.lens_light_model, 'set_default_conditioning'):
            self.lens_light_model.set_default_conditioning(**self._default_conditioning)
        return self

    def clear_default_conditioning(self):
        self._default_conditioning = {}
        for m in (self.coupled_model, self.convergence_model, self.lens_light_model):
            if hasattr(m, 'clear_default_conditioning'):
                m.clear_default_conditioning()
        return self

    def _merge_conditioning_kwargs(self, kwargs):
        merged = dict(getattr(self, '_default_conditioning', {}) or {})
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        return merged

    def _split(self, x):
        if x.ndim < 4 or int(x.shape[1]) != 2:
            raise ValueError(f'HybridLensPrior expects packed lens latent [B,2,H,W], got {tuple(x.shape)}')
        return x[:, 0:1], x[:, 1:2]

    def _combine_guidance(self, marginal, coupled):
        return marginal + self.guidance_scale * (coupled - marginal)

    def _split_coupled_like(self, out_coupled, out_conv, out_light):
        c_conv = int(out_conv.shape[1])
        c_light = int(out_light.shape[1])
        if int(out_coupled.shape[1]) != (c_conv + c_light):
            raise ValueError(
                f'Coupled output channels ({out_coupled.shape[1]}) do not match '\
                f'marginal outputs ({c_conv}+{c_light}).'
            )
        return out_coupled[:, :c_conv], out_coupled[:, c_conv:c_conv + c_light]

    @property
    def sigma_min(self):
        return getattr(self.coupled_model, 'sigma_min', None)

    @property
    def sigma_max(self):
        return getattr(self.coupled_model, 'sigma_max', None)

    def sigma(self, t):
        return self.coupled_model.sigma(t)

    def sigma_inv(self, sigma):
        return self.coupled_model.sigma_inv(sigma)

    def round_sigma(self, sigma):
        if hasattr(self.coupled_model, 'round_sigma'):
            return self.coupled_model.round_sigma(sigma)
        return torch.as_tensor(sigma)

    def get_in_shape(self):
        return self.coupled_model.get_in_shape()

    def tweedie(self, x, sigma, **kwargs):
        model_kwargs = self._merge_conditioning_kwargs(kwargs)
        kappa, light = self._split(x)
        d_coupled = self.coupled_model.tweedie(x, sigma, **model_kwargs)
        d_conv = self.convergence_model.tweedie(kappa, sigma, **model_kwargs)
        d_light = self.lens_light_model.tweedie(light, sigma, **model_kwargs)
        d_marg = torch.cat([d_conv, d_light], dim=1)
        return self._combine_guidance(d_marg, d_coupled)

    def score(self, x, sigma, **kwargs):
        model_kwargs = self._merge_conditioning_kwargs(kwargs)
        kappa, light = self._split(x)
        s_coupled = self.coupled_model.score(x, sigma, **model_kwargs)
        s_conv = self.convergence_model.score(kappa, sigma, **model_kwargs)
        s_light = self.lens_light_model.score(light, sigma, **model_kwargs)
        s_marg = torch.cat([s_conv, s_light], dim=1)
        return self._combine_guidance(s_marg, s_coupled)

    def forward(self, x, sigma_or_t, *args, **kwargs):
        """
        Supports both score/tweedie-style wrappers and DPS raw network calls.
        For DPS-style calls, sigma_or_t is the discrete timestep tensor.
        """
        model_kwargs = self._merge_conditioning_kwargs(kwargs)
        kappa, light = self._split(x)

        out_coupled = self.coupled_model(x, sigma_or_t, *args, **model_kwargs)
        out_conv = self.convergence_model(kappa, sigma_or_t, *args, **model_kwargs)
        out_light = self.lens_light_model(light, sigma_or_t, *args, **model_kwargs)

        c_coupled_conv, c_coupled_light = self._split_coupled_like(out_coupled, out_conv, out_light)
        out_marg = torch.cat([out_conv, out_light], dim=1)
        out_coupled_repacked = torch.cat([c_coupled_conv, c_coupled_light], dim=1)
        return self._combine_guidance(out_marg, out_coupled_repacked)
