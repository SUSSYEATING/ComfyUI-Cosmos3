"""
ComfyUI-Cosmos3 — Unified ComfyUI custom nodes for NVIDIA Cosmos3 (Edge, Nano, Super)
with native ConvRot (INT8 / INT6 / INT4) support and Cosmos3-Edge VLM Reasoning (<think> & VQA).
"""
from __future__ import annotations

import os
import torch
import node_helpers
import comfy.model_management
import comfy.utils

from .cosmos3.loader import (
    ALLOWED_COSMOS3_REPOS,
    Cosmos3UndTowerHandle,
    cosmos3_base_repo_options,
    cosmos3_checkpoint_options,
    load_cosmos3_model,
    load_cosmos3_tokenizer,
    load_cosmos3_und_tower,
    load_cosmos3_vae,
    stream_und_prefill,
)
from .cosmos3.reasoner import clear_reasoner_cache, load_cosmos3_edge_reasoner_bundle
from .cosmos3.scheduler import compute_cosmos3_sigmas
from .cosmos3.tokenizer import Cosmos3TextEncoderWrapper


# ---------------------------------------------------------------------------
# 1. Cosmos3Loader (Single-File ConvRot Dropdown + Full Directory Support)
# ---------------------------------------------------------------------------

class Cosmos3Loader:
    """Load Cosmos3 (Edge / Nano / Super) transformer, VAE, tokenizer, and optional audio VAE.

    Automatically discovers single-file ConvRot `.safetensors` checkpoints (`INT8`, `INT6`, `INT4`)
    and model folders in `ComfyUI/models/cosmos3/` or `ComfyUI/models/diffusion_models/`, fetching
    auxiliary config/VAE/tokenizer files from local folders or Hugging Face Hub automatically.
    """

    @classmethod
    def INPUT_TYPES(cls):
        opts = cosmos3_checkpoint_options()
        return {
            "required": {
                "checkpoint": (opts, {
                    "default": opts[0],
                    "tooltip": "Single-file ConvRot `.safetensors` or Cosmos3 checkpoint folder inside models/cosmos3/ (or models/diffusion_models/).",
                }),
                "weight_dtype": (["default", "fp8_e4m3fn", "int8"], {
                    "default": "default",
                    "tooltip": "Keep `default` for pre-quantized ConvRot INT8/INT6/INT4 checkpoints (auto-detected) or native BF16.",
                }),
            },
            "optional": {
                "base_repo": (cosmos3_base_repo_options(), {
                    "default": "auto",
                    "tooltip": "Base config/VAE/tokenizer source (`auto` infers nvidia/Cosmos3-Edge, Nano, or Super; or select an allowlisted official repo / local folder under models/cosmos3/).",
                }),
                "split_reasoner": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Load only the generator half (requires Cosmos3 Und Tower Loader wired into Cosmos3 Text Encode).",
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "COSMOS3_TEXT_ENCODER", "VAE", "COSMOS3_AUDIO_VAE")
    RETURN_NAMES = ("model", "text_encoder", "vae", "audio_vae")
    FUNCTION = "load"
    CATEGORY = "Cosmos3"

    def load(self, checkpoint: str, weight_dtype: str = "default", base_repo: str = "auto", split_reasoner: bool = False):
        clear_reasoner_cache()
        model, aux_source = load_cosmos3_model(
            checkpoint,
            weight_dtype=weight_dtype,
            tower="gen" if split_reasoner else "both",
            base_repo=base_repo,
        )
        vae = load_cosmos3_vae(aux_source)
        text_encoder = load_cosmos3_tokenizer(aux_source)

        audio_vae = None
        if aux_source not in ALLOWED_COSMOS3_REPOS and os.path.isdir(os.path.join(aux_source, "sound_tokenizer")):
            from .cosmos3.avae import Cosmos3AudioVAE
            audio_vae = Cosmos3AudioVAE(aux_source)

        return (model, text_encoder, vae, audio_vae)


# ---------------------------------------------------------------------------
# 1b. Cosmos3UndTowerLoader
# ---------------------------------------------------------------------------

class Cosmos3UndTowerLoader:
    """Streaming understanding-tower handle for `split_reasoner` mode."""

    @classmethod
    def INPUT_TYPES(cls):
        opts = cosmos3_checkpoint_options()
        return {
            "required": {
                "checkpoint": (opts, {"default": opts[0]}),
                "weight_dtype": (["default", "fp8_e4m3fn", "int8"], {"default": "default"}),
            },
            "optional": {
                "base_repo": (cosmos3_base_repo_options(), {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("COSMOS3_UND_TOWER",)
    RETURN_NAMES = ("und_tower",)
    FUNCTION = "load"
    CATEGORY = "Cosmos3"

    def load(self, checkpoint: str, weight_dtype: str = "default", base_repo: str = "auto"):
        return (load_cosmos3_und_tower(checkpoint, weight_dtype=weight_dtype, base_repo=base_repo),)


# ---------------------------------------------------------------------------
# 2. Cosmos3TextEncode
# ---------------------------------------------------------------------------

class Cosmos3TextEncode:
    """Tokenize a prompt for Cosmos3 T2V, I2V, or T2I (`num_frames=1`)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text_encoder": ("COSMOS3_TEXT_ENCODER",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "tooltip": "Plain text or JSON-structured Cosmos3 prompt.",
                }),
                "width": ("INT", {"default": 832, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 480, "min": 256, "max": 4096, "step": 16}),
                "num_frames": ("INT", {
                    "default": 49, "min": 1, "max": 401, "step": 4,
                    "tooltip": "Use 1 for Text-to-Image, or 4k+1 (e.g. 49, 93, 121) for video.",
                }),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "add_resolution_template": ("BOOLEAN", {"default": True}),
                "add_duration_template": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "und_tower": ("COSMOS3_UND_TOWER",),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "Cosmos3"

    def encode(
        self,
        text_encoder,
        prompt: str,
        width: int,
        height: int,
        num_frames: int,
        fps: float,
        add_resolution_template: bool,
        add_duration_template: bool,
        und_tower=None,
    ):
        if not isinstance(text_encoder, Cosmos3TextEncoderWrapper):
            raise TypeError("Invalid Cosmos3 text encoder handle.")
        token_ids = text_encoder.tokenize(
            prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            fps=fps,
            add_resolution_template=add_resolution_template,
            add_duration_template=add_duration_template,
        )
        ids_tensor = torch.tensor(token_ids, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
        extras = {"cosmos3_fps": float(fps)}

        if und_tower is not None:
            if not isinstance(und_tower, Cosmos3UndTowerHandle):
                raise TypeError("Invalid Cosmos3 understanding tower handle.")
            device = comfy.model_management.get_torch_device()
            ids = torch.tensor(token_ids, dtype=torch.long, device=device)
            with torch.inference_mode():
                extras["cosmos3_und_kv"] = stream_und_prefill(
                    und_tower, ids, device, compute_dtype=torch.bfloat16
                )

        return ([[ids_tensor, extras]],)


# ---------------------------------------------------------------------------
# 3. Cosmos3DefaultNegativePrompt
# ---------------------------------------------------------------------------

class Cosmos3DefaultNegativePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text_encoder": ("COSMOS3_TEXT_ENCODER",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("negative_prompt",)
    FUNCTION = "get_negative_prompt"
    CATEGORY = "Cosmos3"

    def get_negative_prompt(self, text_encoder):
        if not isinstance(text_encoder, Cosmos3TextEncoderWrapper):
            raise TypeError("Invalid Cosmos3 text encoder handle.")
        return (text_encoder.default_negative_prompt(),)


# ---------------------------------------------------------------------------
# 4. Cosmos3EmptyLatentVideo
# ---------------------------------------------------------------------------

class Cosmos3EmptyLatentVideo:
    """Empty Cosmos3 latent (`length=1` for Text-to-Image, `4k+1` for Video)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 832, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 480, "min": 256, "max": 4096, "step": 16}),
                "length": ("INT", {"default": 49, "min": 1, "max": 401, "step": 4}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "generate"
    CATEGORY = "Cosmos3"

    def generate(self, width: int, height: int, length: int, batch_size: int):
        latent_t = (length - 1) // 4 + 1
        samples = torch.zeros(
            [batch_size, 48, latent_t, height // 16, width // 16],
            device=comfy.model_management.intermediate_device(),
        )
        return ({"samples": samples},)


# ---------------------------------------------------------------------------
# 5. Cosmos3ImageToVideo
# ---------------------------------------------------------------------------

class Cosmos3ImageToVideo:
    """First-frame image conditioning for Cosmos3 I2V."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "width": ("INT", {"default": 832, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 480, "min": 256, "max": 4096, "step": 16}),
                "length": ("INT", {"default": 49, "min": 1, "max": 401, "step": 4}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "encode"
    CATEGORY = "Cosmos3"

    def encode(self, positive, negative, vae, image, width: int, height: int, length: int, batch_size: int):
        img = comfy.utils.common_upscale(
            image[:1].movedim(-1, 1), width, height, "bilinear", "center"
        ).movedim(1, -1)
        pixel_video = img.expand(length, -1, -1, -1).clone()
        cond_latent = vae.encode(pixel_video[:, :, :, :3])
        latent_t = cond_latent.shape[2]
        mask = torch.zeros((1, 1, latent_t, 1, 1), dtype=cond_latent.dtype, device=cond_latent.device)
        mask[:, :, 0] = 1.0

        cond_values = {"cosmos3_cond_latent": cond_latent, "cosmos3_cond_mask": mask}
        positive = node_helpers.conditioning_set_values(positive, cond_values)
        negative = node_helpers.conditioning_set_values(negative, cond_values)

        empty_samples = torch.zeros(
            [batch_size, 48, latent_t, height // 16, width // 16],
            device=comfy.model_management.intermediate_device(),
        )
        return (positive, negative, {"samples": empty_samples})


# ---------------------------------------------------------------------------
# 6. Cosmos3Scheduler
# ---------------------------------------------------------------------------

class Cosmos3Scheduler:
    _DISTILLED_4STEP = [1.0, 0.9375, 0.8333333333333334, 0.625, 0.0]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "steps": ("INT", {"default": 35, "min": 1, "max": 200}),
                "flow_shift": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "schedule": (["flow", "distilled_4step"], {"default": "flow"}),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "get_sigmas"
    CATEGORY = "Cosmos3"

    def get_sigmas(self, steps: int, flow_shift: float, denoise: float, schedule: str = "flow"):
        if schedule == "distilled_4step":
            return (torch.tensor(self._DISTILLED_4STEP, dtype=torch.float32),)
        return (compute_cosmos3_sigmas(steps=steps, flow_shift=flow_shift, denoise=denoise),)


# ---------------------------------------------------------------------------
# 7. Cosmos3Reasoner (NEW: Multimodal VLM Understanding & <think> Reasoning)
# ---------------------------------------------------------------------------

class Cosmos3Reasoner:
    """Multimodal VLM Understanding, Captioning & <think> Reasoning powered by the same
    Cosmos3-Edge single-file ConvRot (`INT8` / `INT6` / `INT4`) or BF16 checkpoint.
    """

    @classmethod
    def INPUT_TYPES(cls):
        opts = cosmos3_checkpoint_options()
        return {
            "required": {
                "checkpoint": (opts, {"default": opts[0]}),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Describe what you see in this image in detail.",
                }),
                "enable_thinking": ("BOOLEAN", {"default": True}),
                "max_new_tokens": ("INT", {"default": 512, "min": 1, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.05, "max": 1.0, "step": 0.05}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Optional single image or video-frame batch [N, H, W, 3]."}),
                "base_repo": (cosmos3_base_repo_options(), {"default": "auto"}),
                "max_pixels": ("INT", {"default": 1048576, "min": 65536, "max": 4194304, "step": 65536}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("answer", "thinking", "full_text")
    FUNCTION = "reason"
    CATEGORY = "Cosmos3"

    def reason(
        self,
        checkpoint: str,
        prompt: str,
        enable_thinking: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int = 42,
        image=None,
        base_repo: str = "auto",
        max_pixels: int = 1048576,
    ):
        bundle = load_cosmos3_edge_reasoner_bundle(checkpoint, base_repo=base_repo)
        comfy.model_management.load_models_gpu([bundle["patcher"]])
        answer, thinking, full_text = bundle["model"].generate_text(
            tokenizer=bundle["tokenizer"],
            prompt=prompt,
            images=image,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            max_pixels=max_pixels,
            device=bundle["load_device"],
            dtype=bundle["dtype"],
        )
        return (answer, thinking, full_text)


# ---------------------------------------------------------------------------
# 8-10. Audio+Video Nodes (Cosmos3-Nano / Super with sound_tokenizer)
# ---------------------------------------------------------------------------

class Cosmos3EmptyAVLatentVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "width": ("INT", {"default": 832, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 480, "min": 256, "max": 4096, "step": 16}),
                "length": ("INT", {"default": 93, "min": 5, "max": 401, "step": 4}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "generate"
    CATEGORY = "Cosmos3"

    def generate(self, positive, negative, width: int, height: int, length: int, fps: float, batch_size: int):
        from .cosmos3.av_pack import audio_sample_count, extra_frames, sound_token_count

        latent_t = (length - 1) // 4 + 1
        latent_h, latent_w = height // 16, width // 16
        t_sound = sound_token_count(length, fps)
        n_extra = extra_frames(t_sound, latent_h, latent_w)
        n_samples = audio_sample_count(length, fps)

        packed = torch.zeros(
            [batch_size, 48, latent_t + n_extra, latent_h, latent_w],
            device=comfy.model_management.intermediate_device(),
        )
        latent = {
            "samples": packed,
            "cosmos3_sound_tokens": t_sound,
            "cosmos3_video_frames_lat": latent_t,
            "cosmos3_audio_samples": n_samples,
        }
        cond_meta = {"cosmos3_sound_tokens": t_sound}
        positive = node_helpers.conditioning_set_values(positive, cond_meta)
        negative = node_helpers.conditioning_set_values(negative, cond_meta)
        return (positive, negative, latent)


class Cosmos3SplitAVLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT", "COSMOS3_AUDIO_LATENT")
    RETURN_NAMES = ("video", "audio")
    FUNCTION = "split"
    CATEGORY = "Cosmos3"

    def split(self, latent):
        from .cosmos3.av_pack import unpack_sound

        t_video_lat = latent.get("cosmos3_video_frames_lat")
        t_sound = latent.get("cosmos3_sound_tokens")
        n_samples = latent.get("cosmos3_audio_samples")
        if t_video_lat is None or t_sound is None or n_samples is None:
            raise ValueError("Latent was not created by Cosmos3EmptyAVLatentVideo.")
        video_lat, sound_lat = unpack_sound(latent["samples"], int(t_video_lat), int(t_sound))
        return ({"samples": video_lat}, {"samples": sound_lat, "cosmos3_audio_samples": int(n_samples)})


class Cosmos3AudioDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio_vae": ("COSMOS3_AUDIO_VAE",),
                "audio_latent": ("COSMOS3_AUDIO_LATENT",),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "decode"
    CATEGORY = "Cosmos3"

    def decode(self, audio_vae, audio_latent):
        from .cosmos3.avae import Cosmos3AudioVAE

        if not isinstance(audio_vae, Cosmos3AudioVAE):
            raise TypeError("Invalid Cosmos3AudioVAE handle.")
        waveform = audio_vae.decode(audio_latent["samples"]).float().cpu()
        n_samples = audio_latent.get("cosmos3_audio_samples")
        if n_samples is not None:
            waveform = waveform[..., : int(n_samples)]
        return ({"waveform": waveform, "sample_rate": 48000},)


NODE_CLASS_MAPPINGS = {
    "Cosmos3Loader": Cosmos3Loader,
    "Cosmos3UndTowerLoader": Cosmos3UndTowerLoader,
    "Cosmos3TextEncode": Cosmos3TextEncode,
    "Cosmos3DefaultNegativePrompt": Cosmos3DefaultNegativePrompt,
    "Cosmos3EmptyLatentVideo": Cosmos3EmptyLatentVideo,
    "Cosmos3ImageToVideo": Cosmos3ImageToVideo,
    "Cosmos3Scheduler": Cosmos3Scheduler,
    "Cosmos3Reasoner": Cosmos3Reasoner,
    "Cosmos3EmptyAVLatentVideo": Cosmos3EmptyAVLatentVideo,
    "Cosmos3SplitAVLatent": Cosmos3SplitAVLatent,
    "Cosmos3AudioDecode": Cosmos3AudioDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Cosmos3Loader": "Cosmos3 Loader",
    "Cosmos3UndTowerLoader": "Cosmos3 Und Tower Loader (reasoner)",
    "Cosmos3TextEncode": "Cosmos3 Text Encode",
    "Cosmos3DefaultNegativePrompt": "Cosmos3 Default Negative Prompt",
    "Cosmos3EmptyLatentVideo": "Cosmos3 Empty Latent Video",
    "Cosmos3ImageToVideo": "Cosmos3 Image to Video",
    "Cosmos3Scheduler": "Cosmos3 Scheduler (UniPC sigmas)",
    "Cosmos3Reasoner": "Cosmos3 Edge Reasoner (VLM / <think>)",
    "Cosmos3EmptyAVLatentVideo": "Cosmos3 Empty AV Latent Video",
    "Cosmos3SplitAVLatent": "Cosmos3 Split AV Latent",
    "Cosmos3AudioDecode": "Cosmos3 Audio Decode",
}
