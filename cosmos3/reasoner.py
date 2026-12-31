"""
cosmos3/reasoner.py

Self-contained pure-PyTorch Multimodal Understanding / VLM Reasoning engine for NVIDIA Cosmos3-Edge
(BF16 and ConvRot INT8 / INT6 / INT4 via comfy-kitchen), requiring ZERO bleeding-edge git transformers.

Implements exact upstream:
  - Cosmos3EdgeImageProcessor (smart_resize + HWC block-major 2x2 patchification)
  - Cosmos3EdgeVisionModel (27-layer SigLIP2 NaFlex ViT + 2D bilinear antialiased pos-emb)
  - Cosmos3EdgePatchMerger (LayerNorm -> 2x2 merge -> linear_fc1 -> GELU -> linear_fc2)
  - Cosmos3EdgeTextModel + lm_head (28-layer Nemotron-Dense UND + interleaved 3D mRoPE + KV cache)
"""
from __future__ import annotations

import gc
import functools
import inspect
import itertools
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from transformers import AutoTokenizer

import comfy.model_management
import comfy.model_patcher
import comfy.ops

from .convrot_ops import apply_convrot_to_module
from .loader import resolve_aux_file, resolve_checkpoint_target, validate_aux_source, validate_cosmos3_shard_paths


# =============================================================================
# 1. Exact Cosmos3-Edge Image Preprocessing (smart_resize + HWC block-major)
# =============================================================================

def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 256 * 256,
    max_pixels: int = 1024 * 1024,
) -> Tuple[int, int]:
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height = int(height * scale)
        width = int(width * scale)
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def preprocess_comfy_images(
    images: torch.Tensor,
    patch_size: int = 16,
    merge_size: int = 2,
    min_pixels: int = 256 * 256,
    max_pixels: int = 1024 * 1024,
) -> Tuple[torch.Tensor, torch.LongTensor]:
    """Convert ComfyUI IMAGE [N, H, W, 3] in [0, 1] into packed Cosmos3-Edge patches & grid_thw."""
    # ComfyUI IMAGE is [N, H, W, C] float32 in [0, 1]
    imgs = images[..., :3].detach().float().clamp(0.0, 1.0).permute(0, 3, 1, 2)  # [N, 3, H, W]
    N, C, H, W = imgs.shape
    factor = patch_size * merge_size
    rh, rw = smart_resize(H, W, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    if (rh, rw) != (H, W):
        imgs = F.interpolate(imgs, size=(rh, rw), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    # Normalize with mean=0.5, std=0.5 -> [-1, 1]
    imgs = (imgs - 0.5) / 0.5

    gh, gw = rh // patch_size, rw // patch_size
    patches = imgs.reshape(
        N,
        C,
        gh // merge_size,
        merge_size,
        patch_size,
        gw // merge_size,
        merge_size,
        patch_size,
    )
    # Exact upstream order: (N, gh//m, gw//m, m, m, p, p, C) -> HWC within each patch
    patches = patches.permute(0, 2, 5, 3, 6, 4, 7, 1).contiguous()
    flat = patches.reshape(N * gh * gw, patch_size * patch_size * C)
    grid_thw = torch.tensor([[1, gh, gw]] * N, dtype=torch.long)
    return flat, grid_thw


# =============================================================================
# 2. Exact SigLIP2 Vision Encoder + GELU Spatial Merger Projector
# =============================================================================

class _VisionEmbeddings(nn.Module):
    def __init__(self, hidden_size: int = 1152, patch_size: int = 16, num_channels: int = 3, num_patches: int = 256, spatial_merge_size: int = 2):
        super().__init__()
        self.embed_dim = hidden_size
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.position_embedding_size = int(num_patches ** 0.5)
        self.patch_embedding = nn.Linear(num_channels * patch_size * patch_size, hidden_size)
        self.position_embedding = nn.Embedding(num_patches, hidden_size)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.LongTensor) -> torch.Tensor:
        target_dtype = pixel_values.dtype
        target_device = pixel_values.device
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))

        pos_w = self.position_embedding.weight.to(device=target_device, dtype=target_dtype)
        pos_grid = pos_w.reshape(
            self.position_embedding_size, self.position_embedding_size, -1
        ).permute(2, 0, 1).unsqueeze(0)
        src_dtype = pos_grid.dtype
        if pos_grid.device.type == "cpu":
            pos_grid = pos_grid.float()

        m = self.spatial_merge_size
        chunks = []
        for temporal, height, width in grid_thw.tolist():
            resized = F.interpolate(pos_grid, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
            resized = resized.squeeze(0).permute(1, 2, 0).to(src_dtype)
            resized = resized.reshape(height // m, m, width // m, m, -1).transpose(1, 2).reshape(height * width, -1)
            chunks.append(resized.repeat(temporal, 1))
        return patch_embeds + torch.cat(chunks, dim=0)


class _VisionAttention(nn.Module):
    def __init__(self, hidden_size: int = 1152, num_heads: int = 16):
        super().__init__()
        self.embed_dim = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor, lengths: List[int]) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        q = self.q_proj(hidden_states).reshape(seq_len, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        k = self.k_proj(hidden_states).reshape(seq_len, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        v = self.v_proj(hidden_states).reshape(seq_len, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)

        outs = []
        for qi, ki, vi in zip(torch.split(q, lengths, dim=2), torch.split(k, lengths, dim=2), torch.split(v, lengths, dim=2)):
            oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=False)
            outs.append(oi.transpose(1, 2).reshape(-1, self.embed_dim))
        return self.out_proj(torch.cat(outs, dim=0))


class _VisionMLP(nn.Module):
    def __init__(self, hidden_size: int = 1152, intermediate_size: int = 4304):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _VisionLayer(nn.Module):
    def __init__(self, hidden_size: int = 1152, intermediate_size: int = 4304, num_heads: int = 16, eps: float = 1e-6):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.self_attn = _VisionAttention(hidden_size, num_heads)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=eps)
        self.mlp = _VisionMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, lengths: List[int]) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x), lengths)
        x = x + self.mlp(self.layer_norm2(x))
        return x


class _VisionEncoder(nn.Module):
    def __init__(self, num_layers: int = 27, hidden_size: int = 1152, intermediate_size: int = 4304, num_heads: int = 16, eps: float = 1e-6):
        super().__init__()
        self.layers = nn.ModuleList([_VisionLayer(hidden_size, intermediate_size, num_heads, eps) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, lengths: List[int]) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, lengths)
        return x


class Cosmos3EdgeVisionTower(nn.Module):
    def __init__(self, vcfg: dict):
        super().__init__()
        hs = int(vcfg.get("hidden_size", 1152))
        inter = int(vcfg.get("intermediate_size", 4304))
        heads = int(vcfg.get("num_attention_heads", 16))
        layers = int(vcfg.get("num_hidden_layers", 27))
        eps = float(vcfg.get("layer_norm_eps", 1e-6))
        self.embeddings = _VisionEmbeddings(
            hidden_size=hs,
            patch_size=int(vcfg.get("patch_size", 16)),
            num_channels=int(vcfg.get("num_channels", 3)),
            num_patches=int(vcfg.get("num_patches", 256)),
            spatial_merge_size=int(vcfg.get("spatial_merge_size", 2)),
        )
        self.encoder = _VisionEncoder(layers, hs, inter, heads, eps)
        self.post_layernorm = nn.LayerNorm(hs, eps=eps)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.LongTensor) -> torch.Tensor:
        lengths = []
        for t, h, w in grid_thw.tolist():
            lengths.extend([h * w] * t)
        x = self.embeddings(pixel_values, grid_thw)
        x = self.encoder(x, lengths)
        return self.post_layernorm(x)


class Cosmos3EdgePatchMerger(nn.Module):
    def __init__(self, vcfg: dict, pcfg: dict, text_hidden: int):
        super().__init__()
        self.spatial_merge_size = int(pcfg.get("spatial_merge_size", vcfg.get("spatial_merge_size", 2)))
        self.input_hidden_size = int(pcfg.get("input_hidden_size", vcfg.get("hidden_size", 1152)))
        self.hidden_size = self.input_hidden_size * (self.spatial_merge_size ** 2)
        self.use_postshuffle_norm = bool(pcfg.get("use_postshuffle_norm", False))
        proj_inter = int(pcfg.get("merger_intermediate_size", 11520))
        out_hidden = int(pcfg.get("out_hidden_size", text_hidden))
        self.norm = nn.LayerNorm(self.hidden_size if self.use_postshuffle_norm else self.input_hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, proj_inter)
        self.linear_fc2 = nn.Linear(proj_inter, out_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, self.spatial_merge_size ** 2, self.input_hidden_size)
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


# =============================================================================
# 3. Nemotron-Dense Reasoner LM (UND Tower + lm_head + Interleaved 3D mRoPE)
# =============================================================================

class _TextRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(orig)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class _TextAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.n_rep = num_heads // num_kv_heads
        self.to_q = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.to_out = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, S, _ = x.shape
        q = self.to_q(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        if self.n_rep > 1:
            k_rep = k[:, :, None, :, :].expand(B, self.num_kv_heads, self.n_rep, k.shape[2], self.head_dim).reshape(B, self.num_heads, k.shape[2], self.head_dim)
            v_rep = v[:, :, None, :, :].expand(B, self.num_kv_heads, self.n_rep, v.shape[2], self.head_dim).reshape(B, self.num_heads, v.shape[2], self.head_dim)
        else:
            k_rep, v_rep = k, v

        out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(S > 1))
        out = out.transpose(1, 2).reshape(B, S, self.num_heads * self.head_dim)
        return self.to_out(out), new_cache


class _TextMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.up_proj(x)).square())


class _TextLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int, intermediate_size: int, eps: float):
        super().__init__()
        self.input_layernorm = _TextRMSNorm(hidden_size, eps)
        self.self_attn = _TextAttention(hidden_size, num_heads, num_kv_heads, head_dim)
        self.post_attention_layernorm = _TextRMSNorm(hidden_size, eps)
        self.mlp = _TextMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kv_cache=None):
        attn_out, new_cache = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_cache


class Cosmos3EdgeReasonerModel(nn.Module):
    """Self-contained Cosmos3-Edge VLM (SigLIP2 + GELU Merger + Nemotron UND + lm_head)."""

    def __init__(self, cfg: dict):
        super().__init__()
        vcfg = cfg["vision_config"]
        pcfg = cfg.get("projector_config", {})
        tcfg = cfg["text_config"]

        self.cfg = cfg
        self.spatial_merge_size = int(vcfg.get("spatial_merge_size", 2))
        self.image_token_id = int(cfg.get("image_token_id", 19))
        self.video_token_id = int(cfg.get("video_token_id", 18))
        self.vision_start_token_id = int(cfg.get("vision_start_token_id", 20))
        self.vision_end_token_id = int(cfg.get("vision_end_token_id", 21))

        hs = int(tcfg["hidden_size"])
        nh = int(tcfg["num_attention_heads"])
        nkv = int(tcfg["num_key_value_heads"])
        hd = int(tcfg.get("head_dim", hs // nh))
        inter = int(tcfg["intermediate_size"])
        n_layers = int(tcfg["num_hidden_layers"])
        eps = float(tcfg.get("rms_norm_eps", 1e-5))
        vocab_size = int(tcfg["vocab_size"])

        rp = tcfg.get("rope_parameters", {})
        self.mrope_section = tuple(rp.get("mrope_section", (24, 20, 20)))
        rope_theta = float(rp.get("rope_theta", 1e8))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.visual = Cosmos3EdgeVisionTower(vcfg)
        self.projector = Cosmos3EdgePatchMerger(vcfg, pcfg, hs)

        # UND tower keys match Cosmos3OmniTransformer canonical layout directly
        self.embed_tokens = nn.Embedding(vocab_size, hs)
        self.layers = nn.ModuleList([_TextLayer(hs, nh, nkv, hd, inter, eps) for _ in range(n_layers)])
        self.norm = _TextRMSNorm(hs, eps)
        self.lm_head = nn.Linear(hs, vocab_size, bias=False)

    def _compute_mrope(self, position_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [3, B, S]
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
        cos = freqs.cos()
        sin = freqs.sin()

        def _recomp(f):
            out = f[0].clone()
            for dim, offset in enumerate((1, 2), start=1):
                length = self.mrope_section[dim] * 3
                idx = slice(offset, length, 3)
                out[..., idx] = f[dim, ..., idx]
            return torch.cat((out, out), dim=-1)

        return _recomp(cos).to(dtype), _recomp(sin).to(dtype)

    def _build_3d_positions(
        self,
        input_ids: torch.Tensor,
        grid_thw: Optional[torch.LongTensor],
        mm_type_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        device = input_ids.device
        S = input_ids.shape[1]
        if grid_thw is None:
            pos = torch.arange(S, device=device, dtype=torch.long).view(1, 1, S).expand(3, 1, S)
            return pos, S

        m = self.spatial_merge_size
        grid_iter = iter(grid_thw.tolist())
        groups = []
        for k, grp in itertools.groupby(enumerate(mm_type_ids[0].tolist()), lambda x: x[1]):
            g = list(grp)
            groups.append((k, g[0][0], g[-1][0] + 1))

        cur_pos = 0
        parts = []
        for mtype, s_idx, e_idx in groups:
            if mtype == 0:
                n = e_idx - s_idx
                parts.append(torch.arange(n, device=device, dtype=torch.long).view(1, n).expand(3, n) + cur_pos)
                cur_pos += n
            else:
                t, h, w = next(grid_iter)
                lt, lh, lw = t, h // m, w // m
                pt = torch.arange(lt, device=device, dtype=torch.long) + cur_pos
                ph = torch.arange(lh, device=device, dtype=torch.long) + cur_pos
                pw = torch.arange(lw, device=device, dtype=torch.long) + cur_pos
                tg, hg, wg = torch.meshgrid(pt, ph, pw, indexing="ij")
                vp = torch.stack([tg, hg, wg], dim=0).reshape(3, -1)
                parts.append(vp)
                cur_pos = int(vp.max().item()) + 1
        pos = torch.cat(parts, dim=1).unsqueeze(1)  # [3, 1, S]
        return pos, cur_pos

    @torch.inference_mode()
    def generate_text(
        self,
        tokenizer,
        prompt: str,
        images: Optional[torch.Tensor] = None,
        enable_thinking: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int = 42,
        max_pixels: int = 1024 * 1024,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[str, str, str]:
        if device is None:
            device = comfy.model_management.get_torch_device()
        if dtype is None:
            dtype = getattr(self, "_compute_dtype", torch.bfloat16)

        grid_thw = None
        img_embeds = None
        content = []
        if images is not None and images.numel() > 0:
            pixel_values, grid_thw = preprocess_comfy_images(images, max_pixels=max_pixels)
            v_feat = self.visual(pixel_values.to(device=device, dtype=dtype), grid_thw)
            img_embeds = self.projector(v_feat).to(dtype=dtype)
            for _ in range(grid_thw.shape[0]):
                content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(enable_thinking),
        )

        # Expand each `<|image_pad|>` into exact number of merged visual tokens
        if grid_thw is not None:
            img_tok_str = tokenizer.convert_ids_to_tokens(self.image_token_id)
            m2 = self.spatial_merge_size ** 2
            for t, h, w in grid_thw.tolist():
                n_tok = (t * h * w) // m2
                rendered = rendered.replace(img_tok_str, img_tok_str * n_tok, 1)

        input_ids = torch.tensor([tokenizer.encode(rendered, add_special_tokens=False)], dtype=torch.long, device=device)
        mm_type = (input_ids == self.image_token_id).to(torch.int32)

        inputs_embeds = self.embed_tokens(input_ids)
        if img_embeds is not None:
            mask = (input_ids == self.image_token_id).unsqueeze(-1)
            inputs_embeds = inputs_embeds.masked_scatter(mask, img_embeds)

        pos_ids, next_pos = self._build_3d_positions(input_ids, grid_thw, mm_type)
        cos, sin = self._compute_mrope(pos_ids, dtype)

        kv_caches = []
        h = inputs_embeds
        for layer in self.layers:
            h, kv = layer(h, cos, sin, kv_cache=None)
            kv_caches.append(kv)
        logits = self.lm_head(self.norm(h[:, -1:, :]))[:, 0, :]

        eos_ids = {int(tokenizer.eos_token_id)}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)

        gen = torch.Generator(device=device).manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        out_ids: List[int] = []

        for _ in range(int(max_new_tokens)):
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = logits.float() / max(float(temperature), 1e-6)
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < float(top_p) < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    drop = cdf > float(top_p)
                    drop[..., 1:] = drop[..., :-1].clone()
                    drop[..., 0] = False
                    sorted_p = sorted_p.masked_fill(drop, 0.0)
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    pick = torch.multinomial(sorted_p, 1, generator=gen)
                    next_tok = sorted_idx.gather(-1, pick)
                else:
                    next_tok = torch.multinomial(probs, 1, generator=gen)

            tid = int(next_tok.item())
            if tid in eos_ids:
                break
            out_ids.append(tid)

            step_pos = torch.full((3, 1, 1), next_pos, dtype=torch.long, device=device)
            next_pos += 1
            step_cos, step_sin = self._compute_mrope(step_pos, dtype)
            h = self.embed_tokens(next_tok)
            for idx_l, layer in enumerate(self.layers):
                h, kv_caches[idx_l] = layer(h, step_cos, step_sin, kv_cache=kv_caches[idx_l])
            logits = self.lm_head(self.norm(h))[:, 0, :]

        full_text = tokenizer.decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        thinking = ""
        answer = full_text
        if "</think>" in full_text:
            parts = full_text.split("</think>", 1)
            thinking = parts[0].replace("<think>", "").strip()
            answer = parts[1].strip()
        elif enable_thinking:
            thinking = full_text.replace("<think>", "").strip()
            answer = ""
        return answer, thinking, full_text


# =============================================================================
# 4. ComfyUI Native DynamicVRAM Patcher & Weight-Streaming Reasoner Loader
# =============================================================================

_REASONER_CACHE: dict = {"key": None, "bundle": None}


def clear_reasoner_cache() -> None:
    if _REASONER_CACHE["bundle"] is not None:
        _REASONER_CACHE["bundle"] = None
        _REASONER_CACHE["key"] = None
        gc.collect()
        comfy.model_management.soft_empty_cache()


def _wrap_custom_norm_for_comfy_cast(mod: nn.Module) -> bool:
    if not hasattr(mod, "weight") or not isinstance(mod.weight, nn.Parameter):
        return False
    if getattr(mod, "_cosmos3_comfy_norm_wrapped", False):
        return True
    orig_fwd = mod.forward
    mod.weight_function = []
    mod.bias_function = []
    mod.comfy_cast_weights = False
    if not hasattr(mod, "bias"):
        mod.bias = None

    @functools.wraps(orig_fwd)
    def _cast_fwd(x: torch.Tensor, *args, **kwargs):
        need_cast = (
            getattr(mod, "comfy_cast_weights", False)
            or len(getattr(mod, "weight_function", ())) > 0
            or len(getattr(mod, "bias_function", ())) > 0
            or mod.weight.device != x.device
        )
        if need_cast:
            orig_w = mod._parameters.get("weight")
            orig_b = mod._parameters.get("bias")
            if hasattr(comfy.ops, "CastBiasWeightContext"):
                with comfy.ops.CastBiasWeightContext(mod, x, offloadable=True) as (w, b):
                    try:
                        mod._parameters["weight"] = w
                        if b is not None and "bias" in mod._parameters:
                            mod._parameters["bias"] = b
                        return orig_fwd(x, *args, **kwargs)
                    finally:
                        mod._parameters["weight"] = orig_w
                        if "bias" in mod._parameters:
                            mod._parameters["bias"] = orig_b
            else:
                w, b = comfy.ops.cast_bias_weight(mod, x)
                try:
                    mod._parameters["weight"] = w
                    if b is not None and "bias" in mod._parameters:
                        mod._parameters["bias"] = b
                    return orig_fwd(x, *args, **kwargs)
                finally:
                    mod._parameters["weight"] = orig_w
                    if "bias" in mod._parameters:
                        mod._parameters["bias"] = orig_b
        return orig_fwd(x, *args, **kwargs)

    mod.forward = _cast_fwd
    mod._cosmos3_comfy_norm_wrapped = True
    return True


def _enable_reasoner_weight_streaming(model: nn.Module) -> int:
    swaps = {
        nn.Linear: comfy.ops.disable_weight_init.Linear,
        nn.LayerNorm: comfy.ops.disable_weight_init.LayerNorm,
        nn.Embedding: comfy.ops.disable_weight_init.Embedding,
    }
    try:
        from comfy.quant_ops import QuantizedTensor
    except Exception:
        QuantizedTensor = None

    streamed = 0
    for mod in model.modules():
        new_cls = swaps.get(type(mod))
        if new_cls is not None:
            mod.__class__ = new_cls
            mod.weight_function = []
            mod.bias_function = []
            has_qt = QuantizedTensor is not None and isinstance(getattr(mod, "weight", None), QuantizedTensor)
            mod.comfy_cast_weights = bool(has_qt)
            if not hasattr(mod, "bias"):
                mod.bias = None
            streamed += 1
        elif "norm" in type(mod).__name__.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            if _wrap_custom_norm_for_comfy_cast(mod):
                streamed += 1
    return streamed


def _hydrate_reasoner_quantized_tensors(merged_sd: Dict[str, Any], compute_dtype: torch.dtype) -> Optional[str]:
    try:
        from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor, get_layout_class
    except Exception:
        return None

    q_keys = [k for k in merged_sd if k.endswith(".comfy_quant")]
    if not q_keys:
        return None

    layers_conf: Dict[str, Dict[str, Any]] = {}
    for k in q_keys:
        prefix = k[: -len(".comfy_quant")]
        layers_conf[prefix] = json.loads(bytes(merged_sd[k].tolist()).decode("utf-8"))

    needed_fmts = {conf.get("format", "int8_tensorwise") for conf in layers_conf.values()}
    if not needed_fmts.issubset(set(QUANT_ALGOS.keys())):
        return None

    for k in q_keys:
        merged_sd.pop(k, None)

    for prefix, conf in sorted(layers_conf.items()):
        w_key = f"{prefix}.weight"
        if w_key not in merged_sd:
            continue
        fmt = conf.get("format", "int8_tensorwise")
        qconfig = QUANT_ALGOS[fmt]
        layout_type = qconfig["comfy_tensor_layout"]
        layout_cls = get_layout_class(layout_type)
        weight = merged_sd[w_key]
        params_conf = conf.get("params", {}) if isinstance(conf.get("params"), dict) else {}

        if fmt == "int8_tensorwise":
            scale = merged_sd.pop(f"{prefix}.weight_scale")
            scales: Dict[str, Any] = {"scale": scale}
            if conf.get("convrot", params_conf.get("convrot", False)):
                scales["convrot"] = True
                scales["convrot_groupsize"] = int(
                    conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                )
            orig_shape = tuple(weight.shape)
        elif fmt in ("asym_w4a8_int8", "w6a8_int8"):
            s_rel = merged_sd.pop(f"{prefix}.weight_s_rel", None)
            if s_rel is None:
                s_rel = merged_sd.pop(f"{prefix}.weight_scale_rel")
            if s_rel.dtype == torch.uint8:
                s_rel = s_rel.view(torch.float8_e4m3fn)
            s_channel = merged_sd.pop(f"{prefix}.weight_s_channel", None)
            if s_channel is None:
                s_channel = merged_sd.pop(f"{prefix}.weight_scale")
            codebook = merged_sd.pop(f"{prefix}.weight_codebook", None)
            group_size = int(conf.get("group_size", params_conf.get("group_size", 16)))
            convrot_groupsize = int(conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256)))
            orig_shape = (int(weight.shape[0]), int(s_rel.shape[1]) * group_size)
            scales = {
                "scale": s_rel,
                "s_channel": s_channel,
                "codebook": codebook,
                "group_size": group_size,
                "convrot_groupsize": convrot_groupsize,
            }
        else:
            return None

        merged_sd.pop(f"{prefix}.input_scale", None)
        params = layout_cls.Params(**scales, orig_dtype=compute_dtype, orig_shape=orig_shape)
        merged_sd[w_key] = QuantizedTensor(weight.to(dtype=qconfig["storage_t"]), layout_type, params)

    return "+".join(sorted(needed_fmts))


def _create_reasoner_patcher(model: nn.Module, load_device, offload_device):
    base = getattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher)
    if (
        load_device is not None
        and comfy.model_management.is_device_cpu(load_device)
        and hasattr(comfy.model_patcher, "ModelPatcherDynamic")
        and issubclass(base, comfy.model_patcher.ModelPatcherDynamic)
    ):
        base = comfy.model_patcher.ModelPatcher
    return base(model, load_device=load_device, offload_device=offload_device)


def _extract_und_sd(shard_paths: List[str]) -> dict[str, torch.Tensor]:
    validated = validate_cosmos3_shard_paths(shard_paths)
    und_sd: dict[str, torch.Tensor] = {}
    skip_tokens = (
        "_moe_gen",
        ".add_q_proj.",
        ".add_k_proj.",
        ".add_v_proj.",
        ".to_add_out.",
        ".norm_added_",
        ".k_norm_und_for_gen.",
        "action_",
        "proj_in.",
        "proj_out.",
        "time_embedder.",
        "audio_",
        "rotary_emb.inv_freq",
    )
    for sp in validated:
        sd = safetensors_load_file(sp, device="cpu")
        for k, v in sd.items():
            if any(tok in k for tok in skip_tokens):
                continue
            und_sd[k] = v
        del sd
    return und_sd


def load_cosmos3_edge_reasoner_bundle(checkpoint: str, base_repo: str = "auto") -> dict:
    shard_paths, aux_source = resolve_checkpoint_target(checkpoint, base_repo=base_repo)
    shard_paths = validate_cosmos3_shard_paths(shard_paths)
    aux_source = validate_aux_source(aux_source)
    key = (tuple(shard_paths), aux_source)
    if _REASONER_CACHE["key"] == key and _REASONER_CACHE["bundle"] is not None:
        return _REASONER_CACHE["bundle"]

    clear_reasoner_cache()
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    dtype = torch.bfloat16

    cfg_path = resolve_aux_file(aux_source, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "vision_config" not in cfg or "text_config" not in cfg:
        raise ValueError(f"Checkpoint '{aux_source}' does not include Cosmos3-Edge VLM vision/text configs.")

    # Tokenizer (offline-first, no remote code)
    try:
        tokenizer = AutoTokenizer.from_pretrained(aux_source, local_files_only=True, trust_remote_code=False)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(aux_source, local_files_only=False, trust_remote_code=False)

    model = Cosmos3EdgeReasonerModel(cfg).to(dtype=dtype)
    model._compute_dtype = dtype

    # Load BF16 vision_encoder + projector onto CPU
    vis_path = resolve_aux_file(aux_source, "vision_encoder/model.safetensors")
    vis_raw = safetensors_load_file(vis_path, device="cpu")
    vis_sd = {}
    for k, v in vis_raw.items():
        nk = k[len("model."):] if k.startswith("model.") else k
        vis_sd[nk] = v.to(dtype) if v.is_floating_point() else v
    del vis_raw

    # Load UND tower + lm_head (BF16 or ConvRot INT8/INT6/INT4) onto CPU for ComfyUI DynamicVRAM
    und_sd = _extract_und_sd(shard_paths)
    merged: Dict[str, Any] = {}
    merged.update(vis_sd)
    merged.update(und_sd)
    del vis_sd, und_sd

    hydrated_fmt = _hydrate_reasoner_quantized_tensors(merged, dtype)
    if hydrated_fmt is not None or not any(k.endswith(".comfy_quant") for k in merged):
        missing, _ = model.load_state_dict(merged, strict=False, assign=True)
        try:
            from comfy.quant_ops import QuantizedTensor
        except Exception:
            QuantizedTensor = None

        def _cast_cpu(t: torch.Tensor):
            if QuantizedTensor is not None and isinstance(t, QuantizedTensor):
                return t
            if t.is_floating_point() and t.dtype != dtype:
                return t.to(device="cpu", dtype=dtype)
            return t.to(device="cpu") if t.device.type != "cpu" else t

        model._apply(_cast_cpu)
        streamed = _enable_reasoner_weight_streaming(model)
        info = {"mode": "comfy_dynamic_vram", "format": hydrated_fmt or "bfloat16", "streamed_modules": streamed, "missing": len(missing)}
    else:
        info = apply_convrot_to_module(model, merged, dtype=dtype, device=offload_device)
        streamed = _enable_reasoner_weight_streaming(model)
        info["mode"] = "comfy_kitchen_module_fallback"
        info["streamed_modules"] = streamed
    del merged

    model.eval().requires_grad_(False)
    patcher = _create_reasoner_patcher(model, load_device=load_device, offload_device=offload_device)
    print(f"[Cosmos3 Reasoner] Loaded '{checkpoint}' (DynamicVRAM) -> {info}", flush=True)

    bundle = {"model": model, "patcher": patcher, "tokenizer": tokenizer, "info": info, "load_device": load_device, "dtype": dtype}
    _REASONER_CACHE["key"] = key
    _REASONER_CACHE["bundle"] = bundle
    return bundle
