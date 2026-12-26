"""Native comfy-kitchen ConvRot INT8 / INT6 (w6a8_int8) / INT4 (asym_w4a8_int8) linear modules for ComfyUI-Cosmos3."""
from __future__ import annotations

import json
from typing import Optional

import torch
import torch.nn as nn

try:
    import comfy_kitchen as ck
except Exception:
    ck = None

try:
    from comfy_kitchen.backends.eager.w4a8_int8 import _dequant_int4_grouped_to_int8 as _ck_unpack_to_int8
except Exception:
    _ck_unpack_to_int8 = None


def _require_ck():
    if ck is None:
        raise ImportError(
            "ConvRot quantized checkpoints require `comfy-kitchen` (`pip install -U comfy-kitchen`)."
        )
    return ck


def decode_comfy_quant(tensor: torch.Tensor) -> dict:
    return json.loads(bytes(tensor.detach().cpu().numpy().tolist()).decode("utf-8"))


def has_convrot_keys(keys) -> bool:
    return any(k.endswith(".comfy_quant") for k in keys)


class ConvRotInt8Linear(nn.Module):
    """Direct comfy-kitchen ConvRot INT8 linear layer (`int8_tensorwise`)."""

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        convrot: bool = True,
        convrot_groupsize: int = 256,
    ):
        super().__init__()
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("weight_scale", weight_scale.to(torch.float32).reshape(-1).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        self.convrot = bool(convrot)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = _require_ck()
        orig_shape = x.shape
        x_in = x.to(torch.bfloat16) if x.dtype == torch.float32 else x
        x2d = x_in.reshape(-1, orig_shape[-1])
        bias = self.bias.to(dtype=x2d.dtype) if (self.bias is not None and self.bias.dtype != x2d.dtype) else self.bias
        out = k.int8_linear(
            x2d,
            self.weight,
            self.weight_scale,
            bias=bias,
            out_dtype=x.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


class ConvRotPackedLinear(nn.Module):
    """Direct comfy-kitchen ConvRot W6A8 (`w6a8_int8`) / W4A8 (`asym_w4a8_int8`) linear layer."""

    def __init__(
        self,
        qdata: torch.Tensor,
        s_rel: torch.Tensor,
        s_channel: torch.Tensor,
        codebook: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 16,
        convrot_groupsize: int = 256,
        preunpack_w8: bool = False,
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_features = int(s_channel.reshape(-1).shape[0])
        self.in_features = int(s_rel.shape[1]) * self.group_size
        self.register_buffer("s_channel", s_channel.to(torch.float32).reshape(-1).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None

        cb_f32 = codebook.to(torch.float32).contiguous() if codebook is not None else None
        if (preunpack_w8 or self.convrot_groupsize != 256) and _ck_unpack_to_int8 is not None:
            w8 = _ck_unpack_to_int8(qdata.contiguous(), s_rel.contiguous(), cb_f32, self.group_size).contiguous()
            self.register_buffer("_fast_w8", w8)
            self.qdata = None
            self.s_rel = None
            self.codebook = None
        else:
            self._fast_w8 = None
            self.register_buffer("qdata", qdata.contiguous())
            self.register_buffer("s_rel", s_rel.contiguous())
            if cb_f32 is not None:
                self.register_buffer("codebook", cb_f32)
            else:
                self.codebook = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = _require_ck()
        orig_shape = x.shape
        x_in = x.to(torch.bfloat16) if x.dtype == torch.float32 else x
        x2d = x_in.reshape(-1, orig_shape[-1])
        bias = self.bias.to(dtype=x2d.dtype) if (self.bias is not None and self.bias.dtype != x2d.dtype) else self.bias
        if self._fast_w8 is not None:
            out = k.int8_linear(
                x2d,
                self._fast_w8,
                self.s_channel,
                bias=bias,
                out_dtype=x.dtype,
                convrot=True,
                convrot_groupsize=self.convrot_groupsize,
            )
        else:
            out = k.w4a8_int8_linear(
                x2d,
                self.qdata,
                self.s_rel,
                self.s_channel,
                codebook=self.codebook,
                bias=bias,
                group_size=self.group_size,
                convrot_groupsize=self.convrot_groupsize,
                out_dtype=x.dtype,
            )
        return out.reshape(*orig_shape[:-1], self.out_features)


def set_submodule(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def normalize_comfy_quant_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize packed ConvRot scale keys (`weight_scale_rel` -> `weight_s_rel`, `weight_scale` -> `weight_s_channel`)
    for ComfyUI's native `mixed_precision_ops` (`AsymW4A8Int8Layout`).
    """
    quant_prefixes = [k[: -len(".comfy_quant")] for k in sd.keys() if k.endswith(".comfy_quant")]
    if not quant_prefixes:
        return sd
    out = dict(sd)
    for prefix in quant_prefixes:
        meta = decode_comfy_quant(out[f"{prefix}.comfy_quant"])
        fmt = meta.get("format", "")
        if fmt in ("w6a8_int8", "asym_w4a8_int8", "w5a8_int8", "w3a8_int8"):
            if f"{prefix}.weight_s_rel" not in out and f"{prefix}.weight_scale_rel" in out:
                out[f"{prefix}.weight_s_rel"] = out.pop(f"{prefix}.weight_scale_rel")
            if f"{prefix}.weight_s_channel" not in out and f"{prefix}.weight_scale" in out:
                out[f"{prefix}.weight_s_channel"] = out.pop(f"{prefix}.weight_scale")
    return out


def apply_convrot_to_module(
    root: nn.Module,
    sd: dict[str, torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
    preunpack_w8: bool = False,
) -> dict:
    """Install standard BF16/FP32 or ConvRot INT8/INT6/INT4 tensors into `root`."""
    quant_prefixes = sorted(k[: -len(".comfy_quant")] for k in sd.keys() if k.endswith(".comfy_quant"))
    quant_set = set(quant_prefixes)

    regular_sd = {}
    for k, v in sd.items():
        if k.endswith(
            (
                ".comfy_quant",
                ".weight_scale",
                ".weight_s_rel",
                ".weight_scale_rel",
                ".weight_s_channel",
                ".weight_codebook",
            )
        ):
            continue
        if k.endswith(".weight") and k[:-7] in quant_set:
            continue
        if k.endswith(".bias") and k[:-5] in quant_set:
            continue
        regular_sd[k] = v.to(dtype) if v.is_floating_point() else v

    missing, unexpected = root.load_state_dict(regular_sd, strict=False)
    formats: dict[str, int] = {}

    if quant_prefixes:
        _require_ck()
        for prefix in quant_prefixes:
            meta = decode_comfy_quant(sd[f"{prefix}.comfy_quant"])
            fmt = meta["format"]
            formats[fmt] = formats.get(fmt, 0) + 1
            bias = sd.get(f"{prefix}.bias")
            if bias is not None:
                bias = bias.to(dtype)
            cgs = int(meta.get("convrot_groupsize", 256))
            if fmt == "int8_tensorwise":
                mod: nn.Module = ConvRotInt8Linear(
                    weight=sd[f"{prefix}.weight"],
                    weight_scale=sd[f"{prefix}.weight_scale"],
                    bias=bias,
                    convrot=bool(meta.get("convrot", True)),
                    convrot_groupsize=cgs,
                )
            elif fmt in ("w6a8_int8", "asym_w4a8_int8"):
                s_rel = sd.get(f"{prefix}.weight_s_rel")
                if s_rel is None:
                    s_rel = sd[f"{prefix}.weight_scale_rel"]
                s_ch = sd.get(f"{prefix}.weight_s_channel")
                if s_ch is None:
                    s_ch = sd[f"{prefix}.weight_scale"]
                mod = ConvRotPackedLinear(
                    qdata=sd[f"{prefix}.weight"],
                    s_rel=s_rel,
                    s_channel=s_ch,
                    codebook=sd.get(f"{prefix}.weight_codebook"),
                    bias=bias,
                    group_size=int(meta.get("group_size", 16)),
                    convrot_groupsize=cgs,
                    preunpack_w8=preunpack_w8,
                )
            else:
                raise ValueError(f"Unsupported ConvRot format {fmt!r} at {prefix}")
            set_submodule(root, prefix, mod)

    if device is not None:
        root.to(device=device)

    missing_nonquant = [m for m in missing if m[:-7] not in quant_set and m[:-5] not in quant_set]
    return {
        "formats": formats if formats else {str(dtype): 0},
        "quantized_layers": len(quant_prefixes),
        "missing_nonquant": missing_nonquant,
        "unexpected_count": len(unexpected),
    }
