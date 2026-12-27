"""
cosmos3/loader.py

Unified ComfyUI-native loader for the NVIDIA Cosmos3 family (Edge, Nano, Super)
supporting BOTH:
  - Single-file ConvRot `.safetensors` checkpoints (`int8_tensorwise`, `w6a8_int8`, `asym_w4a8_int8`)
    with automatic offline-first Hugging Face Hub fallback for config/VAE/tokenizer
  - Full local checkpoint directories (`transformer/`, `vae/`, `text_tokenizer/`, `sound_tokenizer/`)

Uses ComfyUI's native `comfy.ops.mixed_precision_ops` (`TensorWiseINT8Layout` with ConvRot,
`AsymW4A8Int8Layout` for INT6/INT4) and `ModelPatcherDynamic` with ZERO global layout overrides.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.quant_ops
import comfy.sd
import comfy.utils
import folder_paths

from .convrot_ops import apply_convrot_to_module, normalize_comfy_quant_keys
from .model_base import Cosmos3ModelConfig, Cosmos3Omni
from .tokenizer import Cosmos3TextEncoderWrapper
from .towers import is_dropped_key, is_und_key, resolve_shard_files


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Folder registration, strict path containment & checkpoint discovery
# ---------------------------------------------------------------------------

ALLOWED_COSMOS3_REPOS = (
    "nvidia/Cosmos3-Edge",
    "nvidia/Cosmos3-Nano",
    "nvidia/Cosmos3-Super",
    "nvidia/Cosmos3-Super-Text2Image",
    "nvidia/Cosmos3-Super-Text2Image-4Step",
    "nvidia/Cosmos3-Super-Image2Video",
    "nvidia/Cosmos3-Super-Image2Video-4Step",
)

_DEFAULT_COSMOS3_DIR = Path(folder_paths.models_dir) / "cosmos3"
if "cosmos3" not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path("cosmos3", str(_DEFAULT_COSMOS3_DIR))


def _assert_safe_relative_name(value: str, err_msg: str = "Invalid Cosmos3 path.") -> str:
    """Reject non-string, empty, NUL, drive/UNC, absolute, or `..` inputs BEFORE touching the filesystem."""
    if not isinstance(value, str):
        raise ValueError(err_msg)
    s = value.strip()
    if not s or "\0" in s or ":" in s or s.startswith(("/", "\\")):
        raise ValueError(err_msg)
    parts = s.replace("\\", "/").split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(err_msg)
    return s


def _is_under_roots(path: str, roots: List[Path]) -> bool:
    """Lexical containment check (no filesystem access): supports user symlinks, junctions, and mapped drives."""
    if not isinstance(path, str) or not path or "\0" in path:
        return False
    p_abs = os.path.normcase(os.path.abspath(path))
    for root in roots:
        r_abs = os.path.normcase(os.path.abspath(str(root)))
        try:
            if p_abs != r_abs and os.path.commonpath([r_abs, p_abs]) == r_abs:
                return True
        except ValueError:
            continue
    return False


def get_cosmos3_roots() -> List[Path]:
    roots: List[Path] = []
    seen = set()

    def _add(p: Path):
        ap = os.path.abspath(str(p))
        key = os.path.normcase(ap)
        if key not in seen:
            seen.add(key)
            roots.append(Path(ap))

    try:
        for p in folder_paths.get_folder_paths("cosmos3"):
            _add(Path(p))
    except Exception:
        pass
    for key in ("diffusion_models", "unet", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(key):
                cand = Path(p).parent / "cosmos3"
                if cand.exists():
                    _add(cand)
        except Exception:
            pass
    _add(_DEFAULT_COSMOS3_DIR)
    return roots


def _get_diffusion_roots() -> List[Path]:
    roots: List[Path] = []
    seen = set()
    for key in ("diffusion_models", "unet", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(key):
                ap = os.path.abspath(str(p))
                k = os.path.normcase(ap)
                if k not in seen:
                    seen.add(k)
                    roots.append(Path(ap))
        except Exception:
            pass
    return roots


def get_allowed_cosmos3_model_roots() -> List[Path]:
    """All registered folders permitted to hold Cosmos3 checkpoint shards."""
    return get_cosmos3_roots() + _get_diffusion_roots()


def validate_cosmos3_shard_paths(shard_paths) -> List[str]:
    """Normalize and verify every shard path stays strictly inside allowed Cosmos3 model folders.

    Checks lexical containment BEFORE touching the filesystem (prevents UNC/NTLM leaks and
    existence oracles) while following user-placed links/junctions inside model folders as ComfyUI does.
    """
    err = ValueError("Invalid Cosmos3 shard path.")
    if not isinstance(shard_paths, (list, tuple)) or not shard_paths:
        raise err
    roots = get_allowed_cosmos3_model_roots()
    validated: List[str] = []
    for raw in shard_paths:
        if not isinstance(raw, str) or not raw or "\0" in raw:
            raise err
        p_abs = os.path.abspath(raw)
        if not p_abs.lower().endswith(".safetensors"):
            raise err
        if not _is_under_roots(p_abs, roots):
            raise err
        if not os.path.isfile(p_abs):
            raise err
        validated.append(p_abs)
    return validated


def validate_aux_source(aux_source: str) -> str:
    """Verify `aux_source` is either an allowlisted official NVIDIA Cosmos3 HF repo or a folder inside models/cosmos3/."""
    err = ValueError("Invalid Cosmos3 base repository or model directory.")
    if not isinstance(aux_source, str):
        raise err
    s = aux_source.strip()
    if not s or "\0" in s:
        raise err
    if s in ALLOWED_COSMOS3_REPOS:
        return s
    roots = get_cosmos3_roots()
    if _is_under_roots(s, roots) and os.path.isdir(s):
        return os.path.abspath(s)
    raise err


def cosmos3_base_repo_options() -> List[str]:
    """Dropdown options for `base_repo`: `auto`, allowlisted official repos, and folders under models/cosmos3/."""
    opts: List[str] = ["auto", *ALLOWED_COSMOS3_REPOS]
    seen = set(opts)
    for root in get_cosmos3_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if (
                item.is_dir()
                and _is_under_roots(str(item), [root])
                and (item / "transformer" / "config.json").is_file()
            ):
                if item.name not in seen:
                    seen.add(item.name)
                    opts.append(item.name)
    return opts


def discover_cosmos3_checkpoints() -> Dict[str, Path]:
    """Discover both single-file `.safetensors` checkpoints and Cosmos3 model folders."""
    found: Dict[str, Path] = {}
    for root in get_cosmos3_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if not _is_under_roots(str(item), [root]):
                continue
            if item.is_file() and item.suffix.lower() == ".safetensors":
                found.setdefault(item.name, item)
            elif item.is_dir() and (item / "transformer" / "config.json").is_file():
                found.setdefault(item.name, item)
    for root in _get_diffusion_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if not _is_under_roots(str(item), [root]):
                continue
            if item.is_file() and item.suffix.lower() == ".safetensors" and "cosmos3" in item.name.lower():
                found.setdefault(item.name, item)
    return found


def cosmos3_checkpoint_options() -> List[str]:
    names = sorted(discover_cosmos3_checkpoints().keys())
    return names if names else [
        "cosmos3-edge-int8-convrot.safetensors",
        "cosmos3-edge-int6-convrot.safetensors",
        "cosmos3-edge-int4-convrot.safetensors",
        "Cosmos3-Edge",
    ]


def infer_base_repo(checkpoint_name: str, base_repo: str = "auto") -> str:
    if isinstance(base_repo, str) and base_repo.strip() and base_repo.strip().lower() != "auto":
        req = base_repo.strip()
        if req in ALLOWED_COSMOS3_REPOS:
            return req
        # Otherwise must be a safe relative folder name strictly inside models/cosmos3/
        clean = _assert_safe_relative_name(req, "Invalid Cosmos3 base_repo selection.")
        for root in get_cosmos3_roots():
            cand = root / clean
            if _is_under_roots(str(cand), [root]) and cand.is_dir():
                return os.path.abspath(str(cand))
        raise ValueError(
            f"Cosmos3 base_repo must be 'auto', one of {list(ALLOWED_COSMOS3_REPOS)}, or a folder under models/cosmos3/."
        )
    low = checkpoint_name.lower()
    if "nano" in low:
        return "nvidia/Cosmos3-Nano"
    if "super" in low and "image2video" in low and "4step" in low:
        return "nvidia/Cosmos3-Super-Image2Video-4Step"
    if "super" in low and "image2video" in low:
        return "nvidia/Cosmos3-Super-Image2Video"
    if "super" in low and "text2image" in low and "4step" in low:
        return "nvidia/Cosmos3-Super-Text2Image-4Step"
    if "super" in low and "text2image" in low:
        return "nvidia/Cosmos3-Super-Text2Image"
    if "super" in low:
        return "nvidia/Cosmos3-Super"
    return "nvidia/Cosmos3-Edge"


def resolve_checkpoint_target(checkpoint: str, base_repo: str = "auto") -> Tuple[List[str], str]:
    """Resolve `checkpoint` strictly inside registered Cosmos3 / diffusion model folders."""
    clean = _assert_safe_relative_name(checkpoint, "Invalid Cosmos3 checkpoint selection.")

    found = discover_cosmos3_checkpoints()
    if clean in found:
        target = found[clean]
        if target.is_file():
            shards = validate_cosmos3_shard_paths([str(target)])
            return shards, _resolve_aux_source(target.name, base_repo, local_hint=target.parent)
        shards = validate_cosmos3_shard_paths(resolve_shard_files(str(target / "transformer")))
        return shards, validate_aux_source(str(target))

    # Check relative file/folder strictly inside cosmos3 or diffusion model roots
    for root in get_allowed_cosmos3_model_roots():
        cand = root / clean
        if not _is_under_roots(str(cand), [root]):
            continue
        if cand.is_file() and cand.suffix.lower() == ".safetensors":
            shards = validate_cosmos3_shard_paths([str(cand)])
            return shards, _resolve_aux_source(cand.name, base_repo, local_hint=cand.parent)
        if cand.is_dir() and (cand / "transformer").is_dir() and _is_under_roots(str(cand), get_cosmos3_roots()):
            shards = validate_cosmos3_shard_paths(resolve_shard_files(str(cand / "transformer")))
            return shards, validate_aux_source(str(cand))

    raise FileNotFoundError(
        "Cosmos3 checkpoint not found in registered ComfyUI/models/cosmos3/ or ComfyUI/models/diffusion_models/ folders."
    )


def _resolve_aux_source(ckpt_name: str, base_repo: str, local_hint: Optional[Path] = None) -> str:
    repo = infer_base_repo(ckpt_name, base_repo)
    if repo not in ALLOWED_COSMOS3_REPOS:
        return validate_aux_source(repo)
    short_name = repo.split("/")[-1]
    for root in get_cosmos3_roots():
        cand = root / short_name
        if (
            _is_under_roots(str(cand), [root])
            and cand.is_dir()
            and (cand / "transformer" / "config.json").is_file()
        ):
            return os.path.abspath(str(cand))
    if (
        local_hint is not None
        and _is_under_roots(str(local_hint), get_cosmos3_roots())
        and (local_hint / "transformer" / "config.json").is_file()
    ):
        return os.path.abspath(str(local_hint))
    return repo


def resolve_aux_file(aux_source: str, rel_path: str) -> str:
    """Resolve an auxiliary checkpoint file locally (under models/cosmos3/) or from allowlisted HF repos."""
    safe_aux = validate_aux_source(aux_source)
    clean_rel = _assert_safe_relative_name(rel_path, "Invalid Cosmos3 auxiliary file path.")
    if safe_aux not in ALLOWED_COSMOS3_REPOS:
        local = os.path.join(safe_aux, *clean_rel.split("/"))
        if not _is_under_roots(local, [Path(safe_aux)]) or not os.path.isfile(local):
            raise FileNotFoundError("Required auxiliary file missing inside Cosmos3 model folder.")
        return os.path.abspath(local)
    try:
        return hf_hub_download(safe_aux, clean_rel, local_files_only=True)
    except Exception:
        return hf_hub_download(safe_aux, clean_rel, local_files_only=False)


# ---------------------------------------------------------------------------
# FP8 helper & transformer key filter
# ---------------------------------------------------------------------------

_FP8_SKIP_PATTERNS = ("norm", "embed_tokens", "time_embedder", "bias")


def _should_skip_fp8(key: str, tensor: torch.Tensor) -> bool:
    if tensor.ndim <= 1:
        return True
    kl = key.lower()
    return any(pat in kl for pat in _FP8_SKIP_PATTERNS)


def _filter_transformer_keys(sd: Dict[str, torch.Tensor], tower: str = "both") -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if is_dropped_key(k):
            continue
        if tower != "both" and is_und_key(k) != (tower == "und"):
            continue
        out[k] = v
    return out


_CONFIG_PASSTHROUGH = (
    "hidden_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "intermediate_size",
    "latent_channel", "latent_patch_size", "vocab_size", "rope_theta",
    "rope_scaling", "base_fps", "enable_fps_modulation", "timestep_scale",
    "rms_norm_eps", "patch_latent_dim", "sound_gen", "sound_dim",
    "hidden_act", "qk_norm_for_text", "use_und_k_norm_for_gen",
)

_CONFIG_KEY_ALIASES = {
    "unified_3d_mrope_temporal_modality_margin": "mrope_margin",
    "rope_axes_dim": "mrope_section",
}


def load_transformer_config(aux_source: str) -> Dict:
    path = resolve_aux_file(aux_source, "transformer/config.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cfg = {k: raw[k] for k in _CONFIG_PASSTHROUGH if k in raw}
    for src, dst in _CONFIG_KEY_ALIASES.items():
        if src in raw:
            cfg[dst] = raw[src]
    return cfg


def _native_convrot_supported() -> bool:
    return (
        "int8_tensorwise" in comfy.quant_ops.QUANT_ALGOS
        and "w6a8_int8" in comfy.quant_ops.QUANT_ALGOS
        and "asym_w4a8_int8" in comfy.quant_ops.QUANT_ALGOS
    )


# ---------------------------------------------------------------------------
# load_cosmos3_model
# ---------------------------------------------------------------------------

def load_cosmos3_model(
    checkpoint: str,
    weight_dtype: str = "default",
    tower: str = "both",
    base_repo: str = "auto",
) -> Tuple[comfy.model_patcher.ModelPatcher, str]:
    """Load Cosmos3 Omni transformer (BF16, FP8, or ConvRot INT8/INT6/INT4) into a ComfyUI ModelPatcher."""
    shard_paths, aux_source = resolve_checkpoint_target(checkpoint, base_repo=base_repo)
    unet_config = load_transformer_config(aux_source)
    unet_config["tower"] = tower

    with safe_open(shard_paths[0], framework="pt", device="cpu") as _f:
        prequant = any(k.endswith(".comfy_quant") for k in _f.keys())

    use_native_mixed = (weight_dtype == "int8" or prequant) and _native_convrot_supported()
    use_fallback_convrot = prequant and not use_native_mixed

    if weight_dtype == "fp8_e4m3fn" and not prequant:
        unet_dtype = torch.float8_e4m3fn
        manual_cast_dtype = torch.bfloat16
    else:
        unet_dtype = torch.bfloat16
        manual_cast_dtype = None

    model_config = Cosmos3ModelConfig(unet_config)
    model_config.set_inference_dtype(unet_dtype, manual_cast_dtype)

    if use_native_mixed:
        quant_config = {"mixed_ops": True}
        model_config.quant_config = quant_config
        model_config.custom_operations = comfy.ops.mixed_precision_ops(quant_config, torch.bfloat16)

    offload_device = comfy.model_management.unet_offload_device()
    load_device = comfy.model_management.get_torch_device()

    model = Cosmos3Omni(model_config, device=offload_device)
    target = model.diffusion_model

    expected = {k for k, _ in target.named_parameters() if not is_dropped_key(k)}
    loaded = set()
    unexpected_all = []
    fp8_count = 0
    int8_count = 0
    linear_weight_keys = set()

    if use_native_mixed:
        linear_weight_keys = {
            name + ".weight"
            for name, m in target.named_modules()
            if isinstance(m, model_config.custom_operations.Linear)
        }
        expected |= linear_weight_keys

    quant_sd = {} if (use_native_mixed or use_fallback_convrot) else None

    for shard_path in shard_paths:
        shard = comfy.utils.load_torch_file(shard_path, safe_load=True)
        shard = _filter_transformer_keys(shard, tower)

        if weight_dtype == "fp8_e4m3fn" and not prequant:
            for k in list(shard.keys()):
                t = shard[k]
                if not _should_skip_fp8(k, t):
                    shard[k] = t.to(torch.float8_e4m3fn)
                    fp8_count += 1
        elif use_native_mixed or use_fallback_convrot:
            for k, t in shard.items():
                if (not prequant) and k in linear_weight_keys and t.ndim == 2:
                    w = t.to(load_device, dtype=torch.float32)
                    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 127.0
                    qw = (w / scale).round().clamp(-128, 127).to(torch.int8)
                    base = k[: -len(".weight")]
                    quant_sd[k] = qw.to("cpu")
                    quant_sd[base + ".weight_scale"] = scale.to("cpu")
                    quant_sd[base + ".comfy_quant"] = torch.tensor(
                        list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")),
                        dtype=torch.uint8,
                    )
                    int8_count += 1
                else:
                    quant_sd[k] = t
            del shard
            continue

        shard = model_config.process_unet_state_dict(shard)
        _, unexpected = target.load_state_dict(shard, strict=False)
        loaded.update(k for k in shard if k in expected)
        unexpected_all.extend(unexpected)
        del shard

    if use_native_mixed:
        quant_sd = normalize_comfy_quant_keys(model_config.process_unet_state_dict(quant_sd))
        _, unexpected = target.load_state_dict(quant_sd, strict=False)
        loaded.update(k for k in quant_sd if k in expected)
        unexpected_all.extend(unexpected)
        del quant_sd
    elif use_fallback_convrot:
        info = apply_convrot_to_module(target, quant_sd, dtype=torch.bfloat16)
        del quant_sd
        loaded = expected - set(info["missing_nonquant"])

    # Preserve upstream fp32 precision on time_embedder
    if hasattr(target, "time_embedder") and target.time_embedder is not None:
        target.time_embedder.to(dtype=torch.float32)

    missing = sorted(expected - loaded)
    if missing:
        raise RuntimeError(f"Cosmos3 transformer missing {len(missing)} keys (first: {missing[:5]})")

    patcher_cls = getattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher)
    patcher = patcher_cls(model, load_device=load_device, offload_device=offload_device)
    print(
        f"[Cosmos3] Loaded '{checkpoint}' (aux={aux_source}, prequant={prequant}, "
        f"native_mixed={use_native_mixed}, tower={tower})",
        flush=True,
    )
    return patcher, aux_source


class Cosmos3UndTowerHandle:
    """Opaque in-memory handle for a validated Cosmos3 understanding tower (cannot be forged via API JSON)."""

    __slots__ = ("aux_source", "unet_config", "weight_dtype", "prequant", "shard_paths")

    def __init__(
        self,
        aux_source: str,
        unet_config: dict,
        weight_dtype: str,
        prequant: bool,
        shard_paths: List[str],
    ):
        self.aux_source = validate_aux_source(aux_source)
        self.unet_config = dict(unet_config)
        self.weight_dtype = str(weight_dtype)
        self.prequant = bool(prequant)
        self.shard_paths = tuple(validate_cosmos3_shard_paths(shard_paths))


def load_cosmos3_und_tower(checkpoint: str, weight_dtype: str = "default", base_repo: str = "auto") -> Cosmos3UndTowerHandle:
    shard_paths, aux_source = resolve_checkpoint_target(checkpoint, base_repo=base_repo)
    shard_paths = validate_cosmos3_shard_paths(shard_paths)
    unet_config = load_transformer_config(aux_source)
    with safe_open(shard_paths[0], framework="pt", device="cpu") as f:
        prequant = any(k.endswith(".comfy_quant") for k in f.keys())
    return Cosmos3UndTowerHandle(
        aux_source=aux_source,
        unet_config=unet_config,
        weight_dtype=weight_dtype,
        prequant=prequant,
        shard_paths=shard_paths,
    )


def _und_weight_map(shard_paths) -> Dict[str, str]:
    validated = validate_cosmos3_shard_paths(list(shard_paths))
    out = {}
    for path in validated:
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = path
    return out


def stream_und_prefill(
    desc: Cosmos3UndTowerHandle,
    token_ids: torch.Tensor,
    device,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if not isinstance(desc, Cosmos3UndTowerHandle):
        raise TypeError("Invalid Cosmos3 understanding tower handle.")

    from .model import Cosmos3UndPrefiller

    shard_paths = validate_cosmos3_shard_paths(list(desc.shard_paths))
    weight_dtype = desc.weight_dtype
    prequant = desc.prequant
    unet_config = dict(desc.unet_config)
    use_native_mixed = (weight_dtype == "int8" or prequant) and _native_convrot_supported()

    if weight_dtype == "fp8_e4m3fn" and not prequant:
        build_dtype = torch.float8_e4m3fn
        operations = comfy.ops.manual_cast
    elif use_native_mixed:
        build_dtype = torch.bfloat16
        operations = comfy.ops.mixed_precision_ops({"mixed_ops": True}, torch.bfloat16)
    else:
        build_dtype = torch.bfloat16
        operations = comfy.ops.disable_weight_init

    prefiller = Cosmos3UndPrefiller(
        device=device, dtype=build_dtype, operations=operations, **unet_config
    )
    weight_map = {
        k: p for k, p in _und_weight_map(shard_paths).items()
        if not is_dropped_key(k) and is_und_key(k)
    }
    validated_unique = validate_cosmos3_shard_paths(sorted(set(weight_map.values())))
    handles = {p: safe_open(p, framework="pt", device="cpu").__enter__() for p in validated_unique}

    def fetch(key: str):
        return handles[weight_map[key]].get_tensor(key)

    def fill(module, prefix: str):
        sd = {k[len(prefix):]: fetch(k) for k in weight_map if k.startswith(prefix)}
        if weight_dtype == "fp8_e4m3fn" and not prequant:
            sd = {k: (v.to(torch.float8_e4m3fn) if not _should_skip_fp8(k, v) else v) for k, v in sd.items()}
        elif weight_dtype == "int8" and not prequant:
            names = {n + ".weight" for n, m in module.named_modules() if isinstance(m, operations.Linear)}
            out = {}
            for k, v in sd.items():
                if k in names and v.ndim == 2:
                    w = v.to(device, dtype=torch.float32)
                    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 127.0
                    base = k[: -len(".weight")]
                    out[k] = (w / scale).round().clamp(-128, 127).to(torch.int8).cpu()
                    out[base + ".weight_scale"] = scale.cpu()
                    out[base + ".comfy_quant"] = torch.tensor(
                        list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")),
                        dtype=torch.uint8,
                    )
                else:
                    out[k] = v
            sd = out
        if use_native_mixed:
            sd = normalize_comfy_quant_keys(sd)
            missing, _ = module.load_state_dict(sd, strict=False)
        elif prequant:
            info = apply_convrot_to_module(module, sd, dtype=compute_dtype, device=device)
            missing = info["missing_nonquant"]
        else:
            missing, _ = module.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"Understanding tower missing {len(missing)} weights under {prefix!r}: {missing[:3]}")

    try:
        fill(prefiller.embed_tokens, "embed_tokens.")
        und_seq = prefiller.begin(token_ids, compute_dtype)
        prefiller.embed_tokens = torch.nn.Identity()

        und_kv = []
        for i in range(prefiller.num_hidden_layers):
            fill(prefiller.layer, f"layers.{i}.")
            und_seq, k_und, v_und = prefiller.run_layer(und_seq)
            und_kv.append((k_und, v_und))
        return Cosmos3UndPrefiller.pack(und_kv)
    finally:
        for h in handles.values():
            h.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# VAE key conversion: diffusers AutoencoderKLWan -> comfy WanVAE (vae2_2)
# ---------------------------------------------------------------------------

def _convert_vae_state_dict(diffusers_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}

    def _resnet_key(diffusers_sub: str) -> str:
        mapping = {
            "conv1.weight": "residual.2.weight",
            "conv1.bias": "residual.2.bias",
            "conv2.weight": "residual.6.weight",
            "conv2.bias": "residual.6.bias",
            "norm1.gamma": "residual.0.gamma",
            "norm2.gamma": "residual.3.gamma",
            "conv_shortcut.weight": "shortcut.weight",
            "conv_shortcut.bias": "shortcut.bias",
        }
        if diffusers_sub not in mapping:
            raise ValueError(f"Unknown resnet sub-key: {diffusers_sub!r}")
        return mapping[diffusers_sub]

    for diff_key, tensor in diffusers_sd.items():
        parts = diff_key.split(".")
        if diff_key.startswith("quant_conv."):
            out["conv1." + diff_key[len("quant_conv."):]] = tensor
            continue
        if diff_key.startswith("post_quant_conv."):
            out["conv2." + diff_key[len("post_quant_conv."):]] = tensor
            continue
        if parts[0] == "encoder":
            rest = parts[1:]
            if rest[0] == "conv_in":
                out[f"encoder.conv1.{rest[1]}"] = tensor
            elif rest[0] == "conv_out":
                out[f"encoder.head.2.{rest[1]}"] = tensor
            elif rest[0] == "norm_out":
                out[f"encoder.head.0.{rest[1]}"] = tensor
            elif rest[0] == "mid_block":
                if rest[1] == "resnets":
                    idx = 0 if int(rest[2]) == 0 else 2
                    out[f"encoder.middle.{idx}.{_resnet_key('.'.join(rest[3:]))}"] = tensor
                elif rest[1] == "attentions":
                    out[f"encoder.middle.1.{'.'.join(rest[3:])}"] = tensor
            elif rest[0] == "down_blocks":
                bidx = int(rest[1])
                r2 = rest[2:]
                if r2[0] == "resnets":
                    out[f"encoder.downsamples.{bidx}.downsamples.{int(r2[1])}.{_resnet_key('.'.join(r2[2:]))}"] = tensor
                elif r2[0] == "downsampler":
                    out[f"encoder.downsamples.{bidx}.downsamples.2.{'.'.join(r2[1:])}"] = tensor
            else:
                out[diff_key] = tensor
            continue
        if parts[0] == "decoder":
            rest = parts[1:]
            if rest[0] == "conv_in":
                out[f"decoder.conv1.{rest[1]}"] = tensor
            elif rest[0] == "conv_out":
                out[f"decoder.head.2.{rest[1]}"] = tensor
            elif rest[0] == "norm_out":
                out[f"decoder.head.0.{rest[1]}"] = tensor
            elif rest[0] == "mid_block":
                if rest[1] == "resnets":
                    idx = 0 if int(rest[2]) == 0 else 2
                    out[f"decoder.middle.{idx}.{_resnet_key('.'.join(rest[3:]))}"] = tensor
                elif rest[1] == "attentions":
                    out[f"decoder.middle.1.{'.'.join(rest[3:])}"] = tensor
            elif rest[0] == "up_blocks":
                bidx = int(rest[1])
                r2 = rest[2:]
                if r2[0] == "resnets":
                    out[f"decoder.upsamples.{bidx}.upsamples.{int(r2[1])}.{_resnet_key('.'.join(r2[2:]))}"] = tensor
                elif r2[0] == "upsampler":
                    out[f"decoder.upsamples.{bidx}.upsamples.3.{'.'.join(r2[1:])}"] = tensor
            else:
                out[diff_key] = tensor
            continue
        out[diff_key] = tensor
    return out


def load_cosmos3_vae(aux_source: str) -> comfy.sd.VAE:
    vae_path = resolve_aux_file(aux_source, "vae/diffusion_pytorch_model.safetensors")
    diffusers_sd = comfy.utils.load_torch_file(vae_path, safe_load=True)
    converted_sd = _convert_vae_state_dict(diffusers_sd)
    del diffusers_sd
    vae = comfy.sd.VAE(sd=converted_sd)
    model_keys = set(vae.first_stage_model.state_dict().keys())
    converted_keys = set(converted_sd.keys())
    if converted_keys != model_keys:
        raise RuntimeError(
            f"Cosmos3 VAE key mismatch: extra={len(converted_keys - model_keys)}, "
            f"missing={len(model_keys - converted_keys)}"
        )
    return vae


def load_cosmos3_tokenizer(aux_source: str) -> Cosmos3TextEncoderWrapper:
    return Cosmos3TextEncoderWrapper(aux_source)
