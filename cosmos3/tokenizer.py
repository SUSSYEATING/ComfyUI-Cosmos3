"""
cosmos3/tokenizer.py

Cosmos3TextEncoderWrapper — tokenizer-only wrapper for Cosmos3 (Edge, Nano, Super).
Supports local checkpoint directories and automatic offline-first Hugging Face Hub fallback.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


_SYSTEM_PROMPT_VIDEO = "You are a helpful assistant who will generate videos from a give prompt."
_SYSTEM_PROMPT_IMAGE = "You are a helpful assistant who will generate images from a give prompt."

_DURATION_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
_VIDEO_RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."
_IMAGE_RESOLUTION_TEMPLATE = "This image is of {height}x{width} resolution."
_INVERSE_DURATION_TEMPLATE = "The video is not {duration:.1f} seconds long and is not of {fps:.0f} FPS."
_INVERSE_VIDEO_RESOLUTION_TEMPLATE = "This video is not of {height}x{width} resolution."
_INVERSE_IMAGE_RESOLUTION_TEMPLATE = "This image is not of {height}x{width} resolution."


def _load_tokenizer_auto(model_dir_or_repo: str):
    from .loader import ALLOWED_COSMOS3_REPOS, validate_aux_source

    safe_src = validate_aux_source(model_dir_or_repo)
    if safe_src not in ALLOWED_COSMOS3_REPOS:
        sub = os.path.join(safe_src, "text_tokenizer")
        tok_path = sub if os.path.isdir(sub) else safe_src
        return AutoTokenizer.from_pretrained(tok_path, local_files_only=True, trust_remote_code=False)

    # Allowlisted HF repo ID: try root and text_tokenizer subfolder; offline-first, no remote code
    for subfolder in (None, "text_tokenizer"):
        kw = {"subfolder": subfolder} if subfolder else {}
        try:
            return AutoTokenizer.from_pretrained(safe_src, local_files_only=True, trust_remote_code=False, **kw)
        except Exception:
            pass
    for subfolder in (None, "text_tokenizer"):
        kw = {"subfolder": subfolder} if subfolder else {}
        try:
            return AutoTokenizer.from_pretrained(safe_src, local_files_only=False, trust_remote_code=False, **kw)
        except Exception:
            pass
    return AutoTokenizer.from_pretrained(safe_src, trust_remote_code=False)


class Cosmos3TextEncoderWrapper:
    """Wraps the Cosmos3 tokenizer (Nemotron on Edge, Qwen2 on Nano/Super)."""

    def __init__(self, model_dir_or_repo: str, tokenizer=None):
        from .loader import validate_aux_source

        self.model_dir = validate_aux_source(model_dir_or_repo)
        self.tokenizer = tokenizer if tokenizer is not None else _load_tokenizer_auto(self.model_dir)
        self._eos_token_id = self.tokenizer.eos_token_id
        self._vision_start_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")

    def tokenize(
        self,
        prompt: str,
        width: int = 1280,
        height: int = 720,
        num_frames: int = 189,
        fps: float = 24.0,
        add_resolution_template: bool = True,
        add_duration_template: bool = True,
        is_negative: bool = False,
        use_system_prompt: bool = False,
    ) -> List[int]:
        is_image = (num_frames == 1)

        if is_image:
            res_template = _IMAGE_RESOLUTION_TEMPLATE
            inv_res_template = _INVERSE_IMAGE_RESOLUTION_TEMPLATE
        else:
            res_template = _VIDEO_RESOLUTION_TEMPLATE
            inv_res_template = _INVERSE_VIDEO_RESOLUTION_TEMPLATE

        text = prompt

        def _append(base: str, addition: str) -> str:
            base = base.rstrip(".")
            return f"{base}. {addition}" if base else addition

        if not is_image and add_duration_template:
            duration = num_frames / fps
            if is_negative:
                text = _append(text, _INVERSE_DURATION_TEMPLATE.format(duration=duration, fps=fps))
            else:
                text = _append(text, _DURATION_TEMPLATE.format(duration=duration, fps=fps))

        if add_resolution_template:
            if is_negative:
                text = _append(text, inv_res_template.format(height=height, width=width))
            else:
                text = _append(text, res_template.format(height=height, width=width))

        conversations = []
        if use_system_prompt:
            system_prompt = _SYSTEM_PROMPT_IMAGE if is_image else _SYSTEM_PROMPT_VIDEO
            conversations.append({"role": "system", "content": system_prompt})
        conversations.append({"role": "user", "content": text})

        result = self.tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            add_vision_id=False,
            return_dict=True,
        )
        ids = result["input_ids"] if isinstance(result, dict) else result.input_ids
        return list(ids) + [self._eos_token_id, self._vision_start_id]

    def default_negative_prompt(self) -> str:
        from .loader import ALLOWED_COSMOS3_REPOS, resolve_aux_file

        if self.model_dir not in ALLOWED_COSMOS3_REPOS:
            try:
                neg_path = resolve_aux_file(self.model_dir, "assets/negative_prompt.json")
                with open(neg_path, "r", encoding="utf-8") as f:
                    return json.dumps(json.load(f))
            except FileNotFoundError:
                return ""
        for local_only in (True, False):
            try:
                p = hf_hub_download(self.model_dir, "assets/negative_prompt.json", local_files_only=local_only)
                with open(p, "r", encoding="utf-8") as f:
                    return json.dumps(json.load(f))
            except Exception:
                pass
        return ""
