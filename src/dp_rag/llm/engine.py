"""Unified HuggingFace LLM engine with disk response cache and logit hook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch


class HFLocalEngine:
    """Manages local/cloud HuggingFace CausalLM inference, caching, and token logits."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        cache_path: Optional[Path] = None,
        use_cache: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.use_cache = use_cache and cache_path is not None
        self.cache_path = cache_path
        self._cache: Dict[str, str] = {}
        self._tokenizer = None
        self._model = None

        if self.use_cache and self.cache_path is not None:
            self._load_cache()

    def _load_cache(self) -> None:
        assert self.cache_path is not None
        if self.cache_path.exists():
            with self.cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    self._cache[item["key"]] = item["response"]

    def _save_cache_entry(self, key: str, response: str) -> None:
        if not self.use_cache or self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

    @property
    def tokenizer(self):
        self._ensure_loaded()
        return self._tokenizer

    @property
    def model(self):
        self._ensure_loaded()
        return self._model

    def format_prompt(self, user_prompt: str, system_prompt: str) -> str:
        """Apply chat template if available, otherwise use structured fallback."""
        tok = self.tokenizer
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(tok, "apply_chat_template") and tok.chat_template is not None:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"

    def _make_cache_key(
        self,
        user_prompt: str,
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        payload = json.dumps(
            {
                "model": self.model_name,
                "system": system_prompt,
                "prompt": user_prompt,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @torch.inference_mode()
    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "You are a helpful medical assistant.",
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> str:
        """Generate a single response (deterministic when temperature == 0.0)."""
        cache_key = self._make_cache_key(user_prompt, system_prompt, max_new_tokens, temperature)
        if self.use_cache and temperature == 0.0 and cache_key in self._cache:
            return self._cache[cache_key]

        formatted = self.format_prompt(user_prompt, system_prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        output_ids = self.model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        generated_tokens = output_ids[0][prompt_len:]
        text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        if self.use_cache and temperature == 0.0:
            self._cache[cache_key] = text
            self._save_cache_entry(cache_key, text)
        return text

    @torch.inference_mode()
    def next_token_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """Expose next-token logits and KV cache for Stage 3 token-level DP decoding."""
        outputs = self.model(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device) if attention_mask is not None else None,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return outputs.logits[:, -1, :], outputs.past_key_values

    def get_peak_vram_gb(self) -> float:
        if torch.cuda.is_available() and self.device.startswith("cuda"):
            return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        return 0.0
