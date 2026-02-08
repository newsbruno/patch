from __future__ import annotations

import math
from dataclasses import dataclass, field

COMPRESSION_LEVELS: dict[str, int] = {
    "balanced": 4,
    "aggressive": 2,
    "maximum": 1,
}


@dataclass
class PatchConfig:
    d_model: int = 768
    num_patches: int = 64
    adaptive_patches: bool = False
    compression_level: str = "balanced"
    patches_per_segment: int | None = None
    min_patches: int = 4
    max_patches: int = 512
    encoder_num_layers: int = 4
    encoder_num_heads: int = 8
    encoder_intermediate_size: int = 2048
    max_input_length: int = 4096
    dtype: str = "float32"
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.patches_per_segment is None:
            if self.compression_level not in COMPRESSION_LEVELS:
                available = ", ".join(sorted(COMPRESSION_LEVELS))
                raise ValueError(
                    f"Unknown compression_level '{self.compression_level}'. "
                    f"Available: {available}"
                )
            self.patches_per_segment = COMPRESSION_LEVELS[self.compression_level]

    def compute_num_patches(self, compressible_tokens: int) -> int:
        if not self.adaptive_patches:
            return self.num_patches
        assert self.patches_per_segment is not None
        k = max(
            self.min_patches,
            self.patches_per_segment * int(math.log2(max(compressible_tokens, 1))),
        )
        return min(k, self.max_patches)


@dataclass
class SelectorConfig:
    strategy: str = "rule_based"
    min_verbatim_length: int = 1
    max_compressible_length: int = 2048
    verbatim_patterns: list[str] = field(default_factory=lambda: [
        r"\?$",
        r"```[\s\S]*?```",
        r"\b[A-Z]{2,}_[A-Z]{2,}\b",
        r"\b\d{4,}\b",
    ])


SELECTOR_PRESETS: dict[str, list[str]] = {
    "strict": [
        r"\?$",
    ],
    "default": [
        r"\?$",
        r"```[\s\S]*?```",
        r"\b[A-Z]{2,}_[A-Z]{2,}\b",
        r"\b\d{4,}\b",
    ],
    "code": [
        r"\?$",
        r"```",
        r"^(def |class |import |from |if |for |while |return )",
        r"\b[A-Z]{2,}_[A-Z]{2,}\b",
    ],
    "rag": [
        r"\?$",
        r"\b[A-Z]{2,}_[A-Z]{2,}\b",
    ],
}


@dataclass
class CacheConfig:
    max_entries: int = 1024
    enabled: bool = True


@dataclass
class DistillationConfig:
    learning_rate: float = 1e-4
    num_epochs: int = 3
    batch_size: int = 8
    logit_weight: float = 1.0
    hidden_weight: float = 0.5
    hidden_layers: list[int] = field(default_factory=lambda: [-1])
    max_grad_norm: float = 1.0


@dataclass
class PatchStats:
    original_tokens: int
    patch_tokens: int
    verbatim_tokens: int

    @property
    def effective_tokens(self) -> int:
        return self.patch_tokens + self.verbatim_tokens

    @property
    def total_tokens(self) -> int:
        return self.effective_tokens

    @property
    def reduction_ratio(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return 1.0 - (self.effective_tokens / self.original_tokens)

    @property
    def collapse_factor(self) -> float:
        if self.effective_tokens == 0:
            return 0.0
        return self.original_tokens / self.effective_tokens
