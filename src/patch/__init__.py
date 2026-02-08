"""PATCH — Latent Context Patching.

Compress long prompts into reusable latent prefixes
that inject into existing LLMs without retraining.
"""

from patch.cache import PatchCache
from patch.config import (
    COMPRESSION_LEVELS,
    SELECTOR_PRESETS,
    CacheConfig,
    DistillationConfig,
    PatchConfig,
    PatchStats,
    SelectorConfig,
)
from patch.encoder import BaseEncoder, PatchEncoder
from patch.prompt import PromptBuilder
from patch.runtime import BaseAdapter, HuggingFaceAdapter
from patch.selector import (
    BaseSelector,
    ModelBasedSelector,
    RuleBasedSelector,
    SelectionResult,
    Span,
    SpanKind,
)
from patch.training import DistillationTrainer

__version__ = "0.1.0"

__all__ = [
    "BaseAdapter",
    "BaseEncoder",
    "BaseSelector",
    "CacheConfig",
    "COMPRESSION_LEVELS",
    "DistillationConfig",
    "DistillationTrainer",
    "HuggingFaceAdapter",
    "ModelBasedSelector",
    "PatchCache",
    "PatchConfig",
    "PatchEncoder",
    "PatchStats",
    "PromptBuilder",
    "SELECTOR_PRESETS",
    "RuleBasedSelector",
    "SelectionResult",
    "SelectorConfig",
    "Span",
    "SpanKind",
]
