from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from transformers import PreTrainedTokenizerBase

from patch.config import PatchConfig


class BaseEncoder(ABC):
    def __init__(self, config: PatchConfig) -> None:
        self.config = config

    @abstractmethod
    def encode(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """Compress token embeddings into patch tokens.

        Args:
            token_embeddings: Shape [batch, seq_len, d_model].

        Returns:
            Patch tokens of shape [batch, num_patches, d_model].
        """
        ...

    @abstractmethod
    def encode_text(
        self,
        text: str,
        tokenizer: PreTrainedTokenizerBase,
        embedding_layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Compress raw text into patch tokens.

        Tokenizes, embeds, and compresses in one call.

        Args:
            text: Raw text to compress.
            tokenizer: Tokenizer compatible with the target LLM.
            embedding_layer: The LLM's input embedding layer.

        Returns:
            Patch tokens of shape [1, num_patches, d_model].
        """
        ...

    @abstractmethod
    def parameters(self) -> list[torch.nn.Parameter]:
        ...
