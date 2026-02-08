from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class BaseAdapter(ABC):
    @abstractmethod
    def generate(
        self,
        patch_tokens: torch.Tensor,
        token_ids: torch.Tensor,
        max_new_tokens: int = 128,
        **kwargs: Any,
    ) -> list[str]:
        """Generate text using patch tokens and verbatim token IDs.

        Args:
            patch_tokens: Shape [batch, num_patches, d_model].
            token_ids: Shape [batch, seq_len].
            max_new_tokens: Maximum tokens to generate.

        Returns:
            List of generated text strings, one per batch element.
        """
        ...
