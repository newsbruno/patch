from __future__ import annotations

import torch
from transformers import PreTrainedTokenizerBase


class PromptBuilder:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, device: str = "cpu") -> None:
        self.tokenizer = tokenizer
        self.device = device

    def build(
        self,
        patch_tokens: torch.Tensor,
        verbatim_text: str,
    ) -> torch.Tensor:
        """Assemble a hybrid prompt from patch tokens and verbatim text.

        Concatenates patch_tokens with the token embeddings of verbatim_text
        along the sequence dimension.

        Args:
            patch_tokens: Shape [batch, num_patches, d_model].
            verbatim_text: Text to tokenize and keep verbatim.

        Returns:
            Combined embeddings of shape [batch, num_patches + seq_len, d_model].
        """
        token_ids = self.tokenizer(
            verbatim_text,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )["input_ids"].to(self.device)

        return self.build_from_ids(patch_tokens, token_ids)

    def build_from_ids(
        self,
        patch_tokens: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Assemble prompt components for LLM consumption.

        Args:
            patch_tokens: Shape [batch, num_patches, d_model].
            token_ids: Shape [batch, seq_len] token IDs for verbatim text.

        Returns:
            Dict with 'patch_tokens', 'token_ids', and 'patch_length' for
            the runtime adapter to use.
        """
        return {
            "patch_tokens": patch_tokens,
            "token_ids": token_ids,
            "patch_length": torch.tensor(patch_tokens.size(1)),
        }

    def build_embeddings(
        self,
        patch_tokens: torch.Tensor,
        verbatim_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Concatenate patch tokens with verbatim embeddings directly.

        Args:
            patch_tokens: Shape [batch, num_patches, d_model].
            verbatim_embeddings: Shape [batch, seq_len, d_model].

        Returns:
            Shape [batch, num_patches + seq_len, d_model].
        """
        return torch.cat([patch_tokens, verbatim_embeddings], dim=1)
