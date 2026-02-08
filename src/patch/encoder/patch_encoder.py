from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from patch.config import PatchConfig
from patch.encoder.base import BaseEncoder


class PatchEncoderNetwork(nn.Module):
    def __init__(self, config: PatchConfig) -> None:
        super().__init__()
        self.config = config
        self.query_tokens = nn.Parameter(
            torch.randn(1, config.num_patches, config.d_model) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.encoder_num_heads,
            dim_feedforward=config.encoder_intermediate_size,
            batch_first=True,
            norm_first=True,
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.encoder_num_heads,
            batch_first=True,
        )
        self.self_attention_layers = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.encoder_num_layers,
        )
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """Compress token embeddings into patch tokens.

        Args:
            token_embeddings: Shape [batch, seq_len, d_model].

        Returns:
            Shape [batch, num_patches, d_model].
        """
        batch_size = token_embeddings.size(0)
        queries = self.query_tokens.expand(batch_size, -1, -1)

        attended, _ = self.cross_attention(
            query=queries,
            key=token_embeddings,
            value=token_embeddings,
        )

        refined = self.self_attention_layers(attended)
        return self.layer_norm(refined)


class PatchEncoder(BaseEncoder):
    def __init__(self, config: PatchConfig) -> None:
        super().__init__(config)
        self.network = PatchEncoderNetwork(config)
        self._move_to_device()

    def _move_to_device(self) -> None:
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        dtype = dtype_map.get(self.config.dtype, torch.float32)
        self.network = self.network.to(device=self.config.device, dtype=dtype)

    def encode(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """Compress token embeddings into patch tokens.

        Args:
            token_embeddings: Shape [batch, seq_len, d_model].

        Returns:
            Shape [batch, num_patches, d_model].
        """
        return self.network(token_embeddings)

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
            Shape [1, num_patches, d_model].
        """
        token_ids = tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=self.config.max_input_length,
        )["input_ids"].to(self.config.device)

        with torch.no_grad():
            embeddings = embedding_layer(token_ids)

        return self.encode(embeddings)

    def parameters(self) -> list[torch.nn.Parameter]:
        return list(self.network.parameters())
