from __future__ import annotations

from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from patch.runtime.base import BaseAdapter


class HuggingFaceAdapter(BaseAdapter):
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def generate(
        self,
        patch_tokens: torch.Tensor,
        token_ids: torch.Tensor,
        max_new_tokens: int = 128,
        **kwargs: Any,
    ) -> list[str]:
        """Generate via HuggingFace using inputs_embeds injection.

        Embeds the verbatim token IDs using the model's embedding layer,
        concatenates with patch tokens, and generates with inputs_embeds.
        """
        with torch.no_grad():
            verbatim_embeds = self.model.get_input_embeddings()(token_ids)

        combined = torch.cat([patch_tokens, verbatim_embeds], dim=1)

        attention_mask = torch.ones(
            combined.shape[:2],
            dtype=torch.long,
            device=combined.device,
        )

        outputs = self.model.generate(
            inputs_embeds=combined,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )

        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
