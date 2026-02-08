import torch
import torch.nn as nn

from patch.runtime.huggingface import HuggingFaceAdapter


class FakeEmbedding(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(100, d_model))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[input_ids]


class FakeModel(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.embed = FakeEmbedding(d_model)

    def get_input_embeddings(self) -> FakeEmbedding:
        return self.embed

    def generate(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 10,
        **kwargs: object,
    ) -> torch.Tensor:
        batch = inputs_embeds.size(0)
        return torch.tensor([[1, 2, 3]] * batch)


class FakeTokenizer:
    def batch_decode(self, ids: torch.Tensor, **kwargs: object) -> list[str]:
        return ["generated text"] * ids.size(0)


class TestHuggingFaceAdapter:
    def test_generate_returns_strings(self) -> None:
        d_model = 32
        model = FakeModel(d_model)
        tokenizer = FakeTokenizer()
        adapter = HuggingFaceAdapter(model=model, tokenizer=tokenizer)  # type: ignore[arg-type]

        patch_tokens = torch.randn(1, 4, d_model)
        token_ids = torch.tensor([[1, 2, 3]])
        results = adapter.generate(patch_tokens, token_ids)

        assert len(results) == 1
        assert isinstance(results[0], str)

    def test_batch_generation(self) -> None:
        d_model = 32
        model = FakeModel(d_model)
        tokenizer = FakeTokenizer()
        adapter = HuggingFaceAdapter(model=model, tokenizer=tokenizer)  # type: ignore[arg-type]

        patch_tokens = torch.randn(2, 4, d_model)
        token_ids = torch.tensor([[1, 2], [3, 4]])
        results = adapter.generate(patch_tokens, token_ids)

        assert len(results) == 2
