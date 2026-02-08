import torch

from patch.prompt import PromptBuilder


class FakeTokenizer:
    def __call__(
        self, text: str, return_tensors: str = "pt", **kwargs: object
    ) -> dict[str, torch.Tensor]:
        ids = [ord(c) % 100 for c in text[:20]]
        return {"input_ids": torch.tensor([ids])}


class TestPromptBuilder:
    def test_build_from_ids(self) -> None:
        tokenizer = FakeTokenizer()
        builder = PromptBuilder(tokenizer=tokenizer)  # type: ignore[arg-type]
        patch_tokens = torch.randn(1, 8, 64)
        token_ids = torch.tensor([[1, 2, 3, 4]])
        result = builder.build_from_ids(patch_tokens, token_ids)
        assert "patch_tokens" in result
        assert "token_ids" in result
        assert "patch_length" in result
        assert result["patch_length"].item() == 8

    def test_build_embeddings_concat(self) -> None:
        tokenizer = FakeTokenizer()
        builder = PromptBuilder(tokenizer=tokenizer)  # type: ignore[arg-type]
        patches = torch.randn(1, 8, 64)
        verbatim = torch.randn(1, 12, 64)
        combined = builder.build_embeddings(patches, verbatim)
        assert combined.shape == (1, 20, 64)

    def test_build_embeddings_preserves_content(self) -> None:
        tokenizer = FakeTokenizer()
        builder = PromptBuilder(tokenizer=tokenizer)  # type: ignore[arg-type]
        patches = torch.ones(1, 4, 32)
        verbatim = torch.zeros(1, 6, 32)
        combined = builder.build_embeddings(patches, verbatim)
        assert torch.allclose(combined[:, :4, :], patches)
        assert torch.allclose(combined[:, 4:, :], verbatim)

    def test_build_calls_tokenizer(self) -> None:
        tokenizer = FakeTokenizer()
        builder = PromptBuilder(tokenizer=tokenizer)  # type: ignore[arg-type]
        patches = torch.randn(1, 4, 64)
        result = builder.build(patches, "hello world")
        assert isinstance(result, dict)
