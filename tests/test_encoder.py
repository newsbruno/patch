import torch
import torch.nn as nn

from patch.config import PatchConfig
from patch.encoder import PatchEncoder


class FakeTokenizer:
    def __call__(
        self, text: str, return_tensors: str = "pt", **kwargs: object
    ) -> dict[str, torch.Tensor]:
        ids = [ord(c) % 100 for c in text[:20]]
        return {"input_ids": torch.tensor([ids])}


class FakeEmbeddingLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(100, d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed(input_ids)


class TestPatchEncoder:
    def test_output_shape(self, patch_config: PatchConfig, fake_embeddings: torch.Tensor) -> None:
        encoder = PatchEncoder(patch_config)
        result = encoder.encode(fake_embeddings)
        batch, num_patches, d_model = result.shape
        assert batch == fake_embeddings.size(0)
        assert num_patches == patch_config.num_patches
        assert d_model == patch_config.d_model

    def test_single_batch(self, patch_config: PatchConfig) -> None:
        torch.manual_seed(42)
        encoder = PatchEncoder(patch_config)
        x = torch.randn(1, 16, patch_config.d_model)
        result = encoder.encode(x)
        assert result.shape == (1, patch_config.num_patches, patch_config.d_model)

    def test_different_seq_lengths(self, patch_config: PatchConfig) -> None:
        torch.manual_seed(42)
        encoder = PatchEncoder(patch_config)
        short = torch.randn(1, 8, patch_config.d_model)
        long = torch.randn(1, 128, patch_config.d_model)
        result_short = encoder.encode(short)
        result_long = encoder.encode(long)
        assert result_short.shape == result_long.shape

    def test_parameters_exist(self, patch_config: PatchConfig) -> None:
        encoder = PatchEncoder(patch_config)
        params = encoder.parameters()
        assert len(params) > 0
        assert all(isinstance(p, torch.nn.Parameter) for p in params)

    def test_gradients_flow(self, patch_config: PatchConfig) -> None:
        torch.manual_seed(42)
        encoder = PatchEncoder(patch_config)
        x = torch.randn(1, 16, patch_config.d_model)
        result = encoder.encode(x)
        loss = result.sum()
        loss.backward()
        for p in encoder.parameters():
            assert p.grad is not None

    def test_deterministic_with_seed(self, patch_config: PatchConfig) -> None:
        x = torch.randn(1, 16, patch_config.d_model)

        torch.manual_seed(0)
        encoder = PatchEncoder(patch_config)
        encoder.network.eval()
        r1 = encoder.encode(x)

        torch.manual_seed(0)
        encoder2 = PatchEncoder(patch_config)
        encoder2.network.eval()
        r2 = encoder2.encode(x)

        assert torch.allclose(r1, r2)

    def test_encode_text(self, patch_config: PatchConfig) -> None:
        torch.manual_seed(42)
        encoder = PatchEncoder(patch_config)
        tokenizer = FakeTokenizer()
        embedding_layer = FakeEmbeddingLayer(patch_config.d_model)
        result = encoder.encode_text(
            text="Hello world this is a test",
            tokenizer=tokenizer,
            embedding_layer=embedding_layer,
        )
        assert result.shape == (1, patch_config.num_patches, patch_config.d_model)

    def test_encode_text_no_grad_on_embeddings(self, patch_config: PatchConfig) -> None:
        torch.manual_seed(42)
        encoder = PatchEncoder(patch_config)
        tokenizer = FakeTokenizer()
        embedding_layer = FakeEmbeddingLayer(patch_config.d_model)
        result = encoder.encode_text(
            text="test input",
            tokenizer=tokenizer,
            embedding_layer=embedding_layer,
        )
        loss = result.sum()
        loss.backward()
        assert embedding_layer.embed.weight.grad is None
