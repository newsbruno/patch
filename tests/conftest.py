import pytest
import torch

from patch.config import CacheConfig, PatchConfig, SelectorConfig


@pytest.fixture
def patch_config() -> PatchConfig:
    return PatchConfig(
        d_model=64,
        num_patches=8,
        encoder_num_layers=2,
        encoder_num_heads=4,
        encoder_intermediate_size=128,
        max_input_length=512,
    )


@pytest.fixture
def selector_config() -> SelectorConfig:
    return SelectorConfig()


@pytest.fixture
def cache_config() -> CacheConfig:
    return CacheConfig(max_entries=4)


@pytest.fixture
def fake_embeddings(patch_config: PatchConfig) -> torch.Tensor:
    torch.manual_seed(42)
    return torch.randn(2, 32, patch_config.d_model)
