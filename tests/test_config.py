import pytest

from patch.config import (
    COMPRESSION_LEVELS,
    SELECTOR_PRESETS,
    CacheConfig,
    DistillationConfig,
    PatchConfig,
    PatchStats,
    SelectorConfig,
)


class TestPatchConfig:
    def test_default_values(self) -> None:
        config = PatchConfig()
        assert config.d_model == 768
        assert config.num_patches == 64
        assert config.encoder_num_layers == 4
        assert config.encoder_num_heads == 8
        assert config.device == "cpu"

    def test_custom_values(self) -> None:
        config = PatchConfig(d_model=1024, num_patches=128)
        assert config.d_model == 1024
        assert config.num_patches == 128

    def test_compute_num_patches_fixed(self) -> None:
        config = PatchConfig(num_patches=32, adaptive_patches=False)
        assert config.compute_num_patches(100) == 32
        assert config.compute_num_patches(10000) == 32

    def test_compute_num_patches_adaptive(self) -> None:
        config = PatchConfig(adaptive_patches=True, patches_per_segment=8, min_patches=4)
        k_small = config.compute_num_patches(16)
        k_large = config.compute_num_patches(1024)
        assert k_large > k_small

    def test_adaptive_respects_min(self) -> None:
        config = PatchConfig(adaptive_patches=True, min_patches=8)
        assert config.compute_num_patches(1) >= 8

    def test_adaptive_respects_max(self) -> None:
        config = PatchConfig(adaptive_patches=True, max_patches=32)
        assert config.compute_num_patches(1_000_000) <= 32

    def test_adaptive_scales_logarithmically(self) -> None:
        config = PatchConfig(
            adaptive_patches=True, patches_per_segment=4, min_patches=4, max_patches=512
        )
        k_128 = config.compute_num_patches(128)
        k_1024 = config.compute_num_patches(1024)
        k_8192 = config.compute_num_patches(8192)
        assert k_128 < k_1024 < k_8192

    def test_compression_level_balanced(self) -> None:
        config = PatchConfig(adaptive_patches=True, compression_level="balanced")
        assert config.patches_per_segment == 4

    def test_compression_level_aggressive(self) -> None:
        config = PatchConfig(adaptive_patches=True, compression_level="aggressive")
        assert config.patches_per_segment == 2

    def test_compression_level_maximum(self) -> None:
        config = PatchConfig(adaptive_patches=True, compression_level="maximum")
        assert config.patches_per_segment == 1

    def test_compression_level_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown compression_level"):
            PatchConfig(compression_level="nonexistent")

    def test_explicit_patches_per_segment_overrides_level(self) -> None:
        config = PatchConfig(
            adaptive_patches=True, compression_level="balanced", patches_per_segment=6
        )
        assert config.patches_per_segment == 6

    def test_aggressive_produces_fewer_patches(self) -> None:
        balanced = PatchConfig(
            adaptive_patches=True, compression_level="balanced", min_patches=1
        )
        aggressive = PatchConfig(
            adaptive_patches=True, compression_level="aggressive", min_patches=1
        )
        assert aggressive.compute_num_patches(200) <= balanced.compute_num_patches(200)

    def test_maximum_produces_fewest_patches(self) -> None:
        aggressive = PatchConfig(
            adaptive_patches=True, compression_level="aggressive", min_patches=1
        )
        maximum = PatchConfig(
            adaptive_patches=True, compression_level="maximum", min_patches=1
        )
        assert maximum.compute_num_patches(200) <= aggressive.compute_num_patches(200)


class TestCompressionLevels:
    def test_all_levels_exist(self) -> None:
        assert "balanced" in COMPRESSION_LEVELS
        assert "aggressive" in COMPRESSION_LEVELS
        assert "maximum" in COMPRESSION_LEVELS

    def test_levels_are_ordered(self) -> None:
        assert COMPRESSION_LEVELS["balanced"] > COMPRESSION_LEVELS["aggressive"]
        assert COMPRESSION_LEVELS["aggressive"] > COMPRESSION_LEVELS["maximum"]


class TestSelectorConfig:
    def test_default_strategy(self) -> None:
        config = SelectorConfig()
        assert config.strategy == "rule_based"
        assert len(config.verbatim_patterns) > 0

    def test_custom_patterns(self) -> None:
        config = SelectorConfig(verbatim_patterns=[r"\d+"])
        assert config.verbatim_patterns == [r"\d+"]


class TestSelectorPresets:
    def test_all_presets_exist(self) -> None:
        assert "strict" in SELECTOR_PRESETS
        assert "default" in SELECTOR_PRESETS
        assert "code" in SELECTOR_PRESETS
        assert "rag" in SELECTOR_PRESETS

    def test_strict_is_minimal(self) -> None:
        assert len(SELECTOR_PRESETS["strict"]) < len(SELECTOR_PRESETS["default"])

    def test_all_presets_have_patterns(self) -> None:
        for name, patterns in SELECTOR_PRESETS.items():
            assert len(patterns) > 0, f"Preset '{name}' has no patterns"


class TestCacheConfig:
    def test_defaults(self) -> None:
        config = CacheConfig()
        assert config.max_entries == 1024
        assert config.enabled is True


class TestDistillationConfig:
    def test_defaults(self) -> None:
        config = DistillationConfig()
        assert config.learning_rate == 1e-4
        assert config.logit_weight == 1.0
        assert config.hidden_weight == 0.5
        assert config.hidden_layers == [-1]


class TestPatchStats:
    def test_effective_tokens(self) -> None:
        stats = PatchStats(original_tokens=100, patch_tokens=16, verbatim_tokens=10)
        assert stats.effective_tokens == 26
        assert stats.total_tokens == stats.effective_tokens

    def test_reduction_ratio(self) -> None:
        stats = PatchStats(original_tokens=100, patch_tokens=16, verbatim_tokens=10)
        assert stats.reduction_ratio == 0.74

    def test_collapse_factor(self) -> None:
        stats = PatchStats(original_tokens=100, patch_tokens=16, verbatim_tokens=10)
        assert stats.collapse_factor == 100 / 26

    def test_collapse_factor_zero_effective(self) -> None:
        stats = PatchStats(original_tokens=50, patch_tokens=0, verbatim_tokens=0)
        assert stats.collapse_factor == 0.0

    def test_reduction_ratio_zero_original(self) -> None:
        stats = PatchStats(original_tokens=0, patch_tokens=0, verbatim_tokens=0)
        assert stats.reduction_ratio == 0.0

    def test_no_reduction(self) -> None:
        stats = PatchStats(original_tokens=20, patch_tokens=10, verbatim_tokens=10)
        assert stats.reduction_ratio == 0.0

    def test_full_reduction(self) -> None:
        stats = PatchStats(original_tokens=50, patch_tokens=0, verbatim_tokens=0)
        assert stats.reduction_ratio == 1.0
