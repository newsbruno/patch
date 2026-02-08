import torch

from patch.cache import PatchCache
from patch.config import CacheConfig


class TestPatchCache:
    def test_put_and_get(self, cache_config: CacheConfig) -> None:
        cache = PatchCache(cache_config)
        tokens = torch.randn(1, 8, 64)
        cache.put("hello", tokens)
        result = cache.get("hello")
        assert result is not None
        assert torch.equal(result, tokens)

    def test_miss_returns_none(self, cache_config: CacheConfig) -> None:
        cache = PatchCache(cache_config)
        assert cache.get("nonexistent") is None

    def test_eviction(self) -> None:
        cache = PatchCache(CacheConfig(max_entries=2))
        cache.put("a", torch.randn(1, 4, 32))
        cache.put("b", torch.randn(1, 4, 32))
        cache.put("c", torch.randn(1, 4, 32))
        assert cache.get("a") is None
        assert cache.get("b") is not None
        assert cache.get("c") is not None

    def test_lru_ordering(self) -> None:
        cache = PatchCache(CacheConfig(max_entries=2))
        cache.put("a", torch.randn(1, 4, 32))
        cache.put("b", torch.randn(1, 4, 32))
        cache.get("a")
        cache.put("c", torch.randn(1, 4, 32))
        assert cache.get("a") is not None
        assert cache.get("b") is None

    def test_len(self) -> None:
        cache = PatchCache(CacheConfig(max_entries=10))
        assert len(cache) == 0
        cache.put("x", torch.randn(1, 4, 32))
        assert len(cache) == 1

    def test_contains(self) -> None:
        cache = PatchCache()
        cache.put("text", torch.randn(1, 4, 32))
        assert "text" in cache
        assert "other" not in cache

    def test_clear(self) -> None:
        cache = PatchCache()
        cache.put("a", torch.randn(1, 4, 32))
        cache.put("b", torch.randn(1, 4, 32))
        cache.clear()
        assert len(cache) == 0

    def test_disabled_cache(self) -> None:
        cache = PatchCache(CacheConfig(enabled=False))
        cache.put("a", torch.randn(1, 4, 32))
        assert cache.get("a") is None
        assert len(cache) == 0

    def test_update_existing_key(self) -> None:
        cache = PatchCache()
        t1 = torch.randn(1, 4, 32)
        t2 = torch.randn(1, 4, 32)
        cache.put("key", t1)
        cache.put("key", t2)
        result = cache.get("key")
        assert result is not None
        assert torch.equal(result, t2)
        assert len(cache) == 1
