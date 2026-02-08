from __future__ import annotations

import hashlib
from collections import OrderedDict

import torch

from patch.config import CacheConfig


class PatchCache:
    def __init__(self, config: CacheConfig | None = None) -> None:
        self.config = config or CacheConfig()
        self._store: OrderedDict[str, torch.Tensor] = OrderedDict()

    def get(self, text: str) -> torch.Tensor | None:
        key = self._hash(text)
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        return None

    def put(self, text: str, patch_tokens: torch.Tensor) -> None:
        if not self.config.enabled:
            return
        key = self._hash(text)
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = patch_tokens
            return
        if len(self._store) >= self.config.max_entries:
            self._store.popitem(last=False)
        self._store[key] = patch_tokens

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, text: str) -> bool:
        return self._hash(text) in self._store

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
