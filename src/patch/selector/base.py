from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from patch.config import SelectorConfig


class SpanKind(Enum):
    VERBATIM = "verbatim"
    COMPRESSIBLE = "compressible"


@dataclass
class Span:
    text: str
    start: int
    end: int
    kind: SpanKind


@dataclass
class SelectionResult:
    spans: list[Span]

    @property
    def verbatim_spans(self) -> list[str]:
        return [s.text for s in self.spans if s.kind == SpanKind.VERBATIM]

    @property
    def compressible_spans(self) -> list[str]:
        return [s.text for s in self.spans if s.kind == SpanKind.COMPRESSIBLE]

    @property
    def verbatim(self) -> list[Span]:
        return [s for s in self.spans if s.kind == SpanKind.VERBATIM]

    @property
    def compressible(self) -> list[Span]:
        return [s for s in self.spans if s.kind == SpanKind.COMPRESSIBLE]

    @property
    def verbatim_char_count(self) -> int:
        return sum(len(s.text) for s in self.spans if s.kind == SpanKind.VERBATIM)

    @property
    def compressible_char_count(self) -> int:
        return sum(len(s.text) for s in self.spans if s.kind == SpanKind.COMPRESSIBLE)

    @property
    def compressible_ratio(self) -> float:
        total = self.verbatim_char_count + self.compressible_char_count
        if total == 0:
            return 0.0
        return self.compressible_char_count / total

    def demote_weakest_verbatim(self, keep_last_n: int = 1) -> SelectionResult:
        """Convert excess verbatim spans to compressible, keeping only the last N.

        Useful for maximizing compression when only the final user
        query/instruction must stay verbatim.
        """
        verbatim_indices = [i for i, s in enumerate(self.spans) if s.kind == SpanKind.VERBATIM]
        if len(verbatim_indices) <= keep_last_n:
            return self

        to_demote = set(verbatim_indices[:-keep_last_n])
        new_spans = []
        for i, span in enumerate(self.spans):
            if i in to_demote:
                new_spans.append(Span(
                    text=span.text,
                    start=span.start,
                    end=span.end,
                    kind=SpanKind.COMPRESSIBLE,
                ))
            else:
                new_spans.append(span)
        return SelectionResult(spans=new_spans)

    def consolidate(self) -> SelectionResult:
        """Merge adjacent spans of the same kind to reduce fragmentation."""
        if not self.spans:
            return self
        merged: list[Span] = [self.spans[0]]
        for span in self.spans[1:]:
            prev = merged[-1]
            if span.kind == prev.kind and span.start == prev.end:
                merged[-1] = Span(
                    text=prev.text + span.text,
                    start=prev.start,
                    end=span.end,
                    kind=prev.kind,
                )
            else:
                merged.append(span)
        return SelectionResult(spans=merged)


class BaseSelector(ABC):
    def __init__(self, config: SelectorConfig) -> None:
        self.config = config

    @abstractmethod
    def select(self, text: str) -> SelectionResult:
        """Split text into verbatim and compressible spans with offsets.

        Args:
            text: Raw input text.

        Returns:
            SelectionResult with positioned spans.
        """
        ...
