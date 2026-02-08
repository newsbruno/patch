from __future__ import annotations

import re

from patch.config import SELECTOR_PRESETS, SelectorConfig
from patch.selector.base import BaseSelector, SelectionResult, Span, SpanKind


class RuleBasedSelector(BaseSelector):
    def __init__(self, config: SelectorConfig | None = None) -> None:
        super().__init__(config or SelectorConfig())
        self._patterns = [re.compile(p) for p in self.config.verbatim_patterns]

    @classmethod
    def from_preset(cls, preset: str) -> RuleBasedSelector:
        """Create a selector from a named preset.

        Available presets: 'strict', 'default', 'code', 'rag'.
        """
        if preset not in SELECTOR_PRESETS:
            available = ", ".join(sorted(SELECTOR_PRESETS))
            raise ValueError(f"Unknown preset '{preset}'. Available: {available}")
        config = SelectorConfig(verbatim_patterns=SELECTOR_PRESETS[preset])
        return cls(config)

    def select(self, text: str) -> SelectionResult:
        """Split text by matching verbatim patterns against each line.

        Lines matching any configured pattern are kept verbatim.
        Remaining lines are grouped into compressible spans.
        """
        spans: list[Span] = []
        compressible_lines: list[str] = []
        compressible_start: int | None = None
        offset = 0

        for line in text.split("\n"):
            line_end = offset + len(line)

            if self._is_verbatim(line):
                if compressible_lines:
                    joined = "\n".join(compressible_lines)
                    if joined.strip():
                        assert compressible_start is not None
                        spans.append(Span(
                            text=joined,
                            start=compressible_start,
                            end=offset - 1,
                            kind=SpanKind.COMPRESSIBLE,
                        ))
                    compressible_lines = []
                    compressible_start = None

                spans.append(Span(
                    text=line,
                    start=offset,
                    end=line_end,
                    kind=SpanKind.VERBATIM,
                ))
            else:
                if compressible_start is None:
                    compressible_start = offset
                compressible_lines.append(line)

            offset = line_end + 1

        if compressible_lines:
            joined = "\n".join(compressible_lines)
            if joined.strip():
                assert compressible_start is not None
                spans.append(Span(
                    text=joined,
                    start=compressible_start,
                    end=offset - 1,
                    kind=SpanKind.COMPRESSIBLE,
                ))

        return SelectionResult(spans=spans)

    def _is_verbatim(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        if len(stripped) <= self.config.min_verbatim_length:
            return True
        return any(p.search(stripped) for p in self._patterns)
