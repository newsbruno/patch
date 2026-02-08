from __future__ import annotations

import torch
import torch.nn as nn

from patch.config import SelectorConfig
from patch.selector.base import BaseSelector, SelectionResult, Span, SpanKind


class SpanClassifier(nn.Module):
    def __init__(self, input_dim: int = 256, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, span_features: torch.Tensor) -> torch.Tensor:
        """Predict verbatim probability for each span.

        Args:
            span_features: Shape [num_spans, input_dim].

        Returns:
            Probabilities of shape [num_spans].
        """
        return torch.sigmoid(self.net(span_features)).squeeze(-1)


class ModelBasedSelector(BaseSelector):
    def __init__(
        self,
        config: SelectorConfig | None = None,
        classifier: SpanClassifier | None = None,
        threshold: float = 0.5,
    ) -> None:
        super().__init__(config or SelectorConfig(strategy="model_based"))
        self.classifier = classifier or SpanClassifier()
        self.threshold = threshold

    def select(self, text: str) -> SelectionResult:
        """Split text using a learned classifier on sentence-level spans.

        Each sentence is classified as verbatim or compressible
        based on the classifier's predicted probability exceeding
        the threshold.
        """
        raw_spans = self._split_into_spans(text)
        if not raw_spans:
            return SelectionResult(spans=[])

        texts = [s[0] for s in raw_spans]
        features = self._extract_features(texts)
        with torch.no_grad():
            probs = self.classifier(features)

        spans: list[Span] = []
        for (span_text, start, end), prob in zip(raw_spans, probs):
            kind = SpanKind.VERBATIM if prob.item() >= self.threshold else SpanKind.COMPRESSIBLE
            spans.append(Span(text=span_text, start=start, end=end, kind=kind))

        return SelectionResult(spans=spans)

    def _split_into_spans(self, text: str) -> list[tuple[str, int, int]]:
        result: list[tuple[str, int, int]] = []
        offset = 0
        for line in text.split("\n"):
            stripped = line.strip()
            if stripped:
                start = text.index(stripped, offset)
                result.append((stripped, start, start + len(stripped)))
            offset += len(line) + 1
        return result

    def _extract_features(self, spans: list[str]) -> torch.Tensor:
        """Build a simple feature vector per span.

        Uses character-level statistics as a lightweight baseline.
        Production use should replace this with a proper embedding model.
        """
        input_dim = self.classifier.net[0].in_features  # type: ignore[index]
        features = torch.zeros(len(spans), input_dim)
        for i, span in enumerate(spans):
            char_codes = [ord(c) % input_dim for c in span[:input_dim]]
            for _j, code in enumerate(char_codes):
                features[i, code] += 1.0
            norm = features[i].norm()
            if norm > 0:
                features[i] = features[i] / norm
        return features
