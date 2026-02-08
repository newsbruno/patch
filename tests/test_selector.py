import pytest

from patch.config import SelectorConfig
from patch.selector import ModelBasedSelector, RuleBasedSelector, SelectionResult, Span, SpanKind


class TestRuleBasedSelector:
    def test_question_is_verbatim(self) -> None:
        selector = RuleBasedSelector()
        result = selector.select("Some background context\nWhat is the answer?")
        assert "What is the answer?" in result.verbatim_spans

    def test_code_block_is_verbatim(self) -> None:
        selector = RuleBasedSelector(SelectorConfig(verbatim_patterns=[r"```"]))
        text = "Here is context\n```python\nprint('hi')\n```"
        result = selector.select(text)
        assert any("```" in s for s in result.verbatim_spans)

    def test_numbers_are_verbatim(self) -> None:
        selector = RuleBasedSelector()
        result = selector.select("Some text\nOrder ID: 12345")
        assert any("12345" in s for s in result.verbatim_spans)

    def test_plain_text_is_compressible(self) -> None:
        selector = RuleBasedSelector()
        result = selector.select(
            "This is a normal paragraph of background text that has no special markers"
        )
        assert len(result.compressible_spans) > 0

    def test_empty_input(self) -> None:
        selector = RuleBasedSelector()
        result = selector.select("")
        assert result.verbatim_spans == []
        assert result.compressible_spans == []

    def test_all_verbatim(self) -> None:
        selector = RuleBasedSelector()
        text = "What is this?\nWhere is that?\nID: 99999"
        result = selector.select(text)
        assert len(result.verbatim_spans) >= 2

    def test_returns_selection_result(self) -> None:
        selector = RuleBasedSelector()
        result = selector.select("hello")
        assert isinstance(result, SelectionResult)

    def test_custom_patterns(self) -> None:
        config = SelectorConfig(verbatim_patterns=[r"^KEEP:"])
        selector = RuleBasedSelector(config)
        result = selector.select("KEEP: this line\nnormal line")
        assert "KEEP: this line" in result.verbatim_spans

    def test_spans_have_offsets(self) -> None:
        selector = RuleBasedSelector()
        text = "Background info\nWhat is the answer?"
        result = selector.select(text)
        assert len(result.spans) > 0
        for span in result.spans:
            assert isinstance(span, Span)
            assert span.start >= 0
            assert span.end > span.start
            assert span.kind in (SpanKind.VERBATIM, SpanKind.COMPRESSIBLE)

    def test_offsets_align_with_source(self) -> None:
        selector = RuleBasedSelector()
        text = "Some context here\nWhat is this?"
        result = selector.select(text)
        for span in result.verbatim:
            assert text[span.start:span.end] == span.text

    def test_verbatim_property(self) -> None:
        selector = RuleBasedSelector()
        result = selector.select("Background\nWhat is this?")
        assert all(s.kind == SpanKind.VERBATIM for s in result.verbatim)

    def test_compressible_property(self) -> None:
        selector = RuleBasedSelector()
        result = selector.select("Background text here\nWhat is this?")
        assert all(s.kind == SpanKind.COMPRESSIBLE for s in result.compressible)


class TestRuleBasedSelectorPresets:
    def test_from_preset_strict(self) -> None:
        selector = RuleBasedSelector.from_preset("strict")
        result = selector.select("Founded in 2015\nWhat is the product?")
        assert "What is the product?" in result.verbatim_spans
        assert "Founded in 2015" not in result.verbatim_spans

    def test_from_preset_rag(self) -> None:
        selector = RuleBasedSelector.from_preset("rag")
        result = selector.select("Some context\nWhat is this?")
        assert "What is this?" in result.verbatim_spans

    def test_from_preset_code(self) -> None:
        selector = RuleBasedSelector.from_preset("code")
        result = selector.select("Background\ndef foo():\n    pass")
        assert any("def foo():" in s for s in result.verbatim_spans)

    def test_from_preset_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown preset"):
            RuleBasedSelector.from_preset("nonexistent")

    def test_strict_compresses_more_than_default(self) -> None:
        text = "Founded in 2015 with ID TASK_COMPLETE\nLong background info\nWhat?"
        default = RuleBasedSelector()
        strict = RuleBasedSelector.from_preset("strict")
        r_default = default.select(text)
        r_strict = strict.select(text)
        assert r_strict.compressible_ratio >= r_default.compressible_ratio


class TestSelectionResultDemotion:
    def test_demote_reduces_verbatim(self) -> None:
        selector = RuleBasedSelector()
        text = "What is A?\nWhat is B?\nWhat is C?"
        result = selector.select(text)
        demoted = result.demote_weakest_verbatim(keep_last_n=1)
        assert len(demoted.verbatim_spans) == 1
        assert "What is C?" in demoted.verbatim_spans

    def test_demote_keeps_all_when_under_budget(self) -> None:
        selector = RuleBasedSelector()
        text = "Background text\nWhat is this?"
        result = selector.select(text)
        demoted = result.demote_weakest_verbatim(keep_last_n=5)
        assert len(demoted.verbatim_spans) == len(result.verbatim_spans)

    def test_demote_increases_compressible_ratio(self) -> None:
        selector = RuleBasedSelector()
        text = "ID: 12345\nCode: 67890\nWhat is it?"
        result = selector.select(text)
        demoted = result.demote_weakest_verbatim(keep_last_n=1)
        assert demoted.compressible_ratio >= result.compressible_ratio

    def test_compressible_ratio_all_compressible(self) -> None:
        selector = RuleBasedSelector.from_preset("strict")
        result = selector.select("This is all background text without questions")
        assert result.compressible_ratio == 1.0

    def test_compressible_ratio_empty(self) -> None:
        result = SelectionResult(spans=[])
        assert result.compressible_ratio == 0.0

    def test_char_counts(self) -> None:
        selector = RuleBasedSelector()
        text = "Background text\nWhat?"
        result = selector.select(text)
        assert result.verbatim_char_count > 0
        assert result.verbatim_char_count + result.compressible_char_count > 0


class TestConsolidation:
    def test_merges_adjacent_compressible(self) -> None:
        spans = [
            Span(text="aaa", start=0, end=3, kind=SpanKind.COMPRESSIBLE),
            Span(text="bbb", start=3, end=6, kind=SpanKind.COMPRESSIBLE),
        ]
        result = SelectionResult(spans=spans).consolidate()
        assert len(result.spans) == 1
        assert result.spans[0].text == "aaabbb"
        assert result.spans[0].start == 0
        assert result.spans[0].end == 6

    def test_does_not_merge_different_kinds(self) -> None:
        spans = [
            Span(text="aaa", start=0, end=3, kind=SpanKind.COMPRESSIBLE),
            Span(text="bbb", start=3, end=6, kind=SpanKind.VERBATIM),
        ]
        result = SelectionResult(spans=spans).consolidate()
        assert len(result.spans) == 2

    def test_does_not_merge_non_adjacent(self) -> None:
        spans = [
            Span(text="aaa", start=0, end=3, kind=SpanKind.COMPRESSIBLE),
            Span(text="bbb", start=5, end=8, kind=SpanKind.COMPRESSIBLE),
        ]
        result = SelectionResult(spans=spans).consolidate()
        assert len(result.spans) == 2

    def test_empty_result(self) -> None:
        result = SelectionResult(spans=[]).consolidate()
        assert len(result.spans) == 0

    def test_single_span(self) -> None:
        spans = [Span(text="abc", start=0, end=3, kind=SpanKind.VERBATIM)]
        result = SelectionResult(spans=spans).consolidate()
        assert len(result.spans) == 1

    def test_demote_then_consolidate_reduces_spans(self) -> None:
        spans = [
            Span(text="What is A?", start=0, end=10, kind=SpanKind.VERBATIM),
            Span(text="What is B?", start=10, end=20, kind=SpanKind.VERBATIM),
            Span(text="What is C?", start=20, end=30, kind=SpanKind.VERBATIM),
        ]
        result = SelectionResult(spans=spans)
        demoted = result.demote_weakest_verbatim(keep_last_n=1).consolidate()
        assert len(demoted.compressible) == 1
        assert demoted.compressible[0].text == "What is A?What is B?"

    def test_consolidate_preserves_char_count(self) -> None:
        spans = [
            Span(text="aaa", start=0, end=3, kind=SpanKind.COMPRESSIBLE),
            Span(text="bbb", start=3, end=6, kind=SpanKind.COMPRESSIBLE),
            Span(text="ccc", start=6, end=9, kind=SpanKind.VERBATIM),
        ]
        original = SelectionResult(spans=spans)
        consolidated = original.consolidate()
        assert original.compressible_char_count == consolidated.compressible_char_count
        assert original.verbatim_char_count == consolidated.verbatim_char_count


class TestModelBasedSelector:
    def test_produces_valid_result(self) -> None:
        selector = ModelBasedSelector(threshold=0.5)
        result = selector.select("Some text to classify.\nAnother sentence here.")
        assert isinstance(result, SelectionResult)
        total = len(result.verbatim_spans) + len(result.compressible_spans)
        assert total > 0

    def test_empty_input(self) -> None:
        selector = ModelBasedSelector()
        result = selector.select("")
        assert result.verbatim_spans == []
        assert result.compressible_spans == []

    def test_threshold_affects_split(self) -> None:
        text = "Line one.\nLine two.\nLine three."
        low = ModelBasedSelector(threshold=0.0)
        high = ModelBasedSelector(threshold=1.0)
        result_low = low.select(text)
        result_high = high.select(text)
        assert len(result_low.verbatim_spans) >= len(result_high.verbatim_spans)

    def test_spans_have_offsets(self) -> None:
        selector = ModelBasedSelector(threshold=0.5)
        result = selector.select("First sentence.\nSecond sentence.")
        for span in result.spans:
            assert isinstance(span, Span)
            assert span.start >= 0
            assert span.end > span.start
