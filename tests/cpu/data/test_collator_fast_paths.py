"""Bit-for-bit equivalence tests for vectorized SFT collator fast paths, O(1) varlen kwargs, and completion spans."""

from __future__ import annotations

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerFast

from halo.data.collators.packing import DataCollatorWithFlattening, DataCollatorWithPacking
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    SpanBounds,
    filter_eos_after_responses,
    resolve_completion_spans,
)
from halo.models.segment_markers import SegmentMarkers, segment_marker_kwargs, single_row_varlen_kwargs


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<eos>": 1, **{f"t{i}": i for i in range(2, 100)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", padding_side="right")


class _ReferencePackingCollator(DataCollatorWithPacking):
    """Use the regular padded collator before flattening."""


def _assert_same_batch(actual, expected) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            assert actual[key].dtype == value.dtype
            assert torch.equal(actual[key], value), f"mismatch on {key}"
        else:
            assert actual[key] == value


@pytest.mark.parametrize("with_labels", [False, True])
@pytest.mark.parametrize("pad_equals_eos", [False, True])
@pytest.mark.parametrize("return_seq_idx", [False, True])
@pytest.mark.parametrize("emit_varlen_always", [False, True])
@pytest.mark.parametrize("emit_varlen_on_flash_restart", [False, True])
@pytest.mark.parametrize("as_tensors", [False, True])
def test_packing_collator_fast_path_matches_reference(
    monkeypatch,
    with_labels: bool,
    pad_equals_eos: bool,
    return_seq_idx: bool,
    emit_varlen_always: bool,
    emit_varlen_on_flash_restart: bool,
    as_tensors: bool,
) -> None:
    tokenizer = _tiny_tokenizer()
    if pad_equals_eos:
        tokenizer.pad_token = tokenizer.eos_token
    pad = tokenizer.pad_token_id
    raw_examples = [
        {"input_ids": [5, 6, pad, pad, 8, 1], "seq_lengths": [3, 3]},
        {"input_ids": [10, 11, 12, 1], "seq_lengths": [1, 3]},
    ]
    if with_labels:
        raw_examples[0]["labels"] = [-100, 6, -100, pad, 8, 1]
        raw_examples[1]["labels"] = [-100, 11, 12, 1]
    if as_tensors:
        for ex in raw_examples:
            ex["input_ids"] = torch.tensor(ex["input_ids"], dtype=torch.long)
            if with_labels:
                ex["labels"] = torch.tensor(ex["labels"], dtype=torch.long)

    kwargs = {
        "tokenizer": tokenizer,
        "return_seq_idx": return_seq_idx,
        "emit_varlen_always": emit_varlen_always,
        "emit_varlen_on_flash_restart": emit_varlen_on_flash_restart,
    }
    expected = _ReferencePackingCollator(**kwargs)(raw_examples)

    def _unexpected_padding(*args, **kwargs):
        pytest.fail("Complete unmasked packed rows should flatten without padding")

    monkeypatch.setattr(DataCollatorForLanguageModeling, "torch_call", _unexpected_padding)
    actual = DataCollatorWithPacking(**kwargs)(raw_examples)
    _assert_same_batch(actual, expected)
    assert actual["labels"][0, 2] == (1 if pad_equals_eos and not with_labels else -100)
    assert actual["labels"][0, 3] == -100  # EOS or pad at the start of the next document.
    assert actual["labels"][0, 5] == actual["labels"][0, 9] == 1


def test_packed_attention_mask_still_governs_eos_restoration() -> None:
    tokenizer = _tiny_tokenizer()
    tokenizer.pad_token = tokenizer.eos_token
    rows = [
        {"input_ids": [5, 1, 1, 7, 1], "seq_lengths": [3, 2], "attention_mask": [1, 0, 1, 1, 1]},
        {"input_ids": [8, 1, 1], "seq_lengths": [2], "attention_mask": [1, 1, 0]},
    ]
    kwargs = {
        "tokenizer": tokenizer,
        "return_seq_idx": True,
        "emit_varlen_one_document": True,
        "emit_varlen_always": True,
    }
    actual = DataCollatorWithPacking(**kwargs)(rows)
    _assert_same_batch(actual, _ReferencePackingCollator(**kwargs)(rows))
    assert actual["labels"].tolist() == [[-100, -100, 1, -100, 1, -100, 1]]


@pytest.mark.parametrize("collator", [DataCollatorWithPacking, _ReferencePackingCollator])
def test_packed_labels_wider_than_the_batch_are_rejected(collator) -> None:
    rows = [{"input_ids": [5, 6], "seq_lengths": [2], "labels": [5, 6, 7]}]
    with pytest.raises(RuntimeError, match="expanded size"):
        collator(tokenizer=_tiny_tokenizer())(rows)


@pytest.mark.parametrize("with_labels", [False, True])
@pytest.mark.parametrize("return_seq_idx", [False, True])
def test_flattening_collator_fast_path_matches_reference(with_labels: bool, return_seq_idx: bool) -> None:
    tokenizer = _tiny_tokenizer()
    features = [
        {"input_ids": [5, 6, 7]},
        {"input_ids": torch.tensor([8, 9, 10, 11], dtype=torch.long)},
        {"input_ids": [12]},
    ]
    if with_labels:
        features[0]["labels"] = [5, -100, 7]
        features[1]["labels"] = torch.tensor([8, 9, -100, 11], dtype=torch.long)
        features[2]["labels"] = [12]

    actual = DataCollatorWithFlattening(tokenizer=tokenizer, return_seq_idx=return_seq_idx)(features)

    class _RefFlatten(DataCollatorWithFlattening):
        pass

    expected = _RefFlatten(tokenizer=tokenizer, return_seq_idx=return_seq_idx)(features)

    _assert_same_batch(actual, expected)


def test_single_row_varlen_kwargs_matches_segment_marker_kwargs() -> None:
    for seq_len in (1, 17, 4096):
        batch = {"input_ids": torch.ones((1, seq_len), dtype=torch.long)}
        actual = single_row_varlen_kwargs(batch)
        expected = segment_marker_kwargs(torch.arange(seq_len).unsqueeze(0), SegmentMarkers(cu_seq_lens=True))
        assert set(actual) == set(expected)
        assert torch.equal(actual["cu_seq_lens_q"], expected["cu_seq_lens_q"])
        assert actual["cu_seq_lens_q"] is actual["cu_seq_lens_k"]
        assert actual["max_length_q"] == expected["max_length_q"] == seq_len


def test_completion_spans_fast_search_exact_behavior() -> None:
    # Multi-turn sequence with turn opener (50), marker [50, 51], EOS (99), and truncated final turn.
    seq = [50, 10, 11, 99, 50, 51, 20, 21, 99, 50, 12, 99, 50, 51, 30, 31, 99, 50, 51, 40]
    starts, ends = resolve_completion_spans(
        seq,
        response_token_ids=[50, 51],
        eos_token_ids=frozenset({99}),
        span_bounds=SpanBounds(turn_opener=50),
        **PACKED_SPAN_POLICY,
    )
    assert starts == [4, 12, 17]
    assert ends == [8, 16, -1]
    assert filter_eos_after_responses([4, 12, 17], [3, 8, 11, 16], [9, 17, 20]) == [8, 16, -1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
