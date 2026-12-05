"""Bit-for-bit parity tests for ``halo.data.pipeline.native_bpe`` across all five major LLM BPE tokenizer families
(GPT-2, cl100k/Llama-3, Qwen3/NFC, o200k/gpt-oss, Mistral Tekken, and Gemma/SentencePiece Metaspace + Digits)."""

from __future__ import annotations

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.pipeline.native_bpe import is_native_bpe_supported, tokenize_text_dataset_native
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_TRAIN_CORPUS = [
    "The quick brown fox jumps over the lazy dog. 12345 67890!",
    "def compute_loss(logits, labels):\n    return logits.mean()  # comment\n",
    "don't DON'T we're WE'RE they've THEY'VE you'll YOU'LL she'd SHE'D I'm",
    "CamelCase NASA12345 http://example.com/a/b/c?x=1&y=2 foo_bar-baz///\r\n\n",
    "Ünïcodé — em—dashes… “quotes” café naïve 日本語テスト 🚀🔥✨",
    "   leading   spaces   and   trailing   tabs\t\t\n\n  \n  \n  foo",
]

_TEST_DOCUMENTS = [
    "The quick brown fox jumps over the lazy dog. 12345 67890!",
    "don't DON'T I'm I'M we're WE'RE they've THEY'VE you'll YOU'LL she'd SHE'D",
    "  \n  \n  foo   \r\n   bar///\n\nbaz!!  ???\n",
    "CamelCase NASA12345 A's B'S foo's BAR'S http://example.com/a/b?c=1",
    "Ünïcodé — em—dashes… “quotes” café naïve 日本語テスト 🚀🔥✨",
    "decomposed e\u0301 and math \U0001d54f symbol fallback test",
    "prefix <|endoftext|> middle <|im_start|>assistant\nhello<|im_end|> tail",
    "   leading spaces 0 1 12 123 1234 12345 123456 trailing   ",
    "",
    None,
    "single",
    "hello   world  \t  foo\r\n\r\nbar",
]

_CL100K_3 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CL100K_1 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_O200K = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_TEKKEN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _build_tokenizer(family: str) -> PreTrainedTokenizerFast:
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]
    if family == "metaspace_gemma":
        tok = Tokenizer(models.BPE(byte_fallback=True, unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True),
                pre_tokenizers.Digits(individual_digits=True),
            ]
        )
        trainer = trainers.BpeTrainer(
            vocab_size=600,
            special_tokens=["<unk>", *specials],
            initial_alphabet=[f"<0x{b:02X}>" for b in range(256)] + ["▁"],
        )
        tok.train_from_iterator(_TRAIN_CORPUS, trainer=trainer)
    elif family == "metaspace_never":
        tok = Tokenizer(models.BPE(byte_fallback=True, unk_token="<unk>"))
        tok.normalizer = normalizers.Replace(" ", "▁")
        tok.pre_tokenizer = pre_tokenizers.Split("▁", behavior="merged_with_next")
        trainer = trainers.BpeTrainer(
            vocab_size=600,
            special_tokens=["<unk>", *specials],
            initial_alphabet=[f"<0x{b:02X}>" for b in range(256)] + ["▁"],
        )
        tok.train_from_iterator(_TRAIN_CORPUS, trainer=trainer)
    else:
        tok = Tokenizer(models.BPE())
        if family == "gpt2":
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        else:
            regex_map = {
                "cl100k": _CL100K_3,
                "qwen3_nfc": _CL100K_1,
                "o200k": _O200K,
                "tekken": _TEKKEN,
            }
            if family == "qwen3_nfc":
                tok.normalizer = normalizers.NFC()
            tok.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Split(Regex(regex_map[family]), behavior="isolated", invert=False),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
        trainer = trainers.BpeTrainer(
            vocab_size=600,
            special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(_TRAIN_CORPUS, trainer=trainer)

    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
    )


@pytest.mark.parametrize(
    "family", ["gpt2", "cl100k", "qwen3_nfc", "o200k", "tekken", "metaspace_gemma", "metaspace_never"]
)
@pytest.mark.parametrize(("truncate", "append_eos"), [(False, True), (True, True), (True, False)])
def test_native_bpe_matches_hf_bit_for_bit(family: str, truncate: bool, append_eos: bool) -> None:
    tokenizer = _build_tokenizer(family)
    assert is_native_bpe_supported(tokenizer), f"{family} should be supported by native C11 BPE"

    max_length = 16
    ds = Dataset.from_dict({"text": _TEST_DOCUMENTS})
    result = tokenize_text_dataset_native(
        ds,
        tokenizer,
        text_field="text",
        max_length=max_length,
        append_eos=append_eos,
        truncate=truncate,
        num_proc=4,
    )
    assert result is not None
    tokenized, original_len = result
    assert original_len == len(_TEST_DOCUMENTS)

    expected_ids: list[list[int]] = []
    eos_id = tokenizer.eos_token_id
    for text in _TEST_DOCUMENTS:
        if not isinstance(text, str) or not text:
            continue
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            ids = ids[:cap]
        if add_eos:
            ids = [*ids, eos_id]
        expected_ids.append(ids)

    assert tokenized["input_ids"] == expected_ids
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected_ids]


@pytest.mark.parametrize("max_length", [128, 1])
def test_text_bake_matches_row_processor_for_native_and_fallback_rows(tmp_path, monkeypatch, max_length) -> None:
    tokenizer = _build_tokenizer("cl100k")
    # The native encoder delegates the added-token row to HF; the plain row stays native.
    tokenizer.add_tokens([AddedToken("<STRIP>", lstrip=True, rstrip=True, special=True)])
    ds = Dataset.from_dict({"text": ["plain text no special", "hello   <STRIP>   world", "", None]})
    config = PreprocessingConfig(model_name_or_path="local", mode="text", max_length=max_length, num_proc=2)
    process = build_text_row_processor(tokenizer, max_length=max_length)
    expected = [process(row) for row in ds if row["text"]]

    def _unexpected_map(*args, **kwargs):
        pytest.fail("Contiguous raw text with a supported tokenizer must take the native path")

    monkeypatch.setattr(tokenization, "coordinated_map", _unexpected_map)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        actual = list(tokenize_dataset(ds, tokenizer, config))
    assert actual == expected
    if max_length == 1:
        assert actual == [{"input_ids": [tokenizer.eos_token_id], "attention_mask": [1]}] * 2


def test_large_string_arrow_column_parity() -> None:
    tokenizer = _build_tokenizer("o200k")
    arr = pa.array(_TEST_DOCUMENTS, type=pa.large_string())
    ds = Dataset(pa.Table.from_arrays([arr], names=["text"]))
    result = tokenize_text_dataset_native(
        ds, tokenizer, text_field="text", max_length=64, append_eos=True, truncate=False, num_proc=2
    )
    assert result is not None
    tokenized, _ = result
    expected = [
        [*tokenizer(t, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id]
        for t in _TEST_DOCUMENTS
        if isinstance(t, str) and t
    ]
    assert tokenized["input_ids"] == expected


def test_empty_split_raises_same_error_through_tokenize_dataset(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _build_tokenizer("gpt2")
    ds = Dataset.from_dict({"text": ["", None, ""]})
    cfg = PreprocessingConfig(model_name_or_path="local", mode="text", max_length=64, num_proc=2)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped during tokenization"):
        tokenize_dataset(ds, tokenizer, cfg, "train")


def test_unsupported_tokenizer_falls_back_cleanly() -> None:
    class _FakeTokenizer:
        eos_token_id = 0

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2], "attention_mask": [1, 1]}

    assert not is_native_bpe_supported(_FakeTokenizer())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
