"""Bit-for-bit equivalence tests between ``pack_bfd_arrow_native`` and ``trl.data_utils._pack_bfd``."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.pipeline.sequence_packing import pack_bfd_arrow_native


def _random_table(
    n_rows: int,
    seq_length: int,
    *,
    seed: int,
    large: bool,
    val_type: pa.DataType,
    include_labels: bool,
) -> pa.Table:
    rng = np.random.default_rng(seed)
    long_mask = rng.random(n_rows) < 0.12
    lengths = np.where(
        long_mask, rng.integers(seq_length, 3 * seq_length + 5, n_rows), rng.integers(0, seq_length, n_rows)
    )
    # Inject empty rows and exact seq_length rows to exercise every boundary.
    if n_rows >= 10:
        lengths[0] = 0
        lengths[1] = seq_length
        lengths[2] = seq_length + 1
        lengths[3] = 1
        lengths[4] = 0
    list_type = pa.large_list(val_type) if large else pa.list_(val_type)
    ids = [rng.integers(1, 5000, int(n)).tolist() for n in lengths]
    arrays = [pa.array(ids, type=list_type)]
    names = ["input_ids"]
    if include_labels:
        labels = [rng.integers(-100, 5000, int(n)).tolist() for n in lengths]
        arrays.append(pa.array(labels, type=list_type))
        names.append("labels")
    return pa.Table.from_arrays(arrays, names=names)


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("val_type", [pa.int32(), pa.int64()])
@pytest.mark.parametrize("include_labels", [False, True])
def test_native_bfd_matches_trl_exactly(
    overflow: str, large: bool, val_type: pa.DataType, include_labels: bool
) -> None:
    seq_length = 64
    table = _random_table(2_503, seq_length, seed=42, large=large, val_type=val_type, include_labels=include_labels)

    expected_batches = [
        _pack_bfd(table.slice(start, min(1000, table.num_rows - start)), seq_length, on_seq_length_overflow=overflow)
        for start in range(0, table.num_rows, 1000)
    ]
    expected = pa.concat_tables(expected_batches)

    for threads in (1, 2, 4):
        actual = pack_bfd_arrow_native(
            table,
            seq_length,
            batch_rows=1000,
            split_overflow=(overflow == "split"),
            num_threads=threads,
        )
        assert actual is not None
        assert actual.schema == expected.schema
        assert actual.to_pydict() == expected.to_pydict()


def test_native_bfd_handles_sliced_table_with_nonzero_offset() -> None:
    seq_length = 32
    table = _random_table(250, seq_length, seed=7, large=False, val_type=pa.int32(), include_labels=True).slice(
        37, 150
    )
    expected = _pack_bfd(table, seq_length, on_seq_length_overflow="split")
    actual = pack_bfd_arrow_native(table, seq_length, batch_rows=1000, split_overflow=True, num_threads=2)
    assert actual is not None
    assert actual.schema == expected.schema
    assert actual.to_pydict() == expected.to_pydict()


def test_native_bfd_handles_all_empty_rows() -> None:
    table = pa.Table.from_arrays([pa.array([[], [], []], type=pa.list_(pa.int32()))], names=["input_ids"])
    actual = pack_bfd_arrow_native(table, 32, batch_rows=1000, split_overflow=False, num_threads=2)
    assert actual is not None
    assert actual.num_rows == 0
    assert actual.column_names == ["input_ids", "seq_lengths"]


def test_native_bfd_defers_mixed_list_offsets_to_trl() -> None:
    table = pa.table(
        {
            "input_ids": pa.array([[1, 2]], type=pa.list_(pa.int32())),
            "labels": pa.array([[1, 2]], type=pa.large_list(pa.int32())),
        }
    )
    assert pack_bfd_arrow_native(table, 32) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
