"""Bit-identical native C11 flat-buffer Best-Fit Decreasing (BFD) packer matching TRL's ``_pack_bfd``.
Packs 1,000-row batches in parallel across pthreads over raw PyArrow buffers without Python objects or process forks,
producing the exact same bins, tie-breaking order, and Arrow schema as single-process TRL."""

from __future__ import annotations

import ctypes

import numpy as np
import pyarrow as pa

from halo.data.pipeline.native_bpe import BfdPlanResult, load_native_library


def _extract_list_column_buffers(col: pa.Array) -> tuple[np.ndarray, np.ndarray, pa.DataType, bool] | None:
    """Return ``(offsets_i64_zero_based, values_np, pa_val_type, is_large)`` or None if unsupported."""
    is_large = pa.types.is_large_list(col.type)
    if not (is_large or pa.types.is_list(col.type)):
        return None
    if col.null_count > 0:
        return None
    val_type = col.type.value_type
    if val_type not in (pa.int32(), pa.int64(), pa.int16(), pa.int8(), pa.uint8(), pa.uint32(), pa.uint64()):
        return None
    vals_arr = col.values
    if vals_arr.null_count > 0:
        return None
    offsets = col.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    base = int(offsets[0])
    offsets = offsets - base if base != 0 else np.ascontiguousarray(offsets, dtype=np.int64)
    vals_np = vals_arr.to_numpy(zero_copy_only=False)
    if base != 0:
        vals_np = vals_np[base : base + int(offsets[-1])]
    vals_np = np.ascontiguousarray(vals_np)
    return offsets, vals_np, val_type, is_large


def pack_bfd_arrow_native(
    table: pa.Table,
    seq_length: int,
    *,
    batch_rows: int = 1000,
    split_overflow: bool = False,
    num_threads: int = 1,
) -> pa.Table | None:
    """Pack an Arrow table with exact TRL ``_pack_bfd`` semantics in C11 pthreads; returns None if unsupported."""
    if not table.num_rows or not table.num_columns or not 0 < seq_length < (1 << 31):
        return None
    list_type = table.schema.types[0]
    is_large = pa.types.is_large_list(list_type)
    for column in table.columns:
        if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)):
            return None
        if pa.types.is_large_list(column.type) != is_large:
            return None
        # A whole-column merge must fit Arrow's offsets before TRL's batched fallback can be tried.
        if not is_large and sum(c.offsets[-1].as_py() - c.offsets[0].as_py() for c in column.chunks) >= (1 << 31):
            return None
    lib = load_native_library()
    if lib is None:
        return None

    combined = table.combine_chunks()
    n_rows = combined.num_rows
    if n_rows == 0:
        return None

    parsed_cols: list[tuple[str, np.ndarray, np.ndarray, pa.DataType, bool]] = []
    ref_lens: np.ndarray | None = None
    for name in combined.column_names:
        col = combined.column(name).chunks[0]
        extracted = _extract_list_column_buffers(col)
        if extracted is None:
            return None
        offs, vals_np, val_type, is_large = extracted
        lens = np.diff(offs)
        if ref_lens is None:
            ref_lens = lens
        elif not np.array_equal(lens, ref_lens):
            return None
        parsed_cols.append((name, offs, vals_np, val_type, is_large))

    # TRL derives seq_lengths dtype from pc.list_value_length(col0): int32 for ListArray, int64 for LargeListArray.
    col0_is_large = parsed_cols[0][4]
    row_offsets = np.ascontiguousarray(parsed_cols[0][1], dtype=np.int64)

    plan = BfdPlanResult()
    rc = lib.bfd_build_plan(
        row_offsets.ctypes.data,
        n_rows,
        int(batch_rows),
        int(seq_length),
        1 if split_overflow else 0,
        max(1, int(num_threads)),
        ctypes.byref(plan),
    )
    if rc != 0:
        return None

    try:
        n_bins = int(plan.n_bins)
        n_frags = int(plan.n_frags)
        total_tokens = int(plan.total_tokens)

        bin_offs_i64 = np.ctypeslib.as_array(plan.bin_offsets, shape=(n_bins + 1,)).copy()
        sl_offs_i32 = np.ctypeslib.as_array(plan.seq_len_offsets, shape=(n_bins + 1,)).copy()
        sl_vals_i32 = (
            np.ctypeslib.as_array(plan.seq_len_vals, shape=(n_frags,)).copy()
            if n_frags > 0
            else np.empty(0, dtype=np.int32)
        )
        frag_src_offs = (
            np.ctypeslib.as_array(plan.frag_src_offs, shape=(n_frags,)).copy()
            if n_frags > 0
            else np.empty(0, dtype=np.int64)
        )
    finally:
        lib.bfd_free_plan(ctypes.byref(plan))

    frag_dst_offs = np.empty(n_frags, dtype=np.int64)
    if n_frags > 0:
        frag_dst_offs[0] = 0
        if n_frags > 1:
            np.cumsum(sl_vals_i32[:-1], dtype=np.int64, out=frag_dst_offs[1:])

    out_arrays: list[pa.Array] = []
    out_names: list[str] = []
    for name, _offs, vals_np, val_type, is_large in parsed_cols:
        if not is_large and total_tokens >= (1 << 31):
            return None
        dst_np = np.empty(total_tokens, dtype=vals_np.dtype)
        if n_frags > 0:
            rc = lib.bfd_gather_column(
                vals_np.ctypes.data,
                dst_np.ctypes.data,
                frag_src_offs.ctypes.data,
                sl_vals_i32.ctypes.data,
                frag_dst_offs.ctypes.data,
                n_frags,
                vals_np.dtype.itemsize,
                max(1, int(num_threads)),
            )
            if rc != 0:
                return None
        val_pa = pa.array(dst_np, type=val_type)
        if is_large:
            arr = pa.LargeListArray.from_arrays(pa.array(bin_offs_i64, type=pa.int64()), val_pa)
        else:
            arr = pa.ListArray.from_arrays(pa.array(bin_offs_i64.astype(np.int32), type=pa.int32()), val_pa)
        out_arrays.append(arr)
        out_names.append(name)

    sl_vals_pa = (
        pa.array(sl_vals_i32.astype(np.int64), type=pa.int64())
        if col0_is_large
        else pa.array(sl_vals_i32, type=pa.int32())
    )
    seq_lengths_arr = pa.ListArray.from_arrays(pa.array(sl_offs_i32, type=pa.int32()), sl_vals_pa)
    out_arrays.append(seq_lengths_arr)
    out_names.append("seq_lengths")
    return pa.Table.from_arrays(out_arrays, names=out_names)
