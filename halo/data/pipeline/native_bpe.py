"""Zero-copy Arrow-to-Arrow native C11 BPE tokenizer & BFD packer library for raw-text dataset preprocessing.
Compiles a single process-private C11 pthreads library once per process (cleaned up on exit) and verifies bit-for-bit
equivalence against the HuggingFace fast tokenizer before encoding; falls back cleanly on any unsupported config."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Dataset
from datasets.table import InMemoryTable

from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

logger = logging.getLogger(__name__)

# Compiled shared library and reusable per-process state (lowercase per mutable-state convention).
_lib_lock = threading.Lock()
_lib_state: dict[str, Any] = {"loaded": False, "lib": None, "tmpdir": None}
_bmp_table_cache: dict[str, np.ndarray] = {}
_model_cache: dict[str, _CompiledBpeModel | None] = {}

# Mode constants shared with C11 source.
_MODE_GPT2 = 0
_MODE_CL100K = 1
_MODE_O200K = 2
_MODE_METASPACE = 3

_FLAG_NFC_CHECK = 1 << 0
_FLAG_DIGIT_LIMIT_1 = 1 << 1
_FLAG_PUNCT_SLASH = 1 << 2
_FLAG_O200K_CONTRACTIONS = 1 << 3
_FLAG_SP_PREPEND_ALWAYS = 1 << 4
_FLAG_SP_PREPEND_NO_LEAD = 1 << 5
_FLAG_SP_SPLIT = 1 << 6
_FLAG_SP_DIGITS = 1 << 7
_FLAG_SP_REPLACE_SPACE = 1 << 8
_FLAG_WHOLE_PIECE_VOCAB = 1 << 9
_FLAG_SP_UNSPLIT = 1 << 10

# Diverse edge-case probes verified against HF fast tokenizer before enabling native C11 encoding.
_SELF_CHECK_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345 67890",
    "don't DON'T I'm I'M we're WE'RE they've THEY'VE you'll YOU'LL she'd SHE'D",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "  \n  \n  foo   \r\n   bar///\n\nbaz!!  ???\n",
    "CamelCase NASA12345 http://example.com/a/b?c=1&d=2 foo_bar-baz",
    "Ünïcodé — em—dashes… “quotes” café naïve 日本語テスト 🚀🔥✨",
    "   leading spaces and 1 12 123 1234 12345 digits",
    "'s 't 're 've 'm 'll 'd A's B'S",
)

# Regex patterns used by major LLM BPE tokenizers (cl100k, Qwen2/3, o200k/gpt-oss/Muse, Mistral Tekken).
_CL100K_PATTERNS_3 = frozenset(
    {
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+",
    }
)
_CL100K_PATTERNS_1 = frozenset(
    {
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+",
    }
)
_O200K_CONTRACT_RE = re.compile(
    r"^\[\^\\r\\n\\p\{L\}\\p\{N\}\]\?\[\\p\{Lu\}\\p\{Lt\}\\p\{Lm\}\\p\{Lo\}\\p\{M\}\]\*"
    r"\[\\p\{Ll\}\\p\{Lm\}\\p\{Lo\}\\p\{M\}\]\+"
    r"(?P<c1>\(\?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d\)\?)?"
    r"\|\[\^\\r\\n\\p\{L\}\\p\{N\}\]\?\[\\p\{Lu\}\\p\{Lt\}\\p\{Lm\}\\p\{Lo\}\\p\{M\}\]\+"
    r"\[\\p\{Ll\}\\p\{Lm\}\\p\{Lo\}\\p\{M\}\]\*"
    r"(?P<c2>\(\?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d\)\?)?"
    r"\|\\p\{N\}(?P<nlim>\{1,3\})?"
    r"\| \?\[\^\\s\\p\{L\}\\p\{N\}\]\+\[\\r\\n(?P<slash>/)?\]\*"
    r"\|\\s\*\[\\r\\n\]\+?"
    r"\|\\s\+\(\?!\\S\)\|\\s\+$"
)

_BPE_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define MODE_GPT2      0
#define MODE_CL100K    1
#define MODE_O200K     2
#define MODE_METASPACE 3

#define FLAG_NFC_CHECK          (1U << 0)
#define FLAG_DIGIT_LIMIT_1      (1U << 1)
#define FLAG_PUNCT_SLASH        (1U << 2)
#define FLAG_O200K_CONTRACTIONS (1U << 3)
#define FLAG_SP_PREPEND_ALWAYS  (1U << 4)
#define FLAG_SP_PREPEND_NO_LEAD (1U << 5)
#define FLAG_SP_SPLIT           (1U << 6)
#define FLAG_SP_DIGITS          (1U << 7)
#define FLAG_SP_REPLACE_SPACE   (1U << 8)
#define FLAG_WHOLE_PIECE_VOCAB  (1U << 9)
#define FLAG_SP_UNSPLIT         (1U << 10)

/* BMP low-nibble categories:
   0 = other (non-L, non-N, non-M, non-WS)
   1 = Ll, 2 = Lu/Lt, 3 = Lm/Lo, 4 = M, 5 = N, 6 = WS (non-\r\n), 7 = \r/\n
   bit 4 (0x10) = NFC-unsafe */
#define IS_LETTER(c)     ((c) >= 1 && (c) <= 3)
#define IS_LOWER_SET(c)  ((c) == 1 || (c) == 3 || (c) == 4)
#define IS_UPPER_SET(c)  ((c) == 2 || (c) == 3 || (c) == 4)
#define IS_NUM(c)        ((c) == 5)
#define IS_SPACE(c)      ((c) == 6 || (c) == 7)
#define IS_RN(c)         ((c) == 7)
#define IS_OTHER_CL(c)   ((c) == 0 || (c) == 4)

static inline uint64_t hash_bytes(const uint8_t *p, uint32_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    for (uint32_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h ? h : 1;
}

static inline uint64_t hash_pair(uint32_t a, uint32_t b) {
    uint64_t k = ((uint64_t)a << 32) | (uint64_t)b;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

typedef struct {
    uint64_t key;
    uint32_t rank;
    uint32_t merged;
} MergeEntry;

typedef struct {
    uint64_t key;
    uint32_t off;
    uint16_t len;
    int32_t  id;
} SymEntry;

typedef struct {
    MergeEntry *merges;
    uint32_t    merge_mask;
    int32_t     byte_to_id[256];
    int32_t     byte_fallback[256];
    int32_t     ascii_sym[128];
    int32_t     metaspace_sym_id;
    SymEntry   *sym_tab;
    uint32_t    sym_mask;
    uint8_t    *sym_arena;
    uint32_t    sym_arena_len;
    int32_t     unk_id;
    int32_t     mode;
    uint32_t    flags;
    /* Added tokens sorted by descending byte length (leftmost-longest match).
       spec_ids[k] >= 0: inline plain added token; spec_ids[k] < 0: complex token -> fallback. */
    uint8_t     special_first[256];
    uint8_t    *spec_arena;
    uint32_t   *spec_offs;
    uint16_t   *spec_lens;
    int32_t    *spec_ids;
    uint32_t    n_specs;
    uint8_t     bmp_cat[65536];
} BpeModel;

static inline int find_merge(const BpeModel *m, uint32_t a, uint32_t b, uint32_t *out_rank, uint32_t *out_merged) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint32_t idx = (uint32_t)hash_pair(a, b) & m->merge_mask;
    for (;;) {
        uint64_t k = m->merges[idx].key;
        if (k == key) {
            *out_rank = m->merges[idx].rank;
            *out_merged = m->merges[idx].merged;
            return 1;
        }
        if (k == UINT64_MAX) return 0;
        idx = (idx + 1) & m->merge_mask;
    }
}

static inline int32_t find_sym(const BpeModel *m, const uint8_t *s, uint32_t len) {
    if (!m->sym_tab) return -1;
    uint64_t h = hash_bytes(s, len);
    uint32_t idx = (uint32_t)h & m->sym_mask;
    for (;;) {
        const SymEntry *e = &m->sym_tab[idx];
        if (e->key == 0) return -1;
        if (e->key == h && e->len == len && memcmp(m->sym_arena + e->off, s, len) == 0) return e->id;
        idx = (idx + 1) & m->sym_mask;
    }
}

#define CACHE_BITS         18
#define CACHE_SIZE         (1U << CACHE_BITS)
#define CACHE_MASK         (CACHE_SIZE - 1)
#define MAX_CACHE_WORD_LEN 128
#define CACHE_ARENA_BYTES  (24U * 1024U * 1024U)
#define CACHE_ID_CAP       (6U * 1024U * 1024U)

typedef struct {
    uint64_t hash;
    uint32_t word_off;
    uint32_t id_off;
    uint16_t word_len;
    uint16_t n_ids;
} CacheSlot;

typedef struct {
    CacheSlot *slots;
    uint8_t   *word_arena;
    int32_t   *id_arena;
    uint32_t   word_used;
    uint32_t   id_used;
    int32_t   *sym_ids;
    int32_t   *prev;
    int32_t   *next;
    uint32_t  *pair_rank;
    uint32_t  *pair_merged;
    uint64_t  *merge_heap;
    uint32_t   merge_heap_cap;
    uint32_t   scratch_cap;
    uint8_t   *norm_buf;
    uint32_t   norm_cap;
} ThreadState;

static int ts_init(ThreadState *ts) {
    memset(ts, 0, sizeof(*ts));
    ts->slots = (CacheSlot *)calloc(CACHE_SIZE, sizeof(CacheSlot));
    ts->word_arena = (uint8_t *)malloc(CACHE_ARENA_BYTES);
    ts->id_arena = (int32_t *)malloc(CACHE_ID_CAP * sizeof(int32_t));
    ts->scratch_cap = 4096;
    ts->sym_ids = (int32_t *)malloc(ts->scratch_cap * sizeof(int32_t));
    ts->prev = (int32_t *)malloc(ts->scratch_cap * sizeof(int32_t));
    ts->next = (int32_t *)malloc(ts->scratch_cap * sizeof(int32_t));
    ts->pair_rank = (uint32_t *)malloc(ts->scratch_cap * sizeof(uint32_t));
    ts->pair_merged = (uint32_t *)malloc(ts->scratch_cap * sizeof(uint32_t));
    ts->norm_cap = 4096;
    ts->norm_buf = (uint8_t *)malloc(ts->norm_cap);
    return (ts->slots && ts->word_arena && ts->id_arena && ts->sym_ids && ts->prev &&
            ts->next && ts->pair_rank && ts->pair_merged && ts->norm_buf) ? 0 : -1;
}

static void ts_free(ThreadState *ts) {
    free(ts->slots);
    free(ts->word_arena);
    free(ts->id_arena);
    free(ts->sym_ids);
    free(ts->prev);
    free(ts->next);
    free(ts->pair_rank);
    free(ts->pair_merged);
    free(ts->merge_heap);
    free(ts->norm_buf);
}

static int ts_ensure_scratch(ThreadState *ts, uint32_t need) {
    if (need <= ts->scratch_cap) return 0;
    uint32_t nc = ts->scratch_cap;
    while (nc < need) nc *= 2;
    int32_t *a = (int32_t *)realloc(ts->sym_ids, nc * sizeof(int32_t));
    if (!a) return -1;
    ts->sym_ids = a;
    int32_t *b = (int32_t *)realloc(ts->prev, nc * sizeof(int32_t));
    if (!b) return -1;
    ts->prev = b;
    int32_t *c = (int32_t *)realloc(ts->next, nc * sizeof(int32_t));
    if (!c) return -1;
    ts->next = c;
    uint32_t *d = (uint32_t *)realloc(ts->pair_rank, nc * sizeof(uint32_t));
    if (!d) return -1;
    ts->pair_rank = d;
    uint32_t *e = (uint32_t *)realloc(ts->pair_merged, nc * sizeof(uint32_t));
    if (!e) return -1;
    ts->pair_merged = e;
    ts->scratch_cap = nc;
    return 0;
}

static int ts_ensure_norm(ThreadState *ts, uint32_t need) {
    if (need <= ts->norm_cap) return 0;
    uint32_t nc = ts->norm_cap;
    while (nc < need) nc *= 2;
    uint8_t *nb = (uint8_t *)realloc(ts->norm_buf, nc);
    if (!nb) return -1;
    ts->norm_buf = nb;
    ts->norm_cap = nc;
    return 0;
}

typedef struct {
    int32_t *data;
    size_t   len;
    size_t   cap;
} IntVec;

static inline int iv_ensure(IntVec *v, size_t extra) {
    if (v->len + extra <= v->cap) return 0;
    size_t nc = v->cap ? v->cap * 2 : 131072;
    while (nc < v->len + extra) nc *= 2;
    int32_t *p = (int32_t *)realloc(v->data, nc * sizeof(int32_t));
    if (!p) return -1;
    v->data = p;
    v->cap = nc;
    return 0;
}

static void push_merge(uint64_t *heap, uint32_t *count, uint64_t key) {
    uint32_t i = (*count)++;
    while (i) {
        uint32_t parent = (i - 1) / 2;
        if (heap[parent] <= key) break;
        heap[i] = heap[parent];
        i = parent;
    }
    heap[i] = key;
}

static uint64_t pop_merge(uint64_t *heap, uint32_t *count) {
    uint64_t first = heap[0], last = heap[--*count];
    uint32_t i = 0;
    while (i < *count / 2) {
        uint32_t child = 2 * i + 1;
        if (child + 1 < *count && heap[child + 1] < heap[child]) child++;
        if (last <= heap[child]) break;
        heap[i] = heap[child];
        i = child;
    }
    if (*count) heap[i] = last;
    return first;
}

static void refresh_merge(const BpeModel *m, ThreadState *ts, int32_t left, uint32_t *queued) {
    if (left < 0) return;
    int32_t right = ts->next[left];
    uint32_t rank, id;
    if (right < 0 || !find_merge(m, (uint32_t)ts->sym_ids[left], (uint32_t)ts->sym_ids[right], &rank, &id)) {
        ts->pair_rank[left] = UINT32_MAX;
        return;
    }
    ts->pair_rank[left] = rank;
    ts->pair_merged[left] = id;
    if (queued) push_merge(ts->merge_heap, queued, ((uint64_t)rank << 32) | (uint32_t)left);
}

static int32_t run_bpe_merges(const BpeModel *m, ThreadState *ts, uint32_t n) {
    if (n <= 1) return n;
    int32_t  *ids = ts->sym_ids;
    int32_t  *prev = ts->prev;
    int32_t  *next = ts->next;
    uint32_t *prank = ts->pair_rank;
    uint32_t *pmerged = ts->pair_merged;
    /* Direct scans avoid heap traffic on short pieces. Each long-piece merge adds at most two entries. */
    int use_heap = n > 24;
    uint32_t queued = 0;
    if (use_heap && ts->merge_heap_cap < 3 * n) {
        uint64_t *heap = (uint64_t *)realloc(ts->merge_heap, (size_t)(3 * n) * sizeof(uint64_t));
        if (!heap) return -1;
        ts->merge_heap = heap;
        ts->merge_heap_cap = 3 * n;
    }

    for (uint32_t i = 0; i < n; i++) {
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
    }
    for (uint32_t i = 0; i < n; i++) refresh_merge(m, ts, (int32_t)i, use_heap ? &queued : NULL);

    for (;;) {
        uint32_t best_rank = UINT32_MAX;
        int32_t  best_pos = -1;
        if (use_heap) {
            while (queued) {
                uint64_t entry = pop_merge(ts->merge_heap, &queued);
                uint32_t pos = (uint32_t)entry;
                if (prank[pos] == (uint32_t)(entry >> 32)) { best_pos = (int32_t)pos; break; }
            }
        } else {
            for (int32_t i = 0; i != -1; i = next[i]) {
                uint32_t r = prank[i];
                if (r < best_rank) {
                    best_rank = r;
                    best_pos = i;
                }
            }
        }
        if (best_pos == -1) break;
        int32_t right = next[best_pos];
        int32_t after = next[right];
        ids[best_pos] = (int32_t)pmerged[best_pos];
        next[best_pos] = after;
        prank[right] = UINT32_MAX;
        if (after != -1) prev[after] = best_pos;
        refresh_merge(m, ts, best_pos, use_heap ? &queued : NULL);
        refresh_merge(m, ts, prev[best_pos], use_heap ? &queued : NULL);
    }

    uint32_t out_n = 0;
    for (int32_t i = 0; i != -1; i = next[i]) ids[out_n++] = ids[i];
    return out_n;
}

static inline uint32_t utf8_decode(const uint8_t *s, uint32_t len, uint32_t pos, uint32_t *out_cp) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80) { *out_cp = b0; return 1; }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < len) {
        uint8_t b1 = s[pos + 1];
        if ((b1 & 0xC0) != 0x80) { *out_cp = 0x110000; return 1; }
        uint32_t cp = ((uint32_t)(b0 & 0x1F) << 6) | (b1 & 0x3F);
        *out_cp = (cp >= 0x80) ? cp : 0x110000;
        return 2;
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < len) {
        uint8_t b1 = s[pos + 1], b2 = s[pos + 2];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) { *out_cp = 0x110000; return 1; }
        uint32_t cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (b2 & 0x3F);
        *out_cp = (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) ? cp : 0x110000;
        return 3;
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < len) {
        uint8_t b1 = s[pos + 1], b2 = s[pos + 2], b3 = s[pos + 3];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) { *out_cp = 0x110000; return 1; }
        uint32_t cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) |
                      ((uint32_t)(b2 & 0x3F) << 6) | (b3 & 0x3F);
        *out_cp = (cp >= 0x10000 && cp <= 0x10FFFF) ? cp : 0x110000;
        return 4;
    }
    *out_cp = 0x110000;
    return 1;
}

static inline int cp_cat(const BpeModel *m, uint32_t cp) {
    if (cp < 65536) {
        uint8_t v = m->bmp_cat[cp];
        if ((m->flags & FLAG_NFC_CHECK) && (v & 0x10)) return -1;
        return (int)(v & 0x0F);
    }
    if (cp >= 0x1F300 && cp <= 0x1FAFF) return 0;
    return -1;
}

static int encode_piece(const BpeModel *m, ThreadState *ts, const uint8_t *p, uint32_t len, IntVec *out) {
    if (len == 0) return 0;
    if (len > UINT32_MAX / 8) return -2;
    if (m->flags & FLAG_WHOLE_PIECE_VOCAB) {
        int32_t id = find_sym(m, p, len);
        if (id >= 0) {
            if (iv_ensure(out, 1) != 0) return -1;
            out->data[out->len++] = id;
            return 0;
        }
    }
    uint64_t h = 0;
    uint32_t slot_idx = 0;
    if (len <= MAX_CACHE_WORD_LEN) {
        h = hash_bytes(p, len);
        slot_idx = (uint32_t)h & CACHE_MASK;
        const CacheSlot *s = &ts->slots[slot_idx];
        if (s->hash == h && s->word_len == len && memcmp(ts->word_arena + s->word_off, p, len) == 0) {
            if (iv_ensure(out, s->n_ids) != 0) return -1;
            memcpy(out->data + out->len, ts->id_arena + s->id_off, s->n_ids * sizeof(int32_t));
            out->len += s->n_ids;
            return 0;
        }
    }

    uint32_t n_syms = 0;
    if (m->mode != MODE_METASPACE) {
        if (ts_ensure_scratch(ts, len) != 0) return -1;
        for (uint32_t i = 0; i < len; i++) {
            int32_t id = m->byte_to_id[p[i]];
            if (id < 0) return -2;
            ts->sym_ids[i] = id;
        }
        n_syms = len;
    } else {
        if (ts_ensure_scratch(ts, len) != 0) return -1;
        uint32_t pos = 0;
        while (pos < len) {
            uint8_t b0 = p[pos];
            uint32_t cl;
            int32_t id;
            if (b0 < 0x80) {
                cl = 1;
                id = m->ascii_sym[b0];
            } else if (b0 == 0xE2 && pos + 2 < len && p[pos + 1] == 0x96 && p[pos + 2] == 0x81) {
                cl = 3;
                id = m->metaspace_sym_id;
            } else {
                uint32_t cp;
                cl = utf8_decode(p, len, pos, &cp);
                if (cp >= 0x110000) return -2;
                id = find_sym(m, p + pos, cl);
            }
            if (id >= 0) {
                ts->sym_ids[n_syms++] = id;
            } else {
                int ok = 1;
                for (uint32_t k = 0; k < cl; k++) {
                    if (m->byte_fallback[p[pos + k]] < 0) { ok = 0; break; }
                }
                if (ok) {
                    for (uint32_t k = 0; k < cl; k++) ts->sym_ids[n_syms++] = m->byte_fallback[p[pos + k]];
                } else if (m->unk_id >= 0) {
                    ts->sym_ids[n_syms++] = m->unk_id;
                } else {
                    return -2;
                }
            }
            pos += cl;
        }
    }

    int32_t out_n = run_bpe_merges(m, ts, n_syms);
    if (out_n < 0) return -1;
    if (iv_ensure(out, out_n) != 0) return -1;
    memcpy(out->data + out->len, ts->sym_ids, out_n * sizeof(int32_t));
    out->len += out_n;

    if (len <= MAX_CACHE_WORD_LEN && out_n <= 65535 &&
        ts->word_used + len <= CACHE_ARENA_BYTES &&
        ts->id_used + out_n <= CACHE_ID_CAP) {
        CacheSlot *s = &ts->slots[slot_idx];
        s->word_off = ts->word_used;
        s->id_off = ts->id_used;
        s->word_len = (uint16_t)len;
        s->n_ids = (uint16_t)out_n;
        memcpy(ts->word_arena + ts->word_used, p, len);
        memcpy(ts->id_arena + ts->id_used, ts->sym_ids, out_n * sizeof(int32_t));
        ts->word_used += len;
        ts->id_used += out_n;
        s->hash = h;
    }
    return 0;
}

static inline uint32_t match_contraction_ci(const uint8_t *s, uint32_t len, uint32_t pos) {
    if (pos + 1 >= len || s[pos] != '\'') return 0;
    uint8_t c1 = s[pos + 1] | 0x20;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        uint8_t c2 = s[pos + 2] | 0x20;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static int encode_seg_gpt2(const BpeModel *m, ThreadState *ts, const uint8_t *s, uint32_t len, IntVec *out) {
    uint32_t i = 0;
    while (i < len) {
        uint32_t start = i;
        uint32_t cp;
        uint32_t cl = utf8_decode(s, len, i, &cp);
        int cat = cp_cat(m, cp);
        if (cat < 0) return 1;

        if (cp == '\'' && i + 1 < len) {
            uint8_t c1 = s[i + 1];
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                i += 2;
                int rc = encode_piece(m, ts, s + start, i - start, out);
                if (rc != 0) return rc;
                continue;
            }
            if (i + 2 < len) {
                uint8_t c2 = s[i + 2];
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3;
                    int rc = encode_piece(m, ts, s + start, i - start, out);
                    if (rc != 0) return rc;
                    continue;
                }
            }
        }

        if (cp == ' ' && i + 1 < len) {
            uint32_t ncp;
            uint32_t ncl = utf8_decode(s, len, i + 1, &ncp);
            int ncat = cp_cat(m, ncp);
            if (ncat < 0) return 1;
            if (!IS_SPACE(ncat)) {
                int group = IS_LETTER(ncat) ? 1 : (IS_NUM(ncat) ? 2 : 0);
                i += 1 + ncl;
                while (i < len) {
                    uint32_t xcp;
                    uint32_t xcl = utf8_decode(s, len, i, &xcp);
                    int xcat = cp_cat(m, xcp);
                    if (xcat < 0) return 1;
                    int xg = IS_SPACE(xcat) ? 3 : (IS_LETTER(xcat) ? 1 : (IS_NUM(xcat) ? 2 : 0));
                    if (xg != group) break;
                    i += xcl;
                }
                int rc = encode_piece(m, ts, s + start, i - start, out);
                if (rc != 0) return rc;
                continue;
            }
        }

        if (!IS_SPACE(cat)) {
            int group = IS_LETTER(cat) ? 1 : (IS_NUM(cat) ? 2 : 0);
            i += cl;
            while (i < len) {
                uint32_t xcp;
                uint32_t xcl = utf8_decode(s, len, i, &xcp);
                int xcat = cp_cat(m, xcp);
                if (xcat < 0) return 1;
                int xg = IS_SPACE(xcat) ? 3 : (IS_LETTER(xcat) ? 1 : (IS_NUM(xcat) ? 2 : 0));
                if (xg != group) break;
                i += xcl;
            }
            int rc = encode_piece(m, ts, s + start, i - start, out);
            if (rc != 0) return rc;
            continue;
        }

        uint32_t last_ws_start = i;
        i += cl;
        uint32_t ws_count = 1;
        while (i < len) {
            uint32_t xcp;
            uint32_t xcl = utf8_decode(s, len, i, &xcp);
            int xcat = cp_cat(m, xcp);
            if (xcat < 0) return 1;
            if (!IS_SPACE(xcat)) break;
            last_ws_start = i;
            i += xcl;
            ws_count++;
        }
        if (i < len && ws_count > 1) i = last_ws_start;
        int rc = encode_piece(m, ts, s + start, i - start, out);
        if (rc != 0) return rc;
    }
    return 0;
}

static int encode_seg_cl100k(const BpeModel *m, ThreadState *ts, const uint8_t *s, uint32_t len, IntVec *out) {
    uint32_t dlim = (m->flags & FLAG_DIGIT_LIMIT_1) ? 1 : 3;
    int allow_slash = (m->flags & FLAG_PUNCT_SLASH) ? 1 : 0;
    uint32_t i = 0;
    while (i < len) {
        uint32_t start = i;
        uint32_t cp;
        uint32_t cl = utf8_decode(s, len, i, &cp);
        int cat = cp_cat(m, cp);
        if (cat < 0) return 1;

        uint32_t c_len = match_contraction_ci(s, len, i);
        if (c_len > 0) {
            i += c_len;
            int rc = encode_piece(m, ts, s + start, i - start, out);
            if (rc != 0) return rc;
            continue;
        }

        if (IS_LETTER(cat)) {
            i += cl;
            while (i < len) {
                uint32_t xcp;
                uint32_t xcl = utf8_decode(s, len, i, &xcp);
                int xcat = cp_cat(m, xcp);
                if (xcat < 0) return 1;
                if (!IS_LETTER(xcat)) break;
                i += xcl;
            }
            int rc = encode_piece(m, ts, s + start, i - start, out);
            if (rc != 0) return rc;
            continue;
        }
        if (!IS_RN(cat) && !IS_NUM(cat) && i + cl < len) {
            uint32_t ncp;
            uint32_t ncl = utf8_decode(s, len, i + cl, &ncp);
            int ncat = cp_cat(m, ncp);
            if (ncat < 0) return 1;
            if (IS_LETTER(ncat)) {
                i += cl + ncl;
                while (i < len) {
                    uint32_t xcp;
                    uint32_t xcl = utf8_decode(s, len, i, &xcp);
                    int xcat = cp_cat(m, xcp);
                    if (xcat < 0) return 1;
                    if (!IS_LETTER(xcat)) break;
                    i += xcl;
                }
                int rc = encode_piece(m, ts, s + start, i - start, out);
                if (rc != 0) return rc;
                continue;
            }
        }

        if (IS_NUM(cat)) {
            i += cl;
            uint32_t cnt = 1;
            while (cnt < dlim && i < len) {
                uint32_t xcp;
                uint32_t xcl = utf8_decode(s, len, i, &xcp);
                int xcat = cp_cat(m, xcp);
                if (xcat < 0) return 1;
                if (!IS_NUM(xcat)) break;
                i += xcl;
                cnt++;
            }
            int rc = encode_piece(m, ts, s + start, i - start, out);
            if (rc != 0) return rc;
            continue;
        }

        int match_punct = 0;
        if (IS_OTHER_CL(cat)) {
            i += cl;
            match_punct = 1;
        } else if (cp == ' ' && i + 1 < len) {
            uint32_t ncp;
            uint32_t ncl = utf8_decode(s, len, i + 1, &ncp);
            int ncat = cp_cat(m, ncp);
            if (ncat < 0) return 1;
            if (IS_OTHER_CL(ncat)) {
                i += 1 + ncl;
                match_punct = 1;
            }
        }
        if (match_punct) {
            while (i < len) {
                uint32_t xcp;
                uint32_t xcl = utf8_decode(s, len, i, &xcp);
                int xcat = cp_cat(m, xcp);
                if (xcat < 0) return 1;
                if (!IS_OTHER_CL(xcat)) break;
                i += xcl;
            }
            while (i < len && (s[i] == '\r' || s[i] == '\n' || (allow_slash && s[i] == '/'))) i++;
            int rc = encode_piece(m, ts, s + start, i - start, out);
            if (rc != 0) return rc;
            continue;
        }

        uint32_t last_rn_end = IS_RN(cat) ? (i + cl) : start;
        uint32_t last_ws_start = i;
        i += cl;
        uint32_t ws_count = 1;
        while (i < len) {
            uint32_t xcp;
            uint32_t xcl = utf8_decode(s, len, i, &xcp);
            int xcat = cp_cat(m, xcp);
            if (xcat < 0) return 1;
            if (!IS_SPACE(xcat)) break;
            if (IS_RN(xcat)) last_rn_end = i + xcl;
            last_ws_start = i;
            i += xcl;
            ws_count++;
        }
        if (last_rn_end > start) {
            i = last_rn_end;
        } else if (i < len && ws_count > 1) {
            i = last_ws_start;
        }
        int rc = encode_piece(m, ts, s + start, i - start, out);
        if (rc != 0) return rc;
    }
    return 0;
}

static int64_t match_o200k_word_body(const BpeModel *m, const uint8_t *s, uint32_t len, uint32_t pos, int branch) {
    uint32_t p = pos;
    if (branch == 1) {
        uint32_t last_lower_end = 0;
        while (p < len) {
            uint32_t xcp;
            uint32_t xcl = utf8_decode(s, len, p, &xcp);
            int xcat = cp_cat(m, xcp);
            if (xcat < 0) return -1;
            if (IS_UPPER_SET(xcat)) {
                p += xcl;
                if (IS_LOWER_SET(xcat)) last_lower_end = p;
            } else if (xcat == 1) {
                p += xcl;
                while (p < len) {
                    uint32_t ycp;
                    uint32_t ycl = utf8_decode(s, len, p, &ycp);
                    int ycat = cp_cat(m, ycp);
                    if (ycat < 0) return -1;
                    if (!IS_LOWER_SET(ycat)) break;
                    p += ycl;
                }
                return (int64_t)p;
            } else {
                break;
            }
        }
        return (last_lower_end > pos) ? (int64_t)last_lower_end : 0;
    } else {
        if (p >= len) return 0;
        uint32_t cp0;
        uint32_t cl0 = utf8_decode(s, len, p, &cp0);
        int c0 = cp_cat(m, cp0);
        if (c0 < 0) return -1;
        if (!IS_UPPER_SET(c0)) return 0;
        p += cl0;
        while (p < len) {
            uint32_t xcp;
            uint32_t xcl = utf8_decode(s, len, p, &xcp);
            int xcat = cp_cat(m, xcp);
            if (xcat < 0) return -1;
            if (!IS_UPPER_SET(xcat)) break;
            p += xcl;
        }
        while (p < len) {
            uint32_t ycp;
            uint32_t ycl = utf8_decode(s, len, p, &ycp);
            int ycat = cp_cat(m, ycp);
            if (ycat < 0) return -1;
            if (!IS_LOWER_SET(ycat)) break;
            p += ycl;
        }
        return (int64_t)p;
    }
}

static int encode_seg_o200k(const BpeModel *m, ThreadState *ts, const uint8_t *s, uint32_t len, IntVec *out) {
    uint32_t dlim = (m->flags & FLAG_DIGIT_LIMIT_1) ? 1 : 3;
    int allow_slash = (m->flags & FLAG_PUNCT_SLASH) ? 1 : 0;
    int has_contr = (m->flags & FLAG_O200K_CONTRACTIONS) ? 1 : 0;
    uint32_t i = 0;
    while (i < len) {
        uint32_t start = i;
        uint32_t cp;
        uint32_t cl = utf8_decode(s, len, i, &cp);
        int cat = cp_cat(m, cp);
        if (cat < 0) return 1;

        int can_prefix = (!IS_RN(cat) && !IS_LETTER(cat) && !IS_NUM(cat));
        int64_t end = 0;

        if (can_prefix && i + cl < len) {
            end = match_o200k_word_body(m, s, len, i + cl, 1);
            if (end < 0) return 1;
        }
        if (end == 0) {
            end = match_o200k_word_body(m, s, len, i, 1);
            if (end < 0) return 1;
        }
        if (end == 0 && can_prefix && i + cl < len) {
            end = match_o200k_word_body(m, s, len, i + cl, 2);
            if (end < 0) return 1;
        }
        if (end == 0) {
            end = match_o200k_word_body(m, s, len, i, 2);
            if (end < 0) return 1;
        }
        if (end > 0) {
            i = (uint32_t)end;
            if (has_contr) i += match_contraction_ci(s, len, i);
            int rc = encode_piece(m, ts, s + start, i - start, out);
            if (rc != 0) return rc;
            continue;
        }

        if (IS_NUM(cat)) {
            i += cl;
            uint32_t cnt = 1;
            while (cnt < dlim && i < len) {
                uint32_t xcp;
                uint32_t xcl = utf8_decode(s, len, i, &xcp);
                int xcat = cp_cat(m, xcp);
                if (xcat < 0) return 1;
                if (!IS_NUM(xcat)) break;
                i += xcl;
                cnt++;
            }
            int rc = encode_piece(m, ts, s + start, i - start, out);
            if (rc != 0) return rc;
            continue;
        }

        int match_punct = 0;
        if (IS_OTHER_CL(cat)) {
            i += cl;
            match_punct = 1;
        } else if (cp == ' ' && i + 1 < len) {
            uint32_t ncp;
            uint32_t ncl = utf8_decode(s, len, i + 1, &ncp);
            int ncat = cp_cat(m, ncp);
            if (ncat < 0) return 1;
            if (IS_OTHER_CL(ncat)) {
                i += 1 + ncl;
                match_punct = 1;
            }
        }
        if (match_punct) {
            while (i < len) {
                uint32_t xcp;
                uint32_t xcl = utf8_decode(s, len, i, &xcp);
                int xcat = cp_cat(m, xcp);
                if (xcat < 0) return 1;
                if (!IS_OTHER_CL(xcat)) break;
                i += xcl;
            }
            while (i < len && (s[i] == '\r' || s[i] == '\n' || (allow_slash && s[i] == '/'))) i++;
            int rc = encode_piece(m, ts, s + start, i - start, out);
            if (rc != 0) return rc;
            continue;
        }

        uint32_t last_rn_end = IS_RN(cat) ? (i + cl) : start;
        uint32_t last_ws_start = i;
        i += cl;
        uint32_t ws_count = 1;
        while (i < len) {
            uint32_t xcp;
            uint32_t xcl = utf8_decode(s, len, i, &xcp);
            int xcat = cp_cat(m, xcp);
            if (xcat < 0) return 1;
            if (!IS_SPACE(xcat)) break;
            if (IS_RN(xcat)) last_rn_end = i + xcl;
            last_ws_start = i;
            i += xcl;
            ws_count++;
        }
        if (last_rn_end > start) {
            i = last_rn_end;
        } else if (i < len && ws_count > 1) {
            i = last_ws_start;
        }
        int rc = encode_piece(m, ts, s + start, i - start, out);
        if (rc != 0) return rc;
    }
    return 0;
}

static int encode_metaspace_subpiece(const BpeModel *m, ThreadState *ts, const uint8_t *p, uint32_t len, IntVec *out) {
    if (len == 0) return 0;
    if (!(m->flags & FLAG_SP_DIGITS)) {
        return encode_piece(m, ts, p, len, out);
    }
    uint32_t pos = 0;
    while (pos < len) {
        if (p[pos] >= '0' && p[pos] <= '9') {
            int rc = encode_piece(m, ts, p + pos, 1, out);
            if (rc != 0) return rc;
            pos++;
        } else {
            uint32_t seg = pos;
            while (pos < len && !(p[pos] >= '0' && p[pos] <= '9')) pos++;
            int rc = encode_piece(m, ts, p + seg, pos - seg, out);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static int encode_seg_metaspace(const BpeModel *m, ThreadState *ts, const uint8_t *s, uint32_t len, IntVec *out) {
    if (len == 0) return 0;
    int check_nfc = (m->flags & FLAG_NFC_CHECK) ? 1 : 0;
    int prepend_always = (m->flags & FLAG_SP_PREPEND_ALWAYS) ? 1 : 0;
    int prepend_no_lead = (m->flags & FLAG_SP_PREPEND_NO_LEAD) ? 1 : 0;
    int do_split = (m->flags & FLAG_SP_SPLIT) ? 1 : 0;
    int replace_sp = (m->flags & FLAG_SP_REPLACE_SPACE) ? 1 : 0;

    if (!do_split) {
        uint32_t sp_cnt = 0;
        for (uint32_t j = 0; j < len; ) {
            uint8_t b = s[j];
            if (b < 0x80) {
                if (b == ' ') sp_cnt++;
                j++;
            } else {
                if (!(m->flags & FLAG_SP_UNSPLIT) && b == 0xE2 && j + 2 < len &&
                    s[j + 1] == 0x96 && s[j + 2] == 0x81) return 1;
                uint32_t cp;
                uint32_t cl = utf8_decode(s, len, j, &cp);
                if (check_nfc && cp_cat(m, cp) < 0) return 1;
                j += cl;
            }
        }
        int do_prep = prepend_always || (prepend_no_lead && s[0] != ' ');
        uint32_t need = len + (replace_sp ? sp_cnt * 2 : 0) + (do_prep ? 3 : 0);
        if (ts_ensure_norm(ts, need) != 0) return -1;
        uint32_t w = 0;
        if (do_prep) {
            ts->norm_buf[w++] = 0xE2; ts->norm_buf[w++] = 0x96; ts->norm_buf[w++] = 0x81;
        }
        if (replace_sp) {
            for (uint32_t j = 0; j < len; j++) {
                if (s[j] == ' ') {
                    ts->norm_buf[w++] = 0xE2; ts->norm_buf[w++] = 0x96; ts->norm_buf[w++] = 0x81;
                } else {
                    ts->norm_buf[w++] = s[j];
                }
            }
        } else {
            memcpy(ts->norm_buf + w, s, len);
            w += len;
        }
        return encode_metaspace_subpiece(m, ts, ts->norm_buf, w, out);
    }

    uint32_t i = 0;
    while (i < len) {
        uint32_t seg_start = i;
        int prepend_here = 0;
        if (i == 0 && (prepend_always || (prepend_no_lead && s[0] != ' '))) {
            if (prepend_always && s[0] == ' ') {
                static const uint8_t ms[3] = {0xE2, 0x96, 0x81};
                int rc = encode_metaspace_subpiece(m, ts, ms, 3, out);
                if (rc != 0) return rc;
            } else {
                prepend_here = 1;
            }
        }
        int starts_space = 0;
        if (s[i] == ' ') {
            starts_space = 1;
            i++;
        }
        while (i < len) {
            uint8_t b = s[i];
            if (b == ' ') break;
            if (b >= 0x80) {
                if (b == 0xE2 && i + 2 < len && s[i + 1] == 0x96 && s[i + 2] == 0x81) return 1;
                if (check_nfc) {
                    uint32_t cp;
                    uint32_t cl = utf8_decode(s, len, i, &cp);
                    if (cp_cat(m, cp) < 0) return 1;
                    i += cl;
                    continue;
                }
            }
            i++;
        }
        uint32_t raw_off = seg_start + (starts_space ? 1 : 0);
        uint32_t raw_len = i - raw_off;
        int need_ms = starts_space || prepend_here;
        if (need_ms) {
            uint32_t piece_len = raw_len + 3;
            if (ts_ensure_norm(ts, piece_len) != 0) return -1;
            ts->norm_buf[0] = 0xE2; ts->norm_buf[1] = 0x96; ts->norm_buf[2] = 0x81;
            memcpy(ts->norm_buf + 3, s + raw_off, raw_len);
            int rc = encode_metaspace_subpiece(m, ts, ts->norm_buf, piece_len, out);
            if (rc != 0) return rc;
        } else {
            int rc = encode_metaspace_subpiece(m, ts, s + raw_off, raw_len, out);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static inline int encode_segment(const BpeModel *m, ThreadState *ts, const uint8_t *s, uint32_t len, IntVec *out) {
    if (len == 0) return 0;
    if (m->mode == MODE_GPT2) return encode_seg_gpt2(m, ts, s, len, out);
    if (m->mode == MODE_CL100K) return encode_seg_cl100k(m, ts, s, len, out);
    if (m->mode == MODE_O200K) return encode_seg_o200k(m, ts, s, len, out);
    return encode_seg_metaspace(m, ts, s, len, out);
}

/* Split around plain added tokens (leftmost-longest, matching HF AddedVocabulary) inline in C11;
   fall back only for complex added tokens (lstrip/rstrip/single_word/normalized) or metaspace-prepend edge cases. */
static int encode_document(const BpeModel *m, ThreadState *ts, const uint8_t *s, uint32_t len, IntVec *out) {
    if (m->n_specs == 0) {
        return encode_segment(m, ts, s, len, out);
    }
    int ms_prepend = (m->mode == MODE_METASPACE) &&
                     ((m->flags & (FLAG_SP_PREPEND_ALWAYS | FLAG_SP_PREPEND_NO_LEAD)) != 0);
    uint32_t seg_start = 0;
    uint32_t i = 0;
    while (i < len) {
        if (!m->special_first[s[i]]) {
            i++;
            continue;
        }
        uint32_t rem = len - i;
        int matched_k = -1;
        for (uint32_t k = 0; k < m->n_specs; k++) {
            uint16_t sl = m->spec_lens[k];
            if (sl <= rem && m->spec_arena[m->spec_offs[k]] == s[i] &&
                memcmp(s + i, m->spec_arena + m->spec_offs[k], sl) == 0) {
                matched_k = (int)k;
                break; /* specs sorted by descending byte length -> longest match first */
            }
        }
        if (matched_k < 0) {
            i++;
            continue;
        }
        int32_t sid = m->spec_ids[matched_k];
        if (sid < 0 || ms_prepend) {
            return 1;
        }
        if (i > seg_start) {
            int rc = encode_segment(m, ts, s + seg_start, i - seg_start, out);
            if (rc != 0) return rc;
        }
        if (iv_ensure(out, 1) != 0) return -1;
        out->data[out->len++] = sid;
        i += m->spec_lens[matched_k];
        seg_start = i;
    }
    if (seg_start < len) {
        return encode_segment(m, ts, s + seg_start, len - seg_start, out);
    }
    return 0;
}

typedef struct {
    const BpeModel *model;
    const uint8_t  *str_data;
    const int64_t  *str_offsets;
    const uint8_t  *valid_bitmap;
    int64_t         bitmap_offset;
    int64_t         start_row;
    int64_t         end_row;
    int32_t         eos_id;
    int32_t         max_len;
    IntVec          ids;
    int32_t        *row_lens;
    int32_t        *flat_dst;
    int64_t         dst_off;
    int             err;
} WorkerJob;

static void *worker_fn(void *arg) {
    WorkerJob *j = (WorkerJob *)arg;
    ThreadState ts;
    if (ts_init(&ts) != 0) { j->err = -1; return NULL; }
    int64_t count = j->end_row - j->start_row;
    j->row_lens = (int32_t *)malloc((size_t)(count > 0 ? count : 1) * sizeof(int32_t));
    if (!j->row_lens) { ts_free(&ts); j->err = -1; return NULL; }
    j->ids.data = NULL; j->ids.len = 0; j->ids.cap = 0;

    int add_eos = (j->eos_id >= 0);
    int cap = (j->max_len > 0) ? (add_eos ? j->max_len - 1 : j->max_len) : 0;

    for (int64_t r = j->start_row; r < j->end_row; r++) {
        int64_t local = r - j->start_row;
        if (j->valid_bitmap) {
            int64_t bit = r + j->bitmap_offset;
            if (((j->valid_bitmap[bit >> 3] >> (bit & 7)) & 1) == 0) {
                j->row_lens[local] = 0;
                continue;
            }
        }
        int64_t s0 = j->str_offsets[r];
        int64_t s1 = j->str_offsets[r + 1];
        if (s1 <= s0) { j->row_lens[local] = 0; continue; }
        if (s1 - s0 > (int64_t)(UINT32_MAX / 8)) { j->row_lens[local] = -1; continue; }

        size_t before = j->ids.len;
        int rc = encode_document(j->model, &ts, j->str_data + s0, (uint32_t)(s1 - s0), &j->ids);
        if (rc == 1 || rc == -2) {
            j->ids.len = before;
            j->row_lens[local] = -1;
            continue;
        }
        if (rc < 0) { j->err = rc; break; }

        size_t tok_n = j->ids.len - before;
        if (j->max_len > 0 && (int64_t)tok_n > cap) {
            tok_n = (size_t)cap;
            j->ids.len = before + tok_n;
        }
        if (add_eos) {
            if (iv_ensure(&j->ids, 1) != 0) { j->err = -1; break; }
            j->ids.data[j->ids.len++] = j->eos_id;
            tok_n++;
        }
        j->row_lens[local] = (int32_t)tok_n;
    }

    ts_free(&ts);
    return NULL;
}

static void *copy_worker_fn(void *arg) {
    WorkerJob *j = (WorkerJob *)arg;
    if (j->ids.len > 0) {
        memcpy(j->flat_dst + j->dst_off, j->ids.data, j->ids.len * sizeof(int32_t));
    }
    return NULL;
}

BpeModel *bpe_create(
    const uint32_t *m_left, const uint32_t *m_right, const uint32_t *m_merged, uint32_t n_merges,
    const int32_t *byte_to_id, const int32_t *byte_fallback, const int32_t *ascii_sym, int32_t metaspace_sym_id,
    const uint8_t *sym_arena, uint32_t sym_arena_len,
    const uint32_t *sym_offs, const uint16_t *sym_lens, const int32_t *sym_ids, uint32_t n_syms,
    int32_t unk_id, int32_t mode, uint32_t flags,
    const uint8_t *spec_arena, uint32_t spec_arena_len,
    const uint32_t *spec_offs, const uint16_t *spec_lens, const int32_t *spec_ids, uint32_t n_specs,
    const uint8_t *bmp_cat
) {
    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    if (!m) return NULL;

    uint32_t mcap = 16;
    while (mcap < n_merges * 2 + 16) mcap <<= 1;
    m->merges = (MergeEntry *)malloc(mcap * sizeof(MergeEntry));
    if (!m->merges) { free(m); return NULL; }
    for (uint32_t i = 0; i < mcap; i++) m->merges[i].key = UINT64_MAX;
    m->merge_mask = mcap - 1;
    for (uint32_t i = 0; i < n_merges; i++) {
        uint64_t key = ((uint64_t)m_left[i] << 32) | (uint64_t)m_right[i];
        uint32_t idx = (uint32_t)hash_pair(m_left[i], m_right[i]) & m->merge_mask;
        while (m->merges[idx].key != UINT64_MAX && m->merges[idx].key != key) idx = (idx + 1) & m->merge_mask;
        if (m->merges[idx].key == UINT64_MAX) {
            m->merges[idx].key = key;
            m->merges[idx].rank = i;
            m->merges[idx].merged = m_merged[i];
        }
    }

    memcpy(m->byte_to_id, byte_to_id, 256 * sizeof(int32_t));
    memcpy(m->byte_fallback, byte_fallback, 256 * sizeof(int32_t));
    memcpy(m->ascii_sym, ascii_sym, 128 * sizeof(int32_t));
    m->metaspace_sym_id = metaspace_sym_id;
    m->unk_id = unk_id;
    m->mode = mode;
    m->flags = flags;
    memcpy(m->bmp_cat, bmp_cat, 65536);

    if (n_specs > 0) {
        m->spec_arena = (uint8_t *)malloc(spec_arena_len ? spec_arena_len : 1);
        m->spec_offs = (uint32_t *)malloc(n_specs * sizeof(uint32_t));
        m->spec_lens = (uint16_t *)malloc(n_specs * sizeof(uint16_t));
        m->spec_ids = (int32_t *)malloc(n_specs * sizeof(int32_t));
        if (!m->spec_arena || !m->spec_offs || !m->spec_lens || !m->spec_ids) {
            free(m->merges); free(m->spec_arena); free(m->spec_offs); free(m->spec_lens); free(m->spec_ids); free(m);
            return NULL;
        }
        if (spec_arena_len > 0) memcpy(m->spec_arena, spec_arena, spec_arena_len);
        memcpy(m->spec_offs, spec_offs, n_specs * sizeof(uint32_t));
        memcpy(m->spec_lens, spec_lens, n_specs * sizeof(uint16_t));
        memcpy(m->spec_ids, spec_ids, n_specs * sizeof(int32_t));
        m->n_specs = n_specs;
        for (uint32_t i = 0; i < n_specs; i++) {
            if (spec_lens[i] > 0) m->special_first[m->spec_arena[spec_offs[i]]] = 1;
        }
    }

    if (n_syms > 0) {
        uint32_t scap = 16;
        while (scap < n_syms * 2 + 16) scap <<= 1;
        m->sym_tab = (SymEntry *)calloc(scap, sizeof(SymEntry));
        m->sym_arena = (uint8_t *)malloc(sym_arena_len ? sym_arena_len : 1);
        if (!m->sym_tab || !m->sym_arena) {
            free(m->merges); free(m->spec_arena); free(m->spec_offs); free(m->spec_lens); free(m->spec_ids);
            free(m->sym_tab); free(m->sym_arena); free(m);
            return NULL;
        }
        if (sym_arena_len > 0) memcpy(m->sym_arena, sym_arena, sym_arena_len);
        m->sym_arena_len = sym_arena_len;
        m->sym_mask = scap - 1;
        for (uint32_t i = 0; i < n_syms; i++) {
            uint64_t h = hash_bytes(m->sym_arena + sym_offs[i], sym_lens[i]);
            uint32_t idx = (uint32_t)h & m->sym_mask;
            while (m->sym_tab[idx].key != 0) idx = (idx + 1) & m->sym_mask;
            m->sym_tab[idx].key = h;
            m->sym_tab[idx].off = sym_offs[i];
            m->sym_tab[idx].len = sym_lens[i];
            m->sym_tab[idx].id = sym_ids[i];
        }
    }
    return m;
}

void bpe_free(BpeModel *m) {
    if (!m) return;
    free(m->merges);
    free(m->sym_tab);
    free(m->sym_arena);
    free(m->spec_arena);
    free(m->spec_offs);
    free(m->spec_lens);
    free(m->spec_ids);
    free(m);
}

void bpe_free_ptr(void *p) {
    free(p);
}

typedef struct {
    int32_t *flat_ids;
    int64_t  total_ids;
    int32_t *row_lens;
    int64_t  n_rows;
} BatchResult;

int bpe_encode_arrow(
    const BpeModel *m, const uint8_t *str_data, const int64_t *str_offsets,
    const uint8_t *valid_bitmap, int64_t bitmap_offset, int64_t n_rows,
    int32_t eos_id, int32_t max_len, int32_t num_threads, BatchResult *out_res
) {
    out_res->flat_ids = NULL;
    out_res->total_ids = 0;
    out_res->row_lens = NULL;
    out_res->n_rows = n_rows;
    if (n_rows <= 0) return 0;

    if (num_threads < 1) num_threads = 1;
    if (num_threads > n_rows) num_threads = (int32_t)n_rows;

    WorkerJob *jobs = (WorkerJob *)calloc((size_t)num_threads, sizeof(WorkerJob));
    pthread_t *tids = (pthread_t *)calloc((size_t)num_threads, sizeof(pthread_t));
    if (!jobs || !tids) { free(jobs); free(tids); return -1; }

    int64_t base = n_rows / num_threads, rem = n_rows % num_threads, cur = 0;
    for (int i = 0; i < num_threads; i++) {
        int64_t cnt = base + (i < rem ? 1 : 0);
        jobs[i].model = m; jobs[i].str_data = str_data; jobs[i].str_offsets = str_offsets;
        jobs[i].valid_bitmap = valid_bitmap; jobs[i].bitmap_offset = bitmap_offset;
        jobs[i].start_row = cur; jobs[i].end_row = cur + cnt;
        jobs[i].eos_id = eos_id; jobs[i].max_len = max_len;
        cur += cnt;
    }

    for (int i = 1; i < num_threads; i++) {
        if (pthread_create(&tids[i], NULL, worker_fn, &jobs[i]) != 0) {
            worker_fn(&jobs[i]);
            tids[i] = 0;
        }
    }
    worker_fn(&jobs[0]);
    for (int i = 1; i < num_threads; i++) {
        if (tids[i] != 0) pthread_join(tids[i], NULL);
    }

    int err = 0;
    int64_t total = 0;
    for (int i = 0; i < num_threads; i++) {
        if (jobs[i].err != 0) err = jobs[i].err;
        jobs[i].dst_off = total;
        total += (int64_t)jobs[i].ids.len;
    }
    if (err != 0) {
        for (int i = 0; i < num_threads; i++) { free(jobs[i].ids.data); free(jobs[i].row_lens); }
        free(jobs); free(tids);
        return err;
    }

    int32_t *flat = (int32_t *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int32_t));
    int32_t *lens = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    if (!flat || !lens) {
        free(flat); free(lens);
        for (int i = 0; i < num_threads; i++) { free(jobs[i].ids.data); free(jobs[i].row_lens); }
        free(jobs); free(tids);
        return -1;
    }

    /* Parallel gather of thread-local token buffers into flat output. */
    for (int i = 0; i < num_threads; i++) jobs[i].flat_dst = flat;
    if (num_threads > 1 && total >= (1 << 20)) {
        memset(tids, 0, (size_t)num_threads * sizeof(pthread_t));
        for (int i = 1; i < num_threads; i++) {
            if (pthread_create(&tids[i], NULL, copy_worker_fn, &jobs[i]) != 0) {
                copy_worker_fn(&jobs[i]);
                tids[i] = 0;
            }
        }
        copy_worker_fn(&jobs[0]);
        for (int i = 1; i < num_threads; i++) {
            if (tids[i] != 0) pthread_join(tids[i], NULL);
        }
    } else {
        for (int i = 0; i < num_threads; i++) copy_worker_fn(&jobs[i]);
    }

    for (int i = 0; i < num_threads; i++) {
        memcpy(lens + jobs[i].start_row, jobs[i].row_lens,
               (size_t)(jobs[i].end_row - jobs[i].start_row) * sizeof(int32_t));
        free(jobs[i].ids.data);
        free(jobs[i].row_lens);
    }
    free(jobs);
    free(tids);

    out_res->flat_ids = flat;
    out_res->total_ids = total;
    out_res->row_lens = lens;
    out_res->n_rows = n_rows;
    return 0;
}

void bpe_merge_results(
    const int32_t *c_row_lens, int64_t n_rows,
    const int32_t *c_flat,
    const int32_t *fb_row_lens,
    const int32_t *fb_flat,
    int32_t *out_flat,
    int64_t *out_offsets
) {
    int64_t c_pos = 0, fb_idx = 0, fb_pos = 0, o_pos = 0, kept = 0;
    out_offsets[0] = 0;
    for (int64_t r = 0; r < n_rows; r++) {
        int32_t rl = c_row_lens[r];
        if (rl == 0) continue;
        if (rl > 0) {
            memcpy(out_flat + o_pos, c_flat + c_pos, (size_t)rl * sizeof(int32_t));
            c_pos += rl;
            o_pos += rl;
            kept++;
            out_offsets[kept] = o_pos;
        } else {
            int32_t fl = fb_row_lens[fb_idx++];
            if (fl > 0) {
                memcpy(out_flat + o_pos, fb_flat + fb_pos, (size_t)fl * sizeof(int32_t));
                fb_pos += fl;
                o_pos += fl;
                kept++;
                out_offsets[kept] = o_pos;
            }
        }
    }
}

void bpe_free_result(BatchResult *r) {
    free(r->flat_ids);
    free(r->row_lens);
    r->flat_ids = NULL;
    r->row_lens = NULL;
}
"""

_BFD_C_SOURCE = r"""
typedef struct {
    int32_t *tree;
    int32_t  tree_size;
} SegTree;

static inline void st_add(SegTree *st, int32_t val) {
    int32_t i = st->tree_size + val - 1;
    st->tree[i] = val;
    while (i > 1) {
        i >>= 1;
        int32_t l = st->tree[i << 1];
        int32_t r = st->tree[(i << 1) | 1];
        st->tree[i] = (l >= r) ? l : r;
    }
}

static inline void st_remove(SegTree *st, int32_t val) {
    int32_t i = st->tree_size + val - 1;
    st->tree[i] = 0;
    while (i > 1) {
        i >>= 1;
        int32_t l = st->tree[i << 1];
        int32_t r = st->tree[(i << 1) | 1];
        st->tree[i] = (l >= r) ? l : r;
    }
}

static inline int32_t st_search(const SegTree *st, int32_t val) {
    int32_t i = 1;
    while (i < st->tree_size) {
        int32_t left = i << 1;
        i = (st->tree[left] >= val) ? left : (left | 1);
    }
    return st->tree[i];
}

typedef struct {
    int64_t  n_bins;
    int64_t  n_frags;
    int64_t  total_tokens;
    int64_t *bin_tok_lens;
    int32_t *bin_frag_cnts;
    int64_t *frag_src_offs;
    int32_t *frag_lens;
} BatchPlan;

typedef struct {
    const int64_t *row_offsets;
    int64_t        n_rows;
    int32_t        batch_rows;
    int32_t        seq_length;
    int32_t        split_overflow;
    int32_t        start_batch;
    int32_t        end_batch;
    BatchPlan     *plans;
    int            err;
} PlanJob;

static int pack_one_batch(
    const int64_t *row_offsets, int64_t r0, int64_t r1,
    int32_t seq_length, int32_t split_overflow,
    int32_t *tree_buf, int32_t tree_size,
    int32_t *q_head, int32_t *q_tail, int32_t *counts,
    BatchPlan *out
) {
    memset(out, 0, sizeof(*out));
    int64_t n_frags = 0;
    for (int64_t r = r0; r < r1; r++) {
        int64_t len = row_offsets[r + 1] - row_offsets[r];
        if (len <= 0) continue;
        n_frags += split_overflow ? (len + seq_length - 1) / seq_length : 1;
    }
    if (n_frags == 0) return 0;

    int64_t *f_off = (int64_t *)malloc((size_t)n_frags * sizeof(int64_t));
    int32_t *f_len = (int32_t *)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t *order = (int32_t *)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t *frag_next = (int32_t *)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t *bin_next = (int32_t *)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t *bin_fhead = (int32_t *)malloc((size_t)n_frags * sizeof(int32_t));
    int32_t *bin_ftail = (int32_t *)malloc((size_t)n_frags * sizeof(int32_t));
    int64_t *bin_tlen = (int64_t *)malloc((size_t)n_frags * sizeof(int64_t));
    int32_t *bin_fcnt = (int32_t *)malloc((size_t)n_frags * sizeof(int32_t));
    if (!f_off || !f_len || !order || !frag_next || !bin_next || !bin_fhead || !bin_ftail || !bin_tlen || !bin_fcnt) {
        free(f_off); free(f_len); free(order); free(frag_next); free(bin_next);
        free(bin_fhead); free(bin_ftail); free(bin_tlen); free(bin_fcnt);
        return -1;
    }

    memset(counts, 0, (size_t)(seq_length + 1) * sizeof(int32_t));
    int64_t fi = 0;
    for (int64_t r = r0; r < r1; r++) {
        int64_t base = row_offsets[r];
        int64_t len = row_offsets[r + 1] - base;
        if (len <= 0) continue;
        if (split_overflow) {
            int64_t pos = 0;
            while (pos < len) {
                int32_t chunk = (len - pos > seq_length) ? seq_length : (int32_t)(len - pos);
                f_off[fi] = base + pos;
                f_len[fi] = chunk;
                counts[chunk]++;
                fi++;
                pos += chunk;
            }
        } else {
            int32_t chunk = (len > seq_length) ? seq_length : (int32_t)len;
            f_off[fi] = base;
            f_len[fi] = chunk;
            counts[chunk]++;
            fi++;
        }
    }

    int32_t acc = 0;
    for (int32_t l = seq_length; l >= 1; l--) {
        int32_t c = counts[l];
        counts[l] = acc;
        acc += c;
    }
    for (int32_t i = 0; i < (int32_t)n_frags; i++) {
        order[counts[f_len[i]]++] = i;
    }

    memset(tree_buf, 0, (size_t)(2 * tree_size) * sizeof(int32_t));
    for (int32_t s = 0; s <= seq_length; s++) { q_head[s] = -1; q_tail[s] = -1; }
    SegTree st = { tree_buf, tree_size };
    st_add(&st, seq_length);

    int32_t n_bins = 0;
    for (int32_t k = 0; k < (int32_t)n_frags; k++) {
        int32_t idx = order[k];
        int32_t len = f_len[idx];
        int32_t space = st_search(&st, len);
        int32_t b;
        if (space < seq_length) {
            b = q_head[space];
            int32_t nxt = bin_next[b];
            q_head[space] = nxt;
            if (nxt == -1) { q_tail[space] = -1; st_remove(&st, space); }
        } else {
            b = n_bins++;
            bin_fhead[b] = -1; bin_ftail[b] = -1;
            bin_tlen[b] = 0; bin_fcnt[b] = 0;
        }
        frag_next[idx] = -1;
        if (bin_fhead[b] == -1) { bin_fhead[b] = idx; bin_ftail[b] = idx; }
        else { frag_next[bin_ftail[b]] = idx; bin_ftail[b] = idx; }
        bin_tlen[b] += len;
        bin_fcnt[b] += 1;

        int32_t rem = space - len;
        bin_next[b] = -1;
        if (q_head[rem] == -1) { q_head[rem] = b; q_tail[rem] = b; }
        else { bin_next[q_tail[rem]] = b; q_tail[rem] = b; }
        if (rem > 0) st_add(&st, rem);
    }

    int64_t *out_btl = (int64_t *)malloc((size_t)n_bins * sizeof(int64_t));
    int32_t *out_bfc = (int32_t *)malloc((size_t)n_bins * sizeof(int32_t));
    int64_t *out_fso = (int64_t *)malloc((size_t)n_frags * sizeof(int64_t));
    int32_t *out_fln = (int32_t *)malloc((size_t)n_frags * sizeof(int32_t));
    if (!out_btl || !out_bfc || !out_fso || !out_fln) {
        free(out_btl); free(out_bfc); free(out_fso); free(out_fln);
        free(f_off); free(f_len); free(order); free(frag_next); free(bin_next);
        free(bin_fhead); free(bin_ftail); free(bin_tlen); free(bin_fcnt);
        return -1;
    }

    int64_t pos = 0, total_toks = 0;
    for (int32_t b = 0; b < n_bins; b++) {
        out_btl[b] = bin_tlen[b];
        out_bfc[b] = bin_fcnt[b];
        total_toks += bin_tlen[b];
        for (int32_t cur = bin_fhead[b]; cur != -1; cur = frag_next[cur]) {
            out_fso[pos] = f_off[cur];
            out_fln[pos] = f_len[cur];
            pos++;
        }
    }

    free(f_off); free(f_len); free(order); free(frag_next); free(bin_next);
    free(bin_fhead); free(bin_ftail); free(bin_tlen); free(bin_fcnt);

    out->n_bins = n_bins; out->n_frags = n_frags; out->total_tokens = total_toks;
    out->bin_tok_lens = out_btl; out->bin_frag_cnts = out_bfc;
    out->frag_src_offs = out_fso; out->frag_lens = out_fln;
    return 0;
}

static void *plan_worker(void *arg) {
    PlanJob *j = (PlanJob *)arg;
    int32_t ts = 1;
    while (ts < j->seq_length) ts <<= 1;
    int32_t *tree_buf = (int32_t *)malloc((size_t)(2 * ts) * sizeof(int32_t));
    int32_t *q_head = (int32_t *)malloc((size_t)(j->seq_length + 1) * sizeof(int32_t));
    int32_t *q_tail = (int32_t *)malloc((size_t)(j->seq_length + 1) * sizeof(int32_t));
    int32_t *counts = (int32_t *)malloc((size_t)(j->seq_length + 1) * sizeof(int32_t));
    if (!tree_buf || !q_head || !q_tail || !counts) {
        free(tree_buf); free(q_head); free(q_tail); free(counts);
        j->err = -1;
        return NULL;
    }

    for (int32_t bi = j->start_batch; bi < j->end_batch; bi++) {
        int64_t r0 = (int64_t)bi * j->batch_rows;
        int64_t r1 = r0 + j->batch_rows;
        if (r1 > j->n_rows) r1 = j->n_rows;
        if (pack_one_batch(j->row_offsets, r0, r1, j->seq_length, j->split_overflow,
                           tree_buf, ts, q_head, q_tail, counts, &j->plans[bi]) != 0) {
            j->err = -1;
            break;
        }
    }

    free(tree_buf); free(q_head); free(q_tail); free(counts);
    return NULL;
}

typedef struct {
    int64_t  n_bins;
    int64_t  n_frags;
    int64_t  total_tokens;
    int64_t *bin_offsets;
    int32_t *seq_len_offsets;
    int32_t *seq_len_vals;
    int64_t *frag_src_offs;
} BfdPlanResult;

int bfd_build_plan(
    const int64_t *row_offsets, int64_t n_rows, int32_t batch_rows,
    int32_t seq_length, int32_t split_overflow, int32_t num_threads,
    BfdPlanResult *out
) {
    memset(out, 0, sizeof(*out));
    if (n_rows <= 0 || seq_length <= 0 || batch_rows <= 0) return 0;

    int32_t n_batches = (int32_t)((n_rows + batch_rows - 1) / batch_rows);
    if (num_threads < 1) num_threads = 1;
    if (num_threads > n_batches) num_threads = n_batches;

    BatchPlan *plans = (BatchPlan *)calloc((size_t)n_batches, sizeof(BatchPlan));
    PlanJob *jobs = (PlanJob *)calloc((size_t)num_threads, sizeof(PlanJob));
    pthread_t *tids = (pthread_t *)calloc((size_t)num_threads, sizeof(pthread_t));
    if (!plans || !jobs || !tids) { free(plans); free(jobs); free(tids); return -1; }

    int32_t base = n_batches / num_threads, rem = n_batches % num_threads, cur = 0;
    for (int t = 0; t < num_threads; t++) {
        int32_t cnt = base + (t < rem ? 1 : 0);
        jobs[t].row_offsets = row_offsets; jobs[t].n_rows = n_rows;
        jobs[t].batch_rows = batch_rows; jobs[t].seq_length = seq_length;
        jobs[t].split_overflow = split_overflow;
        jobs[t].start_batch = cur; jobs[t].end_batch = cur + cnt;
        jobs[t].plans = plans;
        cur += cnt;
    }

    for (int t = 1; t < num_threads; t++) {
        if (pthread_create(&tids[t], NULL, plan_worker, &jobs[t]) != 0) {
            plan_worker(&jobs[t]);
            tids[t] = 0;
        }
    }
    plan_worker(&jobs[0]);
    for (int t = 1; t < num_threads; t++) {
        if (tids[t] != 0) pthread_join(tids[t], NULL);
    }

    int err = 0;
    int64_t total_bins = 0, total_frags = 0, total_toks = 0;
    for (int t = 0; t < num_threads; t++) if (jobs[t].err != 0) err = jobs[t].err;
    for (int32_t bi = 0; bi < n_batches; bi++) {
        total_bins += plans[bi].n_bins;
        total_frags += plans[bi].n_frags;
        total_toks += plans[bi].total_tokens;
    }
    if (err != 0 || total_frags >= INT32_MAX) {
        for (int32_t bi = 0; bi < n_batches; bi++) {
            free(plans[bi].bin_tok_lens); free(plans[bi].bin_frag_cnts);
            free(plans[bi].frag_src_offs); free(plans[bi].frag_lens);
        }
        free(plans); free(jobs); free(tids);
        return err != 0 ? err : -1;
    }

    int64_t *bin_offs = (int64_t *)malloc((size_t)(total_bins + 1) * sizeof(int64_t));
    int32_t *sl_offs = (int32_t *)malloc((size_t)(total_bins + 1) * sizeof(int32_t));
    int32_t *sl_vals = (int32_t *)malloc((size_t)(total_frags > 0 ? total_frags : 1) * sizeof(int32_t));
    int64_t *f_soffs = (int64_t *)malloc((size_t)(total_frags > 0 ? total_frags : 1) * sizeof(int64_t));
    if (!bin_offs || !sl_offs || !sl_vals || !f_soffs) {
        free(bin_offs); free(sl_offs); free(sl_vals); free(f_soffs);
        for (int32_t bi = 0; bi < n_batches; bi++) {
            free(plans[bi].bin_tok_lens); free(plans[bi].bin_frag_cnts);
            free(plans[bi].frag_src_offs); free(plans[bi].frag_lens);
        }
        free(plans); free(jobs); free(tids);
        return -1;
    }

    bin_offs[0] = 0;
    sl_offs[0] = 0;
    int64_t bpos = 0, fpos = 0, tok_acc = 0;
    int32_t fc_acc = 0;
    for (int32_t bi = 0; bi < n_batches; bi++) {
        BatchPlan *p = &plans[bi];
        for (int64_t k = 0; k < p->n_bins; k++) {
            tok_acc += p->bin_tok_lens[k];
            fc_acc += p->bin_frag_cnts[k];
            bin_offs[++bpos] = tok_acc;
            sl_offs[bpos] = fc_acc;
        }
        if (p->n_frags > 0) {
            memcpy(sl_vals + fpos, p->frag_lens, (size_t)p->n_frags * sizeof(int32_t));
            memcpy(f_soffs + fpos, p->frag_src_offs, (size_t)p->n_frags * sizeof(int64_t));
            fpos += p->n_frags;
        }
        free(p->bin_tok_lens); free(p->bin_frag_cnts);
        free(p->frag_src_offs); free(p->frag_lens);
    }

    free(plans); free(jobs); free(tids);
    out->n_bins = total_bins; out->n_frags = total_frags; out->total_tokens = total_toks;
    out->bin_offsets = bin_offs; out->seq_len_offsets = sl_offs;
    out->seq_len_vals = sl_vals; out->frag_src_offs = f_soffs;
    return 0;
}

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    const int64_t *frag_src_offs;
    const int32_t *frag_lens;
    const int64_t *frag_dst_offs;
    int64_t        start_frag;
    int64_t        end_frag;
    size_t         elem_size;
} GatherJob;

static void *gather_worker(void *arg) {
    GatherJob *j = (GatherJob *)arg;
    size_t es = j->elem_size;
    for (int64_t i = j->start_frag; i < j->end_frag; i++) {
        memcpy(j->dst + (size_t)j->frag_dst_offs[i] * es,
               j->src + (size_t)j->frag_src_offs[i] * es,
               (size_t)j->frag_lens[i] * es);
    }
    return NULL;
}

int bfd_gather_column(
    const uint8_t *src, uint8_t *dst,
    const int64_t *frag_src_offs, const int32_t *frag_lens, const int64_t *frag_dst_offs,
    int64_t n_frags, int32_t elem_size, int32_t num_threads
) {
    if (n_frags <= 0) return 0;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > n_frags) num_threads = (int32_t)n_frags;

    GatherJob *jobs = (GatherJob *)calloc((size_t)num_threads, sizeof(GatherJob));
    pthread_t *tids = (pthread_t *)calloc((size_t)num_threads, sizeof(pthread_t));
    if (!jobs || !tids) { free(jobs); free(tids); return -1; }

    int64_t base = n_frags / num_threads, rem = n_frags % num_threads, cur = 0;
    for (int t = 0; t < num_threads; t++) {
        int64_t cnt = base + (t < rem ? 1 : 0);
        jobs[t].src = src; jobs[t].dst = dst;
        jobs[t].frag_src_offs = frag_src_offs;
        jobs[t].frag_lens = frag_lens;
        jobs[t].frag_dst_offs = frag_dst_offs;
        jobs[t].start_frag = cur; jobs[t].end_frag = cur + cnt;
        jobs[t].elem_size = (size_t)elem_size;
        cur += cnt;
    }
    for (int t = 1; t < num_threads; t++) {
        if (pthread_create(&tids[t], NULL, gather_worker, &jobs[t]) != 0) {
            gather_worker(&jobs[t]);
            tids[t] = 0;
        }
    }
    gather_worker(&jobs[0]);
    for (int t = 1; t < num_threads; t++) {
        if (tids[t] != 0) pthread_join(tids[t], NULL);
    }
    free(jobs); free(tids);
    return 0;
}

void bfd_free_plan(BfdPlanResult *r) {
    free(r->bin_offsets);
    free(r->seq_len_offsets);
    free(r->seq_len_vals);
    free(r->frag_src_offs);
    memset(r, 0, sizeof(*r));
}
"""


BPE_SOURCE_ID = hashlib.sha256(_BPE_C_SOURCE.encode()).hexdigest()


class _BatchResult(ctypes.Structure):
    _fields_ = [
        ("flat_ids", ctypes.POINTER(ctypes.c_int32)),
        ("total_ids", ctypes.c_int64),
        ("row_lens", ctypes.POINTER(ctypes.c_int32)),
        ("n_rows", ctypes.c_int64),
    ]


class BfdPlanResult(ctypes.Structure):
    """C11 BFD packing plan returned by ``bfd_build_plan``."""

    _fields_ = [
        ("n_bins", ctypes.c_int64),
        ("n_frags", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("bin_offsets", ctypes.POINTER(ctypes.c_int64)),
        ("seq_len_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("seq_len_vals", ctypes.POINTER(ctypes.c_int32)),
        ("frag_src_offs", ctypes.POINTER(ctypes.c_int64)),
    ]


class _OwnedCBuffer:
    """Lifetime anchor releasing a C-allocated buffer when PyArrow drops its foreign_buffer view."""

    def __init__(self, free_fn: Any, ptr: int) -> None:
        weakref.finalize(self, free_fn, ptr)


class _CompiledBpeModel:
    """Process-local handle owning a compiled native BPE model with shutdown-safe cleanup."""

    def __init__(self, lib: ctypes.CDLL, ptr: int, mode: int, flags: int) -> None:
        self.lib = lib
        self.ptr = ptr
        self.mode = mode
        self.flags = flags
        self._finalizer = weakref.finalize(self, lib.bpe_free, ptr)


def _cleanup_tmpdir(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)


def load_native_library() -> ctypes.CDLL | None:
    """Compile and load the unified C11 BPE + BFD shared library once per process into a process-private temp dir."""
    with _lib_lock:
        if _lib_state["loaded"]:
            return _lib_state["lib"]
        _lib_state["loaded"] = True
        compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if compiler is None:
            logger.warning("No C compiler found; skipping native dataset acceleration.")
            return None
        tmpdir = tempfile.mkdtemp(prefix="halo-native-data-")
        atexit.register(_cleanup_tmpdir, tmpdir)
        _lib_state["tmpdir"] = tmpdir
        c_path = Path(tmpdir) / "native_data.c"
        so_path = Path(tmpdir) / "native_data.so"
        c_path.write_text(_BPE_C_SOURCE + "\n" + _BFD_C_SOURCE, encoding="utf-8")
        try:
            subprocess.run(
                [compiler, "-std=c11", "-O2", "-shared", "-fPIC", "-pthread", str(c_path), "-o", str(so_path)],
                check=True,
                capture_output=True,
                timeout=30,
            )
            lib = ctypes.CDLL(str(so_path))
        except (OSError, subprocess.SubprocessError) as exc:
            detail = exc.stderr.decode(errors="replace").strip() if getattr(exc, "stderr", None) else str(exc)
            logger.warning("Native C11 compilation unavailable; skipping native dataset acceleration: %s", detail)
            return None

        lib.bpe_create.restype = ctypes.c_void_p
        lib.bpe_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        lib.bpe_free.argtypes = [ctypes.c_void_p]
        lib.bpe_free_ptr.argtypes = [ctypes.c_void_p]
        lib.bpe_encode_arrow.restype = ctypes.c_int
        lib.bpe_encode_arrow.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_BatchResult),
        ]
        lib.bpe_merge_results.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.bpe_free_result.argtypes = [ctypes.POINTER(_BatchResult)]
        lib.bfd_build_plan.restype = ctypes.c_int
        lib.bfd_build_plan.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(BfdPlanResult),
        ]
        lib.bfd_gather_column.restype = ctypes.c_int
        lib.bfd_gather_column.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.bfd_free_plan.argtypes = [ctypes.POINTER(BfdPlanResult)]
        _lib_state["lib"] = lib
        return lib


def _bmp_category_table() -> np.ndarray:
    """Build the 64 KB BMP Unicode category + NFC-safety lookup table once per process."""
    cached = _bmp_table_cache.get("bmp")
    if cached is not None:
        return cached
    arr = np.zeros(65536, dtype=np.uint8)
    cat_map = {"Ll": 1, "Lu": 2, "Lt": 2, "Lm": 3, "Lo": 3}
    for cp in range(65536):
        ch = chr(cp)
        if cp == 0x0A or cp == 0x0D:
            code = 7
        elif ch.isspace():
            code = 6
        else:
            cat = unicodedata.category(ch)
            if cat in cat_map:
                code = cat_map[cat]
            elif cat[0] == "M":
                code = 4
            elif cat[0] == "N":
                code = 5
            else:
                code = 0
        if cp >= 0x80 and (
            unicodedata.combining(ch) != 0 or (0x1100 <= cp <= 0x11FF) or unicodedata.normalize("NFC", ch) != ch
        ):
            code |= 0x10
        arr[cp] = code
    _bmp_table_cache["bmp"] = arr
    return arr


def _bytelevel_unicode_map() -> dict[int, str]:
    """GPT-2 / HF ByteLevel byte-to-unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def _parse_normalizer(norm: dict[str, Any] | None) -> tuple[bool, int, bool]:
    """Return ``(supported, flags, has_replace_space)`` from a serialized HF normalizer."""
    if norm is None:
        return True, 0, False
    items = norm.get("normalizers", []) if norm.get("type") == "Sequence" else [norm]
    flags = 0
    has_replace_space = False
    for item in items:
        ntype = item.get("type")
        if ntype == "NFC":
            flags |= _FLAG_NFC_CHECK
        elif ntype == "Replace" and item.get("pattern", {}).get("String") == " " and item.get("content") == "▁":
            flags |= _FLAG_SP_REPLACE_SPACE
            has_replace_space = True
        elif ntype == "Prepend" and item.get("prepend") == "▁":
            flags |= _FLAG_SP_PREPEND_ALWAYS
        else:
            return False, 0, False
    return True, flags, has_replace_space


def _match_split_pattern(pattern: str) -> tuple[int, int] | None:
    """Classify a Split Regex pattern into ``(mode, flags)`` or None if unrecognized."""
    if pattern in _CL100K_PATTERNS_3:
        return _MODE_CL100K, 0
    if pattern in _CL100K_PATTERNS_1:
        return _MODE_CL100K, _FLAG_DIGIT_LIMIT_1
    match = _O200K_CONTRACT_RE.match(pattern)
    if match is not None:
        flags = 0
        if match.group("nlim") is None:
            flags |= _FLAG_DIGIT_LIMIT_1
        if match.group("slash") is not None:
            flags |= _FLAG_PUNCT_SLASH
        if match.group("c1") is not None and match.group("c2") is not None:
            flags |= _FLAG_O200K_CONTRACTIONS
        elif match.group("c1") is not None or match.group("c2") is not None:
            return None
        return _MODE_O200K, flags
    return None


def _parse_pretokenizer(pretok: dict[str, Any] | None, norm_flags: int, norm_replace: bool) -> tuple[int, int] | None:
    """Classify HF pre-tokenizer config into ``(mode, flags)`` or None if unsupported."""
    if pretok is None:
        return (_MODE_METASPACE, norm_flags) if norm_replace else None
    items = pretok.get("pretokenizers", []) if pretok.get("type") == "Sequence" else [pretok]
    if (
        norm_replace
        and norm_flags == _FLAG_SP_REPLACE_SPACE
        and len(items) == 1
        and items[0].get("type") == "Split"
        and items[0].get("pattern", {}).get("String") == " "
        and items[0].get("behavior") == "MergedWithPrevious"
        and not items[0].get("invert", False)
    ):
        # This delimiter is absent after normalization. Splitting on its replacement would change the merges.
        return _MODE_METASPACE, norm_flags | _FLAG_SP_UNSPLIT
    if len(items) == 1 and items[0].get("type") == "ByteLevel":
        if items[0].get("add_prefix_space", False) or norm_replace:
            return None
        return (_MODE_GPT2, norm_flags) if items[0].get("use_regex", True) else None

    if (
        len(items) == 2
        and items[0].get("type") == "Split"
        and items[1].get("type") == "ByteLevel"
        and not items[1].get("add_prefix_space", False)
        and not items[1].get("use_regex", False)
        and items[0].get("behavior") == "Isolated"
        and not items[0].get("invert", False)
        and not norm_replace
    ):
        regex = items[0].get("pattern", {}).get("Regex")
        if isinstance(regex, str):
            matched = _match_split_pattern(regex)
            if matched is not None:
                return matched[0], matched[1] | norm_flags
        return None

    flags = norm_flags
    saw_metaspace = norm_replace
    for item in items:
        ptype = item.get("type")
        if ptype == "Metaspace":
            if item.get("replacement", "▁") != "▁":
                return None
            scheme = item.get("prepend_scheme", "always")
            if scheme in ("always", "first"):
                flags |= _FLAG_SP_PREPEND_NO_LEAD
            elif scheme != "never":
                return None
            flags |= _FLAG_SP_REPLACE_SPACE
            if item.get("split", True):
                flags |= _FLAG_SP_SPLIT
            saw_metaspace = True
        elif (
            ptype == "Split"
            and item.get("pattern", {}).get("String") == "▁"
            and item.get("behavior") == "MergedWithNext"
            and not item.get("invert", False)
        ):
            flags |= _FLAG_SP_SPLIT
            saw_metaspace = True
        elif ptype == "Digits" and item.get("individual_digits", False):
            flags |= _FLAG_SP_DIGITS
        else:
            return None
    return (_MODE_METASPACE, flags) if saw_metaspace else None


def _compile_model(tokenizer: Any) -> _CompiledBpeModel | None:
    """Build and cache a native C11 BPE model for ``tokenizer``, or None when unsupported."""
    if type(tokenizer) is GigatokenTokenizerProxy:
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    try:
        raw_state = backend.to_str()
    except Exception:
        return None
    cache_key = hashlib.md5(raw_state.encode("utf-8")).hexdigest()
    with _lib_lock:
        if cache_key in _model_cache:
            return _model_cache[cache_key]

    try:
        state = json.loads(raw_state)
    except Exception:
        _model_cache[cache_key] = None
        return None

    mc = state.get("model") or {}
    if (
        mc.get("type") != "BPE"
        or mc.get("continuing_subword_prefix") not in (None, "")
        or mc.get("end_of_word_suffix") not in (None, "")
        or mc.get("dropout") not in (None, 0, 0.0)
    ):
        _model_cache[cache_key] = None
        return None

    norm_ok, norm_flags, norm_replace = _parse_normalizer(state.get("normalizer"))
    if not norm_ok:
        _model_cache[cache_key] = None
        return None
    parsed = _parse_pretokenizer(state.get("pre_tokenizer"), norm_flags, norm_replace)
    if parsed is None:
        _model_cache[cache_key] = None
        return None
    mode, flags = parsed
    if mc.get("ignore_merges"):
        if mode == _MODE_METASPACE:
            _model_cache[cache_key] = None
            return None
        flags |= _FLAG_WHOLE_PIECE_VOCAB
    if flags & _FLAG_SP_UNSPLIT and any(token.get("normalized", False) for token in state.get("added_tokens", ())):
        _model_cache[cache_key] = None
        return None

    lib = load_native_library()
    if lib is None:
        with _lib_lock:
            _model_cache[cache_key] = None
        return None

    vocab: dict[str, int] = mc.get("vocab") or {}
    merges_raw = mc.get("merges") or []
    m_left = np.empty(len(merges_raw), dtype=np.uint32)
    m_right = np.empty(len(merges_raw), dtype=np.uint32)
    m_merged = np.empty(len(merges_raw), dtype=np.uint32)
    n_merges = 0
    for pair in merges_raw:
        if isinstance(pair, str):
            a, b = pair.split(" ", 1)
        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = pair[0], pair[1]
        else:
            continue
        ia, ib, im = vocab.get(a), vocab.get(b), vocab.get(a + b)
        if ia is not None and ib is not None and im is not None:
            m_left[n_merges] = ia
            m_right[n_merges] = ib
            m_merged[n_merges] = im
            n_merges += 1

    byte_to_id = np.full(256, -1, dtype=np.int32)
    byte_fallback = np.full(256, -1, dtype=np.int32)
    ascii_sym = np.full(128, -1, dtype=np.int32)
    metaspace_sym_id = -1
    sym_chunks: list[bytes] = []
    sym_offs: list[int] = []
    sym_lens: list[int] = []
    sym_ids: list[int] = []

    if mode != _MODE_METASPACE:
        alphabet = _bytelevel_unicode_map()
        for b, ch in alphabet.items():
            vid = vocab.get(ch)
            if vid is not None:
                byte_to_id[b] = vid
        if flags & _FLAG_WHOLE_PIECE_VOCAB:
            if (byte_to_id < 0).any():
                _model_cache[cache_key] = None
                return None
            byte_values = {ch: b for b, ch in alphabet.items()}
            offset = 0
            for token, vid in vocab.items():
                try:
                    bs = bytes(byte_values[char] for char in token)
                except KeyError:
                    continue
                if not bs:
                    continue
                if len(bs) > 65535:
                    _model_cache[cache_key] = None
                    return None
                sym_chunks.append(bs)
                sym_offs.append(offset)
                sym_lens.append(len(bs))
                sym_ids.append(vid)
                offset += len(bs)
    else:
        if mc.get("byte_fallback"):
            for b in range(256):
                vid = vocab.get(f"<0x{b:02X}>")
                if vid is not None:
                    byte_fallback[b] = vid
        if mc.get("fuse_unk") and (byte_fallback < 0).any():
            _model_cache[cache_key] = None
            return None
        aoff = 0
        for s, vid in vocab.items():
            if len(s) == 1:
                cp = ord(s)
                if cp < 128:
                    ascii_sym[cp] = vid
                elif cp == 0x2581:
                    metaspace_sym_id = vid
                else:
                    bs = s.encode("utf-8")
                    sym_chunks.append(bs)
                    sym_offs.append(aoff)
                    sym_lens.append(len(bs))
                    sym_ids.append(vid)
                    aoff += len(bs)

    sym_bytes = b"".join(sym_chunks)
    sym_arena = np.frombuffer(sym_bytes, dtype=np.uint8) if sym_bytes else np.zeros(1, dtype=np.uint8)
    sym_o = np.array(sym_offs, dtype=np.uint32)
    sym_l = np.array(sym_lens, dtype=np.uint16)
    sym_i = np.array(sym_ids, dtype=np.int32)

    # Plain added tokens (lstrip/rstrip/single_word/normalized all False) are matched & emitted inline in C11;
    # complex ones carry id=-1 so any matching document delegates to HF. Sorted by descending byte length.
    spec_entries: dict[bytes, int] = {}
    for ad in state.get("added_tokens", []):
        content = ad.get("content", "")
        if not content:
            continue
        is_plain = not (
            ad.get("lstrip", False)
            or ad.get("rstrip", False)
            or ad.get("single_word", False)
            or ad.get("normalized", False)
        )
        aid = int(ad["id"]) if is_plain and "id" in ad else -1
        bs = content.encode("utf-8")
        if len(bs) <= 65535:
            prev = spec_entries.get(bs)
            spec_entries[bs] = -1 if (prev is not None and prev != aid) else aid
        if mode == _MODE_METASPACE and "▁" in content:
            alt = content.replace("▁", " ").encode("utf-8")
            if alt and len(alt) <= 65535:
                spec_entries[alt] = -1

    sorted_specs = sorted(spec_entries.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    spec_chunks: list[bytes] = []
    spec_offs: list[int] = []
    spec_lens: list[int] = []
    spec_ids: list[int] = []
    soff = 0
    for bs, sid in sorted_specs:
        spec_chunks.append(bs)
        spec_offs.append(soff)
        spec_lens.append(len(bs))
        spec_ids.append(sid)
        soff += len(bs)

    spec_bytes = b"".join(spec_chunks)
    spec_arena = np.frombuffer(spec_bytes, dtype=np.uint8) if spec_bytes else np.zeros(1, dtype=np.uint8)
    spec_o = np.array(spec_offs, dtype=np.uint32)
    spec_l = np.array(spec_lens, dtype=np.uint16)
    spec_i = np.array(spec_ids, dtype=np.int32)

    unk_tok = mc.get("unk_token")
    unk_id = vocab.get(unk_tok, -1) if unk_tok else -1
    bmp_cat = _bmp_category_table()

    ptr = lib.bpe_create(
        m_left.ctypes.data,
        m_right.ctypes.data,
        m_merged.ctypes.data,
        n_merges,
        byte_to_id.ctypes.data,
        byte_fallback.ctypes.data,
        ascii_sym.ctypes.data,
        metaspace_sym_id,
        sym_arena.ctypes.data,
        len(sym_bytes),
        sym_o.ctypes.data if len(sym_o) else 0,
        sym_l.ctypes.data if len(sym_l) else 0,
        sym_i.ctypes.data if len(sym_i) else 0,
        len(sym_i),
        unk_id,
        mode,
        flags,
        spec_arena.ctypes.data,
        len(spec_bytes),
        spec_o.ctypes.data if len(spec_o) else 0,
        spec_l.ctypes.data if len(spec_l) else 0,
        spec_i.ctypes.data if len(spec_i) else 0,
        len(spec_l),
        bmp_cat.ctypes.data,
    )
    if not ptr:
        _model_cache[cache_key] = None
        return None

    compiled = _CompiledBpeModel(lib, ptr, mode, flags)
    probes = list(_SELF_CHECK_PROBES)
    specials = [t for t in getattr(tokenizer, "all_special_tokens", ()) if isinstance(t, str) and t]
    if specials:
        probes.append(" hello ".join(specials[:4]) + " world")
    if not _verify_bit_identity(compiled, tokenizer, probes):
        with _lib_lock:
            _model_cache[cache_key] = None
        return None
    with _lib_lock:
        _model_cache[cache_key] = compiled
    return compiled


def _encode_arrow_array(
    model: _CompiledBpeModel,
    col: pa.Array,
    tokenizer: Any,
    *,
    eos_id: int | None,
    max_len: int,
    num_threads: int,
) -> tuple[np.ndarray, pa.Array, int]:
    """Run native C11 encoding + fallback over one contiguous Arrow string array.
    Returns ``(out_offsets_i64, flat_ids_pa_int32, kept_rows)`` with zero-copy buffer handoff when no fallback runs."""
    n_rows = len(col)
    if n_rows == 0:
        return np.zeros(1, dtype=np.int64), pa.array([], type=pa.int32()), 0

    bufs = col.buffers()
    if pa.types.is_large_string(col.type):
        raw_offs = np.frombuffer(bufs[1], dtype=np.int64, count=col.offset + n_rows + 1)
        offs = np.ascontiguousarray(raw_offs[col.offset : col.offset + n_rows + 1], dtype=np.int64)
    else:
        raw_offs = np.frombuffer(bufs[1], dtype=np.int32, count=col.offset + n_rows + 1)
        offs = np.ascontiguousarray(raw_offs[col.offset : col.offset + n_rows + 1], dtype=np.int64)

    str_data_addr = bufs[2].address if bufs[2] is not None else 0
    valid_addr = bufs[0].address if bufs[0] is not None else 0
    c_eos = -1 if eos_id is None else int(eos_id)

    res = _BatchResult()
    rc = model.lib.bpe_encode_arrow(
        model.ptr,
        str_data_addr,
        offs.ctypes.data,
        valid_addr,
        col.offset,
        n_rows,
        c_eos,
        int(max_len),
        int(num_threads),
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"native BPE encoding failed with status {rc}")

    transferred_flat = False
    try:
        row_lens = np.ctypeslib.as_array(res.row_lens, shape=(n_rows,)).copy()
        fb_idx = np.flatnonzero(row_lens == -1)
        if len(fb_idx) == 0:
            kept_lens = row_lens[row_lens > 0]
            out_offsets = np.empty(len(kept_lens) + 1, dtype=np.int64)
            out_offsets[0] = 0
            if len(kept_lens) > 0:
                np.cumsum(kept_lens, out=out_offsets[1:])
            total_ids = int(res.total_ids)
            if total_ids > 0:
                raw_ptr = ctypes.cast(res.flat_ids, ctypes.c_void_p).value
                owner = _OwnedCBuffer(model.lib.bpe_free_ptr, raw_ptr)
                res.flat_ids = None
                transferred_flat = True
                fbuf = pa.foreign_buffer(raw_ptr, total_ids * 4, base=owner)
                flat_pa = pa.Array.from_buffers(pa.int32(), total_ids, [None, fbuf])
            else:
                flat_pa = pa.array([], type=pa.int32())
            return out_offsets, flat_pa, len(kept_lens)

        fb_texts = [col[int(i)].as_py() for i in fb_idx]
        fb_lens, fb_flat = _encode_fallback_texts(tokenizer, fb_texts, eos_id=eos_id, max_len=max_len)
        c_kept = int(np.count_nonzero(row_lens > 0))
        fb_kept = int(np.count_nonzero(fb_lens > 0))
        kept_rows = c_kept + fb_kept
        total_out = int(res.total_ids) + int(len(fb_flat))
        out_offsets = np.empty(kept_rows + 1, dtype=np.int64)
        out_flat = np.empty(total_out, dtype=np.int32)
        model.lib.bpe_merge_results(
            row_lens.ctypes.data,
            n_rows,
            res.flat_ids,
            fb_lens.ctypes.data,
            fb_flat.ctypes.data if len(fb_flat) else 0,
            out_flat.ctypes.data if total_out else 0,
            out_offsets.ctypes.data,
        )
        return out_offsets, pa.array(out_flat, type=pa.int32()), kept_rows
    finally:
        if transferred_flat:
            model.lib.bpe_free_ptr(ctypes.cast(res.row_lens, ctypes.c_void_p).value)
        else:
            model.lib.bpe_free_result(ctypes.byref(res))


def _encode_fallback_texts(
    tokenizer: Any,
    texts: list[str],
    *,
    eos_id: int | None,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode rare fallback documents via HF fast tokenizer's native Rayon batch encoder."""
    add_eos = eos_id is not None
    cap = (max_len - 1 if add_eos else max_len) if max_len > 0 else 0
    backend = tokenizer.backend_tokenizer
    backend.no_padding()
    backend.no_truncation()
    encs = backend.encode_batch_fast(texts, add_special_tokens=False)
    encoded: list[list[int]] = []
    for enc in encs:
        ids = enc.ids
        if max_len > 0 and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids = [*ids, eos_id]
        encoded.append(ids)

    lens = np.array([len(ids) for ids in encoded], dtype=np.int32)
    total = int(lens.sum())
    flat = np.empty(total, dtype=np.int32)
    pos = 0
    for ids in encoded:
        n = len(ids)
        if n > 0:
            flat[pos : pos + n] = ids
            pos += n
    return lens, flat


def _verify_bit_identity(model: _CompiledBpeModel, tokenizer: Any, probes: tuple[str, ...] | list[str]) -> bool:
    """Verify exact token-for-token equality between native C11 and HF tokenizer on ``probes``."""
    non_empty = [t for t in probes if isinstance(t, str) and t]
    if not non_empty:
        return True
    arr = pa.array(non_empty, type=pa.large_string())
    try:
        offsets, vals_pa, kept = _encode_arrow_array(model, arr, tokenizer, eos_id=None, max_len=0, num_threads=1)
    except Exception:
        return False
    if kept != len(non_empty):
        return False
    vals = vals_pa.to_numpy(zero_copy_only=False)
    for i, text in enumerate(non_empty):
        expected = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        actual = vals[int(offsets[i]) : int(offsets[i + 1])].tolist()
        if actual != expected:
            logger.debug("Native BPE probe mismatch on %r; falling back to HF.", text[:40])
            return False
    return True


def _sample_corpus_probes(col: pa.Array, count: int = 16) -> list[str]:
    """Strided sample of non-empty documents from ``col`` for quick startup parity verification."""
    n = len(col)
    if n == 0:
        return []
    step = max(1, n // count)
    probes: list[str] = []
    for idx in range(0, n, step):
        val = col[idx].as_py()
        if isinstance(val, str) and val:
            probes.append(val[:2048])
            if len(probes) >= count:
                break
    return probes


def is_native_bpe_supported(tokenizer: Any) -> bool:
    """Whether ``tokenizer`` is supported and self-check verified by the native C11 BPE engine."""
    return _compile_model(tokenizer) is not None


def tokenize_text_dataset_native(
    dataset: Dataset,
    tokenizer: Any,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    num_proc: int,
    include_attention_mask: bool = True,
) -> tuple[Dataset, int] | None:
    """Fast path for raw-text ``tokenize_dataset``: returns ``(filtered_dataset, original_len)`` or ``None`` to fall
    back to Halo's standard coordinated map+filter path."""
    if text_field not in dataset.column_names or (truncate and not 0 < max_length < (1 << 31)):
        return None
    model = _compile_model(tokenizer)
    if model is None:
        return None

    col_chunked = dataset.data.column(text_field)
    if not (pa.types.is_string(col_chunked.type) or pa.types.is_large_string(col_chunked.type)):
        return None
    col = col_chunked.combine_chunks()
    original_len = len(col)

    if not _verify_bit_identity(model, tokenizer, _sample_corpus_probes(col, count=16)):
        logger.warning("Native BPE corpus parity check failed; falling back to HF tokenizer.")
        return None

    eos_id = tokenizer.eos_token_id if append_eos else None
    max_len = max_length if truncate else 0
    offsets, ids_vals, _kept_rows = _encode_arrow_array(
        model,
        col,
        tokenizer,
        eos_id=eos_id,
        max_len=max_len,
        num_threads=max(1, int(num_proc)),
    )

    total_tokens = int(offsets[-1]) if len(offsets) else 0
    use_list32 = total_tokens < (1 << 31) - 1
    offs_pa = (
        pa.array(offsets.astype(np.int32, copy=False), type=pa.int32())
        if use_list32
        else pa.array(offsets, type=pa.int64())
    )
    list_cls = pa.ListArray if use_list32 else pa.LargeListArray
    ids_arr = list_cls.from_arrays(offs_pa, ids_vals)

    if include_attention_mask:
        mask_vals = pa.array(np.ones(total_tokens, dtype=np.int8), type=pa.int8())
        mask_arr = list_cls.from_arrays(offs_pa, mask_vals)
        table = pa.Table.from_arrays([ids_arr, mask_arr], names=["input_ids", "attention_mask"])
    else:
        table = pa.Table.from_arrays([ids_arr], names=["input_ids"])
    return Dataset(InMemoryTable(table)), original_len
