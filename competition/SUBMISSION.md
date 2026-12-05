# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: Modal
- Team lead: @1-ARIjitS
- Intended public submission branch: `work`

## What changed and why

Halo prepares contiguous raw text with a native BPE encoder when the tokenizer is supported. A native packer operates
on Arrow buffers with the same groups and document boundaries as TRL. Workers write independent output shards
concurrently.

## Result

The whole pinned sample ran at 3,788.7 rows/s on the base and 17,379.2 rows/s on the candidate (4.5871×).
On an H100 host, Halo pinned 16 CPU workers and took the median of three cold launches per side. Median
whole-launch time fell from 42.1 seconds to 21.1 seconds. Input, output digest, cold-launch, and whole-launch checks passed.
All 16 reference comparisons passed. Qwen3 tokenization also improved; the other 14 workloads stayed within the kit's noise bands.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

The command took 1.12 minutes from an empty cache on the candidate. Clean base and candidate checkouts emitted the
same packed-data digest.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The result covers offline preparation of raw text on the pinned CPU row. It does not measure GPU training step time.
The focused CPU tests and two-rank packing probe passed. The full port-dependent CPU suite could not complete on Modal.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @1-ARIjitS, 2026-12-05
