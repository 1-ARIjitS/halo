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
- Branch of the public fork that holds the final code: `work`

## What changed and why

Halo prepares contiguous raw text with a native BPE encoder when the tokenizer is supported. A native packer operates
on Arrow buffers with the same groups and document boundaries as TRL. Workers write independent output shards
concurrently.

## Result

The whole pinned sample ran at 3,384.0 rows/s on the base and 15,236.9 rows/s on the candidate (4.5027×).
On an H100 host, Halo pinned 16 CPU workers and took the median of three cold launches per side. Median
whole-launch time fell from 48.1 seconds to 24.7 seconds. Input, output digest, cold-launch, and whole-launch checks passed.
All 16 reference comparisons passed with positive gains beyond each row's noise band. Qwen3 tokenization also improved; the other 14 workloads improved too.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

The command took 1.08 minutes from an empty cache on the candidate. Clean base and candidate checkouts emitted the
same packed-data digest.

## What it builds on

The native packer follows [Hugging Face TRL 1.14.2’s best-fit decreasing implementation](https://github.com/huggingface/trl/blob/v1.14.2/trl/data_utils.py), including its bin selection and tie order.

## Limits

The result covers offline preparation of raw text on the pinned CPU row. It does not measure GPU training step time.
The focused CPU tests and two-rank packing probe passed. The full port-dependent CPU suite could not complete on Modal.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @1-ARIjitS, 2026-12-05
