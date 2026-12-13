# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: sft-step-time
- Reference row: inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @aupc2061
- Branch of the public fork: codex/inkling-loop-submission
- Submission status: final review
- Writeup: https://huggingface.co/spaces/aupc2061/halo-inkling-loop

## What changed and why

Inkling Mini's later loop passes repeatedly prepare the same previous-pass states for each message read. The change reuses the concatenated and normalized states within a model forward and recomputes normalization separately for each read during backward. This reduces saved activations while retaining the separate gradient contributions.

## Result

One H200, Inkling-2-Mini attention LoRA, three repeats per side, seed 42. Throughput is median tokens/s/GPU. The reported geometric means cover the nine measured points only. The 32k baseline failed one capacity probe; the candidate was not tested.

| Point | Baseline | Candidate |
|---|---:|---:|
| seq 1k, batch 1 | 1074.0650764657007 | 988.0762600945108 |
| seq 1k, batch 16 | 2695.158653318399 | 2694.8907148246108 |
| seq 2k, batch 1 | 2084.699081828979 | 1981.7840234060384 |
| seq 2k, batch 8 | 2861.3812182440815 | 2862.426262855081 |
| seq 4k, batch 1 | 2660.9367164138794 | 2656.1888642535546 |
| seq 4k, batch 5 | 2903.78976147407 | 2902.7940689078796 |
| seq 8k, batch 1 | 2732.8236575979367 | 2733.7540533579063 |
| seq 8k, batch 2 | 2812.9272558544885 | 2812.814986550729 |
| seq 16k, batch 1 | 2611.9905108435946 | 2611.590706395964 |

The first new 4k batch-5 baseline repeat had no discarded warm-up. The reference data and loss checks passed at all nine points.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1 --root /tmp/halo-reference
```

The command completed from clean checkouts of base and candidate on one H200 in under three minutes per side with cached public data and model files; initial downloads were not timed.

## What it builds on

No third-party published optimization beyond Halo and its dependencies, as reported by the participant.

## Limits

The measured prototype covers single-H200 Mini LoRA. Candidate 32k and multi-GPU behavior have not been verified; no full reference-kit result block was produced for the combined partial runs. The 1k batch-1 point was slower. Focused CPU tests and Ruff passed; the full CPU conventions suite failed in Modal, including port-range and procfs environment errors.

## Acknowledgment

- Rules read and accepted by: @aupc2061, 2026-12-11
