# KV Cache Compression Report

> **Main finding:** Adaptive-rank SVD shrinks BERT's key and value matrices 1.57× while keeping attention-output error under 10% in every layer (5% average).
> INT4 shrinks them 7.53× from float32, but average error rises to 22% and reaches 60% in one layer.

## Summary

| Method | Total size | Bytes/token | Compression | Avg. error | Worst layer |
|---|---:|---:|---:|---:|---:|
| Full (float32) | 13,104.0 KB | 73,728.0 | 1.00× | n/a | n/a |
| SVD | 8,336.2 KB | 46,902.9 | 1.57× | 5.02% | 9.93% |
| INT4 | 1,740.4 KB | 9,792.0 | 7.53× | 21.73% | 60.35% |
| SVD + INT4 | 1,107.2 KB | 6,229.3 | 11.84× | Not measured | Not measured |

**Error** is the relative change in attention output, `‖Δattn‖ / ‖attn‖₂`.

## Setup

| | |
|---|---|
| **Model** | `bert-base-uncased`: 12 layers, 12 heads, head dimension 64 |
| **Measured on** | Attention head 0 in each layer; sizes scaled to all 12 heads |
| **Input** | 182 tokens: "the quick brown fox…" repeated 20 times |
| **Baseline** | float32, 4 bytes per element |

## Results by layer

| Layer | SVD rank | SVD compression | SVD error | INT4 error |
|---:|---:|---:|---:|---:|
| 0 | 8 | 5.92× | 9.93% | 9.23% |
| 1 | 16 | 2.96× | 2.56% | 7.28% |
| 2 | 32 | 1.48× | 4.45% | 16.82% |
| 3 | 16 | 2.96× | 5.65% | 7.29% |
| 4 | 16 | 2.96× | 4.87% | 7.87% |
| 5 | 32 | 1.48× | 6.68% | 29.94% |
| 6 | 32 | 1.48× | 5.36% | 21.43% |
| 7 | 32 | 1.48× | 7.55% | 36.78% |
| 8 | 64 | 0.74× | 0.00% | **60.35%** |
| 9 | 16 | 2.96× | 9.20% | 8.88% |
| 10 | 32 | 1.48× | 3.93% | 9.90% |
| 11 | 64 | 0.74× | 0.00% | 44.97% |

Layers 8 and 11 needed full rank to stay under the 10% limit, so SVD makes them larger, not smaller. They are also the two layers INT4 damages most.

## Method

**SVD.** Each layer uses the smallest rank `r` from {1, 2, 4, 8, 16, 32, 64} that keeps error under 10%. With sequence length `s = 182` and head dimension `d = 64`:

```
Compression = (s × d) / (r × (s + d)) = 11,648 / (246 × r)
```

SVD only saves space when `r` is 47 or lower.

**INT4.** Symmetric 4-bit quantization. Storage assumes one float32 scale per 128 values:

```
Bytes per value = 0.5 + 4/128 = 0.5312
Compression     = 4 / 0.5312  = 7.53×
```

**SVD + INT4.** The 11.84× figure multiplies the two ratios. The methods were not run together.

## Estimated cost and capacity

These are projections from the sizes above, not measurements.

**KV read cost per 1B tokens**, assuming memory bandwidth is the only limit:

| GPU | Bandwidth | Price/hr | Full | SVD | INT4 | SVD + INT4 |
|---|---:|---:|---:|---:|---:|---:|
| H100 SXM5 | 3.35 TB/s | $3.00 | $0.0183 | $0.0117 | $0.0024 | $0.0015 |
| A100 SXM4 | 2.00 TB/s | $2.00 | $0.0205 | $0.0130 | $0.0027 | $0.0017 |
| A10G | 0.60 TB/s | $0.75 | $0.0256 | $0.0163 | $0.0034 | $0.0022 |

**Sequences that fit in 40 GB** (half of an 80 GB H100), at 182 tokens each:

| Method | Sequences | vs. full |
|---|---:|---:|
| Full | 2,980 | 1.0× |
| SVD | 4,685 | 1.6× |
| INT4 | 22,444 | 7.5× |
| SVD + INT4 | 35,281 | 11.8× |

## Limits

- BERT is an encoder and does not keep a KV cache during generation. This tests the compression math, not a working cache.
- The input is one repeated sentence, which may compress more easily than natural text.
- Effects on task accuracy were not measured.

## Carbon footprint

One full run emitted an estimated 3.84 mg CO₂eq (CodeCarbon).
