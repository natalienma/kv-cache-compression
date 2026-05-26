========================================================================
  KV CACHE COMPRESSION — INFERENCE ECONOMICS REPORT
========================================================================

  Model   :  bert-base-uncased
  Config  :  12 layers · 12 heads · head_dim = 64
  Seq len :  182 tokens  (benchmark: "the quick brown fox…" × 20)
  Dtype   :  float32  (4 bytes / element)

========================================================================
  1.  SVD COMPRESSION  (adaptive rank, error threshold ≤ 10 %)
========================================================================

  Storage formulas (one head, rank r, s = seq_len = 182, d = 64):

      Full KV  =  2 × s × d × 4  bytes
               =  2 × 182 × 64 × 4  =  93,184 bytes

      SVD-r KV  =  2 × r × (s + d) × 4  bytes          (S absorbed into U)
                =  1968·r  bytes

      Ratio  =  (s × d) / (r × (s + d))
             =  11648 / (r × 246)

      Memory saved per head  =  2 × 4 × (s·d − r·(s+d))
                              =  93184  −  1968·r  bytes

  Layer  Rank r   Full (KB)   SVD (KB)   Ratio   Attn error              Formula check
      0       8      1092.0      185.2    5.9×       9.93%  (182×64) / (8×246) = 5.92×
      1      16      1092.0      370.5    2.9×       2.56%  (182×64) / (16×246) = 2.96×
      2      32      1092.0      741.0    1.5×       4.45%  (182×64) / (32×246) = 1.48×
      3      16      1092.0      370.5    2.9×       5.65%  (182×64) / (16×246) = 2.96×
      4      16      1092.0      370.5    2.9×       4.87%  (182×64) / (16×246) = 2.96×
      5      32      1092.0      741.0    1.5×       6.68%  (182×64) / (32×246) = 1.48×
      6      32      1092.0      741.0    1.5×       5.36%  (182×64) / (32×246) = 1.48×
      7      32      1092.0      741.0    1.5×       7.55%  (182×64) / (32×246) = 1.48×
      8      64      1092.0     1482.0    0.7×       0.00%  (182×64) / (64×246) = 0.74×
      9      16      1092.0      370.5    2.9×       9.20%  (182×64) / (16×246) = 2.96×
     10      32      1092.0      741.0    1.5×       3.93%  (182×64) / (32×246) = 1.48×
     11      64      1092.0     1482.0    0.7×       0.00%  (182×64) / (64×246) = 0.74×

  Totals (all 12 layers · all 12 heads):
    Full KV   :  13,104.0 KB   →  73,728.0 bytes / token
    SVD KV    :  8,336.2 KB   →  46,902.9 bytes / token
    Ratio     :  1.57×
    Reduction :  26,825.1 bytes / token  (36.4 %)
    Avg error :  5.02 %  (relative ‖Δattn‖ / ‖attn‖₂)

  Cost per 1 B tokens — SVD vs. full  (memory-bandwidth model):
             GPU   BW (TB/s)   $/hr   Full $/1B      SVD $/1B   Saved $/1B   Saving %
       H100 SXM5        3.35  $3.00  $   0.0183  $     0.0117  $    0.0067      36.4%
       A100 SXM4        2.00  $2.00  $   0.0205  $     0.0130  $    0.0075      36.4%
            A10G        0.60  $0.75  $   0.0256  $     0.0163  $    0.0093      36.4%

========================================================================
  2.  INT4 QUANTIZATION  (symmetric, tensor-wise, group_size = 128)
========================================================================

  Storage formulas:

      float32  :  4.0000  bytes / element

      int4     :  0.5000  bytes / element  (4 bits, packed 2-per-byte)
                + 4 / 128   bytes / element  (one float32 scale per group)
               =  0.5312  effective bytes / element

      Ratio    =  4 / 0.5312  =  7.53×

  Error by layer (relative ‖Δattn‖ / ‖attn‖₂):

  Layer    INT4 error    SVD error
      0        9.23%       9.93%
      1        7.28%       2.56%
      2       16.82%       4.45%
      3        7.29%       5.65%
      4        7.87%       4.87%
      5       29.94%       6.68%
      6       21.43%       5.36%
      7       36.78%       7.55%
      8       60.35%       0.00%
      9        8.88%       9.20%
     10        9.90%       3.93%
     11       44.97%       0.00%

  Totals:
    Full KV   :  13,104.0 KB   →  73,728.0 bytes / token
    INT4 KV   :  1,740.4 KB   →  9,792.0 bytes / token
    Ratio     :  7.53×
    Reduction :  63,936.0 bytes / token  (86.7 %)
    Avg error :  21.73 %  (relative)

  Cost per 1 B tokens — INT4 vs. full  (memory-bandwidth model):
             GPU   BW (TB/s)   $/hr   Full $/1B     INT4 $/1B   Saved $/1B   Saving %
       H100 SXM5        3.35  $3.00  $   0.0183  $     0.0024  $    0.0159      86.7%
       A100 SXM4        2.00  $2.00  $   0.0205  $     0.0027  $    0.0178      86.7%
            A10G        0.60  $0.75  $   0.0256  $     0.0034  $    0.0222      86.7%

========================================================================
  3.  COMBINED: SVD + INT4
========================================================================

  Stack SVD (reduce rank) then INT4 (quantize the low-rank factors):

      ratio_combined  =  ratio_svd × ratio_int4
                      =  1.57 × 7.53  =  11.84×

  Summary:

              Method    Total KV   Bytes/token    Ratio   Avg error
     Full (baseline)   13104.0KB     73728.0 B    1.00×           —
            SVD only    8336.2KB     46902.9 B    1.57×       5.02%
           INT4 only    1740.4KB      9792.0 B    7.53×      21.73%
          SVD + INT4    1107.2KB      6229.3 B   11.84×  SVD 5.02% + INT4 21.73%

  Cost per 1 B tokens — memory-bandwidth model:
  (cost = bytes/token × price_per_hr / (bandwidth × 3600))

             GPU   BW (TB/s)   $/hr   Full $/1B    SVD $/1B   INT4 $/1B   Comb $/1B      Max saving
       H100 SXM5        3.35  $3.00  $   0.0183  $   0.0117  $   0.0024  $   0.0015  $   0.0168 (92%)
       A100 SXM4        2.00  $2.00  $   0.0205  $   0.0130  $   0.0027  $   0.0017  $   0.0187 (92%)
            A10G        0.60  $0.75  $   0.0256  $   0.0163  $   0.0034  $   0.0022  $   0.0234 (92%)

========================================================================
  4.  HBM KV-CACHE CAPACITY  (H100 SXM5, 80 GB)
========================================================================

  Assumption: 50 % of 80 GB HBM allocated to KV cache
  KV budget  :  40 GB

  Max concurrent sequences (seq_len = 182):

    Full         2,980 sequences  (1.0× baseline)
    SVD          4,685 sequences  (1.6× baseline)
    INT4        22,444 sequences  (7.5× baseline)
    SVD+INT4    35,281 sequences  (11.8× baseline)

========================================================================
  5.  CARBON FOOTPRINT  (CodeCarbon)
========================================================================

  Scope: model load + SVD experiment + INT4 experiment (single run)

    CO2-equivalent  :  0.0038 g CO2eq
                    =  3.84 μg CO2eq

  Note: CodeCarbon estimates grid carbon intensity from IP geolocation.
  For reproducibility, set CODECARBON_COUNTRY_ISO_CODE or
  CODECARBON_REGION env vars to pin a specific grid.

========================================================================