#!/usr/bin/env python3
"""
report.py  –  KV Cache Compression: Inference Economics Report
==============================================================
Prints a structured cost analysis for two KV-cache compression strategies
applied to bert-base-uncased, then (optionally) reports carbon footprint via
CodeCarbon.

Run from the kv-cache-compression/ directory:
    python report.py

Methodology
-----------
At small-to-medium batch sizes LLM inference is memory-bandwidth bound:
the KV cache must be read from HBM on every decode step.  Reducing KV-cache
bytes therefore reduces per-token latency and cost proportionally:

    latency_per_token  ∝  kv_bytes_read_per_token
    cost_per_token      =  kv_bytes_per_token
                           ÷ (bandwidth_bytes_per_s × 3600 / price_usd_per_hr)

--- SVD storage (adaptive rank r, seq_len s, head_dim d) ---

    Full KV (one head):   2 × s × d × B          B = bytes per element
    SVD-r  (one head):    2 × r × (s + d) × B     (U[:,  :r] and Vt[:r, :])
                                                    S absorbed into U

    Compression ratio  =  (s × d) / (r × (s + d))
    Memory saved       =  2B × (s × d  −  r × (s + d))

--- INT4 storage (symmetric, group_size = 128) ---

    float16  :  2.0000  bytes/element
    int4     :  0.5000  bytes/element  +  2 / group_size  scale overhead
               = 0.5000 + 0.0156 = 0.5156  effective bytes/element

    Ratio    ≈  2.0 / 0.5156  ≈  3.88×

--- Combined (SVD first, then INT4 on the low-rank factors) ---

    ratio_combined = ratio_svd × ratio_int4
"""

import sys
import numpy as np

# ── optional: CodeCarbon ───────────────────────────────────────────────────────
try:
    from codecarbon import EmissionsTracker
    _CODECARBON = True
except ImportError:
    _CODECARBON = False

# ── Hardware profiles (price = Lambda on-demand, May 2025) ────────────────────
GPU_PROFILES = {
    "H100 SXM5": {"bandwidth_tb_s": 3.35,  "price_usd_hr": 3.00},
    "A100 SXM4": {"bandwidth_tb_s": 2.00,  "price_usd_hr": 2.00},
    "A10G":      {"bandwidth_tb_s": 0.60,  "price_usd_hr": 0.75},
}
HBM_GB      = 80.0      # H100 SXM5 / A100 SXM4

# ── Model constants ───────────────────────────────────────────────────────────
NUM_LAYERS  = 12
NUM_HEADS   = 12
HEAD_DIM    = 64
BYTES_FP16  = 2

# INT4: 0.5 bytes/elem data + one float16 scale per group of 128 elements
INT4_GROUP  = 128
BYTES_INT4  = 0.5 + (BYTES_FP16 / INT4_GROUP)      # ≈ 0.5156 bytes/elem


# ── helpers ───────────────────────────────────────────────────────────────────

def cost_per_1b_tokens(bytes_per_token: float, gpu: str) -> float:
    """USD per 1 B tokens given KV-cache bytes/token and GPU type."""
    p   = GPU_PROFILES[gpu]
    bw  = p["bandwidth_tb_s"] * 1e12          # bytes / s
    usd_per_byte = p["price_usd_hr"] / (bw * 3600)
    return bytes_per_token * usd_per_byte * 1_000_000_000


def sep(char="=", n=72):
    return char * n


# ── main ──────────────────────────────────────────────────────────────────────

def run_report():
    # ── 0. optionally start carbon tracker ────────────────────────────────────
    tracker = None
    if _CODECARBON:
        tracker = EmissionsTracker(
            project_name="kv-cache-compression",
            log_level="error",
            save_to_file=False,
        )
        tracker.start()
    else:
        print("[note] codecarbon not installed – carbon section will be skipped.")
        print("       pip install codecarbon\n")

    # ── 1. load model + run experiments ───────────────────────────────────────
    print("Loading bert-base-uncased and extracting KV matrices …")
    from src.extract import extract_qkv
    from src.compress import compute_svd
    from src.evaluate_layer import compression_experiment, quantization_experiment

    outputs, Q_layers, K_layers, V_layers = extract_qkv()
    svd_K, svd_V = compute_svd(K_layers, V_layers)

    print("Running SVD compression experiment (adaptive rank, error ≤ 10%) …")
    adapted_rs, svd_errors, svd_mems, full_mems = compression_experiment(
        Q_layers, K_layers, V_layers, svd_K, svd_V, X=10
    )

    print("Running INT4 quantization experiment …")
    quant_errors = quantization_experiment(
        Q_layers, K_layers, V_layers, per_channel="tensor"
    )

    emissions_kg = tracker.stop() if tracker else None

    # ── 2. aggregate numbers ──────────────────────────────────────────────────
    seq_len  = K_layers[0].shape[0]       # tokens in the benchmark sequence
    d        = HEAD_DIM

    # Bytes per layer (one head); scale to all heads for full-model KV cache
    full_bytes_per_layer = np.array(full_mems, dtype=float) * NUM_HEADS
    svd_bytes_per_layer  = np.array(svd_mems,  dtype=float) * NUM_HEADS

    total_full  = float(full_bytes_per_layer.sum())
    total_svd   = float(svd_bytes_per_layer.sum())
    total_int4  = total_full * (BYTES_INT4 / BYTES_FP16)
    total_comb  = total_svd  * (BYTES_INT4 / BYTES_FP16)

    ratio_svd   = total_full / total_svd
    ratio_int4  = total_full / total_int4
    ratio_comb  = total_full / total_comb

    # Bytes per token = total KV bytes / number of tokens in sequence
    bpt_full  = total_full  / seq_len
    bpt_svd   = total_svd   / seq_len
    bpt_int4  = total_int4  / seq_len
    bpt_comb  = total_comb  / seq_len

    # ── 3. print report ───────────────────────────────────────────────────────
    print()
    print(sep())
    print("  KV CACHE COMPRESSION — INFERENCE ECONOMICS REPORT")
    print(sep())
    print(f"""
  Model   :  bert-base-uncased
  Config  :  {NUM_LAYERS} layers · {NUM_HEADS} heads · head_dim = {d}
  Seq len :  {seq_len} tokens  (benchmark: "the quick brown fox…" × 20)
  Dtype   :  float16  ({BYTES_FP16} bytes / element)
""")

    # ── Section 1 : SVD ───────────────────────────────────────────────────────
    print(sep())
    print("  1.  SVD COMPRESSION  (adaptive rank, error threshold ≤ 10 %)")
    print(sep())
    print(f"""
  Storage formulas (one head, rank r, s = seq_len = {seq_len}, d = {d}):

      Full KV  =  2 × s × d × {BYTES_FP16}  bytes
               =  2 × {seq_len} × {d} × {BYTES_FP16}  =  {2*seq_len*d*BYTES_FP16:,} bytes

      SVD-r KV  =  2 × r × (s + d) × {BYTES_FP16}  bytes          (S absorbed into U)
                =  {2*BYTES_FP16*(seq_len+d)}·r  bytes

      Ratio  =  (s × d) / (r × (s + d))
             =  {seq_len * d} / (r × {seq_len + d})

      Memory saved per head  =  2 × {BYTES_FP16} × (s·d − r·(s+d))
                              =  {2*BYTES_FP16*(seq_len*d)}  −  {2*BYTES_FP16*(seq_len+d)}·r  bytes
""")

    print(f"  {'Layer':>5}  {'Rank r':>6}  "
          f"{'Full (KB)':>10}  {'SVD (KB)':>9}  "
          f"{'Ratio':>6}  {'Attn error':>11}  {'Formula check':>25}")
    print(f"  {'-'*5}  {'-'*6}  {'-'*10}  {'-'*9}  {'-'*6}  {'-'*11}  {'-'*25}")
    for i in range(NUM_LAYERS):
        r       = adapted_rs[i]
        f_kb    = full_bytes_per_layer[i] / 1024
        s_kb    = svd_bytes_per_layer[i]  / 1024
        ratio_i = f_kb / s_kb
        err_i   = svd_errors[i]
        formula = f"({seq_len}×{d}) / ({r}×{seq_len+d}) = {seq_len*d/(r*(seq_len+d)):.2f}×"
        print(f"  {i:>5}  {r:>6}  "
              f"{f_kb:>10.1f}  {s_kb:>9.1f}  "
              f"{ratio_i:>5.1f}×  {err_i*100:>9.2f}%  {formula:>25}")

    pct_svd = (1 - bpt_svd / bpt_full) * 100
    print(f"""
  Totals (all {NUM_LAYERS} layers · all {NUM_HEADS} heads):
    Full KV   :  {total_full/1024:,.1f} KB   →  {bpt_full:,.1f} bytes / token
    SVD KV    :  {total_svd/1024:,.1f} KB   →  {bpt_svd:,.1f} bytes / token
    Ratio     :  {ratio_svd:.2f}×
    Reduction :  {bpt_full - bpt_svd:,.1f} bytes / token  ({pct_svd:.1f} %)
    Avg error :  {np.mean(svd_errors)*100:.2f} %  (relative ‖Δattn‖ / ‖attn‖₂)
""")

    _print_cost_table(bpt_full, bpt_svd, "SVD")

    # ── Section 2 : INT4 ──────────────────────────────────────────────────────
    print()
    print(sep())
    print("  2.  INT4 QUANTIZATION  (symmetric, tensor-wise, group_size = 128)")
    print(sep())
    print(f"""
  Storage formulas:

      float16  :  2.0000  bytes / element

      int4     :  0.5000  bytes / element  (4 bits, packed 2-per-byte)
                + {BYTES_FP16} / {INT4_GROUP}   bytes / element  (one float16 scale per group)
               =  {BYTES_INT4:.4f}  effective bytes / element

      Ratio    =  {BYTES_FP16} / {BYTES_INT4:.4f}  =  {ratio_int4:.2f}×

  Error by layer (relative ‖Δattn‖ / ‖attn‖₂):
""")

    print(f"  {'Layer':>5}  {'INT4 error':>12}  {'SVD error':>11}")
    print(f"  {'-'*5}  {'-'*12}  {'-'*11}")
    for i in range(NUM_LAYERS):
        print(f"  {i:>5}  {quant_errors[i]*100:>10.2f}%  {svd_errors[i]*100:>9.2f}%")

    pct_int4 = (1 - bpt_int4 / bpt_full) * 100
    print(f"""
  Totals:
    Full KV   :  {total_full/1024:,.1f} KB   →  {bpt_full:,.1f} bytes / token
    INT4 KV   :  {total_int4/1024:,.1f} KB   →  {bpt_int4:,.1f} bytes / token
    Ratio     :  {ratio_int4:.2f}×
    Reduction :  {bpt_full - bpt_int4:,.1f} bytes / token  ({pct_int4:.1f} %)
    Avg error :  {np.mean(quant_errors)*100:.2f} %  (relative)
""")

    _print_cost_table(bpt_full, bpt_int4, "INT4")

    # ── Section 3 : Combined ─────────────────────────────────────────────────
    print()
    print(sep())
    print("  3.  COMBINED: SVD + INT4")
    print(sep())
    print(f"""
  Stack SVD (reduce rank) then INT4 (quantize the low-rank factors):

      ratio_combined  =  ratio_svd × ratio_int4
                      =  {ratio_svd:.2f} × {ratio_int4:.2f}  =  {ratio_comb:.2f}×

  Summary:
""")

    rows = [
        ("Full (baseline)", total_full,  bpt_full,  1.0,        "—"),
        ("SVD only",        total_svd,   bpt_svd,   ratio_svd,  f"{np.mean(svd_errors)*100:.2f}%"),
        ("INT4 only",       total_int4,  bpt_int4,  ratio_int4, f"{np.mean(quant_errors)*100:.2f}%"),
        ("SVD + INT4",      total_comb,  bpt_comb,  ratio_comb, f"SVD {np.mean(svd_errors)*100:.2f}% + INT4 {np.mean(quant_errors)*100:.2f}%"),
    ]
    print(f"  {'Method':>18}  {'Total KV':>10}  {'Bytes/token':>12}  "
          f"{'Ratio':>7}  {'Avg error':>10}")
    print(f"  {'-'*18}  {'-'*10}  {'-'*12}  {'-'*7}  {'-'*10}")
    for name, total, bpt, ratio, err in rows:
        print(f"  {name:>18}  {total/1024:>8.1f}KB  "
              f"{bpt:>10.1f} B  {ratio:>6.2f}×  {err:>10}")

    print()
    print(f"  Cost per 1 B tokens — memory-bandwidth model:")
    print(f"  (cost = bytes/token × price_per_hr / (bandwidth × 3600))\n")
    print(f"  {'GPU':>14}  {'BW (TB/s)':>10}  {'$/hr':>5}  "
          f"{'Full $/1B':>10}  {'SVD $/1B':>10}  {'INT4 $/1B':>10}  {'Comb $/1B':>10}  {'Max saving':>14}")
    print(f"  {'-'*14}  {'-'*10}  {'-'*5}  "
          f"{'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*14}")
    for gpu, p in GPU_PROFILES.items():
        c_full = cost_per_1b_tokens(bpt_full, gpu)
        c_svd  = cost_per_1b_tokens(bpt_svd,  gpu)
        c_int4 = cost_per_1b_tokens(bpt_int4, gpu)
        c_comb = cost_per_1b_tokens(bpt_comb, gpu)
        print(f"  {gpu:>14}  {p['bandwidth_tb_s']:>10.2f}  ${p['price_usd_hr']:>4.2f}  "
              f"${c_full:>9.4f}  ${c_svd:>9.4f}  ${c_int4:>9.4f}  ${c_comb:>9.4f}  "
              f"${c_full - c_comb:>9.4f} ({(1-c_comb/c_full)*100:.0f}%)")

    # ── Section 4 : HBM capacity ──────────────────────────────────────────────
    print()
    print(sep())
    print("  4.  HBM KV-CACHE CAPACITY  (H100 SXM5, 80 GB)")
    print(sep())
    kv_budget = HBM_GB * 1e9 * 0.50   # 50 % reserved for weights + activations
    print(f"""
  Assumption: 50 % of {HBM_GB:.0f} GB HBM allocated to KV cache
  KV budget  :  {kv_budget/1e9:.0f} GB

  Max concurrent sequences (seq_len = {seq_len}):
""")
    for name, total in [
        ("Full",     total_full),
        ("SVD",      total_svd),
        ("INT4",     total_int4),
        ("SVD+INT4", total_comb),
    ]:
        n = int(kv_budget / total)
        mult = n / int(kv_budget / total_full)
        print(f"    {name:<10}  {n:>6,} sequences  ({mult:.1f}× baseline)")

    # ── Section 5 : Carbon ───────────────────────────────────────────────────
    print()
    print(sep())
    print("  5.  CARBON FOOTPRINT  (CodeCarbon)")
    print(sep())
    if emissions_kg is not None:
        print(f"""
  Scope: model load + SVD experiment + INT4 experiment (single run)

    CO2-equivalent  :  {emissions_kg*1000:.4f} g CO2eq
                    =  {emissions_kg*1e6:.2f} μg CO2eq

  Note: CodeCarbon estimates grid carbon intensity from IP geolocation.
  For reproducibility, set CODECARBON_COUNTRY_ISO_CODE or
  CODECARBON_REGION env vars to pin a specific grid.
""")
    else:
        print("""
  CodeCarbon not installed.  Run:
      pip install codecarbon
  then re-run this script.
""")

    print(sep())
    print()


def _print_cost_table(bpt_full: float, bpt_compressed: float, label: str):
    """Print a per-GPU cost comparison for one compression method."""
    pct = (1 - bpt_compressed / bpt_full) * 100
    col = label + " $/1B"
    print(f"  Cost per 1 B tokens — {label} vs. full  "
          f"(memory-bandwidth model):")
    print(f"  {'GPU':>14}  {'BW (TB/s)':>10}  {'$/hr':>5}  "
          f"{'Full $/1B':>10}  {col:>12}  {'Saved $/1B':>11}  "
          f"{'Saving %':>9}")
    print(f"  {'-'*14}  {'-'*10}  {'-'*5}  {'-'*10}  {'-'*12}  {'-'*11}  {'-'*9}")
    for gpu, p in GPU_PROFILES.items():
        c_full = cost_per_1b_tokens(bpt_full,       gpu)
        c_comp = cost_per_1b_tokens(bpt_compressed, gpu)
        print(f"  {gpu:>14}  {p['bandwidth_tb_s']:>10.2f}  ${p['price_usd_hr']:>4.2f}  "
              f"${c_full:>9.4f}  ${c_comp:>11.4f}  ${c_full-c_comp:>10.4f}  "
              f"{pct:>8.1f}%")


if __name__ == "__main__":
    run_report()
