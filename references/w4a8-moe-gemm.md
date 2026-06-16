# Case study: W4A8 grouped GEMM for MoE

Concrete techniques for the kernel behind FlagOS KernelGen T1. Read the parent
`SKILL.md` first for the methodology (autotuner, gate, fallback, lean table).
Everything here is a *candidate mode* selected per-shape per-platform by the
correctness-aware tuner — none of them is "the" answer; the tuner picks.

## The problem

Per-expert grouped GEMM with INT4 weights and INT8 activations:

- `x_q`        `[M_total, K]` int8 activations, row scale `x_scale [M_total]`
- `w_q4_packed``[E, N, K//2]` uint8 — two INT4 weights per byte:
  **low nibble = even-k, high nibble = odd-k**
- `w_scale`    `[E, N, K//group_size]`, `w_zero` same shape (per-group zero-point)
- `expert_offsets [E+1]` — row range `[off[e], off[e+1])` belongs to expert `e`
- `out [M_total, N]` bf16

Math: `out[m,n] = x_scale[m] * Σ_g w_scale[e,n,g] * Σ_{k in g} x_q[m,k]·(w[e,n,k]-zp[e,n,g])`

Two structural facts drive everything:

1. **The nibble packing interleaves k.** Naively unpacking gives you even-k and
   odd-k weight streams. The lazy kernel does two half-width (K=group/2) dots —
   `dot(x_even, w_lo) + dot(x_odd, w_hi)`. That split is the recurring bottleneck.
2. **Expert→tile mapping must stay on-device.** Don't precompute it on the host
   (see SKILL.md "no host-side preprocessing"). Use an in-kernel O(E) scan over
   `expert_offsets` to find which expert + row range each program owns:

```python
# every mode starts with this — zero host cost, finds (expert, row0, m_end) for this tile
pid_t, pid_n = tl.program_id(0), tl.program_id(1)
acc_tiles = 0; e_sel = 0; row0 = -1; m_end = 0
prev = tl.load(expert_offsets_ptr).to(tl.int32)
for i in range(E):
    cur = tl.load(expert_offsets_ptr + i + 1).to(tl.int32)
    nt  = (tl.maximum(cur - prev, 0) + BLOCK_M - 1) // BLOCK_M
    hit = (pid_t >= acc_tiles) & (pid_t < acc_tiles + nt)
    e_sel = tl.where(hit, i, e_sel)
    row0  = tl.where(hit, prev + (pid_t - acc_tiles) * BLOCK_M, row0)
    m_end = tl.where(hit, cur, m_end)
    acc_tiles += nt; prev = cur
if row0 < 0: return    # grid is cdiv(M_total,BLOCK_M)+E to cover ragged expert ends
```

INT8 accumulation is exact: `dot(int8, int8) -> int32`. Since `|w - zp| <= 15`,
it fits int8, so you can subtract the zero-point *before* the dot and keep the
whole inner product in integer domain, applying `w_scale` / `x_scale` only in the
epilogue. That's the baseline winner on mature backends.

## Why these techniques, in order

The ladder below goes from "config tweak" to "data-flow rewrite". The early ones
are free; the later ones trade memory traffic for compute structure. **On these
backends the dominant bottleneck is usually memory-access shape (transaction
count / coalescing), not peak bandwidth and not dtype** — a roofline check showed
single-digit-percent of peak BW, meaning the win is in *how* you load, not how
much. That's why `vecw`/`xcoal` move the needle far more than tile sweeps.

### 1. `num_stages=1` (config, not code)

The biggest free win on immature ports. Their software-pipelining codegen is
weak; multi-stage prefetch *slows them down*. Add `(BM, BN, warps, 1, "int8")`
entries to the config table — frequently the per-platform winner and the most
commonly forgotten config. Always sweep stages including 1.

### 2. `vecw` — vectorized weight load

Packed weights are uint8 → a naive load is one narrow transaction per byte. View
the tensor as int32 and load 4 bytes (= 8 nibbles = 8 weights) per transaction,
then unpack in registers. Cuts weight-load transaction count ~4×.

```python
w32 = w_q4_packed.view(torch.int32)     # [E, N, K//8], host-side, free
# in kernel, per group: load QUART = GROUP_SIZE//8 int32s
w = tl.load(w_row + (g*QUART + tl.arange(0,QUART))[None,:], mask=mask_n[:,None], other=0)
b0,b1,b2,b3 = (w & 0xFF), (w>>8 & 0xFF), (w>>16 & 0xFF), (w>>24 & 0xFF)   # 4 bytes
lo_i, hi_i = (bi & 0x0F), (bi>>4 & 0x0F)        # low nibble even-k, high odd-k
# reassemble to [BLOCK_N, HALF] in natural k order. NOTE: tl.join nesting/flatten
# order is backend-dependent — verify it on the target (a maca quirk needed):
w_lo = tl.reshape(tl.join(tl.join(lo0,lo2), tl.join(lo1,lo3)), (BLOCK_N, HALF))
w_hi = tl.reshape(tl.join(tl.join(hi0,hi2), tl.join(hi1,hi3)), (BLOCK_N, HALF))
w_lo = w_lo.to(tl.int8) - zp; w_hi = w_hi.to(tl.int8) - zp      # subtract zp in int8
```

Wide-N tiles (e.g. `32×128`) are the winners. ~1.6× on large-K shapes on the
ports where weight load dominated. **Verify the `tl.join` flatten order on each
backend** — getting it wrong is silently wrong numbers, which is exactly what the
correctness gate exists to catch.

### 3. `xcoal` — coalesced activation read + occupancy

The half-width split also makes you load activations strided (even / odd k). Read
the whole group contiguously instead (fully coalesced), then split *in registers*:

```python
x_all = tl.load(x_row + (k0 + tl.arange(0, GROUP_SIZE))[None,:], mask=mask_m[:,None], other=0)
x_even, x_odd = tl.split(tl.reshape(x_all, (BLOCK_M, HALF, 2)))   # register-side split
part = tl.dot(x_even, tl.trans(w_lo)) + tl.dot(x_odd, tl.trans(w_hi))
```

Combine with **`num_warps=2` (sometimes 1)** for higher occupancy on
bandwidth-bound backends. This was the single largest jump in the whole effort —
multiple× on the immature ports and on NVIDIA — because it fixes the activation
access pattern that every prior mode got wrong. Keep small-`BLOCK_M` variants
(16×*) for high-expert / large-K shapes; they win there.

### 4. `fp16xcoal` — xcoal for backends without int8 dot

Some ports (e.g. an Iluvatar Triton 3.1) **segfault on int8 dot** (missing
codegen) and are stuck at the fp16 ceiling. Reuse xcoal's coalesced load but
unpack to fp16 and do an fp16 dot (subtract zp as fp16). Pure memory-access win,
no int8 needed — lifts those platforms past the fp16-only wall. Lesson: **keep an
fp16 variant of every memory optimization** so int8-less backends still benefit.

### 5. `widedot` — full-width int8 dot, unlock `num_stages=2`

The split into two half-width K=group/2 dots blocks pipelining — with two half
dots, a second stage has nothing to overlap. De-interleave the weights back to
natural k order **in registers** (no extra memory traffic — `tl.join`/`reshape`,
weights already resident from a wide load), keep activations contiguous, and do
**one full-width K=group int8 dot**. The full-width dot is what unlocks
`num_stages=2` software pipelining, the real source of the gain.

Stable +8–17% on large-K shapes on MetaX; neutral/slightly worse on tiny shapes →
keep it as a *candidate* coexisting with xcoal, let the tuner choose per shape.

### 6. `predeq` — decouple dequant from GEMM (data-flow rewrite)

When in-loop unpacking is the bottleneck and the kernel is **compute-bound**,
split into two kernels (QServe / LiquidGEMM style):

```python
# prologue: materialize int8 weights once (natural k order, zp folded in)
w_i8 = torch.empty(E, N, K, dtype=torch.int8, device=...)   # torch.empty = free, no sync
_dequant_kernel[grid_a](w_q4_packed, w_zero, w_i8, ...)
# main: a clean full-width int8 GEMM — single dot, no unpack, no odd/even split
_gemm_i8_kernel[grid_b](x_q, x_scale, w_i8, w_scale, out, expert_offsets, ...)
```

Trade-off, and it's sharp:
- **Wins when compute-bound** (e.g. a T-Head-style GPGPU): the main loop becomes a
  pure int8 matmul that saturates the matrix units.
- **Loses when memory-bound** (full-bandwidth MetaX): the extra weight
  materialization is ~2.5× weight traffic — a tax that erases the win.
- It only stays compliant/cheap because the host side is *just* `torch.empty`
  (zero compute, zero sync). Never move real work to the host here.

So `predeq` is per-platform: exclude it where memory-bound, keep it where
compute-bound. `widedot` beats `predeq` on the memory-bound side precisely because
register de-interleave gets the full-width dot *without* paying the
materialization tax.

## Per-platform summary (illustrative — re-measure in your context)

| backend           | what wins                                  | locked to golden? |
|-------------------|--------------------------------------------|-------------------|
| NVIDIA            | int8 + large tiles + stages 2/3            | no                |
| MetaX (maca)      | xcoal / widedot, int8, **num_stages=1**, small tiles (big-N OOMs) | no |
| Hygon             | xcoal (small BLOCK_M, high-E/large-K)      | no                |
| T-Head (PPU)      | predeq (compute-bound), fp16x              | no                |
| Iluvatar          | **fp16x only** (int8 dot segfaults)        | no                |
| Ascend (NPU)      | conservative int8 only, gated vs golden    | effectively yes   |
| Moore Threads     | golden fp16 — aggressive tiles crash       | yes               |

Ascend/Moore are the "fragile" backends from SKILL.md: aggressive tiles crash at
runtime and poison the whole evaluation, so route them straight to golden (or a
single gated conservative config) with no probing. They rarely beat the framework
baseline anyway — passing matters more than their speedup.

## Dead ends specific to this kernel

- **Host precompute of `expert_ids[tile]`** (cumsum / repeat_interleave) — wins on
  the harness (input caching), loses on the grader (per-call host sync). Device
  prologue to build the map also loses (launch + alloc fixed cost > the O(E) scan
  it replaces). The in-kernel scan is already optimal — it is *not* the bottleneck.
- **persistent kernel** — wins on NVIDIA, regresses on MetaX SM scheduling.
- **split-K + atomic reduce** — only low-occupancy shapes (low E, large K) benefit;
  high-E shapes already saturate; loses on bandwidth-bound backends.
- **bigger tiles / `BLOCK_N≥128`** — shared-memory OOM on MetaX (SRAM limit,
  unrelated to HBM size); doesn't help.
- **fold scale into weights** (skip per-group scalar mul) — the scalar mul wasn't
  the bottleneck; ~no change. Also dangerous: its 3D broadcast miscompiled on some
  ports — exactly the silent-wrong case the gate must catch.
- **int8 `out_dtype=int32` "optimization"** — no-op; you're already in int8 MMA.
- **Marlin/AWQ register interleave + lop3** — Triton doesn't expose mma fragments;
  not reproducible in pure Triton. Don't chase it.
