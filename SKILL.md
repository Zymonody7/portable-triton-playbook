---
name: portable-triton-playbook
description: Playbook for making one Triton kernel run correctly AND fast across many heterogeneous / immature GPU backends (domestic accelerators, multiple vendor Tritons). Use when a single kernel is scored across several platforms at once — e.g. FlagOS KernelGen-style competitions, or porting a quantized grouped-GEMM / MoE kernel to MetaX / Hygon / Iluvatar / Moore Threads / Ascend / T-Head / NVIDIA. Covers the correctness-aware per-platform autotuner pattern, golden fallback, lean config tables, and the dead-ends not worth repeating. For the concrete W4A8 grouped-GEMM MoE techniques, read references/w4a8-moe-gemm.md.
---

# Multi-platform Triton kernel tuning

The hard problem isn't writing a fast kernel for one GPU. It's writing **one
source file** that a grader compiles and runs unmodified on 5–7 different
backends — most of them immature Triton ports — and ranks you first by *number
of platforms passed*, then by average speedup. A config that's 2× faster on one
backend but miscompiles (or worse, compiles and silently computes wrong) on
another costs you a whole platform and drops you behind everyone who played safe.

This skill is the playbook that falls out of that constraint. It is backend- and
kernel-agnostic. The companion file `references/w4a8-moe-gemm.md` works one
concrete kernel (W4A8 grouped GEMM for MoE) end to end with code skeletons.

## The one rule that beats everything: pass first, optimize second

Ranking is lexicographic — `(platforms_passed, avg_speedup)`. So:

- A regression that drops you from 7/7 to 6/7 puts you behind **every** 7/7
  competitor regardless of your average. Guard platform count above all.
- Most submissions in these contests take the *highest historical* score, not
  the last. That means optimization is one-directional risk-free *only if* a new
  config can never make a platform fail. Build that guarantee into the code (see
  the correctness gate below), not into your discipline.

## Architecture: one entry, per-platform correctness-aware autotuner

Do not ship a single hand-picked config. Ship a tuner that, **on the grading
machine, for each problem shape**, times candidate configs and picks the fastest
one *that also computes the right answer on that backend*. Skeleton:

```python
def kernel_entry(...):
    if _is_fragile(x):          # known-flaky backends: don't probe, play safe
        _golden_launch(...)     # a single config verified to run there
        return
    cfg = _pick_config(key, ...)  # cache by (shape, dtype) — tune once per shape
    _launch(cfg, ...)
```

Three pieces make this work. Skip any one and you lose a platform.

### 1. A correctness gate, stricter than the grader

The fastest config is worthless if it's wrong. Immature backends routinely
**compile a config and produce wrong numbers** — try/except won't catch it. So
before timing, compute a reference output with your safest config, and reject any
candidate whose output drifts past tolerance:

```python
# golden reference for THIS shape, on THIS device
_launch(_GOLDEN_CFG, ..., gold_out)

for cfg in _CONFIGS:
    try:
        _launch(cfg, ..., cand_out)
    except Exception:
        continue                      # didn't compile here — skip
    # element-wise, tolerance TIGHTER than the grader's rtol/atol
    if (cand_out - gold_out).abs().max() > tol(gold_out):
        continue                      # compiled but wrong — reject, however fast
    t = _timeit(cfg, ...)
    if t < best_t: best, best_t = cfg, t
```

Two non-obvious points learned the hard way:

- **Make the gate tighter than the grader.** If the grader uses `rtol=0.016` and
  your gate uses `0.03`, a config that's "wrong but not by much" sneaks past your
  gate and gets failed by the grader. Leave margin for the reference's own error.
- A single fixed input can miss *input-dependent* errors, but a multi-input gate
  also kills good configs on noisy shared machines via timing/precision flrakiness.
  Prefer one gate input with a tight, well-justified tolerance over many loose ones.

### 2. Golden fallback that is still a Triton kernel

Some backends (typically DSA/NPU-style and the least-mature ports) will *crash
at runtime* on aggressive tiles — segfault / device-poison that try/except can't
trap and that takes down the whole evaluation. For those, detect the device and
route straight to a conservative `_GOLDEN_CFG` with no probing at all.

Critical compliance point: **the fallback target must itself be a Triton
kernel**, never a torch op. Contest anti-cheat rules commonly say: if the
executed path is pure torch built-ins, or you `except: out = torch.matmul(...)`,
your score is void or you're disqualified. Keep every branch — gate, fragile
detection, every `except` — landing on *another Triton config*. Audit that the
file contains no `torch.matmul/bmm/einsum/linear` on the result path, and add a
comment at each branch making "fallback = another Triton kernel" explicit, so a
strict reviewer doesn't misread the pattern.

### 3. A LEAN config table

Counterintuitive but repeatedly confirmed: **fewer configs scores higher.**

- The grader compiles every config on first sight of each shape. A 30+ entry
  table × N shapes × slow domestic compilers → evaluation **timeout** → no score.
- A noisy tuner (shared eval machines jitter ±20% on timing) picks *worse* with
  more candidates — more chances to mis-time a bad config into the winner slot.

So keep only configs that have actually won on some real backend. When you add a
platform-specific winner, check it doesn't pollute another platform that shares
the same device class (e.g. two CUDA-like backends share one table; an
NV-favored config can get mis-selected on a different vendor under timing noise).
Device-name splitting *can* isolate tables but is fragile and rarely beats a lean
shared table — measure before trusting it.

## No host-side preprocessing

This one burns everyone. You'll be tempted to precompute index maps / expert
assignments / metadata on the host with torch (`cumsum`, `repeat_interleave`,
`.item()`) to simplify the kernel. On your test harness it looks free — because
the harness reuses the same inputs and your cache hits. **The grader changes
inputs every call**, your cache misses every time, and the host work +
device-sync lands in wall-clock and erases the kernel win (or goes negative).

Rules:
- Keep all per-call setup on the device. An in-kernel O(E) scan that looks
  "redundant" is usually *not* the bottleneck and costs zero host time — leave it.
- `torch.empty(...)` for scratch is fine (zero compute, zero sync). Host *compute*
  or host→device *sync* is not.
- A device-side prologue kernel to build metadata only wins if it saves more than
  the extra kernel-launch + buffer-alloc fixed cost — usually it doesn't for
  small shapes. Measure on the grader, not the harness.

## Per-platform sweep checklist

For each new immature backend, before concluding "this platform is capped":

1. **Sweep `num_stages` first — including `num_stages=1`.** Immature Triton ports
   often have weak software-pipelining codegen; multi-stage prefetch *slows them
   down*. `num_stages=1` is frequently the single biggest win and is the most
   commonly missed config. Don't default to 2/3.
2. **Small tiles.** Large `BLOCK_N` (≥128) often hits a hard shared-memory/SRAM
   limit (an OOM unrelated to HBM size — it won't go away on a bigger-VRAM card).
   Start small (e.g. 16–64) and grow only if it compiles and helps.
3. **Occupancy via `num_warps`.** `num_warps=2` (sometimes 1) can beat 4 on
   bandwidth-bound kernels by raising occupancy. Sweep it.
4. **dtype path.** int8 MMA is a big win on mature backends but may *segfault* or
   be slower than fp16 on a port missing int8 dot codegen — keep an fp16 variant
   of every memory-optimization so those platforms still benefit.
5. **Memory access shape.** See the case study: coalesced loads and vectorized
   (wide) weight reads often matter far more than dtype or tile on these backends,
   because the real bottleneck is transaction count / coalescing, not peak BW.

## Workflow discipline

- **Snapshot every version before editing** (`versions/vN.py`) and keep a log
  mapping each version → online per-platform scores. In a fast iteration loop you
  *will* lose track of which change moved which platform otherwise. Roll back by
  copying a snapshot over the live file.
- **Verify correctness on a real machine before submitting**, not just speed. The
  test harness lies about both host overhead (caching) and correctness
  (single-input). Rent the actual backend when a change touches numerics.
- Treat suspicious harness wins skeptically: if the test machine jumps but you
  can't explain *why the grader would see the same*, assume it won't.

## Dead ends (transferable — don't re-derive)

These cost real time and lost on the relevant backends. Confirm in your own
context, but start skeptical:

- **Host-side index/expert-map precompute** — loses on the grader (host overhead),
  every variant tried (torch precompute, persistent kernel with host setup,
  device prologue) regressed. The "redundant" in-kernel scan was already optimal.
- **Persistent kernel (fixed grid = #SMs)** — great on NVIDIA, *regresses* on some
  domestic SM schedulers that prefer tile-flooding parallelism.
- **split-K** — only helps low-occupancy shapes (few experts, large K); on
  high-expert shapes the GPU is already saturated, and the global partial-write +
  reduction adds bandwidth/sync that loses on bandwidth-bound backends.
- **Bigger tiles to fill matrix units** — shared-memory OOM on memory-constrained
  backends; doesn't scale with HBM.
- **Adding non-target configs to a shared table** — pollutes the noisy tuner and
  regresses the platform you weren't even targeting. Keep the table lean.
- **Register-level interleave / Marlin-style lop3 / mma-fragment tricks** — Triton
  doesn't expose mma fragments; not portable. Don't chase them in pure Triton.

## When a platform is genuinely capped

A roofline check ("am I near peak BW / peak FLOPs?") tells you whether there's
headroom. If a backend is at a hard structural limit (matrix-unit throughput,
SRAM size, missing codegen), further tile/config tuning won't move it — the next
gain needs a different *data-flow structure* (see widedot / predeq / vecw in the
case study), not another sweep. Know the difference before spending hours.
