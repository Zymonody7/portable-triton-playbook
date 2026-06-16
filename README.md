# portable-triton-playbook

A playbook for making **one Triton kernel source file** run correctly *and* fast
across many heterogeneous, often immature GPU backends at once — the situation
you hit in cross-platform kernel competitions and when porting quantized
grouped-GEMM / MoE kernels to domestic accelerators.

It is packaged as a [Claude Code](https://claude.com/claude-code) skill but the
content is plain Markdown and reads fine on its own.

## 🏆 Provenance

The techniques here won **Best On-Site Award (智源大会现场最佳奖)** for Task 1
(`w4a8_group_gemm_moe`, W4A8 grouped GEMM for MoE) at the **FlagOS 48-Hour Kernel
Bounty Challenge · Beijing** (BAAI Conference 2026), with a final score of
**34.60** average speedup, passing all **7/7** evaluation platforms:

| 昇腾 Ascend | 天数 Iluvatar | 海光 Hygon | 摩尔 Moore | 沐曦 MetaX | 平头哥 T-Head | 国际通用 NVIDIA | 通过芯片 | 平均加速比 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2.79 | 21.27 | 67.67 | 2.31 | 67.93 | 29.84 | 50.39 | **7/7** | **34.60** |

Ranking in these contests is lexicographic: first by *platforms passed*, then by
average speedup. Everything in this playbook follows from that constraint.

## Contents

- **[SKILL.md](SKILL.md)** — the backend- and kernel-agnostic methodology:
  - pass first, optimize second (lexicographic ranking)
  - the correctness-aware **per-platform autotuner** (entry → fragile routing →
    gate → pick fastest-that's-also-correct)
  - a correctness **gate stricter than the grader's tolerance**
  - **golden fallback that is still a Triton kernel** (anti-cheat compliant)
  - why a **lean config table** scores higher than a big one
  - **no host-side preprocessing** (the harness lies; the grader doesn't)
  - per-platform sweep checklist (**sweep `num_stages=1` first**)
  - transferable dead-ends not worth re-deriving

- **[references/w4a8-moe-gemm.md](references/w4a8-moe-gemm.md)** — the concrete
  W4A8 grouped-GEMM MoE case study with code skeletons for each candidate mode:
  `vecw` (vectorized weight load), `xcoal` (coalesced activation read +
  occupancy), `fp16xcoal` (for backends without int8 dot), `widedot` (full-width
  int8 dot that unlocks `num_stages=2`), and `predeq` (dequant/GEMM decoupling).

## Using it as a Claude Code skill

Drop the folder under `.claude/skills/` (project) or `~/.claude/skills/` (global).
Claude will surface it when you work on multi-platform Triton kernel tuning, or
invoke it directly with `/portable-triton-playbook`.

## License

MIT.
