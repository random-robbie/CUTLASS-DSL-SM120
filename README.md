# CUTLASS-DSL-SM120

An experimental CUTLASS-DSL / CuTe-DSL MoE expert kernel for NVIDIA SM120
(RTX PRO 6000 Blackwell Workstation, RTX 50xx) GPUs, built to accelerate
**Mistral-5-Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) inference —
specifically its custom `CLAMPED_RELU2_NO_MUL` MoE activation, which has no
native fast-path kernel on SM120 hardware.

## Background

Mistral-5-Nano's preview vLLM fork ships a CuTe-DSL W4A8 MXFP4 MoE expert
kernel (`b12x`), but it is hardcoded to SM100/SM103 only. On SM120, the
fork falls back to a much slower vendored kernel (`humming`) — the only
backend that supports `CLAMPED_RELU2_NO_MUL` on this hardware. This
repository is the result of an attempt to close that gap: a new,
SM120-targeted b12x variant (`b12x_experimental`) that adds a non-gated,
`CLAMPED_RELU2_NO_MUL`-native epilogue to the existing gated b12x kernel
family, built from scratch (no existing reference kernel for a non-gated
activation existed in the upstream codebase).

## What's here

- `b12x_clamped_relu2_experts.py` — the new MoE experts class
  (`B12xClampedRelu2Experts`), a CUTLASS-DSL kernel variant with:
  - half-size shared memory vs. the gated kernel (single accumulator
    instead of gate+up dual accumulators)
  - a direct `clamped_relu2` epilogue (scale=16.0) in place of the
    gate/up `silu`-and-multiply combine
  - decode- and prefill-batch-size dispatch fixes needed to make the new
    epilogue reachable across the full range of shapes vLLM's scheduler
    actually produces (two separate dispatch-gap bugs found and fixed
    during integration — see `patches/vllm-integration.patch` comments)
- `patches/vllm-integration.patch` — the minimal integration diff against
  Mistral's preview vLLM fork (`github.com/mistral/Mistral5-NemoChonk-Preview`,
  base commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`) that registers
  `b12x_experimental` as an explicit, opt-in-only `--moe-backend` value.
  It is never selected by `"auto"` or any other existing backend name.

## Status: built, integrated, benchmarked — **not a net win**

This kernel compiles, loads, and serves real traffic correctly (verified
across multiple prompts). It is **not currently recommended for
production use** — honest results from real end-to-end benchmarking on
2x RTX PRO 6000 Workstation (TP=2):

- **Prefill** (24.8K-token prompt): ~13,660–13,748 tok/s vs. the existing
  `humming` backend's ~13,094–14,169 tok/s — within noise, no measurable
  win.
- **Decode** (the batch-size range most real traffic falls in): required
  a padding workaround to reach dispatch at all, and measured **slower**
  than `humming` once padded (106.5 tok/s mean vs. `humming`'s baseline)
  — a real regression, not just "no improvement."
- A further structural gap was found (and scoped, but not built) around
  a decode-range weight-layout requirement (N64-repacked / CSF scale
  encoding) that would need either an unscoped weight-format conversion
  or more padding — see commit history / issue tracker for the
  investigation writeup.

**Conclusion**: config/driver-level tuning (`--moe-backend`, tensor
parallelism, NCCL/all-reduce flags) and a FlashInfer kernel-autotune flag
(`--enable-flashinfer-autotune`, +13-19% single-stream / +10% concurrent
in real deployment) both outperformed this custom kernel effort on this
specific hardware/model/activation combination. This repo is published
as a reference for the SM120 MXFP4/CuTe-DSL dispatch and shared-memory
constraints involved (notably `NVIDIA/cutlass#3096` — SM120's 99KB shared
memory vs. 228KB on SM100/B200, which forces non-TMA fallback paths for
grouped MXFP4 GEMM), in case it's useful to someone else working on SM120
MoE kernels, or as a starting point if the decode-range gap above is
ever closed.

## Applying the patch

```bash
# against github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3
cp b12x_clamped_relu2_experts.py vllm/models/mistral/mistral_large5/nvidia/
git apply patches/vllm-integration.patch
```

Then serve with `--moe-backend b12x_experimental` instead of `humming`.
Not recommended as-is given the benchmark results above; shared for
reference and further work.

## License

Apache License 2.0 (see `LICENSE`), matching the upstream vLLM fork this
work is derived from. Original upstream copyright and license terms
apply to the base vLLM/fork code this patches against, which is not
redistributed here — only the new/modified files and the diff.
