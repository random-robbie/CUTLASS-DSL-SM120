# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental SM120 b12x MoE experts backend for ML5's clamped_relu2 activation.

`vllm.model_executor.layers.fused_moe.b12x.B12xExperts` already drives the
real (site-packages) FlashInfer `b12x` CUTLASS-DSL grouped-GEMM MoE kernel for
MXFP4(weight) x MXFP8(activation) ("w4a8_mx") on SM120/SM121, for SiLU/SiTU
activations. ML5's non-gated `clamped_relu2` activation is not in that
kernel's activation table, and the installed flashinfer package has not been
patched to add it (we do not touch site-packages on a running production
container).

A separate scratch copy of the `b12x` package
(`/tmp/claude-1000/s/603428897758/scratchpad/flashinfer_moe_patch/b12x_patched`,
aliased to `/tmp/b12x_patched` by the bootstrap below) already has a
numerically-validated `clamped_relu2` activation kernel added to its
`_ACTIVATION_KERNEL_SPECS` table. This module wires that patched copy into
vLLM's existing `B12xExperts` control flow (planning, CUDA-graph-safe
warmup, scratch sizing) by subclassing it and patching only the two seams
that need to differ from the stock class: (1) which `b12x` module instance
backs `_require_b12x_fused_moe()` / `get_b12x_fused_moe()`, and (2) the
activation-name string the kernel's activation table expects
("clamped_relu2", not MoEActivation's "clamped_relu2_no_mul").

IMPORTANT PROCESS-WIDE CAVEAT: `b12x`'s bootstrap shim registers
`sys.modules["b12x"]` once per process and raises if `b12x` (or
`flashinfer.experimental.b12x`) was already imported. This backend is
therefore only safe in a process where nothing else has touched the real
`b12x` package yet -- i.e. a fresh, disposable test container started with
`--moe-backend b12x_experimental` from the first request, not the running
`mistral5-nano` production container (which does not use b12x today, but a
hot-swap into a live process is not attempted here regardless; this backend
is only ever selected by an explicit new moe_backend value, never by the
existing "auto"/"humming" default).
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

# Where the prior session's patched b12x copy and bootstrap shim live. The
# bootstrap's own _PATCHED_ROOT points at /tmp/b12x_patched; keep both paths
# in sync here so this file has one place to fix if either moves.
_SCRATCH_ROOT = Path(
    "/tmp/claude-1000/s/603428897758/scratchpad/flashinfer_moe_patch/b12x_patched"
)
_BOOTSTRAP_ALIAS = Path("/tmp/b12x_patched")
_BOOTSTRAP_SCRIPT = Path(
    "/tmp/claude-1000/s/603428897758/scratchpad/b12x_bootstrap_patched.py"
)


def _run_bootstrap_now() -> None:
    spec = importlib.util.spec_from_file_location(
        "_b12x_experimental_bootstrap", _BOOTSTRAP_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # calls install() at import time


# CRITICAL ORDERING: the stock `vllm.model_executor.layers.fused_moe.b12x`
# module (imported right below, so this class can subclass `B12xExperts`)
# transitively imports `vllm.utils.b12x`, which -- at ITS OWN module level --
# eagerly does `importlib.import_module("b12x.moe.fused_moe")` (and other
# b12x submodules) to build its `_B12X_SUBMODULES` cache, as soon as
# `importlib.util.find_spec("b12x")` says b12x is installed. That happens
# unconditionally, the instant anything imports `vllm...fused_moe.b12x` --
# there is no lazy hook to intercept later. If the REAL (site-packages) b12x
# package is still the one registered under `sys.modules["b12x"]` at that
# moment, it wins permanently for this process (our bootstrap's `install()`
# then correctly refuses to clobber it, raising the "already imported"
# RuntimeError seen when this bootstrap was only run from `__init__`).
#
# So the patched-b12x alias MUST be installed here, before the
# `from vllm.model_executor.layers.fused_moe.b12x import B12xExperts` import
# below ever runs -- not lazily in `__init__`/`_supports_current_device` as
# originally written. Once `sys.modules["b12x"]` is our patched copy, the
# stock module's own eager submodule imports resolve against the patched
# tree transparently (no further changes needed on that side).
if "b12x" not in sys.modules and _BOOTSTRAP_ALIAS.exists():
    _run_bootstrap_now()

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.b12x import B12xExperts
import vllm.model_executor.layers.fused_moe.b12x as _b12x_module
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

_patched_fused_moe: ModuleType | None = None


def _install_patched_b12x() -> ModuleType:
    """Import the scratch-patched `b12x.moe.fused_moe`, aliasing it in first.

    Idempotent: returns the cached module on repeated calls. Raises loudly if
    the REAL b12x package is already in sys.modules -- patching over it would
    silently change behavior for any other code path already using it.
    """
    global _patched_fused_moe
    if _patched_fused_moe is not None:
        return _patched_fused_moe

    if "b12x" in sys.modules:
        real = sys.modules["b12x"]
        real_origin = getattr(getattr(real, "__spec__", None), "origin", None)
        if real_origin is None or _SCRATCH_ROOT.name not in str(real_origin):
            raise RuntimeError(
                "b12x_experimental: the real (site-packages) `b12x` package is "
                "already imported in this process. Mixing it with the patched "
                "scratch copy in one process is not supported -- start a fresh "
                "process with --moe-backend b12x_experimental before anything "
                "else imports b12x."
            )
        # Already our patched copy (e.g. a previous call in this process).
    else:
        if not _BOOTSTRAP_ALIAS.exists():
            raise RuntimeError(
                f"b12x_experimental: expected the patched b12x copy symlinked/"
                f"copied to {_BOOTSTRAP_ALIAS} (bootstrap's _PATCHED_ROOT). "
                f"Scratch copy lives at {_SCRATCH_ROOT}; create "
                f"{_BOOTSTRAP_ALIAS} pointing at it before using this backend."
            )
        spec = importlib.util.spec_from_file_location(
            "_b12x_experimental_bootstrap", _BOOTSTRAP_SCRIPT
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # calls install() at import time
        logger.info_once(
            "b12x_experimental: installed patched b12x bootstrap from %s",
            _BOOTSTRAP_SCRIPT,
        )

    fused_moe = importlib.import_module("b12x.moe.fused_moe")
    _patched_fused_moe = fused_moe
    return fused_moe


# MoEActivation name -> the patched kernel's internal activation key. Only
# clamped_relu2 differs from stock B12xExperts' `_b12x_activation_name`;
# delegate everything else to the original so SiLU/SiTU/etc. keep working
# if this class is ever asked to serve them.
_ORIGINAL_ACTIVATION_NAME = _b12x_module._b12x_activation_name


def _patched_activation_name(activation: MoEActivation) -> str:
    if activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
        return "clamped_relu2"
    return _ORIGINAL_ACTIVATION_NAME(activation)


class B12xClampedRelu2Experts(B12xExperts):
    """`B12xExperts` on the scratch-patched b12x copy, for CLAMPED_RELU2_NO_MUL.

    Reuses 100% of the stock class's planning/warmup/scratch-sizing/apply
    control flow (it is already correct for the (kMxfp4Static,
    kMxfp8Dynamic) -> "w4a8_mx" scheme our checkpoint uses -- the same
    generic MXFP4 weight-loading pipeline `Mxfp4MoEMethod` already produces
    for the "humming" backend today). Only two seams differ from upstream:
    the b12x module instance consulted (patched scratch copy, not
    site-packages) and the activation name string passed into it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Install + patch before the base class's __init__ validates the
        # requested quantization scheme (module-level state, process-wide,
        # see _install_patched_b12x's docstring).
        _install_patched_b12x()
        if _b12x_module._b12x_activation_name is not _patched_activation_name:
            _b12x_module._b12x_activation_name = _patched_activation_name
            _b12x_module._require_b12x_fused_moe = _install_patched_b12x
        super().__init__(*args, **kwargs)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.CLAMPED_RELU2_NO_MUL or (
            B12xExperts._supports_activation(activation)
        )

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: mk.FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        # Mirror B12xExperts.is_supported_config's W4A8 activation allowlist,
        # but also accept CLAMPED_RELU2_NO_MUL (ML5's non-gated activation).
        # We can't call the stock method directly: it hard-rejects anything
        # but SiLU/SiTU for (kMxfp4Static, kMxfp8Dynamic) before reaching the
        # shared base-class checks. Re-run its other checks explicitly.
        if moe_config.in_dtype not in (__import__("torch").float16, __import__("torch").bfloat16):
            return (
                False,
                f"kernel does not support {moe_config.in_dtype} input/output dtype",
            )
        unpadded_intermediate_size = (
            moe_config.intermediate_size_per_partition_unpadded
            or moe_config.intermediate_size_per_partition
        )
        if weight_key == kMxfp4Static and unpadded_intermediate_size % 32 != 0:
            return (
                False,
                "MXFP4 requires the per-rank intermediate size to be divisible by 32",
            )
        if weight_key == kMxfp4Static and activation_key == kMxfp8Dynamic:
            if moe_config.activation not in (
                MoEActivation.SILU,
                MoEActivation.SITU,
                MoEActivation.CLAMPED_RELU2_NO_MUL,
            ):
                return (
                    False,
                    "MXFP4 W4A8 (b12x_experimental) supports only SiLU, SiTU, "
                    "and clamped_relu2",
                )
            if (
                moe_config.hidden_dim % 256 != 0
                or moe_config.intermediate_size_per_partition % 32 != 0
            ):
                return (
                    False,
                    (
                        "MXFP4 W4A8 requires hidden size divisible by 256 and "
                        "per-rank intermediate size divisible by 32"
                    ),
                )
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @staticmethod
    def _supports_current_device() -> bool:
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            return False
        try:
            fused_moe = _install_patched_b12x()
        except RuntimeError:
            return False
        return bool(fused_moe.is_supported())
