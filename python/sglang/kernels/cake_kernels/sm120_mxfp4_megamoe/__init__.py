"""Cake SM120 MXFP4 x MXFP8 MegaMoE backend for FlashInfer ``moe_ep``.

Vendored from FlashInfer commit fd7b6cc931096e458a958843abc6c993a0a49f10
(``flashinfer/moe_ep/backends/mega/kernel/sm120/mxfp4_mxfp8_bf16_cake`` ->
``backend``, ``flashinfer/moe_ep/kernel_src/sm120/cake_mxfp4_megamoe`` ->
``kernel_src``) so that it runs on the stock FlashInfer 0.7.1 ``moe_ep``
runtime. Only the package-relative imports were rewritten; the generated
CUDA sources under ``kernel_src/src`` are byte-identical (the JIT loader
verifies them against ``cake_sm120_megamoe_manifest.json``). See ``LICENSE``.

Importing ``backend`` registers the ``sm120_mxfp4_mxfp8_bf16_cake`` mega
kernel with FlashInfer. Importing this package itself loads nothing.
"""
