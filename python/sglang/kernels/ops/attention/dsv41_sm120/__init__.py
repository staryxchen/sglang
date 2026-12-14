"""DeepSeek-V4.1 Flash sparse-MLA kernels for SM120 (RTX PRO Blackwell).

These replace the generic tiled Triton kernel of ``flash_mla_sm120_triton``
when ``SGLANG_SM120_FLASHMLA_BACKEND=triton`` and the DeepSeek-V4.1 SM120
switches are on (see ``sparse_decode`` and ``epilogue``).
"""
