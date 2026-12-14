"""Local compressor projection followed by one CP gather.

The historical filename is retained for import compatibility. There is no
shape table, global-M padding, precision probe, or request-time tuning here.
Only token-independent projection is moved before communication; pooling,
normalization, RoPE and cache publication remain in the attention backend.
"""

from typing import Optional, Tuple

import torch

from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.layers.cp.utils import cp_materialize_global_token_order

Projection = Tuple[torch.Tensor, Optional[torch.Tensor]]


def _local_projection(compressor, x, batch, total: int) -> Projection:
    if compressor.compress_ratio == 1:
        # Request FP32 output so split-K partials cannot be stored in a BF16
        # output buffer. Convert only the completed projection back to BF16
        # for the existing communication/cache contract. Do not toggle the
        # process-wide reduced-precision-reduction flag or dispatch via HPC.
        packet = torch.mm(
            x, compressor.wkv.weight.t(), out_dtype=torch.float32
        ).to(torch.bfloat16)
        gathered = cp_materialize_global_token_order(
            packet.contiguous(), batch, torch.cuda.current_stream()
        )[:total]
        return gathered, None

    if not compressor.use_fused_gate:
        raise ValueError("SM120 CP ratio-2 compressor requires fused KV/score weights")
    # The loaded [2D, H] weight yields one contiguous [local_M, 2D] FP32 packet.
    packet = compressor.project_fused(x)
    gathered = cp_materialize_global_token_order(
        packet.contiguous(), batch, torch.cuda.current_stream()
    )[:total]
    width = packet.shape[-1] // 2
    return gathered[:, :width], gathered[:, width:]


class LocalCPProjection:
    """Installed only for the SM120 Flash CP8 topology by the owning backend."""

    def project(
        self, layer, x, batch, total: int, global_rows: int
    ) -> Optional[Projection]:
        metadata = batch.attn_cp_metadata
        if not (
            layer.compress_ratio in (1, 2)
            and 0 <= int(layer.layer_id) <= 20
            and global_rows == total
            and total > 0
            and isinstance(metadata, InterleaveContextParallelMetadata)
            and metadata.gather_index is None
            and metadata.total_seq_lens == total
            and batch.forward_mode.is_extend_without_speculative()
        ):
            return None
        if not (
            x.ndim == 2
            and x.shape[1] == 5120
            and x.is_cuda
            and x.dtype == torch.bfloat16
        ):
            raise ValueError(
                "CP compressor input must be a CUDA BF16 [local_M, 5120] tensor"
            )
        return _local_projection(layer.compressor, x.contiguous(), batch, total)
