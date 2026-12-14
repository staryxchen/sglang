"""Multimodal preprocessing at the V4.1 CP model boundary.

Scheduler image hash IDs remain untouched. Only model-facing IDs are remapped,
and image embeddings are constructed in full token order before CP sharding.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


MULTIMODAL_CP8_ENV = "SGLANG_DSV41_MULTIMODAL_CP8"


def multimodal_cp8_enabled() -> bool:
    return os.environ.get(MULTIMODAL_CP8_ENV, "0").lower() in {
        "1", "true", "yes", "on"
    }


def validate_multimodal_cp8(
    config, *, parallel=None, cp_strategy=None, encoder_replay=False
) -> None:
    """Admit single-stage image CP without enabling the PP2 text port."""
    if not (encoder_replay or multimodal_cp8_enabled()):
        raise ValueError(
            "This CP port accepts text requests only unless "
            f"{MULTIMODAL_CP8_ENV}=1 is explicitly enabled"
        )
    if parallel is None:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
    if cp_strategy is None:
        from sglang.srt.layers.cp.utils import get_cp_strategy

        strategy = get_cp_strategy()
        cp_strategy = strategy.kind.cli_value if strategy is not None else "none"
    topology = (
        parallel.pp_group.world_size,
        parallel.tp_group.world_size,
        parallel.attn_cp_size,
        parallel.moe_ep_size,
        parallel.attn_dp_size,
    )
    cp_size = parallel.attn_cp_size
    expected = (1, cp_size, cp_size, cp_size, 1)
    supported_size = cp_size in (2, 4, 8) if encoder_replay else cp_size == 8
    if not supported_size or topology != expected or cp_strategy != "interleave":
        raise ValueError(
            "V4.1 multimodal CP requires PP1/TP=CP=EP (2/4/8 for encoder replay, "
            "otherwise CP8), attention DP1 and interleave CP"
        )
    if (
        getattr(config, "model_type", None) != "deepseek_v41"
        or getattr(config, "vision_n_layers", 0) <= 0
        or getattr(config, "language_model_only", False)
    ):
        raise ValueError("V4.1 multimodal CP requires the checkpoint's vision model")


def prepare_multimodal_cp_inputs(
    model, forward_batch, input_embeds=None, *, encoder_replay=False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse native image/cache/chunk handling before the runner slices rows.

    No scheduler input IDs, positions, request lengths or KV locations are
    rewritten. Native preparation owns vision inference and feature caching.
    """
    validate_multimodal_cp8(model.config, encoder_replay=encoder_replay)
    if forward_batch.contains_audio_inputs() or forward_batch.contains_video_inputs():
        raise ValueError("V4.1 multimodal CP currently supports image inputs only")
    model_ids, embeddings = model.prepare_language_model_inputs(
        forward_batch.input_ids, forward_batch, input_embeds
    )
    if embeddings is None:
        # A cached/chunked request can retain MM metadata while this extend
        # contains only text. All IDs have still passed native remapping.
        embeddings = model.get_input_embeddings()(model_ids)
    if model_ids.shape != forward_batch.input_ids.shape:
        raise ValueError("Multimodal preparation changed the CP token layout")
    if (
        embeddings.ndim != 2
        or embeddings.shape[0] != model_ids.numel()
        or embeddings.shape[1] != model.config.hidden_size
        or embeddings.device != model_ids.device
    ):
        raise ValueError("Multimodal CP requires full-order token embeddings")
    return model_ids, embeddings
