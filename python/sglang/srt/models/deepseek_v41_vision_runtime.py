"""Image DP, packed eager ViT and chunk lookahead for interleave CP."""

import logging

import torch

from sglang.srt.arg_groups.dsv41_vision import resolve_dsv41_vision_limits
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult
from sglang.srt.models.deepseek_v41_vision_plan import (
    append_prefetch,
    plan_required,
    underfilled_ranks,
)
from sglang.srt.models.deepseek_v41_vision_queue import ImageQueue
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    image_token_types,
    materialize_image_gpu,
)

logger = logging.getLogger(__name__)


def gather_image_spans(local, work, group, hidden_size, device, dtype):
    """One padded AllGather, with metadata-derived sizes and independent cache storage."""
    if not work.items:
        return []
    counts = [occ.end - occ.start for occ in work.items]
    sizes = [0] * group.world_size
    for owner, count in zip(work.owners, counts):
        sizes[owner] += count
    width = max(sizes)
    packed = torch.zeros((width, hidden_size), device=device, dtype=dtype)
    cursor = 0
    for i, owner in enumerate(work.owners):
        if owner == group.rank_in_group:
            span = local[i]
            if span.shape != (counts[i], hidden_size):
                raise ValueError(
                    "ViT image span does not match the preprocessed token layout"
                )
            packed[cursor : cursor + counts[i]].copy_(span)
            cursor += counts[i]
    gathered = group.all_gather(packed, dim=0)
    offsets = [rank * width for rank in range(group.world_size)]
    spans = []
    for i, (count, owner) in enumerate(zip(counts, work.owners)):
        if owner == group.rank_in_group:
            span = local[i]
        else:
            span = gathered.narrow(0, offsets[owner], count).clone()
        spans.append(span)
        offsets[owner] += count
    return spans


class V41VisionRuntime:
    def __init__(self, model, group, options):
        self.model = model
        self.group = group
        self.rank = group.rank_in_group
        self.cap, self.target = resolve_dsv41_vision_limits(model.config, options)
        self.queue = ImageQueue()
        logger.info(
            "V4.1 vision DP: ranks=%d, per-rank forward cap=%d patches, "
            "tail target=%d patches, eager packed ViT and per-rank LRU",
            group.world_size,
            self.cap,
            self.target,
        )

    def _validate_occurrence(self, occ):
        h, w = occ.shape
        r = self.model.config.vision_downsample_ratio
        count = 2 + ((h + r - 1) // r) * (((w + r - 1) // r) + 1)
        if occ.end - occ.start != count:
            raise ValueError("Image offsets disagree with the preprocessed patch grid")
        precomputed = getattr(occ.item, "precomputed_embeddings", None)
        if isinstance(precomputed, torch.Tensor) and (
            precomputed.shape[-1] != self.model.config.hidden_size
            or precomputed.numel() != count * self.model.config.hidden_size
        ):
            raise ValueError("Precomputed image embedding has an invalid span shape")

    def _encode_batch(self, occurrences):
        model = self.model
        device, dtype = model.image_start.device, model.image_start.dtype
        shapes = [occ.shape for occ in occurrences]
        inputs, encoded_indices, spans = [], [], [None] * len(occurrences)
        for i, occ in enumerate(occurrences):
            item = occ.item
            item.reconstruct(device.index, ipc_consumer_count=model.tp_size)
            precomputed = getattr(item, "precomputed_embeddings", None)
            if precomputed is not None:
                spans[i] = (
                    torch.as_tensor(precomputed, device=device, dtype=dtype)
                    .reshape(-1, model.config.hidden_size)
                    .clone()
                )
                continue
            pixels = torch.as_tensor(item.feature, device=device)
            plan = item.model_specific_data.get(GPU_PLAN_KEY)
            patches = (
                materialize_image_gpu(pixels, plan) if plan is not None else pixels
            )
            inputs.append(patches.to(dtype))
            encoded_indices.append(i)
        if inputs:
            with torch.profiler.record_function("v41.vision.vit_batch"):
                outputs = model.vision.forward_batch(
                    inputs, [shapes[i] for i in encoded_indices]
                )
            with torch.profiler.record_function("v41.vision.aligner_and_span"):
                for i, features in zip(encoded_indices, outputs):
                    h, w = shapes[i]
                    features = model.aligner(features, h, w)
                    r = model.config.vision_downsample_ratio
                    types = image_token_types((h + r - 1) // r, (w + r - 1) // r).to(
                        device
                    )
                    span = torch.empty(
                        (len(types), model.config.hidden_size),
                        device=device,
                        dtype=dtype,
                    )
                    span[types == 0] = model.image_start
                    span[types == 1] = features.to(dtype)
                    span[types == 2] = model.image_newline
                    span[types == 3] = model.image_end
                    spans[i] = span
        return spans

    def _encode(self, work):
        local = {}
        for indices in work.batches[self.rank]:
            with torch.profiler.record_function("v41.vision.microbatch"):
                results = self._encode_batch([work.items[i] for i in indices])
            local.update(zip(indices, results))
        with torch.profiler.record_function("v41.vision.all_gather"):
            return gather_image_spans(
                local,
                work,
                self.group,
                self.model.config.hidden_size,
                self.model.image_start.device,
                self.model.image_start.dtype,
            )

    def _agree_work(self, plan, work, misses):
        """Agree before any rank skips or enters the embedding collective.

        LRU contents and lookahead cursors are process-local. In the usual case
        the independently planned work is identical. On disagreement, discard
        speculative work for this step and encode the union of required misses
        in the common required-image order. This also replaces local hits with
        the newly gathered span, keeping every rank's current output consistent.
        """
        if self.group.world_size == 1:
            return work
        config = (
            self.cap,
            self.target,
            self.model.config.hidden_size,
            str(self.model.image_start.dtype),
        )
        layout = (
            plan.token_count,
            tuple(occ.key for occ in plan.required),
            tuple((p.key, p.src, p.dst, p.count) for p in plan.pieces),
        )
        execution = (
            tuple(occ.key for occ in work.items),
            tuple(work.owners),
            tuple(tuple(tuple(batch) for batch in rank) for rank in work.batches),
        )
        missing = tuple(occ.key for occ in misses)
        # CPU control collective: no image tensors or GPU-to-CPU synchronization.
        states = self.group.all_gather_object((config, layout, execution, missing))
        if any(state[:2] != states[0][:2] for state in states):
            raise ValueError("V4.1 vision ranks disagree on configuration or image layout")
        if all(state[2:] == states[0][2:] for state in states):
            return work
        required_misses = {key for state in states for key in state[3]}
        if self.rank == 0:
            logger.warning(
                "V4.1 vision rank plans differ; rebuilding %d required image spans "
                "with a common plan and skipping speculative encoding this step",
                len(required_misses),
            )
        return plan_required(
            [occ for occ in plan.required if occ.key in required_misses],
            self.group.world_size,
            self.cap,
            self.target,
        )

    def prepare_embeddings(self, input_ids, forward_batch):
        # Resolve the live process-local cache; it is shared across requests.
        from sglang.srt.managers import mm_schedule

        cache = mm_schedule.embedding_cache
        if cache is None:
            raise RuntimeError(
                "Multimodal embedding cache must be initialized before ViT"
            )
        with torch.profiler.record_function("v41.vision.plan"):
            plan = self.queue.prepare(forward_batch)
            if plan.token_count > input_ids.numel():
                raise ValueError(
                    "Image queue token ranges exceed the unsplit forward input"
                )
            outputs, misses = {}, []
            for occ in plan.required:
                self._validate_occurrence(occ)
                entry = cache.get_single(occ.key)
                if entry is None:
                    misses.append(occ)
                else:
                    outputs[occ.key] = entry.embedding
                    plan.mark_ready(occ)
            work = plan_required(misses, self.group.world_size, self.cap, self.target)
            selected = {occ.key for occ in work.items}
            # A disabled cache cannot retain prefetch results across chunks.
            if self.target and cache.max_size > 0:
                for occ in plan.future:
                    if not underfilled_ranks(work, self.target):
                        break
                    if occ.key in selected:
                        continue
                    entry = cache.get_single(occ.key)
                    if entry is not None:
                        plan.mark_ready(occ)
                        continue
                    self._validate_occurrence(occ)
                    if not append_prefetch(work, occ, self.cap, self.target):
                        continue
                    selected.add(occ.key)
            work = self._agree_work(plan, work, misses)
        if work.items:
            with torch.profiler.record_function("v41.vision.encode"):
                spans = self._encode(work)
            for occ, span in zip(work.items, spans):
                cache.set(occ.key, EmbeddingResult(embedding=span))
                # Strong step-local refs survive even if following insertions evict them.
                outputs[occ.key] = span
                plan.mark_ready(occ)
        with torch.profiler.record_function("v41.vision.scatter"):
            embed_tokens = self.model.get_input_embeddings()
            embeddings = embed_tokens(
                input_ids.clamp(min=0, max=embed_tokens.num_embeddings - 1)
            )
            for piece in plan.pieces:
                span = outputs[piece.key]
                if span.is_cuda:
                    # LRU eviction on a later stream must not reuse pending source storage.
                    span.record_stream(torch.cuda.current_stream(span.device))
                embeddings[piece.dst : piece.dst + piece.count].copy_(
                    span[piece.src : piece.src + piece.count]
                )
        forward_batch.mm_input_embeds = embeddings
        return embeddings
