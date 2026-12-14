from copy import copy

import torch

SWA_REPLAY_TOKENS = 128


def run_encoder_swa_replay(
    worker, batch, *, capture_hidden_mode=None, replay_draft_swa=None
):
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        resolve_capture_hidden_mode,
    )

    runner = worker.model_runner
    window = runner.token_to_kv_pool.request_window
    if window is None or not batch.forward_mode.is_extend_without_speculative():
        return
    reset_indices = []
    rows = []
    staged_draft_rows = []
    rebuilt_requests = []
    replay_offset = 0
    for i, reset in enumerate(batch.encoder_swa_reset):
        end = batch.prefix_lens[i]
        req = batch.reqs[i]
        restore_start = getattr(req, "_flexkv_draft_swa_restore_start", None)
        restored_without_draft = (
            replay_draft_swa is not None
            and restore_start is not None
            and getattr(req, "_flexkv_swa_evicted_seqlen", None) == end
        )
        if not (reset or restored_without_draft):
            continue
        if end % 2:
            raise ValueError(
                "encoder SWA replay requires an even cached-prefix boundary"
            )
        reset_indices.append(i)
        if end:
            start = max(0, end - SWA_REPLAY_TOKENS)
            rows.append((i, start, end))
            if restored_without_draft and batch.extend_lens[i] < SWA_REPLAY_TOKENS:
                write_start = max(start, restore_start)
                staged_draft_rows.extend(
                    range(
                        replay_offset + write_start - start, replay_offset + end - start
                    )
                )
                rebuilt_requests.append((req, end))
            replay_offset += end - start
    if rows and any(
        getattr(batch, name, None) is not None
        for name in ("input_embeds", "replace_embeds", "replace_positions")
    ):
        from sglang.srt.environ import envs

        if envs.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY.get():
            raise ValueError("Serial encoder SWA replay cannot reconstruct custom input embeddings")
    if reset_indices:
        indices = _to_device(reset_indices, torch.int64, runner.device)
        window.reset(batch.req_pool_indices[indices])
    if not rows:
        return

    model = runner.model.model
    capture_hidden_mode = resolve_capture_hidden_mode(batch, runner, capture_hidden_mode)
    if getattr(model, "hc_pre_from_prev_sublayer", False):
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import (
            get_disagg,
            get_exec,
            max_prefill_buffer_tokens,
        )

        serial = envs.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY.get()
        tbo = get_exec().overlap.enable_two_batch_overlap
        if serial and tbo:
            raise ValueError("Serial encoder SWA folding requires TBO disabled")
        eligible = (
            not staged_draft_rows
            and (serial or (tbo and getattr(model, "_cake_weight_stager", None) is None))
            and envs.SGLANG_DSV41_CUDA_FOLD_ENCODER_SWA_REPLAY.get()
            and getattr(runner, "canary_manager", None) is None
            and not get_exec().features.enable_return_routed_experts
            and not get_exec().features.enable_return_indexer_topk
            and _can_fold_cp_tbo(
                batch,
                model,
                rows,
                buffer_rows=max_prefill_buffer_tokens(),
                min_rows=(
                    envs.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.get()
                    if serial else 1024
                ),
                full_capture=capture_hidden_mode == CaptureHiddenMode.FULL,
                dspark=getattr(runner, "spec_algorithm", None) is not None
                and runner.spec_algorithm.is_dspark()
                and get_disagg().disaggregation_mode in ("null", "prefill"),
            )
        )
        if serial:
            reason, local_rows = _serial_fold_admission(
                batch, model, rows, buffer_rows=max_prefill_buffer_tokens()
            )
            if not eligible:
                reason = "common_gate"
            _note_serial_fold(runner, reason, batch, rows, local_rows)
            if eligible and reason == "serial_fold":
                with torch.profiler.record_function("dsv41.encoder_replay.serial_fold"):
                    return _build_folded_extend(batch=batch, runner=runner, rows=rows)
        elif eligible and tbo and getattr(model, "_cake_weight_stager", None) is None:
            return _build_folded_extend(batch=batch, runner=runner, rows=rows)

    replay = _build_replay_batch(batch=batch, runner=runner, rows=rows)
    fb = ForwardBatch.init_new(
        replay,
        runner,
        capture_hidden_mode=(
            CaptureHiddenMode.FULL if staged_draft_rows else CaptureHiddenMode.NULL
        ),
        return_hidden_states_before_norm=False,
    )
    fb.encoder_swa_replay = True
    fb.encoder_swa_replay_encoder_only = (
        not staged_draft_rows
        and getattr(model, "hc_pre_from_prev_sublayer", False)
        and _can_skip_decoder_layers(
            getattr(model, "late_layer_start", None),
            batch.extend_lens,
            rows,
            full_capture=capture_hidden_mode == CaptureHiddenMode.FULL,
            return_logprob=getattr(batch, "return_logprob", False),
            logprob_start_lens=getattr(batch, "extend_logprob_start_lens", None),
        )
    )
    result = runner.forward(fb)
    if staged_draft_rows:
        hidden = result.logits_output.hidden_states
        if hidden is None or hidden.shape[0] != replay_offset:
            raise RuntimeError(
                "DSpark SWA replay needs one hidden row per replayed token"
            )
        indices = _to_device(staged_draft_rows, torch.int64, runner.device)
        replay_draft_swa(
            target_hidden=hidden[indices],
            positions=fb.positions[indices],
            forward_batch=fb,
            token_indices=indices,
        )
        for req, end in rebuilt_requests:
            req._flexkv_swa_evicted_seqlen = end - runner.token_to_kv_pool.page_size


def _can_skip_decoder_layers(
    boundary,
    extend_lens,
    rows,
    *,
    full_capture=False,
    return_logprob=False,
    logprob_start_lens=None,
):
    return (
        boundary is not None
        and not full_capture
        and all(
            extend_lens[i] >= SWA_REPLAY_TOKENS
            and (
                not return_logprob
                or (
                    logprob_start_lens is not None
                    and logprob_start_lens[i] >= extend_lens[i]
                )
            )
            for i, _, _ in rows
        )
    )


def _can_fold_cp_tbo(
    batch, model, rows, *, buffer_rows, min_rows=1024, full_capture=False, dspark=False
):
    if not 0 <= min_rows < (1 << 63):
        raise ValueError("Encoder SWA folding minimum tokens must be a nonnegative int64")
    ratios = getattr(getattr(model, "config", None), "compress_ratios", None)
    if ratios is None or any(ratio not in (0, 1, 2) for ratio in ratios):
        return False
    count = batch.extend_num_tokens + sum(end - start for _, start, end in rows)
    if not min_rows <= count <= buffer_rows or (full_capture and not dspark):
        return False
    if model.late_layer_start is not None and not _can_skip_decoder_layers(
        model.late_layer_start, batch.extend_lens, rows
    ):
        return False
    return not batch.return_logprob or all(
        start >= size
        for start, size in zip(
            batch.extend_logprob_start_lens, batch.extend_lens, strict=True
        )
    )


def _serial_fold_admission(batch, model, rows, *, buffer_rows):
    from sglang.srt.layers.cp.padding import interleave_rank_lengths, physical_rank_rows
    from sglang.srt.runtime_context import get_parallel

    if not getattr(model, "_cake_megamoe_ready", False):
        return "cake_not_ready", 0
    parallel = get_parallel()
    if (
        parallel.pp_size != 1
        or parallel.tp_size != 8
        or parallel.attn_cp_size != 8
        or parallel.moe_ep_size != 8
        or parallel.attn_dp_size != 1
        or parallel.cp_strategy != "interleave"
    ):
        return "topology", 0
    if any(item is not None for item in (batch.multimodal_inputs or [])) or any(
        getattr(req, "multimodal_inputs", None) is not None for req in batch.reqs
    ):
        return "multimodal", 0
    if getattr(batch, "input_embeds", None) is not None or getattr(batch, "replace_embeds", None) is not None:
        return "input_embeddings", 0
    count = batch.extend_num_tokens + sum(end - start for _, start, end in rows)
    local_rows = physical_rank_rows(
        interleave_rank_lengths(count, parallel.attn_cp_size), parallel.attn_cp_size
    )
    global_rows = (count + parallel.tp_size - 1) // parallel.tp_size * parallel.tp_size
    if max(global_rows, local_rows * parallel.attn_cp_size) > buffer_rows:
        return "padded_buffer_capacity", local_rows
    capacity = getattr(model, "_cake_max_tokens_per_rank", 0)
    if capacity <= 0 or local_rows > capacity:
        return "cake_capacity", local_rows
    return "serial_fold", local_rows


def _note_serial_fold(runner, reason, batch, rows, local_rows):
    import logging

    noted = getattr(runner, "_encoder_serial_fold_noted", None)
    if noted is None:
        noted = runner._encoder_serial_fold_noted = set()
    if reason not in noted:
        noted.add(reason)
        logging.getLogger(__name__).info(
            "Encoder SWA serial fold: path=%s new_rows=%d replay_rows=%d local_rows=%d",
            reason, batch.extend_num_tokens, sum(end - start for _, start, end in rows), local_rows,
        )


def _build_folded_extend(*, batch, runner, rows):
    replay_lens = [0] * len(batch.reqs)
    for i, start, end in rows:
        replay_lens[i] = end - start
    ids, locations = [], []
    metadata = getattr(runner.req_to_token_pool, "_cpu_kv_slots", None)
    offset = 0
    for req, prefix, old, size in zip(
        batch.reqs, batch.prefix_lens, replay_lens, batch.extend_lens, strict=True
    ):
        if old:
            ids.append(
                _to_device(
                    req.full_untruncated_fill_ids[prefix - old : prefix],
                    batch.input_ids.dtype,
                    runner.device,
                )
            )
            sink = batch.out_cache_loc.new_zeros(old)
            if metadata is not None:
                metadata.bind(sink, torch.zeros(old, dtype=sink.dtype))
            locations.append(sink)
        ids.append(batch.input_ids[offset : offset + size])
        locations.append(batch.out_cache_loc[offset : offset + size])
        offset += size
    folded = copy(batch)
    folded.input_ids = torch.cat(ids)
    folded.out_cache_loc = metadata.cat(locations) if metadata is not None else torch.cat(locations)
    folded.prefill_input_ids_cpu = None
    folded.prefix_lens = [
        p - n for p, n in zip(batch.prefix_lens, replay_lens, strict=True)
    ]
    folded.extend_lens = [
        n + old for n, old in zip(batch.extend_lens, replay_lens, strict=True)
    ]
    folded.extend_num_tokens = sum(folded.extend_lens)
    if batch.extend_logprob_start_lens is not None:
        folded.extend_logprob_start_lens = [
            p + n
            for p, n in zip(batch.extend_logprob_start_lens, replay_lens, strict=True)
        ]
    if batch.global_num_tokens is not None:
        folded.global_num_tokens = [folded.extend_num_tokens]
    folded.engram_history = _engram_history(batch.reqs, folded.prefix_lens, runner)
    floor = _to_device(
        [
            p if old else 0
            for p, old in zip(folded.prefix_lens, replay_lens, strict=True)
        ],
        torch.int64,
        runner.device,
    )
    lengths = _to_device(folded.extend_lens, torch.int64, runner.device)
    return folded, torch.repeat_interleave(
        floor, lengths, output_size=folded.extend_num_tokens
    )


def drop_folded_dspark_rows(
    logits_output, *, extend_lens, folded_extend_lens, tail_lens=None
):
    hidden = logits_output.hidden_states
    token_indices = logits_output.hidden_states_token_indices
    if token_indices is not None:
        if (
            tail_lens is None
            or hidden is None
            or sum(tail_lens) != token_indices.numel()
            or hidden.shape[0] != token_indices.numel()
        ):
            raise RuntimeError(
                "Folded DSpark prefill has invalid decoder-tail metadata"
            )
        original_indices = []
        end = 0
        for size, tail_size in zip(extend_lens, tail_lens, strict=True):
            if tail_size > size:
                raise RuntimeError("A folded DSpark decoder tail includes replay rows")
            end += size
            original_indices.extend(range(end - tail_size, end))
        logits_output.hidden_states_token_indices = _to_device(
            original_indices, token_indices.dtype, token_indices.device
        )
        return
    if hidden is None or hidden.shape[0] != sum(folded_extend_lens):
        raise RuntimeError(
            "Folded DSpark prefill requires a full target hidden capture"
        )
    offset = 0
    live = []
    for size, folded_size in zip(extend_lens, folded_extend_lens, strict=True):
        offset += folded_size
        live.append(hidden[offset - size : offset])
    logits_output.hidden_states = torch.cat(live)


def _build_replay_batch(*, batch, runner, rows):
    indices, starts, ends = map(list, zip(*rows))
    reqs = [batch.reqs[i] for i in indices]
    slots = [int(batch.req_pool_indices_cpu[i]) for i in indices]
    lengths = [end - start for start, end in zip(starts, ends)]
    req_to_token = runner.req_to_token_pool.req_to_token

    replay = copy(batch)
    replay.reqs = reqs
    replay.input_ids = _to_device(
        [
            token
            for req, start, end in zip(reqs, starts, ends)
            for token in req.full_untruncated_fill_ids[start:end]
        ],
        torch.int64,
        runner.device,
    )
    replay.prefill_input_ids_cpu = None
    replay.req_pool_indices = _to_device(
        slots, batch.req_pool_indices.dtype, runner.device
    )
    replay.req_pool_indices_cpu = torch.tensor(slots, dtype=torch.int64)
    replay.prefix_lens = starts
    replay.extend_lens = lengths
    replay.extend_num_tokens = sum(lengths)
    if batch.global_num_tokens is not None:
        replay.global_num_tokens = [replay.extend_num_tokens]
        replay.global_num_tokens_for_logprob = [len(reqs)]
    replay.seq_lens = _to_device(ends, torch.int64, runner.device)
    replay.seq_lens_cpu = torch.tensor(ends, dtype=torch.int64)
    replay.seq_lens_sum = sum(ends)
    replay.orig_seq_lens = replay.seq_lens
    locations = [req_to_token[slot, start:end] for slot, start, end in zip(slots, starts, ends)]
    metadata = getattr(runner.req_to_token_pool, "_cpu_kv_slots", None)
    if metadata is None:
        replay.out_cache_loc = torch.cat(locations).long()
    else:
        joined = metadata.cat(locations)
        replay.out_cache_loc = joined if joined.dtype == torch.int64 else metadata.clone(joined, dtype=torch.int64)
    replay.return_logprob = False
    replay.top_logprobs_nums = None
    replay.token_ids_logprobs = None
    replay.extend_logprob_start_lens = lengths
    replay.extend_input_logprob_token_ids = None
    replay.is_prefill_only = True
    replay.spec_info = None
    replay.sampling_info = None
    replay.has_grammar = False
    replay.multimodal_inputs = (
        [batch.multimodal_inputs[i] for i in indices]
        if batch.multimodal_inputs is not None
        else [None] * len(reqs)
    )
    replay.engram_history = _engram_history(reqs, starts, runner)
    return replay


def _engram_history(reqs, starts, runner):
    hasher = runner.model.model.engram_hasher
    if hasher is None:
        return None
    n = hasher.max_ngram_size - 1
    history = []
    for req, start in zip(reqs, starts):
        ids = list(req.full_untruncated_fill_ids[max(0, start - n) : start])
        history.append([0] * (n - len(ids)) + ids)
    return _to_device(history, torch.int32, runner.device)


def _to_device(values, dtype, device):
    tensor = torch.tensor(
        values, dtype=dtype, pin_memory=str(device).startswith("cuda")
    )
    return tensor.to(device, non_blocking=True)
