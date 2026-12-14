"""Validate the prefill scheduler's target and shared-clock constraints."""

import math

from sglang.srt.arg_groups.fields.schedule import normalize_schedule_policy
from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view


def validate_prefill_ttft(server_args):
    cfg = resolving_view(server_args)
    policy = normalize_schedule_policy(cfg.schedule_policy)
    if policy != "ttft-target":
        return
    if (
        cfg.prefill_ttft_target_s is None
        or not math.isfinite(cfg.prefill_ttft_target_s)
        or cfg.prefill_ttft_target_s <= 0
    ):
        raise ValueError(
            "--schedule-policy ttft-target requires a positive --prefill-ttft-target-s"
        )
    if (
        not math.isfinite(cfg.prefill_ttft_throughput)
        or cfg.prefill_ttft_throughput <= 0
    ):
        raise ValueError("--prefill-ttft-throughput must be finite and positive")
    if cfg.prefill_ttft_overload_objective not in ("max-on-time", "min-total"):
        raise ValueError("Invalid --prefill-ttft-overload-objective")
    if cfg.pp_size != 1:
        raise ValueError(
            "--schedule-policy ttft-target requires --pp-size 1 for a shared scheduling clock"
        )
    if cfg.disaggregation_mode == "decode":
        raise ValueError(
            "--schedule-policy ttft-target requires a worker that runs prefill"
        )
    if cfg.schedule_policy != policy:
        declare_resolution(server_args, "validate_prefill_ttft", schedule_policy=policy)
