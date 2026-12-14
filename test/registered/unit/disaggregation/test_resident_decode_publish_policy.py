"""Ports of SGLang !167 (weight only) and !206 for CUDA prebuilt batches."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.decode_schedule_batch_mixin import ScheduleBatchDisaggregationDecodeMixin
from sglang.srt.disaggregation.utils import can_skip_resident_decode_insert
from sglang.srt.environ import envs


@pytest.mark.parametrize("setting", [None, "0", "1"])
@pytest.mark.parametrize("tail_only", [False, True])
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_prebuilt_registration_policy(monkeypatch, setting, tail_only, external, streaming):
    name = envs.SGLANG_DISAGG_DECODE_CACHE_UNFINISHED_REQ.name
    if setting is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, setting)
    request = NS(output_ids=[7], grammar=None, swa_branching_seqlen=None,
                 kv=NS(swa_branching_seqlen=None), disagg_swa_tail_only=tail_only,
                 session=NS(streaming=True) if streaming else None,
                 origin_input_ids=[1, 2], cached_tokens=0)
    batch = NS(reqs=[request], tree_cache=Mock(), device="cpu",
               req_pool_indices=torch.tensor([0]),
               spec_algorithm=NS(build_disagg_draft_input=lambda *a: None))
    disagg = NS(disaggregation_mode="decode", disaggregation_decode_enable_radix_cache=True,
                disaggregation_decode_enable_offload_kvcache=False)
    memory = NS(enable_hierarchical_cache=False, enable_flexkv=external,
                radix_cache_backend="radix", enable_unified_cache_external_linker=False)
    future_map = Mock()
    with patch("sglang.srt.disaggregation.utils.get_disagg", return_value=disagg), \
         patch("sglang.srt.disaggregation.utils.get_memory", return_value=memory), \
         patch("sglang.srt.disaggregation.decode_schedule_batch_mixin.checkpoint_kv_cache") as checkpoint:
        ScheduleBatchDisaggregationDecodeMixin.process_prebuilt(batch, future_map)
    assert checkpoint.call_count == int(not tail_only and (setting == "1" or external or streaming))
    assert batch.input_ids is None
    assert future_map.stash.call_args.args[1].bonus_tokens.tolist() == [7]
    assert batch.req_pool_indices.tolist() == [0]
    assert request.output_ids == [7]


@pytest.mark.parametrize("field,value", [
    ("disaggregation_mode", "prefill"),
    ("disaggregation_decode_enable_radix_cache", False),
    ("disaggregation_decode_enable_offload_kvcache", True),
    ("enable_hierarchical_cache", True), ("enable_flexkv", True),
    ("radix_cache_backend", "flexkv"), ("enable_unified_cache_external_linker", True),
])
def test_external_and_non_decode_conditions_fail_closed(field, value):
    disagg = NS(disaggregation_mode="decode", disaggregation_decode_enable_radix_cache=True,
                disaggregation_decode_enable_offload_kvcache=False)
    memory = NS(enable_hierarchical_cache=False, enable_flexkv=False,
                radix_cache_backend="radix", enable_unified_cache_external_linker=False)
    target = disagg if hasattr(disagg, field) else memory
    setattr(target, field, value)
    with patch("sglang.srt.disaggregation.utils.get_disagg", return_value=disagg), \
         patch("sglang.srt.disaggregation.utils.get_memory", return_value=memory):
        assert not can_skip_resident_decode_insert(NS(session=None))


def test_l2_weight_default_and_explicit_override(monkeypatch):
    name = envs.SGLANG_FLEXKV_TTFT_L2_RELOAD_WEIGHT.name
    monkeypatch.delenv(name, raising=False)
    assert envs.SGLANG_FLEXKV_TTFT_L2_RELOAD_WEIGHT.get() == 0.35
    monkeypatch.setenv(name, "0.15")
    assert envs.SGLANG_FLEXKV_TTFT_L2_RELOAD_WEIGHT.get() == 0.15
