"""Prefill MM ID buffers preserve processor output and both request codecs."""

import copy
import pickle
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.mm_utils import compact_mm_input_ids
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="stage-b-test-cpu-intel")


def request(ids, mm):
    return TokenizedGenerateReqInput(
        input_text="",
        input_ids=ids,
        input_embeds=None,
        mm_inputs=mm,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


def test_primary_ids_share_buffer_without_mutating_processor():
    ids = list(range(4096))
    primary = array("q", ids)
    mm = MultimodalProcessorOutput(mm_items=[], input_ids=ids)
    compact = compact_mm_input_ids(mm, primary, ids)
    assert compact is not mm
    assert compact.input_ids is primary
    assert mm.input_ids is ids
    assert isinstance(mm.input_ids, list)
    padded = compact.input_ids[:]
    padded[0] = -1
    assert primary[0] == ids[0] == 0


def test_distinct_ids_are_not_replaced_by_primary_buffer():
    ids = list(range(4096))
    mm = MultimodalProcessorOutput(mm_items=[], input_ids=ids.copy())
    primary = array("q", [-1] * len(ids))
    compact = compact_mm_input_ids(mm, primary, ids)
    assert compact.input_ids is not primary
    assert list(compact.input_ids) == ids


def test_padded_ids_keep_int64_sentinels_and_none_primary():
    padded = [-(1 << 63), (1 << 63) - 1] * 2048
    mm = MultimodalProcessorOutput(mm_items=[], padded_input_ids=padded)
    compact = compact_mm_input_ids(mm, None)
    assert compact.input_ids is None
    assert compact.padded_input_ids.typecode == "q"
    assert list(compact.padded_input_ids) == padded
    assert mm.padded_input_ids is padded


def test_small_existing_buffer_and_empty_fields_are_noops():
    for ids in (None, [], [1] * 4095, array("q", range(4096))):
        mm = MultimodalProcessorOutput(mm_items=[], input_ids=ids)
        assert compact_mm_input_ids(mm, None) is mm


def test_both_codecs_preserve_ids_and_pickle_aliases():
    ids = list(range(4096))
    primary = array("q", ids)
    mm = MultimodalProcessorOutput(
        mm_items=[], input_ids=ids, padded_input_ids=ids.copy()
    )
    compact = request(primary, compact_mm_input_ids(mm, primary, ids))
    restored = pickle.loads(pickle.dumps(compact, protocol=pickle.HIGHEST_PROTOCOL))
    assert restored.input_ids is restored.mm_inputs.input_ids
    assert list(restored.mm_inputs.padded_input_ids) == ids
    deduplicated = request(
        primary,
        compact_mm_input_ids(
            MultimodalProcessorOutput(mm_items=[], input_ids=ids), primary, ids
        ),
    )
    duplicated = request(
        primary,
        MultimodalProcessorOutput(mm_items=[], input_ids=ids),
    )
    assert len(pickle.dumps(deduplicated)) < len(pickle.dumps(duplicated))
    decoded = msgpack_decode(msgpack_encode(compact))
    assert isinstance(decoded.mm_inputs.input_ids, array)
    assert list(decoded.input_ids) == list(decoded.mm_inputs.input_ids) == ids
    assert list(decoded.mm_inputs.padded_input_ids) == ids
    legacy = msgpack_decode(msgpack_encode(duplicated))
    assert isinstance(legacy.mm_inputs.input_ids, list)
    assert legacy.mm_inputs.input_ids == ids


def test_array_modality_count_padding_and_tensor_metadata():
    ids = list(range(4096))
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[(2, 5)],
        pad_value=-99,
        feature=torch.ones(2, 3),
        model_specific_data={"n_vit_h": 1, "n_vit_w": 2},
    )
    mm = MultimodalProcessorOutput(mm_items=[item], input_ids=ids)
    primary = array("q", ids)
    compact = compact_mm_input_ids(mm, primary, ids)
    assert compact.mm_items[0] is item
    assert compact.mm_items[0].model_specific_data == item.model_specific_data
    expected = MultimodalProcessorOutput.build_token_modalities(ids, [item])
    actual = MultimodalProcessorOutput.build_token_modalities(compact.input_ids, [item])
    assert actual == expected
    padded = MultimodalProcessorOutput.build_padded_input_ids(compact.input_ids, [item])
    assert padded[2:6] == [-99] * 4
    assert primary[2:6] == array("q", [2, 3, 4, 5])
    inputs = MultimodalInputs.from_processor_output(
        compact, requires_mm_token_modalities=True
    )
    assert inputs.token_modalities == expected


def test_copy_keeps_transport_fields_and_does_not_mutate_parallel_sample_source():
    ids = list(range(4096))
    mm = MultimodalProcessorOutput(
        mm_items=[],
        input_ids=ids,
        im_token_id=123,
        mrope_positions=torch.arange(8),
    )
    first = compact_mm_input_ids(mm, array("q", ids), ids)
    second = compact_mm_input_ids(copy.copy(mm), array("q", ids), ids)
    assert first.input_ids is not second.input_ids
    assert first.im_token_id == second.im_token_id == 123
    assert first.mrope_positions is mm.mrope_positions
    assert mm.input_ids is ids


@pytest.mark.parametrize(
    "mode,enabled,expected",
    [
        (DisaggregationMode.PREFILL, False, False),
        (DisaggregationMode.PREFILL, True, True),
        (DisaggregationMode.DECODE, True, False),
        (DisaggregationMode.NULL, True, False),
    ],
)
def test_tokenizer_gate_preserves_other_roles_and_processor(mode, enabled, expected):
    ids = list(range(4096))
    mm = MultimodalProcessorOutput(mm_items=[], input_ids=ids)
    obj = GenerateReqInput(
        text="", rid="compact-gate", bootstrap_room=1, sampling_params={}
    )
    manager = object.__new__(TokenizerManager)
    manager.disaggregation_mode = mode
    manager.preferred_sampling_params = None
    manager.sampling_params_class = SamplingParams
    manager.tokenizer = None
    manager.model_config = SimpleNamespace(vocab_size=8192)
    manager.rid_to_state = {obj.rid: SimpleNamespace(time_stats=Mock())}
    with (
        envs.SGLANG_PREFILL_COMPACT_MM_IDS.override(enabled),
        patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(disaggregation_transfer_backend="fake"),
        ),
        patch(
            "sglang.srt.managers.tokenizer_manager.get_exec",
            return_value=SimpleNamespace(
                features=SimpleNamespace(
                    enable_watermark=False,
                    watermark_key="",
                    watermark_context_window=0,
                    watermark_default_enabled=False,
                    watermark_enforce_all=False,
                )
            ),
        ),
    ):
        result = manager._create_tokenized_object(obj, "", ids, mm_inputs=mm)
    assert (result.mm_inputs is not mm) is expected
    assert isinstance(result.mm_inputs.input_ids, array if expected else list)
    if expected:
        assert result.mm_inputs.input_ids is result.input_ids
    assert mm.input_ids is ids
    assert list(result.input_ids) == ids
