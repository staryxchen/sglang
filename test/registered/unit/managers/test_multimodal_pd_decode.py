"""Image preprocessing on LM-only PD decode must match image-capable prefill."""

import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.mm_utils import MultiModalityDataPaddingPatternMultimodalTokens
from sglang.srt.managers.schedule_batch import MultimodalInputs
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.multimodal.deepseek_v41_image_processing import patchify_image
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.processors.hash_executor import MultimodalHashExecutor
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMultimodalPDDecode(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.hash_executor = MultimodalHashExecutor(max_workers=1)
        self.addCleanup(self.hash_executor.shutdown)

    def _manager(self, *, pd_decode, image=None):
        config = object.__new__(ModelConfig)
        config.is_multimodal = not pd_decode
        config.is_multimodal_pd_decode = pd_decode
        config.joint_head_config = None
        config.vocab_size = 128
        config.hf_config = SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            language_model_only=pd_decode,
            image_token_id=99,
            vision_patch_size=2,
            vision_downsample_ratio=1,
            vision_max_n_token=32,
            vision_min_pixels=0,
            vision_max_wh_ratio=None,
        )
        # Isolate image IO and executor setup, not preprocessing or tokenization.
        processor = object.__new__(DeepseekV41ImageProcessor)
        processor.hf_config = config.hf_config
        processor.image_token_id = 99
        processor.preprocess_backend = "cpu"
        processor.cpu_patchify = patchify_image
        processor.mm_feature_transport = "cpu"
        processor.use_cuda_ipc = False
        processor.mm_tokens = None
        processor.hash_executor = self.hash_executor
        processor.load_mm_data = AsyncMock(
            return_value=SimpleNamespace(
                images=[image if image is not None else Image.new("RGB", (4, 4), "red")]
            )
        )
        manager = object.__new__(TokenizerManager)
        manager.model_config = config
        manager.mm_processor = processor
        manager.tokenizer = None
        manager.max_req_input_len = None
        manager.context_len = 128
        manager.num_reserved_tokens = 0
        manager.validate_total_tokens = True
        manager.allow_auto_truncate = False
        manager.preferred_sampling_params = None
        manager.sampling_params_class = SamplingParams
        manager.rid_to_state = defaultdict(
            lambda: SimpleNamespace(time_stats=APIServerReqTimeStats())
        )
        return manager

    @staticmethod
    def _request(**overrides):
        values = dict(
            input_ids=[1, 99, 2],
            image_data=["image"],
            sampling_params={"max_new_tokens": 1},
            bootstrap_host="127.0.0.1",
            bootstrap_room=0,
        )
        values.update(overrides)
        request = GenerateReqInput(**values)
        request.normalize_batch_and_arguments()
        return request

    async def test_decode_and_prefill_expand_and_hash_pad_identically(self):
        for precompute in (False, True):
            with (
                self.subTest(precompute=precompute),
                envs.SGLANG_MM_PRECOMPUTE_HASH.override(precompute),
                envs.SGLANG_MM_BUFFER_SIZE_MB.override(0),
            ):
                prefill = self._manager(pd_decode=False)
                decode = self._manager(pd_decode=True)
                p = await prefill._tokenize_one_request(self._request())
                d = await decode._tokenize_one_request(self._request())
                expected = [1] + [99] * 8 + [2]
                self.assertEqual(list(p.input_ids), expected)
                self.assertEqual(list(d.input_ids), expected)
                self.assertEqual(d.bootstrap_room, 0)
                p_mm = MultimodalInputs.from_processor_output(p.mm_inputs)
                d_mm = MultimodalInputs.from_processor_output(d.mm_inputs)
                self.assertEqual(d_mm.mm_items[0].offsets, [(1, 8)])
                self.assertEqual(p_mm.mm_items[0].hash, d_mm.mm_items[0].hash)
                padder = MultiModalityDataPaddingPatternMultimodalTokens()
                p_ids = padder.pad_input_tokens(p.input_ids, p_mm)
                d_ids = padder.pad_input_tokens(d.input_ids, d_mm)
                self.assertEqual(list(p_ids), list(d_ids))
                self.assertEqual(
                    list(d_ids), [1] + [d_mm.mm_items[0].pad_value] * 8 + [2]
                )
                self.assertFalse(decode.model_config.is_multimodal)
                self.assertTrue(decode.model_config.hf_config.language_model_only)

    async def test_decode_requires_real_prefill_bootstrap_metadata(self):
        for overrides in (
            {"bootstrap_host": None},
            {"bootstrap_host": ""},
            {"bootstrap_room": None},
        ):
            with self.subTest(overrides=overrides):
                manager = self._manager(pd_decode=True)
                with self.assertRaisesRegex(ValueError, "bootstrap_host and bootstrap_room"):
                    await manager._tokenize_one_request(self._request(**overrides))
                manager.mm_processor.load_mm_data.assert_not_called()

    async def test_language_only_without_pd_capability_rejects_images(self):
        manager = self._manager(pd_decode=True)
        manager.model_config.is_multimodal_pd_decode = False
        with self.assertRaisesRegex(ValueError, "Multimodal inputs are not supported"):
            await manager._tokenize_one_request(self._request())
        manager.mm_processor.load_mm_data.assert_not_called()

    async def test_decode_rejects_other_media_and_embedding_requests(self):
        requests = (
            self._request(audio_data="audio"),
            self._request(video_data="video"),
            EmbeddingReqInput(input_ids=[1, 99, 2], image_data=["image"]),
        )
        for request in requests:
            with self.subTest(request=type(request).__name__):
                manager = self._manager(pd_decode=True)
                with self.assertRaisesRegex(
                    ValueError, "image generation requests only"
                ):
                    await manager._tokenize_one_request(request)
                manager.mm_processor.load_mm_data.assert_not_called()

    async def test_language_only_text_requests_do_not_require_bootstrap(self):
        manager = self._manager(pd_decode=True)
        manager.model_config.is_multimodal_pd_decode = False
        request = self._request(
            input_ids=[1, 2], image_data=None, bootstrap_host=None, bootstrap_room=None
        )
        result = await manager._tokenize_one_request(request)
        self.assertEqual(list(result.input_ids), [1, 2])
        self.assertIsNone(result.mm_inputs)


if __name__ == "__main__":
    unittest.main()
