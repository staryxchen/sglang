import unittest

from sglang.srt.entrypoints.openai.usage_processor import UsageProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestUsageProcessor(CustomTestCase):
    def test_speculative_reasoning_overshoot_is_capped(self):
        """Raw reasoning can include speculative tokens beyond the visible output."""
        usages = (
            UsageProcessor.calculate_response_usage(
                [
                    {
                        "meta_info": {
                            "prompt_tokens": 10,
                            "completion_tokens": 4,
                            "reasoning_tokens": 6,
                        }
                    }
                ]
            ),
            UsageProcessor.calculate_streaming_usage(
                prompt_tokens={0: 10},
                completion_tokens={0: 4},
                reasoning_tokens={0: 6},
                cached_tokens={},
                n_choices=1,
            ),
        )
        for usage in usages:
            data = usage.model_dump(mode="json")
            self.assertEqual(data["completion_tokens"], 4)
            self.assertEqual(data["completion_tokens_details"]["reasoning_tokens"], 4)
            self.assertEqual(data["reasoning_tokens"], 4)
            self.assertEqual(data["total_tokens"], 14)

    def test_cache_details_follow_reporting_flag(self):
        for enable_cache_report, cached_tokens in (
            (False, 7),
            (True, 0),
            (True, 7),
        ):
            with self.subTest(
                enable_cache_report=enable_cache_report,
                cached_tokens=cached_tokens,
            ):
                usages = (
                    UsageProcessor.calculate_response_usage(
                        [{"meta_info": {"cached_tokens": cached_tokens}}],
                        enable_cache_report=enable_cache_report,
                    ),
                    UsageProcessor.calculate_streaming_usage(
                        prompt_tokens={0: 0},
                        reasoning_tokens={0: 0},
                        completion_tokens={0: 0},
                        cached_tokens={0: cached_tokens},
                        n_choices=1,
                        enable_cache_report=enable_cache_report,
                    ),
                )
                for usage in usages:
                    data = usage.model_dump(mode="json")
                    self.assertEqual(data["reasoning_tokens"], 0)
                    self.assertEqual(
                        data["completion_tokens_details"], {"reasoning_tokens": 0}
                    )
                    details = usage.prompt_tokens_details
                    if enable_cache_report:
                        self.assertIsNotNone(details)
                        self.assertEqual(details.cached_tokens, cached_tokens)
                    else:
                        self.assertIsNone(details)

    def test_multiple_choices_preserve_usage_and_reasoning_breakdown(self):
        # Prompt/cache counts belong to prompts; completion/reasoning counts
        # belong to choices. The nested breakdown must not change total_tokens.
        prompt_tokens = {0: 10, 1: 10, 2: 40, 3: 40}
        completion_tokens = {0: 4, 1: 6, 2: 3, 3: 7}
        reasoning_tokens = {0: 1, 1: 2, 2: 1, 3: 4}
        cached_tokens = {0: 2, 1: 2, 2: 9, 3: 9}
        responses = [
            {
                "meta_info": {
                    "prompt_tokens": prompt_tokens[index],
                    "completion_tokens": completion_tokens[index],
                    "reasoning_tokens": reasoning_tokens[index],
                    "cached_tokens": cached_tokens[index],
                }
            }
            for index in range(4)
        ]
        usages = {
            "ordinary": UsageProcessor.calculate_response_usage(
                responses=responses,
                n_choices=2,
                enable_cache_report=True,
                image_tokens=5,
                audio_tokens=6,
                video_tokens=7,
            ),
            "streaming": UsageProcessor.calculate_streaming_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                cached_tokens=cached_tokens,
                n_choices=2,
                enable_cache_report=True,
                image_tokens=5,
                audio_tokens=6,
                video_tokens=7,
            ),
        }
        for mode, usage in usages.items():
            with self.subTest(mode=mode):
                data = usage.model_dump(mode="json")
                self.assertEqual(data["prompt_tokens"], 50)
                self.assertEqual(data["completion_tokens"], 20)
                self.assertEqual(data["total_tokens"], 70)
                self.assertEqual(data["reasoning_tokens"], 8)
                self.assertEqual(
                    data["completion_tokens_details"], {"reasoning_tokens": 8}
                )
                self.assertEqual(
                    data["prompt_tokens_details"],
                    {
                        "cached_tokens": 11,
                        "image_tokens": 5,
                        "audio_tokens": 6,
                        "video_tokens": 7,
                    },
                )

    def test_optional_reasoning_count_preserves_none_and_zero(self):
        for reasoning_tokens in (None, 0):
            with self.subTest(reasoning_tokens=reasoning_tokens):
                usage = UsageProcessor.calculate_token_usage(
                    prompt_tokens=10,
                    completion_tokens=4,
                    reasoning_tokens=reasoning_tokens,
                )
                data = usage.model_dump(mode="json")
                self.assertEqual(data["reasoning_tokens"], reasoning_tokens)
                self.assertEqual(
                    data["completion_tokens_details"],
                    {"reasoning_tokens": reasoning_tokens},
                )
                self.assertEqual(data["total_tokens"], 14)
                self.assertIsNone(data["prompt_tokens_details"])


if __name__ == "__main__":
    unittest.main()
