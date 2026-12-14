"""Unit tests for migrated ServerArgs CLI metadata."""

import argparse
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestServerArgsMigratedCliMetadata(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(cls.parser)

    def test_prefill_ttft_target_policy_accepts_legacy_alias(self):
        for name in ("ttft-target", "ttft"):
            with self.subTest(name=name):
                args = self.parser.parse_args(
                    [
                        "--model",
                        "dummy",
                        "--schedule-policy",
                        name,
                        "--prefill-ttft-target-s",
                        "0.5",
                    ]
                )
                self.assertEqual(args.schedule_policy, "ttft-target")
                self.assertEqual(
                    ServerArgs.from_cli_args(args).prefill_ttft_target_s, 0.5
                )

    def test_ttft_policy_rejects_incompatible_workers_and_invalid_budgets(self):
        for overrides in (
            {"prefill_ttft_target_s": None},
            {"prefill_ttft_target_s": float("inf")},
            {"prefill_ttft_throughput": 0},
            {"pp_size": 2},
            {"disaggregation_mode": "decode"},
        ):
            options = {"prefill_ttft_target_s": 1.0, **overrides}
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(ValueError, "ttft"),
            ):
                ServerArgs(
                    model_path="dummy", schedule_policy="ttft-target", **options
                ).resolve_once()

    def test_prefill_fill_chunks_keeps_legacy_flag(self):
        options = ("--prefill-fill-chunks", "--prefill-ttft-fill-chunks")
        default = self.parser.parse_args(["--model", "dummy"])
        self.assertFalse(default.prefill_ttft_fill_chunks)
        for option in options:
            with self.subTest(option=option):
                args = self.parser.parse_args(["--model", "dummy", option])
                self.assertTrue(ServerArgs.from_cli_args(args).prefill_ttft_fill_chunks)

    def test_prefill_fill_chunks_config_supports_both_flag_names(self):
        merger = ConfigArgumentMerger(self.parser)
        with TemporaryDirectory() as directory:
            config = Path(directory) / "server.yaml"
            for key in ("prefill-fill-chunks", "prefill-ttft-fill-chunks"):
                for enabled in (False, True):
                    with self.subTest(key=key, enabled=enabled):
                        config.write_text(f"{key}: {str(enabled).lower()}\n")
                        args = self.parser.parse_args(
                            merger.merge_config_with_args(
                                [
                                    "--model",
                                    "dummy",
                                    "--schedule-policy",
                                    "lpm",
                                    "--config",
                                    str(config),
                                ]
                            )
                        )
                        self.assertEqual(args.prefill_ttft_fill_chunks, enabled)

    def test_data_parallel_aliases_keep_old_usage(self):
        for option in ("--data-parallel-size", "--dp-size"):
            with self.subTest(option=option):
                args = self.parser.parse_args(["--model", "dummy", option, "3"])
                self.assertEqual(args.dp_size, 3)
                self.assertEqual(ServerArgs.from_cli_args(args).dp_size, 3)

    def test_request_chat_template_requires_explicit_opt_in(self):
        for flags, expected in (([], False), (["--trust-request-chat-template"], True)):
            with self.subTest(flags=flags):
                args = self.parser.parse_args(["--model", "dummy", *flags])
                self.assertIs(
                    ServerArgs.from_cli_args(args).trust_request_chat_template, expected
                )

    def test_prefill_max_context_accepts_human_readable_values(self):
        for option in (
            "--cuda-graph-prefill-max-context",
            "--context-bucket",
        ):
            with self.subTest(option=option):
                args = self.parser.parse_args(["--model", "dummy", option, "200k"])

                self.assertEqual(
                    ServerArgs.from_cli_args(args).cuda_graph_prefill_max_context,
                    200_000,
                )

    def test_migrated_and_manual_options_parse_together(self):
        args = self.parser.parse_args(
            [
                "--model",
                "dummy",
                "--dtype",
                "bfloat16",
                "--max-total-tokens",
                "1024",
                "--prefill-delayer-forward-passes-buckets",
                "1.5",
                "2.5",
                "--data-parallel-size",
                "2",
                "--load-balance-method",
                "total_tokens",
                "--tp-size",
                "4",
            ]
        )
        server_args = ServerArgs.from_cli_args(args)

        self.assertEqual(server_args.dtype, "bfloat16")
        self.assertEqual(server_args.max_total_tokens, 1024)
        self.assertEqual(server_args.prefill_delayer_forward_passes_buckets, [1.5, 2.5])
        self.assertEqual(server_args.dp_size, 2)
        self.assertEqual(server_args.load_balance_method, "total_tokens")
        self.assertEqual(server_args.tp_size, 4)


if __name__ == "__main__":
    unittest.main()
