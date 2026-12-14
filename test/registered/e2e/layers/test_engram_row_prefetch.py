"""Real DP-sharded Engram lookup, stream ownership, and graph-replay contracts.

Two GPUs suffice to expose rank-ordering bugs. Tables live in registered per-rank
host memory; hashing, FP8 dequantization, AG/RS, BF16 WKV, and gating are real.
No checkpoint, MegaMoE, expert weights, or inference server is required.
"""

import tempfile
import unittest
from types import MethodType, SimpleNamespace

import torch
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="2-gpu-large")


def _assert_equal(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class _ComputeLayer:
    """Small compute boundaries around the production model's Engram schedule."""

    def __init__(self, engram=None):
        self.engram = engram
        self.hc_cfg = None

    def mlp(self, hidden_states, forward_batch, **kwargs):
        return hidden_states * 0.75 - 0.015625

    def forward_hc_pre_from_prev(
        self,
        positions,
        state,
        input_ids,
        forward_batch,
        input_ids_global,
        engram_prefetcher=None,
    ):
        from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayer

        x = state.residual * 0.875 + 0.03125
        x = DeepseekV4DecoderLayer._run_moe_ffn_dp_sync(
            self,
            x,
            forward_batch,
            input_ids=input_ids,
            input_ids_global=input_ids_global,
            engram_prefetcher=engram_prefetcher,
        )
        return type(state)(x)


class _Fixture:
    def __init__(self, rank):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast

        from sglang.srt.layers.engram import (
            Engram,
            EngramHasher,
            EngramLayout,
            EngramRowPrefetcher,
        )

        self.rank = rank
        self.layout = EngramLayout(
            max_ngram_size=4,
            layer_ids=(1, 14),
            num_embeddings=(101, 155),
            primes=(((29,), (31,), (41,)), ((43,), (53,), (59,))),
            n_heads=1,
            head_dim=128,
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                models.WordLevel(
                    {f"token{i}": i for i in range(256)}, unk_token="token0"
                )
            )
        )
        self.hasher = EngramHasher(self.layout, tokenizer, 0, 256).cuda()
        self.hasher.init_history(128, "cuda")
        self.initial_history = (
            (torch.arange(129 * 3, device="cuda").reshape(129, 3) * 7 + rank * 31)
            .remainder(256)
            .to(torch.int32)
        )
        self.hasher.history.copy_(self.initial_history)
        self.engram = []
        self.tables = []
        config = SimpleNamespace(hidden_size=128, hc_mult=2, rms_norm_eps=1e-6)
        for layer_id, num_rows in zip(
            self.layout.layer_ids, self.layout.num_embeddings
        ):
            with torch.device("cuda"):
                module = Engram(config, layer_id, self.layout)
            # Keep host parameters on the CPU; .cuda() on the module would sever
            # the registered host pointer from its tensor and test a different path.
            row = torch.arange(num_rows).unsqueeze(1)
            col = torch.arange(128).unsqueeze(0)
            table = ((row * 11 + col * 3 + layer_id) % 29 - 14).float() / 16
            table = table.to(torch.float8_e4m3fn)
            lo, count = module.embed.row_start, module.embed.rows
            module.embed.weight.copy_(table[lo : lo + count])
            module.embed.scale.view(torch.uint8).fill_(127)  # E8M0 scale = 1.
            weight = torch.arange(module.wkv.weight.numel(), device="cuda")
            module.wkv.weight.copy_(
                ((weight % 17 - 8).float() / 256).reshape_as(module.wkv.weight)
            )
            module.q_weight.fill_(0.75)
            module.k_weight.fill_(1.25)
            self.engram.append(module)
            self.tables.append(table.float().to(device="cuda", dtype=torch.bfloat16))
        self.producer = torch.cuda.Stream()
        self.prefetch = EngramRowPrefetcher(self.producer)
        from sglang.srt.models.deepseek_v4 import DeepseekV4Model

        self.layers = [_ComputeLayer() for _ in range(self.layout.layer_ids[-1] + 1)]
        for layer_id, engram in zip(self.layout.layer_ids, self.engram):
            self.layers[layer_id].engram = engram
        self.model = SimpleNamespace(
            pp_group=SimpleNamespace(world_size=1),
            config=SimpleNamespace(model_type="deepseek_v41", vision_n_layers=0),
            engram_hasher=self.hasher,
            engram_prefetcher=self.prefetch,
            engram_prefetch_layer_ids=self.layout.layer_ids,
            layers=self.layers,
            start_layer=0,
            end_layer=len(self.layers),
            late_layer_start=None,
            dspark_layers_to_capture=(),
        )
        self.model._can_prefetch_engram_rows = MethodType(
            DeepseekV4Model._can_prefetch_engram_rows, self.model
        )
        self.hasher.register_forward_hook(self._remember_hashes)

    def _remember_hashes(self, module, inputs, output):
        self.last_hashes = output

    def batch(self, rows, verify=False, idle=False):
        from sglang.srt.layers.dp_attention import DpPaddingMode
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        block = 6 if verify else 1
        assert rows % block == 0
        bs = rows // block
        slots = (torch.arange(bs, device="cuda") * 5 + 3).remainder(128).int()
        # The last request is padding on rank 1, but deliberately points at a
        # live slot: out_cache_loc, not slot identity, must suppress the commit.
        locations = torch.ones(rows, device="cuda", dtype=torch.int64)
        if self.rank == 1 and rows:
            locations[-block:] = 0
        mode = ForwardMode.TARGET_VERIFY if verify else ForwardMode.DECODE
        return SimpleNamespace(
            forward_mode=ForwardMode.IDLE if idle and self.rank == 1 else mode,
            global_forward_mode=mode,
            is_extend_in_batch=False,
            dp_padding_mode=DpPaddingMode.MAX_LEN,
            req_pool_indices=slots,
            positions=torch.arange(rows, device="cuda").remainder(block) + 9,
            out_cache_loc=locations,
            spec_info=SimpleNamespace(draft_token_num=6),
            global_num_tokens_cpu=[rows, 0 if idle else rows],
            tbo_children=None,
            engram_history=None,
            extend_seq_lens_cpu=None,
        )

    def inputs(self, rows, iteration):
        ids = (
            torch.arange(rows, device="cuda") * 13 + self.rank * 71 + iteration * 19
        ).remainder(256)
        x = torch.arange(rows * 256, device="cuda").reshape(rows, 2, 128)
        x = ((x + self.rank * 11 + iteration * 7) % 31 - 15).to(torch.bfloat16) / 16
        return ids, x

    @staticmethod
    def sizes(rows):
        from sglang.srt.layers.dp_attention import set_dp_buffer_len

        set_dp_buffer_len(
            global_dp_buffer_len=2 * rows,
            local_dp_buffer_len=rows,
            dp_max_padding=True,
            global_num_tokens=[rows, rows],
        )

    def reference_hash(self, ids, batch, history):
        # Independent CPU predecessor construction; never call the CUDA hasher
        # twice to manufacture its own expected history or request ordering.
        from sglang.srt.layers.engram import compute_engram_hash_ids

        if batch.forward_mode.is_idle():
            return torch.zeros((ids.numel(), 2, 3), dtype=torch.int64)
        block = 6 if batch.forward_mode.is_target_verify() else 1
        old = history.cpu()
        ids_cpu = ids.cpu().tolist()
        windows = []
        for request, slot in enumerate(batch.req_pool_indices.cpu().tolist()):
            prefix = old[slot].tolist()
            for offset in range(block):
                prefix.append(ids_cpu[request * block + offset])
                windows.append(list(reversed(prefix[-4:])))
        tokens = torch.tensor(windows, dtype=torch.int64).reshape(-1, 4)
        return compute_engram_hash_ids(
            tokens,
            torch.zeros_like(tokens, dtype=torch.bool),
            self.hasher.pad_id,
            self.hasher.token_map.cpu(),
            self.hasher.multipliers.cpu(),
            self.hasher.primes.cpu(),
            self.hasher.offsets.cpu(),
        )

    def pipeline(self, ids, x, batch, overlap):
        if overlap:
            from sglang.srt.models.deepseek_v4 import DeepseekV4Model

            # Exercise the real layer loop, including the long lifetime of
            # layer 14's rows and its consume-time join, not a copied schedule.
            output, _, _ = DeepseekV4Model._forward_layers_hc_pre_from_prev(
                self.model,
                batch.positions,
                x,
                batch,
                ids,
                None,
                False,
                [],
            )
            return self.last_hashes, output

        hashes = self.hasher(ids, batch)
        for layer in self.layers:
            if layer.engram is not None:
                engram = layer.engram
                x = engram(x, hashes[:, engram.layer_hash_index], batch)
            x = x * 0.875 + 0.03125
            x = x * 0.75 - 0.015625
        return hashes, x

    def eager(self):
        for rows, verify in (
            (1, False),
            (8, False),
            (96, False),
            (6, True),
            (96, True),
        ):
            self.sizes(rows)
            for idle in (False, True):
                batch = self.batch(rows, verify, idle)
                for iteration in (1, 2, 5):
                    ids, x = self.inputs(rows, iteration)
                    before = self.hasher.history.clone()
                    expected_hashes = self.reference_hash(ids, batch, before)
                    hashes, expected = self.pipeline(ids, x, batch, False)
                    expected_history = self.hasher.history.clone()
                    _assert_equal(hashes.cpu(), expected_hashes)
                    self.hasher.history.copy_(before)
                    actual_hashes, actual = self.pipeline(ids, x, batch, True)
                    _assert_equal(actual_hashes, hashes)
                    _assert_equal(actual, expected)
                    _assert_equal(self.hasher.history, expected_history)
                    # Independent dense table reference catches a shared bug in
                    # both lookup paths (wrong rank order, missing shard, stale IDs).
                    for index, engram in enumerate(self.engram):
                        prepared = engram.prepare_rows(hashes[:, index], batch)
                        _assert_equal(prepared, self.tables[index][hashes[:, index]])
                    self.check_history(ids, batch, before)

    def check_history(self, ids, batch, before):
        expected = before.clone()
        slots = batch.req_pool_indices
        if batch.forward_mode.is_target_verify():
            _assert_equal(self.hasher.history, before)
            # Commit includes the anchor and accepted drafts, not the bonus.
            lengths = torch.arange(slots.numel(), device="cuda").remainder(4)
            lengths = torch.tensor([0, 1, 3, 6], device="cuda")[lengths].int()
            if self.rank == 1:
                lengths[-1] = 0
            candidates = ids.reshape(-1, 6)
            for slot, row, length in zip(slots.tolist(), candidates, lengths.tolist()):
                if length:
                    expected[slot] = torch.cat((before[slot], row[:length]))[-3:]
            self.hasher.commit_after_verify(candidates, slots, lengths)
        elif batch.forward_mode.is_decode():
            for slot, token, valid in zip(
                slots.tolist(), ids, batch.out_cache_loc.tolist()
            ):
                if valid:
                    expected[slot] = torch.cat((before[slot, 1:], token.reshape(1)))
        _assert_equal(self.hasher.history[:128], expected[:128])

    def graphs(self):
        from sglang.srt.distributed import parallel_state as ps

        graphs = {}
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream()
        # Match production's shared graph pool, with one replay in flight.
        for rows, verify in ((96, True), (24, True), (8, False)):
            self.sizes(rows)
            batch = self.batch(rows, verify)
            ids, x = self.inputs(rows, 0)
            with ps.graph_capture(stream=stream) as capture:
                for _ in range(2):
                    self.pipeline(ids, x, batch, True)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=capture.stream):
                    hashes, output = self.pipeline(ids, x, batch, True)
            torch.cuda.synchronize()
            graphs[(rows, verify)] = (graph, batch, ids, x, hashes, output)
        for iteration, key in enumerate(
            ((96, True), (8, False), (24, True), (96, True), (8, False))
        ):
            graph, batch, static_ids, static_x, hashes, output = graphs[key]
            rows, _ = key
            self.sizes(rows)
            ids, x = self.inputs(rows, iteration + 11)
            self.hasher.history.copy_(self.initial_history)
            before = self.hasher.history.clone()
            reference_hashes = self.reference_hash(ids, batch, before)
            expected_hashes, expected = self.pipeline(ids, x, batch, False)
            expected_history = self.hasher.history.clone()
            self.hasher.history.copy_(before)
            static_ids.copy_(ids)
            static_x.copy_(x)
            graph.replay()
            _assert_equal(hashes.cpu(), reference_hashes)
            _assert_equal(hashes, expected_hashes)
            _assert_equal(output, expected)
            _assert_equal(self.hasher.history, expected_history)
            self.check_history(ids, batch, before)

    def output_ownership(self):
        rows = 96
        self.sizes(rows)
        batch = self.batch(rows, verify=True)
        ids, x = self.inputs(rows, 29)
        hashes = self.hasher(ids, batch)[:, 0, :]
        engram = self.engram[0]
        expected = engram(x, hashes, batch)
        torch.cuda.synchronize()
        prepared = self.prefetch.start(engram, hashes, batch)
        self.prefetch.wait()
        # Make the consumer read occur after producer-side allocator pressure.
        # Without consume's record_stream, the producer may recycle the freed
        # output while the real WKV is still queued behind this delay.
        torch.cuda._sleep(50_000_000)
        actual = self.prefetch.consume(engram, x, prepared)
        shape, dtype = prepared.shape, prepared.dtype
        del prepared
        with torch.cuda.stream(self.producer):
            pressure = [
                torch.full(shape, -7, dtype=dtype, device="cuda") for _ in range(32)
            ]
        torch.cuda.synchronize()
        _assert_equal(actual, expected)
        del pressure

    def pre_moe_join(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayer

        self.sizes(96)
        batch = self.batch(96, verify=True)
        ids, x = self.inputs(96, 37)
        hashes = self.hasher(ids, batch)[:, 0, :]
        engram = self.engram[0]
        expected = engram(x, hashes, batch)
        torch.cuda.synchronize()
        prepared = self.prefetch.start(engram, hashes, batch)
        # A known stale value makes the stream dependency observable. Queue its
        # replacement behind a delay, then enter the real pre-MoE launch method.
        self.prefetch.wait()
        torch.cuda.synchronize()
        saved = prepared.clone()
        prepared.zero_()
        self.producer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.producer):
            torch.cuda._sleep(50_000_000)
            prepared.copy_(saved)
        branch = torch.cuda.Stream()

        def compute_consumer(hidden_states, forward_batch, **kwargs):
            # Substitute only the expert boundary; this is real WKV/gate work
            # on a fork, not an echo or an assertion about calls to a mock.
            branch.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(branch):
                result = engram.apply_rows(hidden_states, prepared)
            torch.cuda.current_stream().wait_stream(branch)
            return result

        layer = SimpleNamespace(mlp=compute_consumer)
        actual = DeepseekV4DecoderLayer._run_moe_ffn_dp_sync(
            layer,
            x,
            batch,
            input_ids=ids,
            input_ids_global=None,
            engram_prefetcher=self.prefetch,
        )
        _assert_equal(actual, expected)


@torch.inference_mode()
def _run_rank(rank, rendezvous):
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.environ import envs
    from sglang.srt.layers.dp_attention import initialize_dp_attention
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.runtime_context import get_server_args, reset_context
    from sglang.test.test_utils import publish_build_topology

    torch.cuda.set_device(rank)
    torch.set_default_dtype(torch.bfloat16)
    torch.manual_seed(0)
    ps.set_custom_all_reduce(False)
    try:
        ps.init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"file://{rendezvous}",
            timeout=120,
        )
        publish_build_topology(
            world_rank=rank,
            tp_size=2,
            attn_dp_size=2,
            ep_size=2,
            moe_a2a_backend="deepep",
            deepep_mode="low_latency",
            device="cuda",
        )
        ps.initialize_model_parallel()
        initialize_dp_attention(get_server_args())
        initialize_moe_config()
        with (
            envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.override(True),
            envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.override("per_rank"),
        ):
            fixture = _Fixture(rank)
            fixture.eager()
            fixture.graphs()
            fixture.output_ownership()
            fixture.pre_moe_join()
        torch.cuda.synchronize()
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()
        reset_context()


class TestEngramRowPrefetch(CustomTestCase):
    def test_distributed_rows_history_graphs_and_stream_ownership(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA GPUs")
        with tempfile.TemporaryDirectory(prefix="engram-row-prefetch-") as directory:
            mp.spawn(_run_rank, args=(f"{directory}/rendezvous",), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
