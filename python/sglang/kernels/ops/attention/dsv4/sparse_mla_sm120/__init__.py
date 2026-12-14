"""SM120 attention dispatch for DSPARK V4.1 static verify with mixed paged KV."""

import hashlib
import logging
import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)
IMPL = os.getenv("SGLANG_DSV41_SPARSE_MLA_IMPL", "baseline")
if IMPL not in ("baseline", "sm120"):
    raise ValueError("SGLANG_DSV41_SPARSE_MLA_IMPL must be baseline or sm120")
AUDIT = os.getenv("SGLANG_DSV41_SPARSE_MLA_AUDIT", "0") == "1"


@lru_cache(maxsize=1)
def load_gather():
    from flashinfer.jit import env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    # The prepared descriptor and validation headers are private FlashInfer APIs.
    # Refuse another binding revision before the pointers cross the FFI boundary.
    csrc = Path(env.FLASHINFER_CSRC_DIR) / "sparse_mla_sm120"
    fingerprint = hashlib.sha256((csrc / "attention_binding.cu").read_bytes()).hexdigest()
    if fingerprint != "3dcc9ad2f2d6e40631739b0d5fa71aa57f4557894bdc3dfa478077c7f7089c53":
        logger.warning("Different FlashInfer SM120 descriptor revision; using baseline")
        return None
    src = Path(__file__).parent
    return gen_jit_spec(
        "dsv41_sparse_bf16_gather_specialized_d79e22c299f9a8",
        [src / "execute.cu"],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[12]
        ),
        extra_include_paths=[csrc],
    ).build_and_load().execute_attention


def _page_size(signature, bytes_per_token):
    shape = signature[0]
    if len(shape) == 2:
        return shape[1] // bytes_per_token
    if len(shape) == 4 and shape[1] == 1:
        return shape[2]
    return shape[1]


def recommended(signatures, facts):
    q, main, ids, _, lens, sink, extra, extra_ids, extra_lens, *_ = signatures
    if None in (extra, extra_ids, lens, sink, extra_lens):
        return False
    m, heads, width = q[0]
    page = _page_size(extra, 288)
    if not (
        6 <= m <= 96 and m % 6 == 0 and (heads, width) == (64, 512)
        and ids[0][-1] == 128 and extra_ids[0][-1] == 512
        and _page_size(main, 528) == 256 and page in (128, 256)
        and (m, page) != (6, 256)
        and str(facts["numeric_route"]) == "bf16"
        and str(facts["implementation"]) == "full_bf16"
        and int(facts["cpb"]) == 1
    ):
        return False
    expected = (0, 10) if m <= 60 else (1, 1)
    return (int(facts["variant"]), int(facts["active_splits"])) == expected


@lru_cache(maxsize=None)
def _audit(m, page, route, choice):
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    logger.info("SparseMLA dispatch rank=%d M=%d extra_page=%d variant=%d impl=%s",
                rank, m, page, route, choice)


class VerifyPlans(dict):
    """Specialize each eagerly prepared FlashInfer plan before its next use.

    FlashInfer also writes updated scratch views into the same cache during
    capture. Preserve the chosen launcher when only scratch views change.
    """

    def __setitem__(self, key, call):
        old = self.get(key)
        if old is not call:
            if old is not None and old.plan is call.plan:
                if old.execute_fn is not call.execute_fn:
                    call = replace(call, execute_fn=old.execute_fn)
            else:
                _, sig = key
                facts = call.plan.inspect()
                execute = call.execute_fn
                selected = None
                if IMPL == "sm120" and recommended(sig, facts):
                    selected = load_gather()
                    if selected is not None:
                        execute = selected
                if AUDIT:
                    label = "gather_specialized" if selected is not None else "baseline"
                    tag = (sig[0][0][0], _page_size(sig[6], 288), int(facts["variant"]), label)
                    original = execute

                    def execute(*args):
                        original(*args)
                        _audit(*tag)

                if execute is not call.execute_fn:
                    call = replace(call, execute_fn=execute)
        super().__setitem__(key, call)
