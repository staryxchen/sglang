"""Stage transfer addresses without blocking the scheduler on GPU work.

Copies stay on the scheduler stream, behind its existing WAR dependency.  The
physical indices are therefore captured before later allocator/map writes.
Only publishing their host arrays is deferred; request ownership and the PD
compaction gate remain held until the sender has actually completed.
"""

from collections import Counter, deque
from dataclasses import dataclass

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.utils.common import async_d2h


@dataclass
class HostTransferIndices:
    tensor: torch.Tensor

    def __len__(self):
        return len(self.tensor)


def stage_page_indices(kv_indices, page_size):
    pages = kv_indices[::page_size] // page_size
    return HostTransferIndices(async_d2h(pages))


def _materialize(value):
    if isinstance(value, HostTransferIndices):
        return value.tensor.numpy()
    if isinstance(value, list):
        return [_materialize(item) for item in value]
    return value


class _PendingMetadataPoller:
    def __init__(self, sender):
        self.sender = sender

    def poll(self):
        # Preserve failures and bootstrap states.  In particular, a fake sender
        # must not release a request while its address snapshot is still queued.
        return min(self.sender.poll(), KVPoll.Transferring)


class DeferredKVSendQueue:
    def __init__(self):
        self.pending = deque()
        self.counts = Counter()

    def enqueue(self, req, sends):
        ready = torch.cuda.Event()
        ready.record()
        sender = req.disagg_kv_sender
        wait_event = getattr(sender, "_early_send_wait_event", None)
        sender._early_send_wait_event = None
        self.pending.append((req.rid, sender, ready, sends, wait_event))
        self.counts[req.rid] += 1

    def poller(self, req):
        sender = req.disagg_kv_sender
        return _PendingMetadataPoller(sender) if self.counts[req.rid] else sender

    def wait_for_snapshots(self):
        # All address copies are recorded on the scheduler stream. Its latest
        # event covers the whole FIFO without waiting on the KV transport.
        if self.pending:
            event = self.pending[-1][2]
            if not event.query():
                event.synchronize()

    def drain(self):
        # Stream ordering makes FIFO sufficient, including multiple chunks of
        # one request. Never synchronize the scheduler in the normal path.
        while self.pending and self.pending[0][2].query():
            rid, sender, _, sends, wait_event = self.pending[0]
            sender._early_send_wait_event = wait_event
            for pages, state, num_tokens in sends:
                sender.send(
                    _materialize(pages),
                    _materialize(state),
                    num_kv_tokens=num_tokens,
                )
            self.pending.popleft()
            self.counts[rid] -= 1
            if not self.counts[rid]:
                del self.counts[rid]

    def cancel(self, req):
        # Abort/retraction is allowed to wait: the queued map reads must finish
        # before releasing the request slot or reusing its physical KV pages.
        if not self.counts[req.rid]:
            return
        retained = deque()
        for entry in self.pending:
            if entry[0] == req.rid:
                entry[2].synchronize()
            else:
                retained.append(entry)
        self.pending = retained
        del self.counts[req.rid]
