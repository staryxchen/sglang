"""Yield background cache work during CPU planning and forward submission."""

from functools import wraps
import os


class _ForwardPause:
    def __init__(self, owner, inbox):
        self.owner = owner
        self.inbox = inbox

    def pause(self):
        if self.owner is not None:
            self.owner.pause()
        if self.inbox is not None:
            self.inbox.pause()

    def resume(self):
        try:
            if self.owner is not None:
                self.owner.resume()
        finally:
            if self.inbox is not None:
                self.inbox.resume()


def store_owner(scheduler):
    if os.getenv("SGLANG_FLEXKV_PAUSE_ON_FORWARD", "1") == "0":
        return None
    cache = getattr(scheduler, "tree_cache", None)
    connector = getattr(cache, "flexkv_connector", None)
    owner = getattr(connector, "forward_pause_owner", None)
    inbox = getattr(scheduler, "flexkv_tokenizer_inbox", None)
    if not callable(getattr(inbox, "pause", None)) or not callable(getattr(inbox, "resume", None)):
        inbox = None
    if owner is None and inbox is None:
        return None
    return _ForwardPause(owner, inbox)


def resume_work(scheduler):
    owner = getattr(scheduler, "_flexkv_forward_pause", None)
    scheduler._flexkv_forward_pause = None
    if owner is not None:
        owner.resume()


def pause_for_planning(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        resume_work(self)
        owner = store_owner(self)
        self._flexkv_forward_pause = owner
        try:
            if owner is not None:
                owner.pause()
            plan = method(self, *args, **kwargs)
        except BaseException:
            resume_work(self)
            raise
        if plan.batch_to_run is None:
            resume_work(self)
        return plan
    return call


def pause_for_forward(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        owner = getattr(self, "_flexkv_forward_pause", None)
        if owner is None:
            owner = store_owner(self)
            self._flexkv_forward_pause = owner
        try:
            if owner is not None:
                owner.pause()
            return method(self, *args, **kwargs)
        finally:
            resume_work(self)
    return call
