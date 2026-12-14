import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[4]
PATH = ROOT / "python/sglang/srt/mem_cache/storage/flexkv/work_control.py"
spec = importlib.util.spec_from_file_location("flexkv_forward_work_control", PATH)
work = importlib.util.module_from_spec(spec)
spec.loader.exec_module(work)


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.delenv("SGLANG_FLEXKV_PAUSE_ON_FORWARD", raising=False)
    owner = Mock()
    inbox = Mock()
    value = NS(
        tree_cache=NS(flexkv_connector=NS(forward_pause_owner=owner)),
        flexkv_tokenizer_inbox=inbox,
    )
    return value, owner, inbox


def test_planning_holds_pause_until_forward_submission(scheduler):
    value, owner, inbox = scheduler

    @work.pause_for_planning
    def plan(self):
        owner.pause.assert_called_once()
        return NS(batch_to_run=object())

    @work.pause_for_forward
    def forward(self):
        assert not owner.resume.called
        return 7

    assert plan(value).batch_to_run is not None
    assert not owner.resume.called
    assert forward(value) == 7
    owner.resume.assert_called_once()
    inbox.resume.assert_called_once()
    assert value._flexkv_forward_pause is None


@pytest.mark.parametrize("stage", ["planning", "forward"])
def test_failure_resumes_background(scheduler, stage):
    value, owner, inbox = scheduler
    decorator = work.pause_for_planning if stage == "planning" else work.pause_for_forward

    @decorator
    def fail(self):
        raise ValueError("failure")

    with pytest.raises(ValueError, match="failure"):
        fail(value)
    owner.resume.assert_called_once()
    inbox.resume.assert_called_once()


def test_no_batch_and_idle_resume(scheduler):
    value, owner, _ = scheduler

    @work.pause_for_planning
    def plan(self):
        return NS(batch_to_run=None)

    assert plan(value).batch_to_run is None
    owner.resume.assert_called_once()
    work.resume_work(value)
    owner.resume.assert_called_once()


def test_disabled_pause_has_no_calls(scheduler, monkeypatch):
    value, owner, inbox = scheduler
    monkeypatch.setenv("SGLANG_FLEXKV_PAUSE_ON_FORWARD", "0")

    @work.pause_for_forward
    def forward(self):
        return 1

    assert forward(value) == 1
    assert not owner.pause.called and not owner.resume.called
    assert not inbox.pause.called and not inbox.resume.called


def test_non_flexkv_scheduler_unchanged():
    scheduler = NS(tree_cache=object())

    @work.pause_for_forward
    def forward(self):
        return 1

    assert forward(scheduler) == 1
