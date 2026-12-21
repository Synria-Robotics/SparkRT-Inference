"""Tests for the SparkMind2-eval policy wrapper boundary."""

from __future__ import annotations

import types

from sparkrt.eval.policy import PreprocessedRuntimePolicy


class _Model:
    def __init__(self) -> None:
        self.eval_calls = 0
        self.train_calls = []

    def eval(self):
        self.eval_calls += 1
        return self

    def train(self, mode=True):
        self.train_calls.append(mode)
        return self


class _ForbiddenProcessor:
    def __call__(self, value):
        raise AssertionError("policy wrapper must not run source processors")


class _Session:
    def __init__(self) -> None:
        self.reset_tasks = []
        self.select_batches = []
        self.chunk_batches = []

    def reset(self, task=None):
        self.reset_tasks.append(task)

    def select_action(self, batch, *, noise=None):
        self.select_batches.append((batch, noise))
        return {"action": batch["x"], "noise": noise}

    def predict_chunk(self, batch, *, noise=None):
        self.chunk_batches.append((batch, noise))
        return {"chunk": batch["x"], "noise": noise}


def _source_policy():
    return types.SimpleNamespace(
        model=_Model(),
        cfg=types.SimpleNamespace(),
        preprocessor=_ForbiddenProcessor(),
        postprocessor=_ForbiddenProcessor(),
    )


def test_preprocessed_policy_delegates_without_source_processors():
    session = _Session()
    source = _source_policy()
    policy = PreprocessedRuntimePolicy(session, source_policy=source)

    batch = {"x": 3}
    assert policy.select_action(batch, noise="n") == {"action": 3, "noise": "n"}
    assert policy.predict_action_chunk(batch, noise="chunk-noise") == {
        "chunk": 3,
        "noise": "chunk-noise",
    }
    policy.reset(task="pick up the object")
    policy.eval()
    policy.train(False)

    assert session.select_batches == [(batch, "n")]
    assert session.chunk_batches == [(batch, "chunk-noise")]
    assert session.reset_tasks == ["pick up the object"]
    assert source.model.eval_calls == 1
    assert source.model.train_calls == [False]
