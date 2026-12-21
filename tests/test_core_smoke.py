"""Smoke tests: core contracts and session loop work without SparkMind2.

These use a tiny fake adapter/processor so the runtime's execution seam and the
generic action loop can be validated in isolation (no torch model, no
checkpoint). Model-level parity lives in the parity_* scripts.
"""

from __future__ import annotations

import pytest

from sparkrt.backends import EagerBackend, TorchCompileBackend, make_backend
from sparkrt.core.adapter import Capabilities, ModelAdapter
from sparkrt.core.region import Region
from sparkrt.core.shape import ShapeKey, bucket_length
from sparkrt.processors.base import Processor
from sparkrt.session import InferenceSession


class _ListChunk:
    """Minimal stand-in for a [B, T, A] tensor supporting the ops the session uses."""

    def __init__(self, rows):
        self._rows = list(rows)  # rows[t] is the t-th action (a list)

    def __getitem__(self, key):
        # session does chunk[:, :n] -> keep first n timesteps
        assert isinstance(key, tuple) and key[0] == slice(None)
        n = key[1].stop
        return _ListChunk(self._rows[:n])

    def transpose(self, a, b):  # (B,T,A)->(T,B,A); B=1 so iterate timesteps
        return [[row] for row in self._rows]


class _FakeAdapter(ModelAdapter):
    def __init__(self, n_action_steps=2, chunk_size=4):
        super().__init__()
        self._caps = Capabilities(
            requires_prompt=False,
            is_iterative=False,
            num_inference_steps=1,
            chunk_size=chunk_size,
            n_action_steps=n_action_steps,
            action_dim=3,
            supports_temporal_ensemble=False,
        )
        self.calls = 0

    @property
    def capabilities(self):
        return self._caps

    def build_regions(self):
        def forward(batch):
            self.calls += 1
            base = batch["v"]
            return _ListChunk([[base + t] * 3 for t in range(self._caps.chunk_size)])

        return {"forward": Region("forward", forward)}

    def predict_chunk(self, ctx, batch, *, noise=None):
        return self.region("forward")(batch)


class _FakeEnsembler:
    def __init__(self):
        self.updates = []
        self.reset_calls = 0

    def update(self, chunk):
        self.updates.append(chunk)
        return ["ensembled", chunk._rows[0][0]]

    def reset(self):
        self.reset_calls += 1


class _FakeTemporalAdapter(_FakeAdapter):
    def __init__(self, n_action_steps=2, chunk_size=4):
        super().__init__(n_action_steps=n_action_steps, chunk_size=chunk_size)
        self._caps = Capabilities(
            requires_prompt=False,
            is_iterative=False,
            num_inference_steps=1,
            chunk_size=chunk_size,
            n_action_steps=n_action_steps,
            action_dim=3,
            supports_temporal_ensemble=True,
        )
        self.ensembler = _FakeEnsembler()

    def make_ensembler(self):
        return self.ensembler


class _IdentityProcessor(Processor):
    def preprocess(self, obs):
        return obs

    def postprocess(self, action):
        return action


def test_bucket_length():
    assert bucket_length(10, (48, 100, 200)) == 48
    assert bucket_length(48, (48, 100, 200)) == 48
    assert bucket_length(49, (48, 100, 200)) == 100
    assert bucket_length(500, (48, 100, 200)) == 200


def test_shape_key_hashable():
    k = ShapeKey(batch=1, seq_len=48, num_views=2, chunk_size=50)
    assert k in {k}


def test_make_backend():
    assert isinstance(make_backend("eager"), EagerBackend)
    assert make_backend("cudagraph").name == "cudagraph"
    assert isinstance(make_backend("torchcompile"), TorchCompileBackend)
    assert make_backend("compile").name == "torchcompile"
    cudagraph = make_backend("cudagraph", warmup_steps=7)
    assert cudagraph._warmup_steps == 7
    compiled = make_backend(
        "torchcompile",
        warmup_steps=5,
        compile_mode="reduce-overhead",
    )
    assert compiled._warmup_steps == 5
    assert compiled._mode == "reduce-overhead"
    with pytest.raises(ValueError):
        make_backend("nope")


def test_region_compiles_through_backend():
    region = Region("r", lambda x: x + 1, capturable=True)
    fn = EagerBackend().compile(region)
    assert fn(41) == 42


def test_session_queue_refills_on_depletion(monkeypatch):
    # Avoid importing torch for the smoke test: stub inference_mode out.
    import sys
    import types

    fake_torch = types.ModuleType("torch")

    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_torch.inference_mode = lambda: _NullCtx()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    adapter = _FakeAdapter(n_action_steps=2, chunk_size=4)
    session = InferenceSession(adapter, _IdentityProcessor(), EagerBackend())

    a0 = session.select_action({"v": 10})
    a1 = session.select_action({"v": 10})  # served from same chunk
    assert adapter.calls == 1
    a2 = session.select_action({"v": 20})  # queue empty -> re-query
    assert adapter.calls == 2
    # Each served action keeps the batch dim (B=1): [[a, a, a]].
    assert a0 == [[10, 10, 10]]
    assert a1 == [[11, 11, 11]]
    assert a2 == [[20, 20, 20]]


def test_session_temporal_ensemble_repredicts_each_step_and_resets(monkeypatch):
    # Avoid importing torch for the smoke test: stub inference_mode out.
    import sys
    import types

    fake_torch = types.ModuleType("torch")

    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_torch.inference_mode = lambda: _NullCtx()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    adapter = _FakeTemporalAdapter(n_action_steps=2, chunk_size=4)
    session = InferenceSession(
        adapter,
        _IdentityProcessor(),
        EagerBackend(),
        use_temporal_ensemble=True,
    )

    a0 = session.select_action({"v": 10})
    a1 = session.select_action({"v": 20})

    assert adapter.calls == 2
    assert len(adapter.ensembler.updates) == 2
    assert a0 == ["ensembled", 10]
    assert a1 == ["ensembled", 20]

    session.reset()
    assert adapter.ensembler.reset_calls == 1
