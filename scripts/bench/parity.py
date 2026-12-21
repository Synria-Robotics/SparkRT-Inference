"""Numerical parity harness: SparkRT session vs SparkMind2 agent.

Run this in your SparkMind2 environment (the one that can import both
``sparkmind`` and ``torch``). It verifies that an action chunk produced through
the SparkRT :class:`~sparkrt.session.InferenceSession` matches the chunk SparkMind2
produces directly, so the runtime is a faithful drop-in for ``select_action``.

Usage::

    # Build (or resume) your agent however you normally do, e.g. via the demo
    # config flow, then:
    from sparkrt.tests.parity import run_parity
    run_parity(agent, obs)            # obs = a policy-format observation dict

``obs`` must be a policy-format observation (the same dict you would pass to
``agent.preprocessor`` / ``policy.select_action``): tensors, and a ``task``
string for Pi0.5. The harness applies the agent's preprocessor itself, so pass
the pre-preprocessor observation.
"""

from __future__ import annotations

from typing import Any, Dict

import sparkrt


def _seed(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_parity(
    agent: Any,
    obs: Dict[str, Any],
    *,
    seed: int = 0,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    backend: str = "eager",
) -> float:
    """Compare one action chunk from SparkRT against SparkMind2.

    :param agent: A constructed SparkMind2 ``ACTAgent`` or ``Pi05Agent``.
    :param obs: A policy-format observation dict (pre-preprocessor).
    :param seed: RNG seed applied identically before each path (matters for the
        stochastic Pi0.5 denoising; harmless for deterministic ACT).
    :param atol/rtol: Tolerances for the allclose check.
    :param backend: SparkRT execution backend to validate (``"eager"`` or
        ``"cudagraph"``).
    :return: Maximum absolute difference between the two chunks.
    :raises AssertionError: If the chunks are not allclose within tolerance.
    """
    import torch

    model_type = str(agent.cfg.Model.type)

    # --- SparkMind2 reference chunk -------------------------------------
    _seed(seed)
    ref_batch = agent.preprocessor(obs)
    with torch.inference_mode():
        if model_type == "act":
            ref = agent.predict_action_chunk(ref_batch)
        elif model_type == "pi05":
            # _get_action_chunk samples noise internally; seeding above makes it
            # reproducible, and the SparkRT path seeds identically below.
            ref = agent._get_action_chunk(ref_batch)
        else:
            raise ValueError(f"unsupported model type for parity: {model_type!r}")

    # --- SparkRT runtime chunk -------------------------------------------
    policy = sparkrt.from_sparkmind_agent(agent, backend=backend)
    session = policy.session
    _seed(seed)
    ours = session.predict_chunk(obs)

    ref = ref.detach().to("cpu", torch.float32)
    ours = ours.detach().to("cpu", torch.float32)

    # ACT chunk is full action_dim already; Pi0.5 session slices to action_dim,
    # while the reference _get_action_chunk also slices - shapes should match.
    if ref.shape != ours.shape:
        raise AssertionError(
            f"shape mismatch: reference {tuple(ref.shape)} vs runtime "
            f"{tuple(ours.shape)}"
        )

    max_abs = (ref - ours).abs().max().item()
    ok = torch.allclose(ref, ours, atol=atol, rtol=rtol)
    print(
        f"[parity] model={model_type} backend={backend} "
        f"shape={tuple(ours.shape)} max_abs_diff={max_abs:.3e} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    if not ok:
        raise AssertionError(
            f"parity FAILED for {model_type} (backend={backend}): "
            f"max_abs_diff={max_abs:.3e} exceeds atol={atol}, rtol={rtol}"
        )
    return max_abs


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(
        "Import run_parity from this module and call it with your constructed "
        "agent and a sample observation; this script needs your model context "
        "and cannot self-construct an agent."
    )
