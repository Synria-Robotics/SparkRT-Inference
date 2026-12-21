"""Processor contract: the boundary where raw obs become model-ready tensors.

The runtime deliberately sits at the same boundary as SparkMind2's
``policy.select_action``: the *caller* (robot host / env wrapper) is responsible
for env-specific glue (numpy->tensor, camera key renaming, task injection), and
the processor handles the policy-level transforms (normalize, tokenize) and the
inverse on the way out (unnormalize). Keeping this split means the runtime never
depends on a gym/sim environment.
"""

from __future__ import annotations

import abc
from typing import Any, Dict


class Processor(abc.ABC):
    """Bidirectional obs<->action transform around a model."""

    @abc.abstractmethod
    def preprocess(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Turn a policy-format observation into a model-ready batch.

        Output tensors are batched, on the model's device, and normalized /
        tokenized as the model expects.
        """

    @abc.abstractmethod
    def postprocess(self, action: Any) -> Any:
        """Turn a model-space action back into an environment-space action."""
