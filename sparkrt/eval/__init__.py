"""Evaluation helpers for plugging SparkRT into external rollout loops.

The helpers in this package are optional integration glue. They are imported
only when an eval workflow asks for them, so normal ``import sparkrt`` stays free
of simulator / SparkMind2 eval dependencies.
"""

from sparkrt.eval.policy import (
    IdentityProcessor,
    PreprocessedRuntimePolicy,
    make_preprocessed_session,
)

__all__ = [
    "IdentityProcessor",
    "PreprocessedRuntimePolicy",
    "make_preprocessed_session",
]
