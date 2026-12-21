"""SparkRT - edge-side low-latency inference runtime for SparkMind2 models.

Public surface:
    from sparkrt import from_sparkmind_agent, InferenceSession

The runtime is organised in four decoupled layers:

    processors  obs -> model-ready tensors -> action   (normalize/tokenize)
    adapters    *what* a model computes (wraps SparkMind2 nn.Module as regions)
    backends    *how* it executes (eager, CUDA Graph, TorchCompile)
    session     unified, stateful select_action() loop (queue + ensemble)

``sparkrt.core`` defines the contracts that tie these together and imports
without any SparkMind2 / heavy dependency, so the execution seam stays clean.
"""

from sparkrt.api import from_sparkmind_agent, load_policy
from sparkrt.config import BackendConfig, Pi05RuntimeConfig, RuntimeConfig
from sparkrt.observation import Observation
from sparkrt.policy import Policy, PolicyMetadata
from sparkrt.session import InferenceSession

__all__ = [
    "from_sparkmind_agent",
    "load_policy",
    "Policy",
    "PolicyMetadata",
    "Observation",
    "InferenceSession",
    "RuntimeConfig",
    "BackendConfig",
    "Pi05RuntimeConfig",
]
__version__ = "1.0.0"
