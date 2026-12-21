"""Model adapters: wrap SparkMind2 nn.Modules as runtime regions."""

from sparkrt.adapters.act_adapter import ACTAdapter
from sparkrt.adapters.pi05_adapter import Pi05Adapter

__all__ = ["ACTAdapter", "Pi05Adapter"]

#: Maps ``cfg.Model.type`` -> adapter class. Extend this (plus a processor) to
#: add a new model; no backend or session changes are required.
ADAPTER_REGISTRY = {
    "act": ACTAdapter,
    "pi05": Pi05Adapter,
}
