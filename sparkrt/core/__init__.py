"""Core runtime contracts (dependency-light).

This package defines the seams that let *what* a model computes (adapters)
vary independently from *how* it runs (backends). Nothing here imports
SparkMind2 or constructs models, so the contracts can be reasoned about and
unit-tested in isolation, and a future native C++/CUDA core can implement the
same ``ExecutionBackend`` protocol without touching adapters or the session.
"""

from sparkrt.core.region import Region
from sparkrt.core.backend import ExecutionBackend
from sparkrt.core.adapter import Capabilities, ModelAdapter
from sparkrt.core.shape import ShapeKey, bucket_length

__all__ = [
    "Region",
    "ExecutionBackend",
    "Capabilities",
    "ModelAdapter",
    "ShapeKey",
    "bucket_length",
]
