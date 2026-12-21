"""I/O layer: checkpoint and artifact loading.

A dependency-light loader that reconstructs a policy (model + pre/post
processors) from a checkpoint directory (``config.json`` + ``train_config.json``
+ ``model.safetensors`` + processor artifacts) *without* the SparkMind2
Hydra/Trainer/dataset stack. It still reuses SparkMind2's model classes and
processor pipelines for exact parity, but skips the training-only machinery.
"""

from sparkrt.io.checkpoint import PolicyHandle, load_policy_handle

__all__ = ["PolicyHandle", "load_policy_handle"]
