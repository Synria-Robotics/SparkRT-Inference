"""Processor that reuses a SparkMind2 agent's own pre/post pipelines.

The agent's ``PolicyProcessorPipeline`` objects apply the checkpoint's
normalization statistics, tokenizer settings and action unnormalization.
The :class:`~sparkrt.processors.base.Processor` interface exposes those
operations to the session.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from sparkrt.processors.base import Processor


class SparkMindProcessor(Processor):
    """Adapt SparkMind2 ``preprocessor`` / ``postprocessor`` callables.

    :param preprocessor: The agent's ``preprocessor`` pipeline (callable on a
        policy-format observation dict).
    :param postprocessor: The agent's ``postprocessor`` pipeline (callable on a
        model-space action tensor).
    """

    def __init__(
        self,
        preprocessor: Callable[[Dict[str, Any]], Dict[str, Any]],
        postprocessor: Callable[[Any], Any],
    ) -> None:
        self._pre = preprocessor
        self._post = postprocessor

    def preprocess(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return self._pre(obs)

    def postprocess(self, action: Any) -> Any:
        return self._post(action)
