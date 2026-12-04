"""bge-large-en-v1.5 embeddings for the Hungarian call mapping.

``CompareFCBase.__init__`` builds ``FlagModel('BAAI/bge-large-en-v1.5',
query_instruction_for_retrieval=..., use_fp16=True)`` and calls ``encode`` on
the serialized calls. This builds the same model once per process, on first
use, and serializes calls to it. FlagEmbedding and torch come from the
``complexfuncbench`` extra.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

MODEL_NAME = "BAAI/bge-large-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages:"


class BGEEmbedder:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        try:
            from FlagEmbedding import FlagModel
        except ImportError as error:
            raise ImportError("ComplexFuncBench needs FlagEmbedding: `uv sync --extra complexfuncbench`.") from error
        return FlagModel(self.model_name, query_instruction_for_retrieval=QUERY_INSTRUCTION, use_fp16=True)

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._model is None:
                self._model = self._load()
            return np.asarray(self._model.encode(texts))


_shared: BGEEmbedder | None = None


def shared_embedder() -> BGEEmbedder:
    global _shared
    if _shared is None:
        _shared = BGEEmbedder()
    return _shared
