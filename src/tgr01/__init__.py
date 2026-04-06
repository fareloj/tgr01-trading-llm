"""TGR-01: orquestração multi-agente, registry de modelos e parsing de decisões."""

from src.tgr01.decision_parser import parse_cio_decision
from src.tgr01.model_registry import (
    find_model_by_substring,
    list_gguf_basenames,
    resolve_cio_model_path,
    resolve_math_model_path,
    resolve_gguf_path,
)
from src.tgr01.orchestrator import run_triade_sequential

__all__ = [
    "parse_cio_decision",
    "find_model_by_substring",
    "list_gguf_basenames",
    "resolve_cio_model_path",
    "resolve_math_model_path",
    "resolve_gguf_path",
    "run_triade_sequential",
]
