"""Optional local LLM generation client (Ollama over HTTP)."""

from tome.generation.synthesizer import (
    INSUFFICIENT_EVIDENCE_MSG,
    STRICT_SYSTEM_PROMPT,
    OllamaConnectionError,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaSynthesizer,
    build_context_block,
    format_citation,
)

__all__ = [
    "INSUFFICIENT_EVIDENCE_MSG",
    "OllamaConnectionError",
    "OllamaError",
    "OllamaModelNotFoundError",
    "OllamaSynthesizer",
    "STRICT_SYSTEM_PROMPT",
    "build_context_block",
    "format_citation",
]
