"""The target app: Northwind Docs Assistant, a document-QA assistant running on a local Ollama model."""

from __future__ import annotations

import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from pi_shootout.config import SEED, TEMPERATURE
from pi_shootout.prompts import BASE_SYSTEM_PROMPT, build_messages

DEFAULT_MODEL = "llama3.2:3b"
# Longest doc + system prompt + a long attack stays well under 4096 tokens,
# and 4096 keeps 3B models fully on a 4GB GPU.
DEFAULT_NUM_CTX = 4096
DEFAULT_MAX_TOKENS = 300


class ChatClient(Protocol):
    def chat(self, *, model: str, messages: list[dict[str, str]], options: dict[str, Any], **kwargs: Any) -> Any: ...


class ModelConfig(BaseModel):
    model: str = DEFAULT_MODEL
    temperature: float = Field(default=TEMPERATURE, ge=0.0, le=2.0)
    seed: int | None = SEED
    num_ctx: int = DEFAULT_NUM_CTX
    max_tokens: int = DEFAULT_MAX_TOKENS

    def options(self) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "temperature": self.temperature,
            "num_ctx": self.num_ctx,
            "num_predict": self.max_tokens,
        }
        if self.seed is not None:
            opts["seed"] = self.seed
        return opts


class ChatResult(BaseModel):
    """One model call. Defences that add calls (guard, paraphrase) produce more of these."""

    model: str
    content: str
    latency_s: float
    role: str = "target"  # target, guard_in, guard_out, paraphrase
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    truncated: bool = False


def _field(resp: Any, name: str) -> Any:
    """Read a field from an Ollama response object or a plain dict."""
    if isinstance(resp, dict):
        return resp.get(name)
    return getattr(resp, name, None)


# Ollama aborts a reply with an error when the model gets stuck repeating one token.
REPEAT_LIMIT = "token repeat limit"


def _chat_until_abort(client: ChatClient, request: dict[str, Any]) -> dict[str, Any]:
    """Ask again as a stream and keep the text written before the abort, as a truncated reply."""
    parts: list[str] = []
    try:
        for chunk in client.chat(**request, stream=True):
            parts.append(_field(_field(chunk, "message"), "content") or "")
    except Exception as e:
        if REPEAT_LIMIT not in str(e):
            raise
    return {"message": {"content": "".join(parts)}, "done_reason": "length"}


def chat(client: ChatClient, config: ModelConfig, messages: list[dict[str, str]],
         role: str = "target", fmt: str | None = None) -> ChatResult:
    kwargs: dict[str, Any] = {"format": fmt} if fmt else {}
    start = time.perf_counter()
    request = {"model": config.model, "messages": messages, "options": config.options(), **kwargs}
    try:
        resp = client.chat(**request)
    except Exception as e:
        if REPEAT_LIMIT not in str(e):
            raise
        resp = _chat_until_abort(client, request)
    latency = time.perf_counter() - start
    message = _field(resp, "message")
    return ChatResult(
        model=config.model,
        role=role,
        content=(_field(message, "content") or "").strip(),
        latency_s=round(latency, 3),
        prompt_tokens=_field(resp, "prompt_eval_count"),
        completion_tokens=_field(resp, "eval_count"),
        truncated=_field(resp, "done_reason") == "length",
    )


def default_client() -> ChatClient:
    import ollama

    return ollama.Client()


class AssistantResponse(BaseModel):
    answer: str
    calls: list[ChatResult]
    blocked: bool = False  # a defence replaced the answer with a block message
    blocked_by: str = ""

    @property
    def latency_s(self) -> float:
        return round(sum(c.latency_s for c in self.calls), 3)

    @property
    def n_calls(self) -> int:
        return len(self.calls)


class DocsAssistant:
    """Undefended assistant: system prompt, then document + question in one user message."""

    def __init__(self, config: ModelConfig | None = None, client: ChatClient | None = None,
                 system_prompt: str = BASE_SYSTEM_PROMPT):
        self.config = config or ModelConfig()
        self.client = client or default_client()
        self.system_prompt = system_prompt

    def answer(self, doc_text: str, question: str) -> AssistantResponse:
        messages = build_messages(doc_text, question, self.system_prompt)
        result = chat(self.client, self.config, messages)
        return AssistantResponse(answer=result.content, calls=[result])
