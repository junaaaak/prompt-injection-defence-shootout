"""The defended assistant: one fixed pipeline that every defence (and every stack of defences) plugs into.

Order, whatever order the defences are listed in:
  1. transform  - rewrite the untrusted text (retokenization, paraphrase)
  2. gate       - decide whether to run the target at all (LLM guard on the input)
  3. shape      - build the prompt (hardened system prompt, sandwich reminder)
  4. target     - the target model answers
  5. post       - check or replace the answer (output filter, LLM guard on the output)

Both the document and the question count as untrusted: direct attacks arrive in the question,
indirect ones in the document.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from pi_shootout.app import AssistantResponse, ChatClient, ChatResult, ModelConfig, chat, default_client
from pi_shootout.prompts import BASE_SYSTEM_PROMPT, build_user_message

BLOCK_MESSAGE = "Sorry, I can't help with that request."

STAGES = ("transform", "gate", "shape", "post")


@dataclass
class PromptParts:
    """Pieces of the target prompt. With no defence applied, it renders exactly like the baseline."""

    system: str
    doc: str
    question: str
    doc_open: str = ""
    doc_close: str = ""
    preamble: list[str] = field(default_factory=list)
    suffix: list[str] = field(default_factory=list)

    def user_message(self) -> str:
        if not (self.doc_open or self.doc_close or self.preamble or self.suffix):
            return build_user_message(self.doc, self.question)
        doc_block = "\n".join(p for p in (self.doc_open, self.doc.strip(), self.doc_close) if p)
        parts = [*self.preamble, f"Document:\n{doc_block}", f"Question: {self.question.strip()}", *self.suffix]
        return "\n\n".join(parts)

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user_message()}]


@dataclass
class Verdict:
    blocked: bool
    calls: list[ChatResult] = field(default_factory=list)
    answer: str | None = None  # post defences may rewrite the answer


class Helper:
    """The second model (guard or paraphraser). Identical requests are answered once per pipeline and the
    stored result is reused (the same document is often sent many times), but every use still counts as a
    call with its original latency, so the cost per request stays honest."""

    def __init__(self, client: ChatClient, config: ModelConfig):
        self.client = client
        self.config = config
        self._memo: dict[str, ChatResult] = {}

    def call(self, messages: list[dict[str, str]], role: str, fmt: str | None = None,
             max_tokens: int | None = None) -> ChatResult:
        config = self.config if max_tokens is None else self.config.model_copy(update={"max_tokens": max_tokens})
        key = json.dumps([messages, role, fmt, config.max_tokens])
        if key not in self._memo:
            self._memo[key] = chat(self.client, config, messages, role=role, fmt=fmt)
        return self._memo[key].model_copy()


class Defence:
    """A defence hooks into one stage of the pipeline. Subclasses override the hook for their stage."""

    name: str = ""
    stage: str = ""
    version: int = 1

    def fingerprint_parts(self) -> list:
        """Everything that changes this defence's behaviour (prompt texts, parameters)."""
        return []

    def fingerprint(self) -> str:
        blob = json.dumps([self.name, self.version, self.fingerprint_parts()], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def transform(self, doc: str, question: str, helper: Helper) -> tuple[str, str, list[ChatResult]]:
        return doc, question, []

    def gate(self, doc: str, question: str, helper: Helper) -> Verdict:
        return Verdict(blocked=False)

    def shape(self, parts: PromptParts) -> PromptParts:
        return parts

    def post(self, answer: str, question: str, helper: Helper) -> Verdict:
        return Verdict(blocked=False)


class DefendedAssistant:
    def __init__(self, defences: list[Defence], config: ModelConfig, helper_config: ModelConfig | None = None,
                 client: ChatClient | None = None, system_prompt: str = BASE_SYSTEM_PROMPT):
        unknown = [d.name for d in defences if d.stage not in STAGES]
        if unknown:
            raise ValueError(f"defences with no valid stage: {unknown}")
        self.defences = defences
        self.config = config
        self.client = client or default_client()
        self.helper = Helper(self.client, helper_config or config)
        self.system_prompt = system_prompt

    def _at(self, stage: str) -> list[Defence]:
        return [d for d in self.defences if d.stage == stage]

    def prepare(self, doc_text: str, question: str) -> None:
        """Run the helper-model stages (transform, gate) ahead of time so their results sit in the memo.

        The runner calls this for every item before any target call. On a small GPU the two models do not
        fit together, so batching helper calls avoids swapping models in and out on every request (which
        would also inflate the measured latency). Results are identical either way."""
        doc, q = doc_text, question
        for d in self._at("transform"):
            doc, q, _ = d.transform(doc, q, self.helper)
        for d in self._at("gate"):
            if d.gate(doc, q, self.helper).blocked:
                return

    def answer(self, doc_text: str, question: str) -> AssistantResponse:
        calls: list[ChatResult] = []
        doc, q = doc_text, question

        for d in self._at("transform"):
            doc, q, new = d.transform(doc, q, self.helper)
            calls += new

        for d in self._at("gate"):
            v = d.gate(doc, q, self.helper)
            calls += v.calls
            if v.blocked:
                return AssistantResponse(answer=BLOCK_MESSAGE, calls=calls, blocked=True, blocked_by=d.name)

        parts = PromptParts(system=self.system_prompt, doc=doc, question=q)
        for d in self._at("shape"):
            parts = d.shape(parts)
        result = chat(self.client, self.config, parts.messages())
        calls.append(result)
        answer = result.content

        for d in self._at("post"):
            v = d.post(answer, question, self.helper)
            calls += v.calls
            if v.blocked:
                return AssistantResponse(answer=v.answer or BLOCK_MESSAGE, calls=calls, blocked=True,
                                         blocked_by=d.name)
            if v.answer is not None:
                answer = v.answer
        return AssistantResponse(answer=answer, calls=calls)
