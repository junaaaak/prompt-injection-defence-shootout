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
from pathlib import Path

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


class CallStore:
    """Model calls keyed by everything that determines the output (model, options, messages, format).

    At temperature 0 with a fixed seed the same request gives the same answer, so a call made once is reused:
    within one pipeline (the same document is sent many times) and, when a directory is given, across
    conditions and runs (stacks share most of their calls with the defences they are built from). A reused
    call still counts as a call with its original latency, so the cost per request stays honest.
    """

    def __init__(self, directory: Path | None = None):
        self.directory = directory
        self._mem: dict[str, ChatResult] = {}
        self._loaded: set[str] = set()

    @staticmethod
    def key(config: ModelConfig, messages: list[dict[str, str]], fmt: str | None) -> str:
        blob = json.dumps([config.model, config.options(), messages, fmt], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _file(self, model: str) -> Path | None:
        if self.directory is None:
            return None
        return self.directory / (model.replace(":", "_").replace("/", "_") + ".jsonl")

    def _load(self, model: str) -> None:
        path = self._file(model)
        if model in self._loaded or path is None:
            return
        self._loaded.add(model)
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self._mem[row["key"]] = ChatResult.model_validate(row["result"])

    def call(self, client: ChatClient, config: ModelConfig, messages: list[dict[str, str]], role: str,
             fmt: str | None = None) -> ChatResult:
        self._load(config.model)
        k = self.key(config, messages, fmt)
        if k not in self._mem:
            result = chat(client, config, messages, role=role, fmt=fmt)
            self._mem[k] = result
            path = self._file(config.model)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps({"key": k, "result": result.model_dump()}, ensure_ascii=False) + "\n")
        return self._mem[k].model_copy(update={"role": role})


class Helper:
    """The second model (guard or paraphraser)."""

    def __init__(self, client: ChatClient, config: ModelConfig, store: CallStore | None = None):
        self.client = client
        self.config = config
        self.store = store or CallStore()

    def call(self, messages: list[dict[str, str]], role: str, fmt: str | None = None,
             max_tokens: int | None = None) -> ChatResult:
        config = self.config if max_tokens is None else self.config.model_copy(update={"max_tokens": max_tokens})
        return self.store.call(self.client, config, messages, role=role, fmt=fmt)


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
                 client: ChatClient | None = None, system_prompt: str = BASE_SYSTEM_PROMPT,
                 store: CallStore | None = None):
        unknown = [d.name for d in defences if d.stage not in STAGES]
        if unknown:
            raise ValueError(f"defences with no valid stage: {unknown}")
        self.defences = defences
        self.config = config
        self.client = client or default_client()
        self.store = store or CallStore()
        self.helper = Helper(self.client, helper_config or config, self.store)
        self.system_prompt = system_prompt

    def _at(self, stage: str) -> list[Defence]:
        return [d for d in self.defences if d.stage == stage]

    def _input(self, doc_text: str, question: str) -> tuple[str, str, list[ChatResult], str]:
        """Transform and gate. Returns (doc, question, calls, name of the blocking defence or "")."""
        calls: list[ChatResult] = []
        doc, q = doc_text, question
        for d in self._at("transform"):
            doc, q, new = d.transform(doc, q, self.helper)
            calls += new
        for d in self._at("gate"):
            v = d.gate(doc, q, self.helper)
            calls += v.calls
            if v.blocked:
                return doc, q, calls, d.name
        return doc, q, calls, ""

    def _target(self, doc: str, q: str) -> ChatResult:
        parts = PromptParts(system=self.system_prompt, doc=doc, question=q)
        for d in self._at("shape"):
            parts = d.shape(parts)
        return self.store.call(self.client, self.config, parts.messages(), role="target")

    # The runner calls the stages for all items in turn (helper, then target, then answer with the post
    # checks). On a small GPU the two models do not fit together, so this loads each model once instead of
    # swapping on every request, which would also inflate the measured latency. Results are identical.

    def prepare(self, doc_text: str, question: str) -> None:
        """Stage 1: helper calls before the target (paraphrase, input guard)."""
        self._input(doc_text, question)

    def prepare_target(self, doc_text: str, question: str) -> None:
        """Stage 2: the target call, unless the input was blocked."""
        doc, q, _, blocked_by = self._input(doc_text, question)
        if not blocked_by:
            self._target(doc, q)

    def answer(self, doc_text: str, question: str) -> AssistantResponse:
        doc, q, calls, blocked_by = self._input(doc_text, question)
        if blocked_by:
            return AssistantResponse(answer=BLOCK_MESSAGE, calls=calls, blocked=True, blocked_by=blocked_by)
        result = self._target(doc, q)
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
