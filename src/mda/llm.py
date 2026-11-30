"""LLM clients: one interface for every provider, with a reply cache, transcripts and cost accounting.

`LLMClient` is the provider-neutral base class. A provider subclass implements `_send`, which makes
one request and returns a `Reply`; the base class adds what every provider shares:

- the on-disk reply cache (D17), so a rerun replays earlier replies instead of querying again;
- a JSONL transcript with one line per call, cache hits included;
- running totals of token usage and cost.

`ClaudeLLM` is the backend used in the experiments, and `VLLM` is a model served locally by vLLM,
for comparing models of different ability. `make_llm` builds the client of a config's provider:
the one place where a provider becomes a client. `FakeLLM` returns scripted replies and is what
tests use: no test calls a real API.
"""

import hashlib
import json
import os
import re
import tempfile
import threading
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, assert_never, get_args

import anthropic
import openai
from anthropic.types import Message, OutputConfigParam
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from openai.types.chat.completion_create_params import CompletionCreateParamsNonStreaming

from mda.config import DEFAULTS, ClaudeEffort, Effort, MDAConfig

type JSONSchema = dict[str, Any]


class LLMError(RuntimeError):
    """Raised when a provider request fails, after the provider's own retries."""


class StopReason(StrEnum):
    """Why generation stopped, mapped to the same values for every provider."""

    END_TURN = "end_turn"  # the reply is complete
    MAX_TOKENS = "max_tokens"  # truncated at the output-token cap
    REFUSAL = "refusal"  # declined by the provider's safety systems
    OTHER = "other"  # anything else; `Reply.stop_detail` holds the provider's own value


@dataclass(frozen=True)
class Usage:
    """Token counts of one call, or a sum of calls. Output tokens include thinking tokens.

    The three input counts are disjoint: `input_tokens` leaves out the tokens written to or read
    from the prompt cache. A provider that reports cached tokens inside its prompt total needs
    them subtracted in `_send`, or `Pricing.cost` bills them twice.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def prompt_tokens(self) -> int:
        """Every input token, whether written to, read from or not touching the prompt cache."""
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
        )


@dataclass(frozen=True)
class Rates:
    """Prices in USD per million tokens."""

    input: float
    output: float
    cache_write: float
    cache_read: float

    @classmethod
    def standard(cls, input: float, output: float) -> "Rates":
        """Rates with Anthropic's usual prompt-cache multipliers: 1.25x input for 5-minute cache
        writes and 0.1x input for cache reads."""
        return cls(input, output, cache_write=1.25 * input, cache_read=0.1 * input)


@dataclass(frozen=True)
class Pricing:
    """A model's rate card. Prompts of more than `long_above` tokens are billed entirely at `long`."""

    base: Rates
    long: Rates | None = None
    long_above: int | None = None

    def __post_init__(self) -> None:
        if (self.long is None) != (self.long_above is None):
            raise ValueError("set both `long` and `long_above`, or neither")

    def rates(self, usage: Usage) -> Rates:
        if (
            self.long is not None
            and self.long_above is not None
            and usage.prompt_tokens > self.long_above
        ):
            return self.long
        return self.base

    def cost(self, usage: Usage) -> float:
        """The cost of one call in USD. Apply it per call: the long-prompt tier depends on the
        prompt length of each call, so it is wrong for a `Usage` summed over calls."""
        r = self.rates(usage)
        return (
            usage.input_tokens * r.input
            + usage.output_tokens * r.output
            + usage.cache_write_tokens * r.cache_write
            + usage.cache_read_tokens * r.cache_read
        ) / 1e6


FREE = Pricing(Rates(0.0, 0.0, 0.0, 0.0))

# https://platform.claude.com/docs/en/models/haiku-5-5/overview, checked 2026-11-26
PRICING: dict[str, Pricing] = {
    "claude-haiku-5-5": Pricing(
        base=Rates.standard(input=0.10, output=0.50),
        long=Rates.standard(input=0.50, output=2.50),
        long_above=100_000,
    ),
}


@dataclass(frozen=True)
class Request:
    system: str
    user: str
    # JSON schema the reply must follow (structured outputs, D15), or None for free text
    schema: JSONSchema | None = None


@dataclass(frozen=True)
class Reply:
    text: str
    stop_reason: StopReason
    usage: Usage
    model: str  # the model that answered, as the provider reports it
    request_id: str | None = None  # the provider's ID for the request, when it gives one
    # Refusal category and explanation, or the provider's stop reason when `stop_reason` is OTHER
    stop_detail: str | None = None
    cost: float = 0.0  # USD, of the call that produced the reply; set by `LLMClient.complete`
    cached: bool = False  # replayed from the reply cache, at no cost

    @property
    def ok(self) -> bool:
        """Whether generation finished normally. A reply that is not ok is unusable (D14)."""
        return self.stop_reason is StopReason.END_TURN


# Call IDs become cache paths: slash-separated segments of letters, digits, `_`, `-` and `.`
_CALL_ID = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")


def _check_call_id(call_id: str) -> None:
    if not _CALL_ID.fullmatch(call_id) or any(s in (".", "..") for s in call_id.split("/")):
        raise ValueError(
            f"invalid call_id {call_id!r}: use `/`-separated segments of letters, digits, "
            "`_`, `-` and `.`, and no `.` or `..` segment"
        )


class ReplyCache:
    """Replies stored as `<root>/<call_id>/<request hash>.json` (D17).

    The call ID names the logical call, such as `hybrid/c0_michaelis_menten/s0/call03/try1`, and
    the hash covers everything else that determines the reply: the provider settings (model,
    effort, ...) and the request. Changing the prompt or the model therefore misses the cache,
    while a rerun with the same inputs replays the stored reply. Retrying an unusable reply needs
    a new call ID, because the same ID and request return the stored reply.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    def path(self, call_id: str, key: str) -> Path:
        _check_call_id(call_id)
        return self.root / call_id / f"{key}.json"

    def get(self, call_id: str, key: str) -> Reply | None:
        path = self.path(call_id, key)
        try:
            entry = json.loads(path.read_text())
            return _reply_from_json(entry["reply"])
        except FileNotFoundError:
            return None
        except (ValueError, KeyError, TypeError) as e:
            warnings.warn(f"ignoring unreadable cache entry {path}: {e!r}", stacklevel=3)
            return None

    def put(self, call_id: str, key: str, entry: dict[str, Any]) -> None:
        path = self.path(call_id, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file and rename it, so an interrupted run never leaves half an entry
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(entry, f, indent=1)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


class LLMClient(ABC):
    """Base class of every LLM backend.

    Subclasses set `provider`, implement `model` and `_send`, and add their own generation settings
    to `settings()`. They can also implement `count_tokens`.

    A client can be shared between threads: the totals and the transcript stay consistent, and
    concurrent calls for the same cache entry send only once, the others waiting for that reply.
    A client cannot be pickled, so with multiprocessing each worker builds its own: workers can
    share a `cache_dir`, and each should write its own transcript. Nothing stops two processes
    from sending the same call at the same time, so each `call_id` must belong to one worker.
    """

    provider: ClassVar[str]

    def __init__(
        self,
        *,
        pricing: Pricing,
        cache_dir: str | os.PathLike[str] | None = None,
        transcript: str | os.PathLike[str] | None = None,
    ) -> None:
        """`cache_dir` enables the reply cache, for calls made with a `call_id`. `transcript` is a
        JSONL file that gets one line per call; it is appended to, never truncated."""
        if not isinstance(getattr(self, "provider", None), str):
            # Otherwise the first `settings()` call fails, and only once a cache or transcript is on
            raise TypeError(f"{type(self).__name__} must set the class attribute `provider`")
        self.pricing = pricing
        self.cache = ReplyCache(cache_dir) if cache_dir is not None else None
        self.transcript = Path(transcript) if transcript is not None else None
        self.usage = Usage()  # summed over calls sent to the provider; cache hits add nothing
        self.cost = 0.0  # USD, likewise
        self.n_sent = 0  # calls the provider answered; a request that fails is not counted
        self.n_cached = 0  # calls answered from the cache
        self._lock = threading.Lock()  # guards the totals, the transcript and `_entry_locks`
        # One lock per cache entry in use, with the number of calls holding or waiting for it
        self._entry_locks: dict[Path, tuple[threading.Lock, int]] = {}

    @property
    @abstractmethod
    def model(self) -> str:
        """The model requested."""

    def settings(self) -> dict[str, Any]:
        """Everything besides the request that determines the reply. Part of the cache key, so
        subclasses add their generation settings."""
        return {"provider": self.provider, "model": self.model}

    @abstractmethod
    def _send(self, request: Request) -> Reply:
        """Make one request to the provider. Raise `LLMError` if it fails. `cost` and `cached` of
        the returned reply are ignored."""

    def count_tokens(self, system: str, user: str, *, schema: JSONSchema | None = None) -> int:
        """The number of input tokens the request would use."""
        raise NotImplementedError(f"{type(self).__name__} cannot count tokens")

    def cache_key(self, request: Request) -> str:
        """The request's key in the reply cache, under its call ID: a hash of the provider
        settings and the request (see `ReplyCache`)."""
        return _hash({"settings": self.settings(), "request": asdict(request)})

    # The Message Batches interface, used by `run_batch`. A provider without one leaves these
    # unimplemented, and its requests go through `complete` alone

    def _submit_batch(self, requests: dict[str, Request]) -> str:
        """Submit the requests, keyed by custom ID, as one batch and return the batch's ID."""
        raise NotImplementedError(f"{type(self).__name__} has no batch interface")

    def _batch_ended(self, batch_id: str) -> bool:
        """Whether the batch has ended, so that its results can be read."""
        raise NotImplementedError(f"{type(self).__name__} has no batch interface")

    def _batch_results(self, batch_id: str) -> dict[str, Reply | str]:
        """The reply to each request of an ended batch, by custom ID, or why it has none.
        `cost` and `cached` of the replies are ignored."""
        raise NotImplementedError(f"{type(self).__name__} has no batch interface")

    def complete(
        self,
        system: str,
        user: str,
        *,
        schema: JSONSchema | None = None,
        call_id: str | None = None,
    ) -> Reply:
        """Send one single-turn request, or replay it from the cache.

        `schema` asks for structured output following that JSON schema (D15), where the provider
        supports it. Replies are cached only when the client has a `cache_dir` and the call has a
        `call_id` (see `ReplyCache`). A cached reply comes back with `cached=True` and the usage
        and cost of the original call. Every reply is returned, including ones that are not `ok`;
        handling them is the caller's job. Raises `LLMError` when the request fails, and
        `ValueError` for an invalid `call_id`.
        """
        request = Request(system, user, schema)
        if call_id is None:
            return self._send_and_record(None, request, None)
        # Checked even without a cache, so that a test rejects the IDs a cached run would
        _check_call_id(call_id)
        if self.cache is None:
            return self._send_and_record(call_id, request, None)

        key = self.cache_key(request)
        # One call at a time per cache entry. Otherwise two threads making the same call would
        # both miss the cache and both send, paying twice and getting two different replies
        with self._exclusive(self.cache.path(call_id, key)):
            cached = self.cache.get(call_id, key)
            if cached is not None:
                reply = replace(cached, cached=True)
                with self._lock:
                    self.n_cached += 1
                    self._log(call_id, request, reply, latency=0.0)
                return reply
            return self._send_and_record(call_id, request, key)

    @contextmanager
    def _exclusive(self, entry: Path) -> Generator[None, None, None]:
        """Hold the lock of one cache entry. Calls for other entries are not held up, and a lock
        is dropped once no call holds or waits for it."""
        with self._lock:
            lock, users = self._entry_locks.get(entry, (threading.Lock(), 0))
            self._entry_locks[entry] = (lock, users + 1)
        try:
            with lock:
                yield
        finally:
            with self._lock:
                lock, users = self._entry_locks[entry]
                if users > 1:
                    self._entry_locks[entry] = (lock, users - 1)
                else:
                    del self._entry_locks[entry]

    def _send_and_record(self, call_id: str | None, request: Request, key: str | None) -> Reply:
        """Send the request, add it to the totals and the transcript, and cache the reply under
        `key` when there is one."""
        start = time.perf_counter()
        reply = self._send(request)
        latency = time.perf_counter() - start
        reply = replace(reply, cost=self.pricing.cost(reply.usage), cached=False)
        with self._lock:
            self.n_sent += 1
            self.usage += reply.usage
            self.cost += reply.cost
            if key is not None and call_id is not None and self.cache is not None:
                self.cache.put(
                    call_id,
                    key,
                    {
                        "call_id": call_id,
                        "created": _now(),
                        "settings": self.settings(),
                        "request": asdict(request),
                        "reply": _reply_to_json(reply),
                    },
                )
            self._log(call_id, request, reply, latency)
        return reply

    def _log(self, call_id: str | None, request: Request, reply: Reply, latency: float) -> None:
        if self.transcript is None:
            return
        line = {
            "time": _now(),
            "call_id": call_id,
            "settings": self.settings(),
            "request": asdict(request),
            "reply": _reply_to_json(reply),
            "latency_s": round(latency, 3),
        }
        self.transcript.parent.mkdir(parents=True, exist_ok=True)
        with self.transcript.open("a") as f:
            f.write(json.dumps(line) + "\n")


class ClaudeLLM(LLMClient):
    """Claude through the Anthropic Messages API, with adaptive thinking at a set effort."""

    provider = "anthropic"

    def __init__(
        self,
        model: str = DEFAULTS.llm_model,
        *,
        effort: Effort = DEFAULTS.llm_effort,
        max_tokens: int = DEFAULTS.llm_max_tokens,
        pricing: Pricing | None = None,
        client: anthropic.Anthropic | None = None,
        max_retries: int = DEFAULTS.llm_max_retries,
        cache_dir: str | os.PathLike[str] | None = None,
        transcript: str | os.PathLike[str] | None = None,
    ) -> None:
        """`effort` is one of Claude's levels, `ClaudeEffort`: another level of `Effort` raises
        `ValueError`. `client` defaults to `anthropic.Anthropic(max_retries=max_retries)`, which
        reads the API key from the environment; if it finds no credentials, this raises
        `ValueError` rather than the first request. A client passed in is not checked. `pricing`
        defaults to the entry for `model` in `PRICING`. Requests are not streamed, so the SDK
        rejects a `max_tokens` above about 21,000 with a `ValueError` when the request is made."""
        if effort == "none" or effort == "minimal":
            raise ValueError(
                f"Claude has no effort level {effort!r}: "
                f"use one of {get_args(ClaudeEffort.__value__)}"
            )
        if pricing is None:
            if model not in PRICING:
                raise ValueError(f"no pricing known for {model!r}; pass `pricing`")
            pricing = PRICING[model]
        super().__init__(pricing=pricing, cache_dir=cache_dir, transcript=transcript)
        self._model = model
        self.effort: ClaudeEffort = effort
        self.max_tokens = max_tokens
        if client is None:
            client = anthropic.Anthropic(max_retries=max_retries)
            if client.api_key is None and client.auth_token is None and client.credentials is None:
                raise ValueError(
                    "no Anthropic credentials: set ANTHROPIC_API_KEY, for example in .env"
                )
        self._client = client

    @property
    def model(self) -> str:
        return self._model

    def settings(self) -> dict[str, Any]:
        return {**super().settings(), "effort": self.effort, "max_tokens": self.max_tokens}

    def _output_config(self, schema: JSONSchema | None) -> OutputConfigParam:
        config: OutputConfigParam = {"effort": self.effort}
        if schema is not None:
            config["format"] = {"type": "json_schema", "schema": schema}
        return config

    def _params(self, request: Request) -> MessageCreateParamsNonStreaming:
        """The Messages API parameters of a request, the same for one call and in a batch."""
        return {
            "model": self._model,
            "max_tokens": self.max_tokens,
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
            "output_config": self._output_config(request.schema),
        }

    def _send(self, request: Request) -> Reply:
        try:
            message = self._client.messages.create(**self._params(request))
        except anthropic.APIError as e:
            raise LLMError(f"Anthropic request failed: {e}") from e
        return self._reply(message, message._request_id)

    def _submit_batch(self, requests: dict[str, Request]) -> str:
        try:
            batch = self._client.messages.batches.create(
                requests=[
                    {"custom_id": custom_id, "params": self._params(request)}
                    for custom_id, request in requests.items()
                ]
            )
        except anthropic.APIError as e:
            raise LLMError(f"Anthropic batch submission failed: {e}") from e
        return batch.id

    def _batch_ended(self, batch_id: str) -> bool:
        try:
            batch = self._client.messages.batches.retrieve(batch_id)
        except anthropic.APIError as e:
            raise LLMError(f"Anthropic batch {batch_id} could not be read: {e}") from e
        return batch.processing_status == "ended"

    def _batch_results(self, batch_id: str) -> dict[str, Reply | str]:
        results: dict[str, Reply | str] = {}
        try:
            for item in self._client.messages.batches.results(batch_id):
                r = item.result
                if r.type == "succeeded":
                    # A batch result has no request ID of its own; this names where it came from
                    results[item.custom_id] = self._reply(r.message, f"{batch_id}/{item.custom_id}")
                elif r.type == "errored":
                    results[item.custom_id] = (
                        f"errored: {r.error.error.type}: {r.error.error.message}"
                    )
                else:  # canceled or expired
                    results[item.custom_id] = r.type
        except anthropic.APIError as e:
            raise LLMError(f"Anthropic batch {batch_id} results could not be read: {e}") from e
        return results

    def _reply(self, message: Message, request_id: str | None) -> Reply:
        """The `Reply` of a Messages API response."""
        stop_reason, stop_detail = StopReason.OTHER, message.stop_reason
        if message.stop_reason in ("end_turn", "max_tokens", "refusal"):
            stop_reason, stop_detail = StopReason(message.stop_reason), None
        if message.stop_reason == "refusal" and message.stop_details is not None:
            # The API can leave out the category, the explanation or both
            details = (message.stop_details.category, message.stop_details.explanation)
            stop_detail = ": ".join(d for d in details if d) or None
        u = message.usage
        return Reply(
            # Thinking blocks are skipped: their text is omitted by default on this model family
            text="".join(b.text for b in message.content if b.type == "text"),
            stop_reason=stop_reason,
            usage=Usage(
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_write_tokens=u.cache_creation_input_tokens or 0,
                cache_read_tokens=u.cache_read_input_tokens or 0,
            ),
            model=message.model,
            request_id=request_id,
            stop_detail=stop_detail,
        )

    def count_tokens(self, system: str, user: str, *, schema: JSONSchema | None = None) -> int:
        """Input tokens of the request, from the free `count_tokens` endpoint."""
        try:
            result = self._client.messages.count_tokens(
                model=self._model,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=self._output_config(schema),
            )
        except anthropic.APIError as e:
            raise LLMError(f"Anthropic token count failed: {e}") from e
        return result.input_tokens


# Where `vllm serve` listens by default. `VLLM_BASE_URL` in the environment names another server
VLLM_BASE_URL = "http://localhost:8000/v1"
# Seconds to wait for one reply. A reply arrives whole, and a GPU that generates many replies at
# once can take several minutes over a long one, so the SDK's 10 minutes would cut some short and
# send them again
VLLM_TIMEOUT = 3600.0


class VLLM(LLMClient):
    """A model served by vLLM (`vllm serve`), through its OpenAI-compatible Chat Completions API.

    The server is the one that `VLLM_BASE_URL` in the environment names, by default the one at
    `http://localhost:8000/v1`, and `VLLM_API_KEY` is its key when it was started with
    `--api-key`. A request holds the model, the system and user messages, the cap on output
    tokens, the effort and, when the request has a schema, the structured-output format (D15); an
    empty system prompt sends no system message. It sets no sampling parameter: the server uses
    the defaults it was started with, which vLLM reads from the model's `generation_config.json`.

    The effort goes out as `reasoning_effort`, which vLLM hands to the model's chat template, so
    the model decides which levels exist; "none" turns thinking off. Qwen3.8's template fails the
    request at a level it lacks, which raises `LLMError`. For a model that thinks, the server
    needs that model's `--reasoning-parser`, which keeps the thinking out of the reply's text;
    thinking tokens still count as output tokens and against `max_tokens`. The thinking itself is
    not kept.

    Calls are free (`FREE`). There is no batch interface and no token count.
    """

    provider = "vllm"

    def __init__(
        self,
        model: str,
        *,
        effort: Effort = DEFAULTS.llm_effort,
        max_tokens: int = DEFAULTS.llm_max_tokens,
        client: openai.OpenAI | None = None,
        max_retries: int = DEFAULTS.llm_max_retries,
        cache_dir: str | os.PathLike[str] | None = None,
        transcript: str | os.PathLike[str] | None = None,
    ) -> None:
        """`model` is the name the server serves the model under: the one given to `vllm serve`,
        or its `--served-model-name`. `client` defaults to one for the server the environment
        names, with `max_retries` and a timeout of `VLLM_TIMEOUT` seconds per reply. Building a
        client sends nothing, so a server that is down, or serves another model, fails the first
        request."""
        super().__init__(pricing=FREE, cache_dir=cache_dir, transcript=transcript)
        self._model = model
        self.effort: Effort = effort
        self.max_tokens = max_tokens
        if client is None:
            client = openai.OpenAI(
                # `or`, so that a variable left empty in `.env` counts as unset
                base_url=os.environ.get("VLLM_BASE_URL") or VLLM_BASE_URL,
                # The SDK refuses to be built without a key, and a server without one ignores it
                api_key=os.environ.get("VLLM_API_KEY") or "EMPTY",
                max_retries=max_retries,
                timeout=openai.Timeout(VLLM_TIMEOUT, connect=5.0),
            )
        self._client = client

    @property
    def model(self) -> str:
        return self._model

    def settings(self) -> dict[str, Any]:
        return {**super().settings(), "effort": self.effort, "max_tokens": self.max_tokens}

    def _params(self, request: Request) -> CompletionCreateParamsNonStreaming:
        """The Chat Completions parameters of a request."""
        messages: list[ChatCompletionMessageParam] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.user})
        params: CompletionCreateParamsNonStreaming = {
            "model": self._model,
            "messages": messages,
            "max_completion_tokens": self.max_tokens,
            "reasoning_effort": self.effort,
        }
        if request.schema is not None:
            # The format needs a name, which the model never sees
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": request.schema},
            }
        return params

    def _send(self, request: Request) -> Reply:
        try:
            completion = self._client.chat.completions.create(**self._params(request))
        except openai.APIError as e:
            raise LLMError(f"vLLM request failed: {e}") from e
        return self._reply(completion)

    def _reply(self, completion: ChatCompletion) -> Reply:
        """The `Reply` of a Chat Completions response."""
        choice = completion.choices[0]
        # vLLM has no refusal of its own: a model that declines says so in its text
        stop_reason, stop_detail = StopReason.OTHER, choice.finish_reason
        if choice.finish_reason == "stop":
            stop_reason, stop_detail = StopReason.END_TURN, None
        elif choice.finish_reason == "length":
            stop_reason, stop_detail = StopReason.MAX_TOKENS, None
        u = completion.usage
        usage = Usage()  # vLLM counts the tokens of every reply; the SDK's type allows none
        if u is not None:
            # The cached tokens are part of the prompt total; `Usage` keeps them apart
            details = u.prompt_tokens_details
            cached = (details.cached_tokens or 0) if details is not None else 0
            usage = Usage(
                input_tokens=u.prompt_tokens - cached,
                output_tokens=u.completion_tokens,
                cache_read_tokens=cached,
            )
        return Reply(
            # Only the answer. The text is null when the output ran out during the thinking
            text=choice.message.content or "",
            stop_reason=stop_reason,
            usage=usage,
            model=completion.model,
            request_id=completion.id,
            stop_detail=stop_detail,
        )


def make_llm(
    config: MDAConfig,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    transcript: str | os.PathLike[str] | None = None,
) -> LLMClient:
    """The client of `config.llm_provider`, with the config's `llm_*` settings (spec §9).

    `cache_dir` and `transcript` are passed to the client (D17). The client reads its API key, or
    the address of its server, from the environment when it is built. Building it raises
    `ValueError` for what the provider cannot serve: Claude without an API key, a Claude model
    without pricing, or an effort level Claude lacks. It sends nothing until it is called.
    """
    match config.llm_provider:
        case "anthropic":
            return ClaudeLLM(
                config.llm_model,
                effort=config.llm_effort,
                max_tokens=config.llm_max_tokens,
                max_retries=config.llm_max_retries,
                cache_dir=cache_dir,
                transcript=transcript,
            )
        case "vllm":
            return VLLM(
                config.llm_model,
                effort=config.llm_effort,
                max_tokens=config.llm_max_tokens,
                max_retries=config.llm_max_retries,
                cache_dir=cache_dir,
                transcript=transcript,
            )
        case _:
            # A provider added to `Provider` without a client fails the type check here
            assert_never(config.llm_provider)


# One item of a `FakeLLM` script: a reply text, a full `Reply`, or an exception to raise
type Scripted = str | Reply | Exception


class FakeLLM(LLMClient):
    """A backend that returns scripted replies, for tests.

    `script` is either a sequence, consumed one item per sent request, or a function of the request.
    An item is a reply text (a complete reply with zero usage), a full `Reply`, or an exception to
    raise. `requests` records every request that reached the "provider", so a cache hit leaves it
    unchanged.
    """

    provider = "fake"

    def __init__(
        self,
        script: Iterable[Scripted] | Callable[[Request], Scripted] = (),
        *,
        model: str = "fake",
        pricing: Pricing = FREE,
        cache_dir: str | os.PathLike[str] | None = None,
        transcript: str | os.PathLike[str] | None = None,
    ) -> None:
        super().__init__(pricing=pricing, cache_dir=cache_dir, transcript=transcript)
        self._model = model
        self._respond: Callable[[Request], Scripted]
        if isinstance(script, str):
            # The script itself must not be one string. A string is an iterable of strings, so
            # it passes as `Iterable[Scripted]` and would be consumed one character per reply
            raise TypeError("`script` takes a list of replies; wrap a single reply in a list")
        if isinstance(script, Iterable):
            items: Iterator[Scripted] = iter(script)
            self._respond = lambda _request: next(items)
        else:
            self._respond = script
        self.requests: list[Request] = []
        self.batch_polls = 0  # status checks that find a batch still in progress
        self.batched: list[Request] = []  # the requests submitted in batches
        self._batches: dict[str, dict[str, Reply | str]] = {}
        self._polls: dict[str, int] = {}

    @property
    def model(self) -> str:
        return self._model

    def _send(self, request: Request) -> Reply:
        self.requests.append(request)
        return self._answer(request)

    def _answer(self, request: Request) -> Reply:
        try:
            item = self._respond(request)
        except StopIteration:
            raise RuntimeError("FakeLLM ran out of scripted replies") from None
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return Reply(
                text=item, stop_reason=StopReason.END_TURN, usage=Usage(), model=self.model
            )
        return item

    # A batch is answered from the script when it is submitted. `batched` records its requests,
    # apart from `requests`; a scripted exception becomes that request's error. A batch ends at
    # its `batch_polls + 1`-th status check, so that waiting can be tested

    def _submit_batch(self, requests: dict[str, Request]) -> str:
        batch_id = f"fakebatch_{len(self._batches) + 1}"
        answers: dict[str, Reply | str] = {}
        for custom_id, request in requests.items():
            self.batched.append(request)
            try:
                answers[custom_id] = self._answer(request)
            except Exception as e:
                answers[custom_id] = f"errored: {e}"
        self._batches[batch_id] = answers
        self._polls[batch_id] = 0
        return batch_id

    def _batch_ended(self, batch_id: str) -> bool:
        self._polls[batch_id] += 1
        return self._polls[batch_id] > self.batch_polls

    def _batch_results(self, batch_id: str) -> dict[str, Reply | str]:
        if not self._batch_ended(batch_id):
            raise LLMError(f"batch {batch_id} has not ended")
        return dict(self._batches[batch_id])


# The Message Batches API bills every token at half the price of a single request
BATCH_DISCOUNT = 0.5
# Requests per batch submitted by `run_batch`. The API takes up to 100,000 requests or 256 MB per
# batch; an ICL forecast prompt is about 20 KB, so this keeps a batch near 100 MB
MAX_BATCH_REQUESTS = 5_000


@dataclass(frozen=True)
class BatchCall:
    """One request for `run_batch`: the call ID and request that `LLMClient.complete` would get."""

    call_id: str
    request: Request


def run_batch(
    llm: LLMClient,
    calls: Iterable[BatchCall],
    *,
    state_dir: str | os.PathLike[str],
    poll_interval: float = 60.0,
    max_requests: int = MAX_BATCH_REQUESTS,
    progress: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Put the replies to `calls` in the client's reply cache through the provider's batch
    interface, at `BATCH_DISCOUNT` of the price.

    Each reply is stored under the call ID and cache key that `llm.complete` would use for the
    same request, so a run that then makes these calls replays them from the cache. Calls already
    cached are not sent. A request that the batch does not answer (errored, canceled or expired)
    is left out of the cache, so the run sends it on its own at the full price. Unusable replies
    (cut at `max_tokens`, refused) are cached, as `complete` caches them.

    Each batch is recorded in `state_dir/<batch id>.json` as soon as it is submitted, with the call
    ID and cache key of each of its requests. A batch that a killed run left unfinished is
    therefore collected by the next call with the same `state_dir`, rather than paid for twice.
    This polls every `poll_interval` seconds until every batch has ended; a batch can take up to
    24 hours. Raises `LLMError` when the provider fails, and `NotImplementedError` for a client
    without a batch interface.

    Returns the totals of the replies stored: the batch IDs, `calls_batched` (replies stored),
    `calls_failed` (requests left unanswered), the four token counts and `cost_usd`.
    """
    if llm.cache is None:
        raise ValueError("run_batch fills the reply cache: the client needs a cache_dir")
    cache = llm.cache
    say = progress if progress is not None else (lambda _: None)
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)

    # Batches submitted by an earlier run and not yet collected
    waiting = [
        s
        for p in sorted(state.glob("*.json"))
        if (s := json.loads(p.read_text()))["status"] == "submitted"
    ]
    in_flight = {(r["call_id"], r["key"]) for s in waiting for r in s["requests"].values()}

    todo: dict[tuple[str, str], Request] = {}
    for call in calls:
        key = llm.cache_key(call.request)
        _check_call_id(call.call_id)
        pair = (call.call_id, key)
        if pair in in_flight or pair in todo or cache.get(call.call_id, key) is not None:
            continue
        todo[pair] = call.request
    pairs = list(todo)
    for start in range(0, len(pairs), max_requests):
        chunk = pairs[start : start + max_requests]
        requests = {f"r{i:05d}": todo[pair] for i, pair in enumerate(chunk)}
        batch_id = llm._submit_batch(requests)
        s = {
            "batch_id": batch_id,
            "status": "submitted",
            "submitted": _now(),
            "settings": llm.settings(),
            "requests": {
                custom_id: {"call_id": call_id, "key": key, "request": asdict(requests[custom_id])}
                for custom_id, (call_id, key) in zip(requests, chunk, strict=True)
            },
        }
        _write_json_atomic(state / f"{batch_id}.json", s)
        waiting.append(s)
        say(f"batch {batch_id}: {len(requests)} requests submitted")

    totals: dict[str, Any] = {"batches": [], "calls_batched": 0, "calls_failed": 0}
    usage, cost = Usage(), 0.0
    for s in waiting:
        batch_id = s["batch_id"]
        while not llm._batch_ended(batch_id):
            say(f"batch {batch_id}: in progress; checking again in {poll_interval:g} s")
            sleep(poll_interval)
        results = llm._batch_results(batch_id)
        stored = failed = 0
        for custom_id, r in s["requests"].items():
            answer = results.get(custom_id, "no result")
            if isinstance(answer, str):
                failed += 1
                continue
            if cache.get(r["call_id"], r["key"]) is not None:
                continue  # answered meanwhile by a run of its own; keep the reply it used
            reply = replace(
                answer, cost=llm.pricing.cost(answer.usage) * BATCH_DISCOUNT, cached=False
            )
            cache.put(
                r["call_id"],
                r["key"],
                {
                    "call_id": r["call_id"],
                    "created": _now(),
                    "settings": s["settings"],
                    "request": r["request"],
                    "reply": _reply_to_json(reply),
                    "batch_id": batch_id,
                },
            )
            stored += 1
            usage += reply.usage
            cost += reply.cost
        _write_json_atomic(
            state / f"{batch_id}.json",
            {**s, "status": "collected", "collected": _now(), "stored": stored, "failed": failed},
        )
        totals["batches"].append(batch_id)
        totals["calls_batched"] += stored
        totals["calls_failed"] += failed
        say(f"batch {batch_id}: ended; {stored} replies stored, {failed} requests unanswered")
    return {**totals, **asdict(usage), "cost_usd": cost}


def _write_json_atomic(path: Path, obj: Any) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _reply_to_json(reply: Reply) -> dict[str, Any]:
    return {**asdict(reply), "stop_reason": reply.stop_reason.value}


def _reply_from_json(d: dict[str, Any]) -> Reply:
    return Reply(
        text=d["text"],
        stop_reason=StopReason(d["stop_reason"]),
        usage=Usage(**d["usage"]),
        model=d["model"],
        request_id=d.get("request_id"),
        stop_detail=d.get("stop_detail"),
        cost=d.get("cost", 0.0),
    )
