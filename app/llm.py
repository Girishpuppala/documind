"""One interface for Claude, OpenAI and Ollama: chat, streaming chat and embeddings.

Every provider takes the same ChatRequest and returns the same ChatResponse, so the rest
of the app never needs to know which model it is talking to.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from app.config import ProviderName, Settings

# ---------------------------------------------------------------------------
# Shared request / response models
# ---------------------------------------------------------------------------


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    provider: ProviderName | None = Field(None, description="Defaults to DEFAULT_PROVIDER")
    model: str | None = Field(None, description="Defaults to the provider's default model")
    messages: list[Message] = Field(..., min_length=1)
    temperature: float | None = Field(None, ge=0, le=2)
    max_tokens: int | None = Field(None, gt=0)
    stream: bool = False


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None  # filled in by the API from MODEL_PRICES


class ChatResponse(BaseModel):
    provider: ProviderName
    model: str
    content: str
    finish_reason: str | None = None
    usage: Usage = Usage()


class StreamChunk(BaseModel):
    """One streamed piece. Text arrives in `delta`; the last chunk has done=True plus usage."""

    delta: str = ""
    done: bool = False
    finish_reason: str | None = None
    usage: Usage | None = None


class ProviderError(Exception):
    """An upstream model call failed. The API turns this into an HTTP error."""

    def __init__(self, provider: str, message: str, status_code: int = 502):
        self.provider = provider
        self.message = message
        self.status_code = status_code
        super().__init__(f"{provider}: {message}")


def _upstream_error(provider: str, status: int, body: str) -> ProviderError:
    detail = body[:500]
    try:
        data = json.loads(body)
        err = data.get("error", data)
        detail = err.get("message", detail) if isinstance(err, dict) else str(err)
    except (ValueError, AttributeError):
        pass
    # Pass client-side errors through (bad model, bad key, rate limit); others become 502.
    code = status if status in (400, 401, 403, 404, 422, 429) else 502
    return ProviderError(provider, f"upstream returned {status}: {detail}", code)


async def _post_json(client: httpx.AsyncClient, provider: str, url: str, payload: dict,
                     headers: dict | None = None) -> dict:
    try:
        resp = await client.post(url, json=payload, headers=headers)
    except httpx.TimeoutException as e:
        raise ProviderError(provider, "upstream request timed out", 504) from e
    except httpx.HTTPError as e:
        raise ProviderError(provider, f"could not reach upstream: {e}") from e
    if resp.status_code >= 400:
        raise _upstream_error(provider, resp.status_code, resp.text)
    return resp.json()


# ---------------------------------------------------------------------------
# Chat providers
# ---------------------------------------------------------------------------


class LLM(ABC):
    name: ProviderName

    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.s = settings

    @property
    @abstractmethod
    def configured(self) -> bool: ...

    @property
    @abstractmethod
    def default_model(self) -> str: ...

    @property
    @abstractmethod
    def setup_hint(self) -> str: ...

    def ensure_configured(self) -> None:
        if not self.configured:
            raise ProviderError(self.name, f"provider not configured: {self.setup_hint}", 503)

    def model_for(self, req: ChatRequest) -> str:
        return req.model or self.default_model

    @abstractmethod
    async def chat(self, req: ChatRequest) -> ChatResponse: ...

    @abstractmethod
    def stream(self, req: ChatRequest) -> AsyncIterator[StreamChunk]: ...

    async def _stream_lines(self, url: str, payload: dict, headers: dict | None = None) -> AsyncIterator[str]:
        try:
            async with self.client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")
                    raise _upstream_error(self.name, resp.status_code, body)
                async for line in resp.aiter_lines():
                    yield line
        except httpx.TimeoutException as e:
            raise ProviderError(self.name, "upstream request timed out", 504) from e
        except httpx.HTTPError as e:
            raise ProviderError(self.name, f"could not reach upstream: {e}") from e


class OpenAILLM(LLM):
    """OpenAI Chat Completions. OPENAI_BASE_URL can point at any OpenAI-compatible server."""

    name = "openai"

    @property
    def configured(self) -> bool:
        return bool(self.s.openai_api_key)

    @property
    def default_model(self) -> str:
        return self.s.openai_default_model

    @property
    def setup_hint(self) -> str:
        return "set OPENAI_API_KEY"

    @property
    def _url(self) -> str:
        return self.s.openai_base_url.rstrip("/") + "/chat/completions"

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.s.openai_api_key}"}

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        p: dict = {"model": self.model_for(req), "messages": [m.model_dump() for m in req.messages],
                   "stream": stream}
        if req.temperature is not None:  # some reasoning models reject temperature, so only send if set
            p["temperature"] = req.temperature
        if req.max_tokens is not None:
            p["max_completion_tokens"] = req.max_tokens
        if stream:
            p["stream_options"] = {"include_usage": True}
        return p

    async def chat(self, req: ChatRequest) -> ChatResponse:
        self.ensure_configured()
        data = await _post_json(self.client, self.name, self._url, self._payload(req, False), self._headers)
        choice = data["choices"][0]
        u = data.get("usage") or {}
        return ChatResponse(provider=self.name, model=data.get("model", self.model_for(req)),
                            content=choice["message"].get("content") or "",
                            finish_reason=choice.get("finish_reason"),
                            usage=Usage(input_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens")))

    async def stream(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.ensure_configured()
        finish, usage = None, Usage()
        async for line in self._stream_lines(self._url, self._payload(req, True), self._headers):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            u = event.get("usage") or (event.get("x_groq") or {}).get("usage")  # Groq reports it here
            if u:
                usage = Usage(input_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens"))
            for choice in event.get("choices", []):
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield StreamChunk(delta=text)
                finish = choice.get("finish_reason") or finish
        yield StreamChunk(done=True, finish_reason=finish, usage=usage)


class GroqLLM(OpenAILLM):
    """Groq: open models (Llama, gpt-oss) on fast hardware, through an OpenAI-compatible API.
    The free tier needs no card; it's capped by requests and tokens per minute and per day."""

    name = "groq"

    @property
    def configured(self) -> bool:
        return bool(self.s.groq_api_key)

    @property
    def default_model(self) -> str:
        return self.s.groq_default_model

    @property
    def setup_hint(self) -> str:
        return "set GROQ_API_KEY"

    @property
    def _url(self) -> str:
        return self.s.groq_base_url.rstrip("/") + "/chat/completions"

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.s.groq_api_key}"}

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        p = super()._payload(req, stream)
        p.pop("stream_options", None)  # Groq puts streaming usage in x_groq.usage
        return p


class AnthropicLLM(LLM):
    """Anthropic Messages API (Claude)."""

    name = "anthropic"
    # Newer Claude models reject `temperature`. The first 400 for a model is remembered here,
    # and from then on that model is called without it.
    _no_temperature: set[str] = set()
    _temperature_ok: set[str] = set()

    @property
    def configured(self) -> bool:
        return bool(self.s.anthropic_api_key)

    @staticmethod
    def _rejects_temperature(e: ProviderError, payload: dict) -> bool:
        return "temperature" in payload and e.status_code == 400 and "temperature" in e.message.lower()

    @property
    def default_model(self) -> str:
        return self.s.anthropic_default_model

    @property
    def setup_hint(self) -> str:
        return "set ANTHROPIC_API_KEY"

    @property
    def _url(self) -> str:
        return self.s.anthropic_base_url.rstrip("/") + "/v1/messages"

    @property
    def _headers(self) -> dict:
        return {"x-api-key": self.s.anthropic_api_key or "", "anthropic-version": self.s.anthropic_version}

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        # Claude takes the system prompt as a top-level field, not as a message.
        system = "\n\n".join(m.content for m in req.messages if m.role == "system")
        messages = [m.model_dump() for m in req.messages if m.role != "system"]
        if not messages:
            raise ProviderError(self.name, "at least one user message is required", 400)
        p: dict = {"model": self.model_for(req), "messages": messages, "stream": stream,
                   "max_tokens": req.max_tokens or self.s.anthropic_default_max_tokens}
        if system:
            p["system"] = system
        if req.temperature is not None and p["model"] not in self._no_temperature:
            p["temperature"] = min(req.temperature, 1.0)  # Claude's range is 0-1
        return p

    async def send(self, payload: dict) -> dict:
        """POST a Messages payload. If the model rejects `temperature`, drop it (here and for
        every later call to that model) and try once more. Also used by the tool loop."""
        try:
            return await _post_json(self.client, self.name, self._url, payload, self._headers)
        except ProviderError as e:
            if not self._rejects_temperature(e, payload):
                raise
            self._no_temperature.add(payload["model"])
            payload.pop("temperature")
            return await _post_json(self.client, self.name, self._url, payload, self._headers)

    async def chat(self, req: ChatRequest) -> ChatResponse:
        self.ensure_configured()
        data = await self.send(self._payload(req, False))
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage") or {}
        return ChatResponse(provider="anthropic", model=data.get("model", self.model_for(req)), content=text,
                            finish_reason=data.get("stop_reason"),
                            usage=Usage(input_tokens=u.get("input_tokens"), output_tokens=u.get("output_tokens")))

    async def stream(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.ensure_configured()
        payload = self._payload(req, True)
        finish, tin, tout = None, None, None
        if "temperature" in payload and payload["model"] not in self._temperature_ok:
            try:  # once per model: find out before streaming starts whether it takes temperature
                await _post_json(self.client, self.name, self._url,
                                 {**payload, "stream": False, "max_tokens": 1}, self._headers)
                self._temperature_ok.add(payload["model"])
            except ProviderError as e:
                if not self._rejects_temperature(e, payload):
                    raise
                self._no_temperature.add(payload["model"])
                payload.pop("temperature")
        async for line in self._stream_lines(self._url, payload, self._headers):
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:].strip())
            etype = event.get("type")
            if etype == "message_start":
                tin = event["message"].get("usage", {}).get("input_tokens")
            elif etype == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta" and delta.get("text"):
                    yield StreamChunk(delta=delta["text"])
            elif etype == "message_delta":
                finish = event.get("delta", {}).get("stop_reason") or finish
                tout = event.get("usage", {}).get("output_tokens", tout)
            elif etype == "error":
                raise ProviderError(self.name, event.get("error", {}).get("message", "stream error"))
            elif etype == "message_stop":
                break
        yield StreamChunk(done=True, finish_reason=finish, usage=Usage(input_tokens=tin, output_tokens=tout))


class OllamaLLM(LLM):
    """Ollama /api/chat: free local models. Streams newline-delimited JSON."""

    name = "ollama"

    @property
    def configured(self) -> bool:
        return self.s.ollama_enabled and bool(self.s.ollama_base_url)

    @property
    def default_model(self) -> str:
        return self.s.ollama_default_model

    @property
    def setup_hint(self) -> str:
        return "set OLLAMA_ENABLED=true and OLLAMA_BASE_URL"

    @property
    def _url(self) -> str:
        return self.s.ollama_base_url.rstrip("/") + "/api/chat"

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        options: dict = {}
        if req.temperature is not None:
            options["temperature"] = req.temperature
        if req.max_tokens is not None:
            options["num_predict"] = req.max_tokens
        p: dict = {"model": self.model_for(req), "messages": [m.model_dump() for m in req.messages],
                   "stream": stream}
        if options:
            p["options"] = options
        return p

    async def chat(self, req: ChatRequest) -> ChatResponse:
        self.ensure_configured()
        data = await _post_json(self.client, self.name, self._url, self._payload(req, False))
        return ChatResponse(provider="ollama", model=data.get("model", self.model_for(req)),
                            content=(data.get("message") or {}).get("content", ""),
                            finish_reason=data.get("done_reason"),
                            usage=Usage(input_tokens=data.get("prompt_eval_count"),
                                        output_tokens=data.get("eval_count")))

    async def stream(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.ensure_configured()
        final: dict = {}
        async for line in self._stream_lines(self._url, self._payload(req, True)):
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("error"):
                raise ProviderError(self.name, event["error"])
            text = (event.get("message") or {}).get("content")
            if text:
                yield StreamChunk(delta=text)
            if event.get("done"):
                final = event
                break
        yield StreamChunk(done=True, finish_reason=final.get("done_reason"),
                          usage=Usage(input_tokens=final.get("prompt_eval_count"),
                                      output_tokens=final.get("eval_count")))


def build_llms(client: httpx.AsyncClient, settings: Settings) -> dict[str, LLM]:
    return {
        "anthropic": AnthropicLLM(client, settings),
        "openai": OpenAILLM(client, settings),
        "ollama": OllamaLLM(client, settings),
        "groq": GroqLLM(client, settings),
    }


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class Embedder:
    """Turns text into vectors with Ollama (free, local) or OpenAI."""

    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.s = settings
        self.provider = settings.embed_provider
        self.model = settings.embed_model

    def _prefix(self, kind: str) -> str:
        # nomic-embed-text is trained with these task prefixes and retrieves better with them.
        if "nomic-embed" in self.model:
            return "search_query: " if kind == "query" else "search_document: "
        return ""

    async def embed(self, texts: list[str], kind: Literal["document", "query"] = "document") -> list[list[float]]:
        if self.provider == "openai" and not self.s.openai_api_key:
            raise ProviderError("openai", "EMBED_PROVIDER=openai needs OPENAI_API_KEY", 503)
        texts = [self._prefix(kind) + t for t in texts]
        out: list[list[float]] = []
        for i in range(0, len(texts), self.s.embed_batch_size):
            batch = texts[i : i + self.s.embed_batch_size]
            if self.provider == "ollama":
                url = self.s.ollama_base_url.rstrip("/") + "/api/embed"
                try:
                    data = await _post_json(self.client, "ollama", url, {"model": self.model, "input": batch})
                except ProviderError as e:
                    if e.status_code == 404:
                        e.message += f" (run: docker compose exec ollama ollama pull {self.model})"
                    raise
                out.extend(data["embeddings"])
            else:
                url = self.s.openai_base_url.rstrip("/") + "/embeddings"
                data = await _post_json(self.client, "openai", url, {"model": self.model, "input": batch},
                                        {"Authorization": f"Bearer {self.s.openai_api_key}"})
                out.extend(d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"]))
        for vec in out:
            if len(vec) != self.s.embed_dim:
                raise ProviderError(self.provider, f"model '{self.model}' returned {len(vec)}-dim vectors but "
                                    f"EMBED_DIM={self.s.embed_dim}. Set EMBED_DIM to {len(vec)}.", 500)
        return out
