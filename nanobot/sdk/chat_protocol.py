"""The text-only Chat Completions subset accepted by the local SDK adapter."""

from __future__ import annotations

import json
import time
from typing import NoReturn, cast
from uuid import uuid4

from nanobot.sdk.types import RunResult

MODEL = "nanobot"
MAX_CHARACTERS = 16_384
MAX_PARTS = 32


class CompletionError(Exception):
    """Only static, client-visible descriptions belong in this exception."""

    def __init__(
        self,
        message: str,
        param: str | None = None,
        *,
        status: int = 400,
        code: str = "invalid_value",
    ) -> None:
        super().__init__(message)
        self.param = param
        self.status = status
        self.code = code

    def payload(self) -> dict[str, object]:
        kind = {
            401: "authentication_error",
            403: "permission_error",
            429: "rate_limit_error",
        }.get(self.status, "server_error" if self.status >= 500 else "invalid_request_error")
        return {"error": {
            "message": str(self),
            "type": kind,
            "param": self.param,
            "code": self.code,
        }}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise CompletionError("Duplicate JSON fields are not allowed.", code="invalid_json")
    return fields


def _invalid_constant(_value: str) -> NoReturn:
    raise CompletionError("Expected a finite JSON number.", code="invalid_json")


def _object(value: object, param: str | None, fields: set[str]) -> dict[str, object]:
    if not isinstance(value, dict):
        raise CompletionError("Expected a JSON object.", param)
    data = cast(dict[str, object], value)
    if data.keys() - fields:
        # Do not reflect arbitrary input keys into the HTTP response or client logs.
        allowed = ", ".join(sorted(fields))
        raise CompletionError(f"Supported fields are {allowed}.", param, code="unsupported_field")
    return data


def _content(value: object) -> str:
    param = "messages[0].content"
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or not 1 <= len(cast(list[object], value)) <= MAX_PARTS:
        raise CompletionError(f"Expected a string or 1 to {MAX_PARTS} text parts.", param)

    text: list[str] = []
    for index, item in enumerate(cast(list[object], value)):
        path = f"{param}[{index}]"
        part = _object(item, path, {"type", "text"})
        if part.get("type") != "text":
            raise CompletionError("Only text parts are supported.", f"{path}.type")
        fragment = part.get("text")
        if not isinstance(fragment, str):
            raise CompletionError("Expected a string.", f"{path}.text")
        text.append(fragment)
    return "".join(text)


def parse_prompt(body: bytes) -> str:
    """Accept a single user turn. Never promote caller data to runtime settings."""
    try:
        request: object = json.loads(
            body.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise CompletionError("Expected UTF-8 JSON.", code="invalid_json") from exc

    data = _object(request, None, {"model", "messages", "stream", "n"})
    if data.get("model") != MODEL:
        raise CompletionError(f"Use the local model alias '{MODEL}'.", "model", code="model_not_found")
    if data.get("stream", False) is not False:
        raise CompletionError("Streaming is not supported. Omit stream or set it to false.", "stream")
    count = data.get("n", 1)
    if type(count) is not int or count != 1:
        raise CompletionError("Only a single completion is supported.", "n")

    messages = data.get("messages")
    if not isinstance(messages, list) or len(cast(list[object], messages)) != 1:
        raise CompletionError("Send exactly one user message per request.", "messages")
    message = _object(cast(list[object], messages)[0], "messages[0]", {"role", "content"})
    if message.get("role") != "user":
        raise CompletionError("Only the user role is supported.", "messages[0].role")

    prompt = _content(message.get("content"))
    param = "messages[0].content"
    if not prompt.strip():
        raise CompletionError("Send non-empty text.", param)
    if len(prompt) > MAX_CHARACTERS:
        raise CompletionError(f"Text exceeds {MAX_CHARACTERS} characters.", param, code="context_length_exceeded")
    try:
        prompt.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CompletionError("Expected valid Unicode text.", param) from exc
    # Commands are dispatched independently of the tool registry.
    if prompt.lstrip().startswith("/"):
        raise CompletionError("Chat commands are disabled.", param, code="unsupported_command")
    return prompt


def completion(result: RunResult) -> dict[str, object]:
    """Return only the final answer and aggregate counts, never the execution trace."""
    if (
        result.error is not None
        or result.failure_error_kind is not None
        or result.stop_reason not in (None, "completed")
        or result.tools_used
        or not result.content.strip()
    ):
        raise CompletionError("The agent could not complete the turn.", status=502, code="agent_error")

    payload: dict[str, object] = {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result.content},
            "finish_reason": "stop",
        }],
    }
    usage = result.usage
    if usage is not None:
        payload["usage"] = {
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        }
    return payload
