"""Opt-in local HTTP adapter for the nanobot SDK. Run with -m and an explicit config."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import os
import re
from contextlib import aclosing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from aiohttp import web

from nanobot.agent.tools.registry import ToolRegistry
from nanobot.config.home import get_selected_home_path, set_home_path
from nanobot.config.loader import load_config, resolve_config_env_vars
from nanobot.config.schema import Config
from nanobot.nanobot import STREAM_EVENT_TOOL_STARTED, Nanobot
from nanobot.sdk.chat_protocol import CompletionError, completion, parse_prompt

_HOST = "127.0.0.1"
_ROUTE = "/v1/chat/completions"
_TOKEN_ENV = "NANOBOT_CHAT_TOKEN"
_MAX_BYTES = 64 * 1024
_MAX_ACTIVE = 4
_READ_SECONDS = 10
_TURN_SECONDS = 120


def _read_token() -> bytes:
    # Consume the adapter credential before config interpolation or SDK startup.
    value = os.environ.pop(_TOKEN_ENV, "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", value):
        raise ValueError(f"Set {_TOKEN_ENV} to a random URL-safe token of 32 to 128 characters.")
    return f"Bearer {value}".encode("ascii")


def _authorize(request: web.Request, credential: bytes) -> None:
    headers = request.headers
    if (
        request.remote != _HOST
        or len(headers.getall("Host", [])) != 1
        or not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", headers["Host"])
        or "Origin" in headers
    ):
        raise CompletionError("Local application requests only.", status=403, code="forbidden")

    auth = headers.getall("Authorization", [])
    if len(auth) != 1 or not hmac.compare_digest(auth[0].encode("utf-8", "replace"), credential):
        raise CompletionError("A valid bearer token is required.", status=401, code="invalid_api_key")


async def _read_prompt(request: web.Request) -> str:
    if request.query_string:
        raise CompletionError("Query parameters are not supported.", code="unsupported_field")
    if request.content_type != "application/json" or "Content-Encoding" in request.headers:
        raise CompletionError("Send uncompressed application/json.", status=415, code="invalid_content_type")

    try:
        if request.content_length is not None and request.content_length > _MAX_BYTES:
            raise web.HTTPRequestEntityTooLarge(max_size=_MAX_BYTES, actual_size=request.content_length)
        async with asyncio.timeout(_READ_SECONDS):
            body = await request.read()
    except web.HTTPRequestEntityTooLarge as exc:
        raise CompletionError("The request exceeds 64 KiB.", status=413, code="request_too_large") from exc
    except TimeoutError as exc:
        raise CompletionError("Request body timed out.", status=408, code="request_timeout") from exc
    return parse_prompt(body)


async def _complete(bot: Nanobot, prompt: str) -> dict[str, object]:
    key = uuid4().hex
    try:
        async with asyncio.timeout(_TURN_SECONDS):
            # Use the SDK's per-turn registry. Mutating bot.tool_registry would
            # also change the permissions of unrelated concurrent turns.
            run = await bot.run_streamed(
                prompt,
                session_key=f"chat-completions:{key}",
                channel="chat-completions",
                chat_id=key,
                sender_id="local",
                ephemeral=True,
                tools=ToolRegistry(),
            )
            async with aclosing(run):
                # An unregistered tool request can be followed by a successful
                # retry. It need not appear in the final tools_used summary.
                async for event in run.stream_events():
                    if event.type == STREAM_EVENT_TOOL_STARTED:
                        raise CompletionError(
                            "The agent requested an unavailable tool.", status=502, code="agent_error",
                        )
                result = await run.wait()
    except CompletionError:
        raise
    except TimeoutError as exc:
        raise CompletionError("The agent timed out.", status=504, code="agent_timeout") from exc
    except Exception as exc:
        # Provider exceptions can contain request data, URLs and credentials.
        raise CompletionError("The agent could not complete the turn.", status=502, code="agent_error") from exc

    return completion(result)


def _failure(error: CompletionError) -> web.Response:
    headers = {"Cache-Control": "no-store"}
    if error.status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    elif error.status == 429:
        headers["Retry-After"] = "1"
    response = web.json_response(error.payload(), status=error.status, headers=headers)
    if error.status == 405:
        response.headers["Allow"] = "POST"
    # Some responses precede the body, including rejected and overloaded requests.
    response.force_close()
    return response


def _application(bot: Nanobot, credential: bytes) -> web.Application:
    """The HTTP application owns the dedicated SDK instance until cleanup."""
    active = asyncio.Semaphore(_MAX_ACTIVE)

    async def handle(request: web.Request) -> web.Response:
        try:
            _authorize(request, credential)
            if request.path != _ROUTE:
                raise CompletionError("Unknown endpoint.", status=404, code="not_found")
            if request.method != "POST":
                raise CompletionError("Use POST.", status=405, code="method_not_allowed")

            # Acquire before reading. Do not accumulate a queue of buffered prompts.
            if active.locked():
                raise CompletionError("All request slots are busy.", status=429, code="server_busy")
            async with active:
                prompt = await _read_prompt(request)
                payload = await _complete(bot, prompt)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})
        except CompletionError as error:
            return _failure(error)

    async def close(_app: web.Application) -> None:
        await bot.aclose()

    app = web.Application(
        client_max_size=_MAX_BYTES,
        handler_args={"auto_decompress": False},
    )
    app.router.add_route("*", "/{path:.*}", handle)
    app.on_cleanup.append(close)
    return app


def _runtime_config(path: Path, home: Path) -> Config:
    if not path.is_file():
        raise FileNotFoundError(path)
    config = load_config(path)
    # The SDK can connect configured MCP servers before applying per-turn
    # tools. Remove them before resolving any of their environment references.
    config.tools.mcp_servers.clear()
    config.tools.restrict_to_workspace = True
    defaults = config.agents.defaults
    defaults.workspace = str(home / "workspace")
    defaults.langfuse_enabled = False
    defaults.provider_retry_mode = "standard"
    return resolve_config_env_vars(config, config_path=path)


async def _start(config: Config, credential: bytes) -> web.Application:
    return _application(Nanobot.from_runtime_config(config), credential)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local text-only Chat Completions adapter.")
    parser.add_argument("--config", type=Path, required=True, help="Explicit nanobot config.json")
    parser.add_argument("--port", type=int, default=8765, help="Loopback TCP port (default 8765)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port from 1 to 65535.")
    try:
        credential = _read_token()
    except ValueError as exc:
        parser.error(str(exc))

    # This entry point runs in its own process. Keep workspace instructions,
    # memory, session files and runtime data separate from the operator's home.
    previous = get_selected_home_path()
    with TemporaryDirectory(prefix="nanobot-chat-") as directory:
        home = Path(directory)
        set_home_path(home)
        try:
            config = _runtime_config(args.config.expanduser().resolve(), home)
            web.run_app(
                _start(config, credential),
                host=_HOST,
                port=args.port,
                access_log=None,
                handler_cancellation=True,
            )
        finally:
            set_home_path(previous)


if __name__ == "__main__":
    main()
