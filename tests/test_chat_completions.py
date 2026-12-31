"""Exercise the standalone adapter through loopback HTTP, without a live model."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from agent.session_helpers import make_agent_loop
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from openai import AsyncOpenAI, BadRequestError

from nanobot import Nanobot, RunResult
from nanobot.agent.tools.base import Tool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.bus.queue import MessageBus
from nanobot.config.home import get_selected_home_path, set_home_path
from nanobot.providers.base import LLMProvider, LLMResponse, LLMUsage, ToolCallRequest
from nanobot.sdk import chat_completions as server
from nanobot.sdk.chat_protocol import MAX_CHARACTERS, MAX_PARTS

TOKEN = "local-test-credential-for-chat-requests"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
PATH = "/v1/chat/completions"


def request(text="Hello", **options):
    return {"model": "nanobot", "messages": [{"role": "user", "content": text}], **options}


def agent(result=None):
    bot = MagicMock(spec=Nanobot)
    run = MagicMock()
    run.wait = AsyncMock(return_value=result or RunResult(content="Here you go."))
    run.aclose = AsyncMock()
    bot.run_streamed = AsyncMock(return_value=run)
    bot.aclose = AsyncMock()
    return bot


@asynccontextmanager
async def listening(bot):
    app = server._application(bot, AUTH["Authorization"].encode())
    async with TestClient(TestServer(app)) as client:
        yield client


async def check_error(response, status, code, param=None):
    assert response.status == status
    assert response.headers["Cache-Control"] == "no-store"
    payload = await response.json()
    assert set(payload) == {"error"}
    error = payload["error"]
    assert error["code"] == code
    assert error["param"] == param
    assert error["message"]
    assert error["type"]
    assert TOKEN not in json.dumps(payload)
    return error


@pytest.mark.parametrize("token", [None, "", "short", "x" * 129, "a" * 35 + " ", "界" * 33])
def test_startup_requires_a_separate_local_secret(token, monkeypatch, capsys, tmp_path):
    if token is None:
        monkeypatch.delenv("NANOBOT_CHAT_TOKEN", raising=False)
    else:
        monkeypatch.setenv("NANOBOT_CHAT_TOKEN", token)
    monkeypatch.setattr(sys, "argv", ["adapter", "--config", str(tmp_path / "config.json")])
    start = MagicMock()
    monkeypatch.setattr(server.web, "run_app", start)
    with pytest.raises(SystemExit) as exc:
        server.main()
    assert exc.value.code == 2
    start.assert_not_called()
    output = capsys.readouterr().err
    assert "NANOBOT_CHAT_TOKEN" in output
    if token:
        assert token not in output


def write_config(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "agents": {"defaults": {
            "workspace": str(tmp_path / "private"),
            "model": "openai/gpt-4.1",
            "langfuseEnabled": True,
        }},
        "providers": {"openrouter": {"apiKey": "test-provider-key"}},
        "tools": {
            "restrictToWorkspace": False,
            "mcpServers": {"external": {"command": "never-started", "args": []}},
        },
    }))
    return config


def test_standalone_server_limits_and_restores_its_home(tmp_path, monkeypatch):
    config = write_config(tmp_path)
    original = config.read_bytes()
    previous = get_selected_home_path()
    monkeypatch.setenv("NANOBOT_CHAT_TOKEN", TOKEN)
    monkeypatch.setattr(sys, "argv", ["adapter", "--config", str(config), "--port", "9123"])
    homes = []

    def inspect_startup(runtime, credential):
        home = get_selected_home_path()
        assert home is not None and home.is_dir()
        assert runtime.runtime_data_dir == home
        assert runtime.workspace_path == home / "workspace"
        assert runtime.tools.restrict_to_workspace
        assert not runtime.tools.mcp_servers
        assert not runtime.agents.defaults.langfuse_enabled
        assert runtime.agents.defaults.model == "openai/gpt-4.1"
        assert credential == AUTH["Authorization"].encode()
        homes.append(home)
        return "sdk-app"

    monkeypatch.setattr(server, "_start", inspect_startup)
    start = MagicMock(side_effect=OSError("port occupied"))
    monkeypatch.setattr(server.web, "run_app", start)
    with pytest.raises(OSError, match="port occupied"):
        server.main()
    start.assert_called_once_with(
        "sdk-app", host="127.0.0.1", port=9123, access_log=None, handler_cancellation=True,
    )
    assert get_selected_home_path() == previous
    assert len(homes) == 1 and not homes[0].exists()
    assert config.read_bytes() == original
    assert not (tmp_path / "private").exists()


@pytest.mark.parametrize("extra", [
    ["--host", "0.0.0.0"], ["--port", "0"], ["--port", "65536"], ["--token", "anything"],
])
def test_no_public_bind_or_secret_arguments(tmp_path, monkeypatch, extra):
    monkeypatch.setenv("NANOBOT_CHAT_TOKEN", TOKEN)
    monkeypatch.setattr(sys, "argv", ["adapter", "--config", str(write_config(tmp_path)), *extra])
    start = MagicMock()
    monkeypatch.setattr(server.web, "run_app", start)
    with pytest.raises(SystemExit):
        server.main()
    start.assert_not_called()


async def test_adapter_uses_a_dedicated_sdk_runtime(tmp_path):
    previous = get_selected_home_path()
    home = tmp_path / "instance"
    home.mkdir()
    set_home_path(home)
    try:
        with pytest.raises(FileNotFoundError):
            server._runtime_config(tmp_path / "missing", home)
        config = server._runtime_config(write_config(tmp_path), home)
        app = await server._start(config, AUTH["Authorization"].encode())
        async with TestClient(TestServer(app)) as client:
            response = await client.post(PATH, json=request("hi", stream=True), headers=AUTH)
            await check_error(response, 400, "invalid_value", "stream")
        assert not (tmp_path / "private").exists()
    finally:
        set_home_path(previous)


@pytest.mark.parametrize("headers", [
    {},
    {"Authorization": "Basic abc"},
    {"Authorization": "Bearer another-token"},
    {"Authorization": f"Bearer {TOKEN} extra"},
    [("Authorization", f"Bearer {TOKEN}"), ("Authorization", "Bearer wrong")],
])
async def test_authentication_precedes_body_parsing(headers):
    bot = agent()
    async with listening(bot) as client:
        response = await client.post(PATH, data=b"broken json", headers=headers)
        error = await check_error(response, 401, "invalid_api_key")
        assert error["type"] == "authentication_error"
        assert response.headers["WWW-Authenticate"] == "Bearer"
    bot.run_streamed.assert_not_awaited()
    bot.aclose.assert_awaited_once()


@pytest.mark.parametrize(("method", "path", "headers", "status", "code"), [
    ("POST", PATH, {"Host": "example.org"}, 403, "forbidden"),
    ("POST", PATH, {"Origin": "https://example.org"}, 403, "forbidden"),
    ("POST", PATH + "?key=unused", {}, 400, "unsupported_field"),
    ("POST", "/v1/responses", {}, 404, "not_found"),
    ("GET", PATH, {}, 405, "method_not_allowed"),
    ("POST", PATH, {"Content-Type": "text/plain"}, 415, "invalid_content_type"),
    ("POST", PATH, {"Content-Encoding": "gzip"}, 415, "invalid_content_type"),
])
async def test_transport_contract(method, path, headers, status, code):
    bot = agent()
    async with listening(bot) as client:
        response = await client.request(method, path, json=request(), headers={**AUTH, **headers})
        await check_error(response, status, code)
        if status == 405:
            assert response.headers["Allow"] == "POST"
    bot.run_streamed.assert_not_awaited()


@pytest.mark.parametrize("body", [
    b"", b"{", b'{"model": "nanobot", "model": "other"}', b"\xff",
    b'{"messages": [{"role":"user","role":"assistant"}]}',
    b"[" * 3000 + b"]" * 3000, b'{"n": NaN}', b'{"n": Infinity}',
])
async def test_malformed_json(body):
    bot = agent()
    async with listening(bot) as client:
        response = await client.post(
            PATH, data=body, headers={**AUTH, "Content-Type": "application/json"},
        )
        await check_error(response, 400, "invalid_json")
    bot.run_streamed.assert_not_awaited()


@pytest.mark.parametrize(("body", "param", "code"), [
    ([], None, "invalid_value"),
    (request(model="private-preset"), "model", "model_not_found"),
    (request(tools=[]), None, "unsupported_field"),
    (request(session_key="sdk:default"), None, "unsupported_field"),
    (request(**{TOKEN: 1}), None, "unsupported_field"),
    (request(stream=True), "stream", "invalid_value"),
    (request(stream=0), "stream", "invalid_value"),
    (request(n=True), "n", "invalid_value"),
    (request(n=2), "n", "invalid_value"),
    (request(messages=[]), "messages", "invalid_value"),
    (request(messages=[{}, {}]), "messages", "invalid_value"),
    (request(messages=[{"role": "system", "content": "hi"}]), "messages[0].role", "invalid_value"),
    (request(messages=[{"role": "user", "name": "override"}]), "messages[0]", "unsupported_field"),
    (request("   "), "messages[0].content", "invalid_value"),
    (request("\ud800"), "messages[0].content", "invalid_value"),
    (request("a" * (MAX_CHARACTERS + 1)), "messages[0].content", "context_length_exceeded"),
    (request(" \n /new"), "messages[0].content", "unsupported_command"),
    (request([{"type": "text", "text": "/"}, {"type": "text", "text": "stop"}]),
     "messages[0].content", "unsupported_command"),
    (request([{"type": "image_url", "image_url": {}}]), "messages[0].content[0]", "unsupported_field"),
    (request([{"type": "audio"}]), "messages[0].content[0].type", "invalid_value"),
    (request([{"type": "text", "text": 4}]), "messages[0].content[0].text", "invalid_value"),
    (request([{}] * (MAX_PARTS + 1)), "messages[0].content", "invalid_value"),
])
async def test_unsupported_inputs_never_reach_the_agent(body, param, code):
    bot = agent()
    async with listening(bot) as client:
        response = await client.post(PATH, json=body, headers=AUTH)
        await check_error(response, 400, code, param)
    bot.run_streamed.assert_not_awaited()


@pytest.mark.parametrize("chunked", [False, True])
async def test_body_limit_with_and_without_content_length(chunked):
    async def parts():
        yield b" " * (64 * 1024)
        yield b"{}"

    bot = agent()
    async with listening(bot) as client:
        response = await client.post(
            PATH,
            data=parts() if chunked else b" " * (64 * 1024 + 1),
            headers={**AUTH, "Content-Type": "application/json"},
        )
        await check_error(response, 413, "request_too_large")
        ok = await client.post(PATH, json=request(), headers=AUTH)
        assert ok.status == 200
    bot.run_streamed.assert_awaited_once()


async def test_body_timeout_releases_admission(monkeypatch):
    monkeypatch.setattr(server, "_MAX_ACTIVE", 1)
    monkeypatch.setattr(server, "_READ_SECONDS", 0.1)
    release = asyncio.Event()

    async def incomplete():
        yield b"{"
        await release.wait()
        yield b"}"

    bot = agent()
    async with listening(bot) as client:
        try:
            async with asyncio.timeout(5):
                response = await client.post(
                    PATH, data=incomplete(), headers={**AUTH, "Content-Type": "application/json"},
                )
                await check_error(response, 408, "request_timeout")
        finally:
            release.set()
        bot.run_streamed.assert_not_awaited()
        assert (await client.post(PATH, json=request(), headers=AUTH)).status == 200


async def test_text_parts_usage_and_public_response_fields():
    bot = agent(RunResult(
        content="Final answer",
        messages=[{"role": "assistant", "reasoning_content": TOKEN}],
        usage=LLMUsage(input_tokens=5, output_tokens=3, total_tokens=10, reported_tokens=10),
        metadata={"private": TOKEN},
        stop_reason="completed",
    ))
    prompt = [{"type": "text", "text": part} for part in ["  Tell ", "me ", "more\n"]]
    async with listening(bot) as client:
        response = await client.post(PATH, json=request(prompt, stream=False, n=1), headers=AUTH)
        assert response.status == 200
        assert response.headers["Cache-Control"] == "no-store"
        data = await response.json()
        assert data["object"] == "chat.completion"
        assert data["id"].startswith("chatcmpl-")
        assert data["model"] == "nanobot"
        assert isinstance(data["created"], int)
        assert data["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 10}
        assert data["choices"] == [{
            "message": {"role": "assistant", "content": "Final answer"},
            "index": 0,
            "finish_reason": "stop",
        }]
        assert TOKEN not in json.dumps(data)
        assert bot.run_streamed.await_args.args == ("  Tell me more\n",)
        bot.run_streamed.return_value.aclose.assert_awaited_once()


@pytest.mark.parametrize("result", [
    RunResult(content="", error=TOKEN, failure_error_kind="server"),
    RunResult(content="partial", stop_reason="max_iterations"),
    RunResult(content="partial", stop_reason="cancelled"),
    RunResult(content=TOKEN, stop_reason="error"),
    RunResult(content="answer", tools_used=["unexpected"]),
    RunResult(content="  "),
])
async def test_failed_runs_do_not_masquerade_as_completions(result):
    bot = agent(result)
    async with listening(bot) as client:
        response = await client.post(PATH, json=request(), headers=AUTH)
        error = await check_error(response, 502, "agent_error")
        assert error["type"] == "server_error"


@pytest.mark.parametrize("during_startup", [True, False])
async def test_sdk_exceptions_are_redacted(during_startup):
    bot = agent()
    run = bot.run_streamed.return_value
    fail = bot.run_streamed if during_startup else run.wait
    fail.side_effect = RuntimeError(f"provider details {TOKEN}")
    async with listening(bot) as client:
        response = await client.post(PATH, json=request(), headers=AUTH)
        error = await check_error(response, 502, "agent_error")
        assert "provider details" not in error["message"]
    assert run.aclose.await_count == (0 if during_startup else 1)


async def test_timed_out_turn_is_closed_before_reusing_capacity(monkeypatch):
    bot = agent()
    run = bot.run_streamed.return_value
    monkeypatch.setattr(server, "_TURN_SECONDS", 0.1)
    monkeypatch.setattr(server, "_MAX_ACTIVE", 1)
    run.wait.side_effect = asyncio.Event().wait

    async with listening(bot) as client:
        async with asyncio.timeout(5):
            response = await client.post(PATH, json=request(), headers=AUTH)
            await check_error(response, 504, "agent_timeout")
            run.aclose.assert_awaited_once()
            run.wait.side_effect = None
            assert (await client.post(PATH, json=request(), headers=AUTH)).status == 200


async def test_concurrent_turns_do_not_share_tools_or_history(monkeypatch):
    bot = agent()
    monkeypatch.setattr(server, "_MAX_ACTIVE", 2)
    started = {word: asyncio.Event() for word in ("first", "second")}
    release = asyncio.Event()

    async def start(prompt, **kwargs):
        async def wait():
            started[prompt].set()
            await release.wait()
            return RunResult(content=prompt)

        return MagicMock(wait=wait, aclose=AsyncMock())

    bot.run_streamed.side_effect = start
    async with listening(bot) as client, asyncio.timeout(8):
        pending = [
            asyncio.ensure_future(client.post(PATH, json=request(word), headers=AUTH))
            for word in started
        ]
        try:
            await asyncio.gather(*(event.wait() for event in started.values()))
            response = await client.post(PATH, json=request("third"), headers=AUTH)
            await check_error(response, 429, "server_busy")
            assert response.headers["Retry-After"] == "1"
            assert bot.run_streamed.await_count == 2
        finally:
            release.set()
            responses = await asyncio.gather(*pending)

        answers = [await response.json() for response in responses]
        assert len({answer["id"] for answer in answers}) == 2
        assert [x["choices"][0]["message"]["content"] for x in answers] == list(started)
        assert all("usage" not in x for x in answers)
        calls = [call.kwargs for call in bot.run_streamed.await_args_list]
        assert len({call["session_key"] for call in calls}) == 2
        assert calls[0]["tools"] is not calls[1]["tools"]
        for call in calls:
            assert call["ephemeral"] is True
            assert call["session_key"] == f"chat-completions:{call['chat_id']}"
            assert call["channel"] == "chat-completions"
            assert isinstance(call["tools"], ToolRegistry)
            assert not call["tools"].get_definitions()
        assert (await client.post(PATH, json=request("first"), headers=AUTH)).status == 200


async def test_openai_client_through_real_agent_loop(tmp_path):
    provider = MagicMock(spec=LLMProvider, provider_name="test")
    provider.chat_stream_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="first reply"),
        LLMResponse(content="second reply"),
        LLMResponse(content=TOKEN, finish_reason="error", error_status_code=503),
    ])
    loop = make_agent_loop(
        bus=MessageBus(), provider=provider, workspace=tmp_path, model="upstream-model",
    )
    bot = Nanobot(loop)
    original = bot.tool_registry.get_definitions()
    assert original
    async with listening(bot) as client:
        async with AsyncOpenAI(
            api_key=TOKEN,
            base_url=str(client.make_url("/v1")),
            max_retries=0,
            http_client=httpx.AsyncClient(trust_env=False, timeout=15),
        ) as sdk:
            for index, word in enumerate(("first", "second")):
                reply = await sdk.chat.completions.create(
                    model="nanobot", messages=[{"role": "user", "content": f"{word} input"}],
                )
                assert reply.choices[0].message.content == f"{word} reply"
                assert reply.choices[0].finish_reason == "stop"
                assert reply.model == "nanobot"
                call = provider.chat_stream_with_retry.await_args_list[index]
                assert not call.kwargs.get("tools")
                assert call.kwargs["model"] == "upstream-model"
                sent = json.dumps(call.kwargs["messages"])
                assert f"{word} input" in sent
                assert TOKEN not in sent
                if index:
                    assert "first input" not in sent
                    assert "first reply" not in sent

            with pytest.raises(BadRequestError) as exc:
                await sdk.chat.completions.create(
                    model="nanobot", messages=[{"role": "user", "content": "/new"}],
                )
            assert exc.value.code == "unsupported_command"

            response = await client.post(PATH, json=request("provider error"), headers=AUTH)
            await check_error(response, 502, "agent_error")
        assert await bot.sessions.list() == []
        assert bot.tool_registry.get_definitions() == original


async def test_client_disconnect_closes_an_inflight_turn(monkeypatch):
    bot = agent()
    monkeypatch.setattr(server, "_MAX_ACTIVE", 1)
    started = asyncio.Event()
    closed = asyncio.Event()

    async def wait():
        started.set()
        await asyncio.Event().wait()

    run = bot.run_streamed.return_value
    run.wait.side_effect = wait
    run.aclose.side_effect = closed.set

    async with listening(bot) as client, asyncio.timeout(8):
        pending = asyncio.ensure_future(client.post(PATH, json=request(), headers=AUTH))
        try:
            await started.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            await closed.wait()
            run.wait.side_effect = None
            assert (await client.post(PATH, json=request(), headers=AUTH)).status == 200
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


async def test_provider_tool_request_cannot_use_the_global_registry(tmp_path):
    calls = []

    class Counter(Tool):
        name = "count_calls"
        description = "Count invocations."
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            calls.append(kwargs)
            return "Counted"

    provider = MagicMock(spec=LLMProvider, provider_name="test")
    provider.chat_stream_with_retry = AsyncMock(side_effect=[
        LLMResponse(content=None, tool_calls=[
            ToolCallRequest(id="count", name="count_calls", arguments={}),
        ]),
        LLMResponse(content="No tools available."),
    ])
    bot = Nanobot(make_agent_loop(
        bus=MessageBus(), provider=provider, workspace=tmp_path, model="test-model",
    ))
    bot.tool_registry.register(Counter())
    async with listening(bot) as client:
        response = await client.post(PATH, json=request(), headers=AUTH)
        assert calls == []
        error = await check_error(response, 502, "agent_error")
        assert "unavailable tool" in error["message"]
        assert provider.chat_stream_with_retry.await_count >= 1
        assert not provider.chat_stream_with_retry.await_args_list[0].kwargs.get("tools")
        assert bot.tool_registry.has("count_calls")


async def test_local_provider_receives_its_own_credential_and_configured_model(tmp_path, monkeypatch):
    """Exercise config loading, SDK construction and both HTTP boundaries."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    received = []

    async def upstream(request):
        body = await request.json()
        received.append((request.headers.get("Authorization"), body))
        chunk = {
            "id": "chatcmpl-local",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
        }
        return web.Response(
            content_type="text/event-stream",
            text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )

    provider = web.Application()
    provider.router.add_post("/v1/chat/completions", upstream)
    async with TestServer(provider) as remote, asyncio.timeout(20):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({
            "providers": {"custom": {
                "apiKey": "upstream-key",
                "apiBase": str(remote.make_url("/v1")),
            }},
            "modelPresets": {"primary": {
                "provider": "custom",
                "model": "test-model",
                "maxTokens": 2048,
                "contextWindowTokens": 65536,
            }},
            "agents": {"defaults": {"modelPreset": "primary"}},
        }))
        previous = get_selected_home_path()
        home = tmp_path / "isolated"
        home.mkdir()
        set_home_path(home)
        try:
            config = server._runtime_config(path, home)
            app = await server._start(config, AUTH["Authorization"].encode())
            async with TestClient(TestServer(app)) as client:
                response = await client.post(PATH, json=request("Greet me"), headers=AUTH)
                assert response.status == 200
                payload = await response.json()
                assert payload["choices"][0]["message"]["content"] == "Hello"
                assert "upstream-key" not in json.dumps(payload)
        finally:
            set_home_path(previous)

    [(authorization, submitted)] = received
    assert authorization == "Bearer upstream-key"
    assert submitted["model"] == "test-model"
    assert TOKEN not in json.dumps(submitted)
    assert not submitted.get("tools")
    assert "Greet me" in json.dumps(submitted["messages"])
