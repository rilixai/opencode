"""Unit tests for the OpenCode MultiVerse Beaker integration (Phase 1 parity)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml
from beaker import RetryableCaseError

REPO_ROOT = Path(__file__).resolve().parent.parent
BEAKER_DIR = REPO_ROOT / ".beaker"
if str(BEAKER_DIR) not in sys.path:
    sys.path.insert(0, str(BEAKER_DIR))

import beaker_integration  # noqa: E402
import opencode_runner  # noqa: E402
from beaker_multiverse import (  # noqa: E402
    MultiVerseCaseInput,
    extract_task_date,
    parse_model_spec,
)
from opencode_runner import (  # noqa: E402
    OpenCodeCandidateSession,
    _classify_extracted_turn,
    _count_opencode_model_calls,
    _extract_opencode_calls,
)


def _assistant_msg(
    *,
    text: str = "",
    finish: str | None = "stop",
    error: dict[str, Any] | None = None,
    step_starts: int = 1,
    tokens: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [{"type": "step-start"} for _ in range(step_starts)]
    if text:
        parts.append({"type": "text", "text": text})
    info: dict[str, Any] = {
        "role": "assistant",
        "providerID": "openai",
        "modelID": "gpt-6-luna",
        "tokens": tokens or {"input": 100, "output": 20, "reasoning": 30, "cache": {"read": 50, "write": 10}},
    }
    if finish is not None:
        info["finish"] = finish
    if error is not None:
        info["error"] = error
    return {"info": info, "parts": parts}


def _user_msg(text: str = "hello") -> dict[str, Any]:
    return {"info": {"role": "user"}, "parts": [{"type": "text", "text": text}]}


def _make_session(
    model_spec: str = "openai:gpt-6-luna",
    *,
    task_date: str = "Mon Apr 13 2026",
    multiverse_root: Path | None = None,
    turn_timeout_seconds: float = 900.0,
    max_model_calls: int = 320,
    watchdog_poll_interval: float = 0.02,
    max_disconnect_retries: int = 2,
) -> OpenCodeCandidateSession:
    return OpenCodeCandidateSession(
        candidate_root=REPO_ROOT,
        mcp_url="http://127.0.0.1:43210/mcp",
        system_prompt="You are a helpful assistant.",
        model=parse_model_spec(model_spec),
        multiverse_root=multiverse_root,
        task_date=task_date,
        turn_timeout_seconds=turn_timeout_seconds,
        max_model_calls=max_model_calls,
        watchdog_poll_interval=watchdog_poll_interval,
        max_disconnect_retries=max_disconnect_retries,
    )


# ---------------------------------------------------------------------------
# 1. Task date extraction & MULTIVERSE_OPENCODE_TASK_DATE env propagation
# ---------------------------------------------------------------------------


def test_task_date_extracted_and_injected_into_subprocess_env(tmp_path: Path) -> None:
    task = MultiVerseCaseInput(
        task_id="task-date-test",
        setting="ST",
        query="Check my calendar for today.",
        available_services=["calendar"],
        global_context_variables="CURRENT DATETIME: 2026-04-13 10:00:00\nTIMEZONE: UTC",
    )
    task_date = extract_task_date(task)
    assert task_date == "Mon Apr 13 2026"

    session = _make_session(task_date=task_date)
    env = session._build_subprocess_env(
        home_dir=tmp_path / "home",
        config_path=tmp_path / "opencode.json",
        base_env={
            "PATH": "/usr/bin",
            "MULTIVERSE_OPENCODE_TASK_DATE": "Wed Dec 09 2026",
        },
    )
    assert env["MULTIVERSE_OPENCODE_TASK_DATE"] == "Mon Apr 13 2026"
    assert env["OPENCODE_DISABLE_MODELS_FETCH"] == "true"


@pytest.mark.asyncio
async def test_run_case_wires_extract_task_date_to_session(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeServer:
        mcp_url = "http://127.0.0.1:41111/mcp"
        multiverse_root = Path("/fake/multiverse")

        def __init__(self, task: Any, *, action_model: str) -> None:
            captured["server_task"] = task
            captured["action_model"] = action_model

        async def __aenter__(self) -> FakeServer:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    class FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            captured["session_kwargs"] = kwargs

        async def start(self) -> None:
            captured["started"] = True

        async def close(self) -> None:
            captured["closed"] = True

    async def fake_run_episode(**kwargs: Any) -> str:
        captured["episode_kwargs"] = kwargs
        return "ok-result"

    monkeypatch.setattr(beaker_integration, "MultiVerseServerHandle", FakeServer)
    monkeypatch.setattr(beaker_integration, "OpenCodeCandidateSession", FakeSession)
    monkeypatch.setattr(beaker_integration, "build_multiverse_prompts", lambda task, model_name: ("sys", "usr"))
    monkeypatch.setattr(beaker_integration, "run_multiverse_episode", fake_run_episode)

    runtime = SimpleNamespace(model="openai:gpt-6-luna", config={})
    case_input = {
        "task_id": "t1",
        "setting": "ST",
        "query": "Do something",
        "available_services": ["calendar"],
        "global_context_variables": "CURRENT DATETIME: 2026-04-13T10:00:00+00:00",
    }
    res = await beaker_integration.run_case(case_input=case_input, runtime=runtime)
    assert res == "ok-result"
    assert captured["started"] is True
    assert captured["closed"] is True
    assert captured["session_kwargs"]["task_date"] == "Mon Apr 13 2026"


# ---------------------------------------------------------------------------
# 2. Real MULTIVERSE_MODEL_POLICY (never probe test fixture)
# ---------------------------------------------------------------------------


def test_real_multiverse_model_policy_replaces_fixture(tmp_path: Path) -> None:
    # Plant a fake probe fixture at the old path to prove it is never read.
    fixture_dir = tmp_path / "docker/assets/fixtures"
    fixture_dir.mkdir(parents=True)
    (fixture_dir / "model-policy.json").write_text(
        json.dumps({"version": 1, "models": {"gpt-policy-probe": {"provider": "openai"}}}),
        encoding="utf-8",
    )

    session = _make_session("openai:gpt-6-luna", multiverse_root=tmp_path)
    env = session._build_subprocess_env(
        home_dir=tmp_path / "home",
        config_path=tmp_path / "opencode.json",
        base_env={"PATH": "/usr/bin"},
    )
    policy = json.loads(env["MULTIVERSE_MODEL_POLICY"])
    assert policy["version"] == 1
    assert "gpt-policy-probe" not in policy["models"]
    luna = policy["models"]["gpt-6-luna"]
    assert luna["provider"] == "openai"
    assert luna["supportsSampling"] is False
    assert luna["contextWindow"] == 1_050_000
    assert luna["maxTokens"] == 128_000
    assert luna["reasoning"] is True
    assert "high" in luna["thinkingEfforts"]
    assert luna["smallOptions"]["reasoningEffort"] == "low"
    # Primary env key populated for OpenCode's provider.ts env loader.
    assert env["OPENAI_API_KEY"] == "beaker-proxy-placeholder"


# ---------------------------------------------------------------------------
# 3. Multi-provider opencode.json generation (OpenAI / Anthropic / Google / OpenRouter)
# ---------------------------------------------------------------------------


def test_opencode_config_openai_limits_reasoning_and_base_url() -> None:
    session = _make_session("openai:gpt-6-luna")

    cfg_native = session._build_opencode_config(env={"OPENAI_API_KEY": "sk-test"})
    assert cfg_native["model"] == "openai/gpt-6-luna"
    assert cfg_native["enabled_providers"] == ["openai"]
    prov = cfg_native["provider"]["openai"]
    assert prov["npm"] == "@ai-sdk/openai"
    assert prov["env"] == ["OPENAI_API_KEY"]
    assert prov["options"]["apiKey"] == "sk-test"
    assert prov["options"]["timeout"] == 240_000
    assert "baseURL" not in prov["options"]
    model_row = prov["models"]["gpt-6-luna"]
    assert model_row["limit"] == {"context": 1_050_000, "input": 922_000, "output": 128_000}
    assert model_row["options"] == {"reasoningEffort": "high"}
    assert model_row["tool_call"] is True
    assert model_row["reasoning"] is True
    assert model_row["temperature"] is False
    assert cfg_native["mcp"]["multiverse"]["timeout"] == 360_000

    cfg_custom = session._build_opencode_config(
        env={"OPENAI_API_KEY": "sk-test", "OPENAI_BASE_URL": "https://proxy.example/v1/"}
    )
    assert cfg_custom["provider"]["openai"]["options"]["baseURL"] == "https://proxy.example/v1"


def test_opencode_config_anthropic_adaptive_and_manual_and_proxy_routing() -> None:
    adaptive_session = _make_session("anthropic:claude-opus-5-5")
    cfg = adaptive_session._build_opencode_config(env={"ANTHROPIC_API_KEY": "ant-key"})
    prov = cfg["provider"]["anthropic"]
    assert prov["npm"] == "@ai-sdk/anthropic"
    assert "baseURL" not in prov["options"]  # Native https://api.anthropic.com/v1/messages
    row = prov["models"]["claude-opus-5-5"]
    assert row["limit"] == {"context": 1_000_000, "input": 872_000, "output": 128_000}
    assert row["temperature"] is False
    assert row["options"] == {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "effort": "high",
    }

    cfg_bare_base = adaptive_session._build_opencode_config(
        env={"ANTHROPIC_API_KEY": "ant-key", "ANTHROPIC_BASE_URL": "https://api.anthropic.com"}
    )
    assert cfg_bare_base["provider"]["anthropic"]["options"]["baseURL"] == "https://api.anthropic.com/v1"

    manual_session = _make_session("anthropic:claude-sonnet-4-5")
    cfg_manual = manual_session._build_opencode_config(env={"ANTHROPIC_API_KEY": "ant-key"})
    assert cfg_manual["provider"]["anthropic"]["models"]["claude-sonnet-4-5"]["options"] == {
        "thinking": {"type": "enabled", "budgetTokens": 16_384}
    }


def test_opencode_config_google_thinking_native_proxy_and_env_key(tmp_path: Path) -> None:
    session = _make_session("google:gemini-3.8-flash")
    cfg = session._build_opencode_config(env={"GEMINI_API_KEY": "gem-key"})
    prov = cfg["provider"]["google"]
    assert prov["npm"] == "@ai-sdk/google"
    assert prov["options"]["apiKey"] == "gem-key"
    assert "baseURL" not in prov["options"]  # Native generateContent / streamGenerateContent
    row = prov["models"]["gemini-3.8-flash"]
    assert row["limit"]["context"] == 1_048_576
    assert row["limit"]["output"] == 65_536
    assert row["options"] == {
        "thinkingConfig": {"thinkingLevel": "high", "includeThoughts": True}
    }

    # Accidental OpenAI-compat URL on Google must be normalized back to native /v1beta.
    cfg_compat = session._build_opencode_config(
        env={
            "GEMINI_API_KEY": "gem-key",
            "GEMINI_BASE_URL": "https://generativelanguage.googleapis.com/v1beta/openai/",
        }
    )
    assert (
        cfg_compat["provider"]["google"]["options"]["baseURL"]
        == "https://generativelanguage.googleapis.com/v1beta"
    )

    # Subprocess env must expose GOOGLE_GENERATIVE_AI_API_KEY for @ai-sdk/google.
    env = session._build_subprocess_env(
        home_dir=tmp_path / "home",
        config_path=tmp_path / "opencode.json",
        base_env={"GEMINI_API_KEY": "gem-key"},
    )
    assert env["GOOGLE_GENERATIVE_AI_API_KEY"] == "gem-key"


def test_opencode_config_openrouter_reasoning_and_base_url() -> None:
    session = _make_session("openrouter:deepseek/deepseek-v4.1-flash")
    cfg = session._build_opencode_config(env={"OPENROUTER_API_KEY": "or-key"})
    prov = cfg["provider"]["openrouter"]
    assert prov["npm"] == "@openrouter/ai-sdk-provider"
    assert prov["options"]["baseURL"] == "https://openrouter.ai/api/v1"
    row = prov["models"]["deepseek/deepseek-v4.1-flash"]
    assert row["limit"]["context"] == 1_000_000
    assert row["limit"]["output"] == 131_072
    assert row["options"] == {"reasoning": {"effort": "high"}}


# ---------------------------------------------------------------------------
# 4. Error classification (fixes bare "token" bug, upstream scoreable vs transient)
# ---------------------------------------------------------------------------


def test_error_classification_no_false_match_on_bare_token() -> None:
    # Previously `_SCOREABLE_MARKERS` matched bare "token" and misclassified auth/rate errors!
    auth_msgs = [
        _assistant_msg(
            finish="error",
            error={"name": "APIError", "data": {"message": "Invalid authentication token", "statusCode": 401}},
        )
    ]
    extracted_auth = _extract_opencode_calls(auth_msgs, default_provider="openai", default_model="gpt-6-luna")
    with pytest.raises(RuntimeError, match="setup/auth"):
        _classify_extracted_turn(extracted_auth)

    rate_msgs = [
        _assistant_msg(
            finish="error",
            error={"name": "APIError", "data": {"message": "Token bucket rate limit exceeded", "statusCode": 429}},
        )
    ]
    extracted_rate = _extract_opencode_calls(rate_msgs, default_provider="openai", default_model="gpt-6-luna")
    with pytest.raises(RetryableCaseError, match="transient"):
        _classify_extracted_turn(extracted_rate)


def test_error_classification_scoreable_and_transient_and_normal_text() -> None:
    # ContextOverflowError -> scored context_window
    ctx_msgs = [
        _assistant_msg(
            finish="error",
            error={"name": "ContextOverflowError", "data": {"message": "400 (no body)"}},
        )
    ]
    out_ctx = _classify_extracted_turn(
        _extract_opencode_calls(ctx_msgs, default_provider="openai", default_model="gpt-6-luna")
    )
    assert out_ctx.termination_reason == "context_window"

    # Policy block -> scored policy_block
    policy_msgs = [
        _assistant_msg(
            finish="error",
            error={"name": "APIError", "data": {"message": "Request blocked by safety filter", "statusCode": 400}},
        )
    ]
    out_policy = _classify_extracted_turn(
        _extract_opencode_calls(policy_msgs, default_provider="openai", default_model="gpt-6-luna")
    )
    assert out_policy.termination_reason == "policy_block"

    # Gemini MALFORMED_FUNCTION_CALL raw finish -> scored malformed
    malformed_msgs = [
        _assistant_msg(
            finish="error",
            error={
                "name": "UnknownError",
                "data": {
                    "message": (
                        "Provider stream ended with finish reason error without error details "
                        "[multiverse_raw_finish reason=MALFORMED_FUNCTION_CALL]"
                    )
                },
            },
        )
    ]
    out_malformed = _classify_extracted_turn(
        _extract_opencode_calls(malformed_msgs, default_provider="google", default_model="gemini-3.8-flash")
    )
    assert out_malformed.termination_reason == "malformed"

    # 502 Bad Gateway -> RetryableCaseError
    gw_msgs = [
        _assistant_msg(
            finish="error",
            error={"name": "APIError", "data": {"message": "Bad Gateway", "statusCode": 502}},
        )
    ]
    with pytest.raises(RetryableCaseError):
        _classify_extracted_turn(
            _extract_opencode_calls(gw_msgs, default_provider="openai", default_model="gpt-6-luna")
        )

    # Normal completed response mentioning "token limit" and "safety filter" MUST stay completed!
    ok_msgs = [
        _assistant_msg(
            text="I explained the token limit and safety filter policy to the user.",
            finish="stop",
            tokens={"input": 100, "output": 20, "reasoning": 45, "cache": {"read": 80, "write": 5}},
        )
    ]
    extracted_ok = _extract_opencode_calls(ok_msgs, default_provider="openai", default_model="gpt-6-luna")
    out_ok = _classify_extracted_turn(extracted_ok)
    assert out_ok.termination_reason == "completed"
    assert out_ok.model_calls[0].input_tokens == 185
    assert out_ok.model_calls[0].output_tokens == 65


# ---------------------------------------------------------------------------
# 5. Mid-turn 320-call watchdog & 900s turn timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_watchdog_aborts_when_model_call_budget_exceeded_mid_turn() -> None:
    aborted = asyncio.Event()
    abort_calls = 0
    stored_msgs: list[dict[str, Any]] = [_user_msg()]

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal abort_calls
        if request.method == "POST" and request.url.path == "/session/s1/message":
            # Simulate an agent loop accumulating 4 calls (exceeding budget=3) until aborted.
            for idx in range(4):
                stored_msgs.append(_assistant_msg(text=f"step {idx}", finish="tool-calls"))
                await asyncio.sleep(0.01)
            await asyncio.wait_for(aborted.wait(), timeout=2.0)
            # Simulate OpenCode dropping the blocking POST socket when aborted.
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        if request.method == "GET" and request.url.path == "/session/s1/message":
            return httpx.Response(200, json=list(stored_msgs))
        if request.method == "POST" and request.url.path == "/session/s1/abort":
            abort_calls += 1
            aborted.set()
            return httpx.Response(200, json=True)
        return httpx.Response(404)

    session = _make_session(max_model_calls=3, turn_timeout_seconds=10.0, watchdog_poll_interval=0.02)
    session.session_id = "s1"
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    try:
        outcome = await session.send_turn("run loop", turn_index=0)
    finally:
        await session._client.aclose()

    assert abort_calls == 1
    assert outcome.termination_reason == "model_call_budget"
    assert "budget" in (outcome.termination_error or "").lower()
    assert len(outcome.model_calls) == 4


@pytest.mark.asyncio
async def test_watchdog_and_client_read_timeout_score_zero_not_retryable() -> None:
    aborted = asyncio.Event()

    async def handler_hang(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/session/s1/message":
            await asyncio.wait_for(aborted.wait(), timeout=2.0)
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        if request.method == "GET" and request.url.path == "/session/s1/message":
            return httpx.Response(200, json=[_user_msg(), _assistant_msg(text="partial", finish="tool-calls")])
        if request.method == "POST" and request.url.path == "/session/s1/abort":
            aborted.set()
            return httpx.Response(200, json=True)
        return httpx.Response(404)

    session = _make_session(turn_timeout_seconds=0.08, watchdog_poll_interval=0.02)
    session.session_id = "s1"
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler_hang))
    try:
        outcome = await session.send_turn("hang", turn_index=0)
    finally:
        await session._client.aclose()

    assert aborted.is_set()
    assert outcome.termination_reason == "turn_timeout"
    assert len(outcome.model_calls) == 1

    # Direct httpx.ReadTimeout (turn timeout before watchdog tick) also returns turn_timeout!
    abort_hit = False

    async def handler_read_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal abort_hit
        if request.method == "POST" and request.url.path == "/session/s2/message":
            raise httpx.ReadTimeout("timed out")
        if request.method == "POST" and request.url.path == "/session/s2/abort":
            abort_hit = True
            return httpx.Response(200, json=True)
        if request.method == "GET" and request.url.path == "/session/s2/message":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    session2 = _make_session(turn_timeout_seconds=10.0, watchdog_poll_interval=1.0)
    session2.session_id = "s2"
    session2._client = httpx.AsyncClient(
        base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler_read_timeout)
    )
    try:
        outcome2 = await session2.send_turn("read-timeout", turn_index=0)
    finally:
        await session2._client.aclose()

    assert abort_hit is True
    assert outcome2.termination_reason == "turn_timeout"


@pytest.mark.asyncio
async def test_connect_timeout_is_retryable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/session/s1/message":
            raise httpx.ConnectTimeout("connect timed out")
        return httpx.Response(200, json=[])

    session = _make_session(max_disconnect_retries=0, watchdog_poll_interval=1.0)
    session.session_id = "s1"
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(RetryableCaseError, match="connect timed out"):
            await session.send_turn("hi", turn_index=0)
    finally:
        await session._client.aclose()


# ---------------------------------------------------------------------------
# 6. HTTP disconnect resilience (keep-alive off, busy recovery, pre-dispatch retry, OOM exit)
# ---------------------------------------------------------------------------


def test_http_client_disables_keepalive_pooling() -> None:
    session = _make_session()
    session.port = 41234
    client = session._create_http_client()
    try:
        assert client.headers.get("connection") == "close"
        pool = client._transport._pool  # type: ignore[attr-defined]
        assert pool._max_keepalive_connections == 0
    finally:
        asyncio.run(client.aclose())


@pytest.mark.asyncio
async def test_mid_turn_disconnect_recovers_by_polling_session_status() -> None:
    status_polls = 0
    post_calls = 0
    msgs = [_user_msg()]

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal status_polls, post_calls
        if request.method == "POST" and request.url.path == "/session/s1/message":
            post_calls += 1
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        if request.method == "GET" and request.url.path == "/session/status":
            status_polls += 1
            if status_polls < 3:
                return httpx.Response(200, json={"s1": {"type": "busy"}})
            msgs.append(_assistant_msg(text="Recovered final answer", finish="stop"))
            return httpx.Response(200, json={})
        if request.method == "GET" and request.url.path == "/session/s1/message":
            return httpx.Response(200, json=list(msgs))
        return httpx.Response(404)

    session = _make_session(watchdog_poll_interval=0.02)
    session.session_id = "s1"
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    try:
        outcome = await session.send_turn("recover me", turn_index=0)
    finally:
        await session._client.aclose()

    assert post_calls == 1  # Never duplicated prompt!
    assert status_polls >= 3
    assert outcome.termination_reason == "completed"
    assert outcome.response_text == "Recovered final answer"


@pytest.mark.asyncio
async def test_pre_dispatch_disconnect_retries_and_succeeds() -> None:
    post_calls = 0
    msgs: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_calls
        if request.method == "POST" and request.url.path == "/session/s1/message":
            post_calls += 1
            if post_calls == 1:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
            msgs.extend([_user_msg(), _assistant_msg(text="Succeeded on retry", finish="stop")])
            return httpx.Response(200, json=msgs[-1])
        if request.method == "GET" and request.url.path == "/session/status":
            return httpx.Response(200, json={})
        if request.method == "GET" and request.url.path == "/session/s1/message":
            return httpx.Response(200, json=list(msgs))
        return httpx.Response(404)

    session = _make_session(watchdog_poll_interval=0.05, max_disconnect_retries=2)
    session.session_id = "s1"
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    try:
        outcome = await session.send_turn("retry me", turn_index=0)
    finally:
        await session._client.aclose()

    assert post_calls == 2
    assert outcome.termination_reason == "completed"
    assert outcome.response_text == "Succeeded on retry"


@pytest.mark.asyncio
async def test_disconnect_with_exited_bun_process_reports_returncode_and_retries_case() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/session/s1/message":
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, json=[])

    session = _make_session(watchdog_poll_interval=0.05)
    session.session_id = "s1"
    session._proc = SimpleNamespace(returncode=-9)  # type: ignore[assignment]
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(RetryableCaseError, match="returncode=-9"):
            await session.send_turn("oom", turn_index=0)
    finally:
        await session._client.aclose()


@pytest.mark.asyncio
async def test_wait_for_mcp_retries_connect_once_and_succeeds() -> None:
    mcp_calls = 0
    connect_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal mcp_calls, connect_calls
        if request.method == "GET" and request.url.path == "/mcp":
            mcp_calls += 1
            if mcp_calls == 1:
                return httpx.Response(200, json={"multiverse": {"status": "failed", "error": "booting"}})
            return httpx.Response(200, json={"multiverse": {"status": "connected"}})
        if request.method == "POST" and request.url.path == "/mcp/multiverse/connect":
            connect_calls += 1
            return httpx.Response(200, json=True)
        return httpx.Response(404)

    session = _make_session()
    session.startup_timeout = 5.0
    session._proc = SimpleNamespace(returncode=None)  # type: ignore[assignment]
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    try:
        await session._wait_for_mcp()
    finally:
        await session._client.aclose()

    assert connect_calls == 1
    assert mcp_calls == 2


@pytest.mark.asyncio
async def test_multi_turn_cumulative_model_call_budget_enforcement() -> None:
    msgs: list[dict[str, Any]] = []
    turn_counter = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_counter
        if request.method == "POST" and request.url.path == "/session/s1/message":
            turn_counter += 1
            msgs.append(_user_msg(f"turn {turn_counter}"))
            if turn_counter == 1:
                msgs.extend(
                    [
                        _assistant_msg(text="tool step", finish="tool-calls"),
                        _assistant_msg(text="first answer", finish="stop"),
                    ]
                )
            else:
                msgs.extend(
                    [
                        _assistant_msg(text="step 3", finish="tool-calls"),
                        _assistant_msg(text="step 4 over budget", finish="stop"),
                    ]
                )
            return httpx.Response(200, json=msgs[-1])
        if request.method == "GET" and request.url.path == "/session/s1/message":
            return httpx.Response(200, json=list(msgs))
        if request.method == "POST" and request.url.path == "/session/s1/abort":
            return httpx.Response(200, json=True)
        return httpx.Response(404)

    session = _make_session(max_model_calls=3, watchdog_poll_interval=1.0)
    session.session_id = "s1"
    session._client = httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))
    try:
        out0 = await session.send_turn("turn 1", turn_index=0)
        assert out0.termination_reason == "completed"
        assert len(out0.model_calls) == 2
        assert session.remaining_model_calls == 1

        out1 = await session.send_turn("turn 2", turn_index=1)
        assert out1.termination_reason == "model_call_budget"
        assert len(out1.model_calls) == 2
        assert session.remaining_model_calls == 0
    finally:
        await session._client.aclose()


# ---------------------------------------------------------------------------
# 7. Configuration defaults, targets hygiene, and anti-hardcoding guardrails
# ---------------------------------------------------------------------------


def test_beaker_yaml_defaults_targets_and_repo_hygiene() -> None:
    cfg = yaml.safe_load((BEAKER_DIR / "beaker.yaml").read_text(encoding="utf-8"))
    extra = cfg["config_defaults"]["extra"]
    assert extra["agent_model"] == "openai:gpt-6-luna"
    assert extra["user_simulator_model"] == "google:gemini-3.6-flash"
    assert cfg["integrations"]["opencode-multiverse"]["scorer_model"] == "google:gemini-3.1-pro-preview"

    # `.beaker/` glue must NOT be in mutable targets.
    targets = beaker_integration.integration.targets
    target_paths = tuple(path for entry in targets for path in getattr(entry, "paths", ()))
    assert target_paths == ("packages/opencode/src",)
    assert all(not p.startswith(".beaker") for p in target_paths)

    # Anti-hardcoding guardrails exist in both OPTIMIZATION_INSTRUCTIONS.md and beaker_integration docstring.
    instructions = (BEAKER_DIR / "OPTIMIZATION_INSTRUCTIONS.md").read_text(encoding="utf-8")
    assert "NEVER hardcode MultiVerse-specific" in instructions
    assert "MULTIVERSE_OPENCODE_TASK_DATE" in instructions
    assert "MULTIVERSE_MODEL_POLICY" in instructions
    assert ".beaker/" in instructions
    assert "NEVER hardcode MultiVerse-specific" in (beaker_integration.__doc__ or "")

    # Verify old probe fixture & broken _SCOREABLE_MARKERS are gone from opencode_runner.py.
    runner_src = (BEAKER_DIR / "opencode_runner.py").read_text(encoding="utf-8")
    assert "fixtures/model-policy.json" not in runner_src
    assert "_SCOREABLE_MARKERS" not in runner_src

    # Verify zero symlinks in repo and <2000 files in mutable targets.
    symlinks = [
        p for p in REPO_ROOT.rglob("*")
        if ".git" not in p.parts and ".venv" not in p.parts and p.is_symlink()
    ]
    assert symlinks == []
    src_files = list((REPO_ROOT / "packages/opencode/src").rglob("*"))
    file_count = sum(1 for p in src_files if p.is_file())
    assert 0 < file_count < 2000

    # Verify model-call counter handles multi-step assistant messages accurately.
    assert _count_opencode_model_calls([_user_msg(), _assistant_msg(step_starts=3), _assistant_msg(step_starts=0, text="hi")]) == 4
