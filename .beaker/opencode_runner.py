"""Async HarnessSession driving candidate OpenCode TypeScript via `bun run serve`."""

from __future__ import annotations

import asyncio
import json
import os
import random
import socket
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from beaker import RetryableCaseError

from beaker_multiverse.conversation import TurnOutcome
from beaker_multiverse.errors import (
    LLM_CALL_TIMEOUT_SECONDS,
    MAX_MODEL_CALLS_ALLOWED,
    TOOL_CALL_TIMEOUT_SECONDS,
    TURN_TIMEOUT_SECONDS,
    AsyncModelCallWatchdog,
    classify_harness_error,
    scoreable_termination_reason,
)
from beaker_multiverse.models import (
    ModelSelection,
    build_opencode_model_options,
    multiverse_model_policy_json,
    provider_api_key,
    provider_base_url,
    resolve_model_capabilities,
)
from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

from opencode_runtime import log_tail, prepare_opencode_checkout, stop_process

_PERMISSION_DENY_ALL_BUILTINS: dict[str, Any] = {
    "bash": "deny",
    "edit": "deny",
    "write": "deny",
    "read": "deny",
    "grep": "deny",
    "glob": "deny",
    "lsp": "deny",
    "apply_patch": "deny",
    "skill": "deny",
    "todowrite": "deny",
    "webfetch": "deny",
    "websearch": "deny",
    "task": "deny",
    "question": "deny",
    "external_directory": "deny",
    "doom_loop": "allow",
}

_PROVIDER_CATALOG: dict[str, dict[str, Any]] = {
    "openai": {
        "name": "OpenAI",
        "npm": "@ai-sdk/openai",
        "env": ["OPENAI_API_KEY"],
    },
    "anthropic": {
        "name": "Anthropic",
        "npm": "@ai-sdk/anthropic",
        "env": ["ANTHROPIC_API_KEY"],
    },
    "google": {
        "name": "Google",
        "npm": "@ai-sdk/google",
        "env": ["GOOGLE_GENERATIVE_AI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"],
    },
    "openrouter": {
        "name": "OpenRouter",
        "npm": "@openrouter/ai-sdk-provider",
        "env": ["OPENROUTER_API_KEY"],
        "api": "https://openrouter.ai/api/v1",
    },
}

_PRIMARY_ENV_KEY: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_GENERATIVE_AI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

_PORT_LOCK = threading.Lock()
_RESERVED_PORTS: set[int] = set()


def _allocate_free_port() -> int:
    with _PORT_LOCK:
        for _ in range(64):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                port = int(sock.getsockname()[1])
            if port not in _RESERVED_PORTS:
                _RESERVED_PORTS.add(port)
                return port
    raise RuntimeError("Could not allocate a unique free loopback port for OpenCode")


def _release_port(port: int) -> None:
    if port <= 0:
        return
    with _PORT_LOCK:
        _RESERVED_PORTS.discard(port)


def _resolve_provider_api_key(provider_id: str, env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    key = provider_api_key(provider_id, env=source)
    if key:
        return key
    if provider_id == "google":
        alt = source.get("GOOGLE_GENERATIVE_AI_API_KEY", "").strip()
        if alt:
            return alt
    return "beaker-proxy-placeholder"


def _normalize_provider_base_url(provider_id: str, raw_url: str) -> str:
    """Normalize explicit base URL overrides while preserving native proxy-safe paths."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if provider_id == "google":
        # Beaker's provider_proxy only proxies native Gemini generateContent endpoints,
        # never OpenAI-compat /v1beta/openai paths.
        for suffix in ("/v1beta/openai", "/v1/openai"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len("/openai")]
                break
        if urlsplit(cleaned).path in ("", "/"):
            cleaned = f"{cleaned}/v1beta"
        return cleaned
    if provider_id == "anthropic":
        # @ai-sdk/anthropic appends /messages onto baseURL; a bare host needs /v1.
        if urlsplit(cleaned).path in ("", "/"):
            cleaned = f"{cleaned}/v1"
        return cleaned
    return cleaned


def _count_opencode_model_calls(messages: list[dict[str, Any]]) -> int:
    """Count cumulative LLM generation steps in an OpenCode session message list."""
    steps = 0
    for item in messages:
        if not isinstance(item, dict):
            continue
        info = item.get("info") if isinstance(item.get("info"), dict) else item
        if not isinstance(info, dict) or info.get("role") != "assistant":
            continue
        parts = item.get("parts") or []
        n_starts = sum(1 for p in parts if isinstance(p, dict) and p.get("type") == "step-start")
        if n_starts:
            steps += n_starts
        elif any(isinstance(p, dict) and p.get("type") in ("text", "reasoning", "tool") for p in parts):
            steps += 1
        elif info.get("error") is not None or info.get("tokens") or info.get("finish"):
            steps += 1
    return steps


@dataclass(frozen=True)
class _ExtractedMessages:
    response_text: str
    model_calls: list[NormalizedModelCall]
    error_name: str | None = None
    error_message: str | None = None
    error_status_code: int | None = None
    error_is_retryable: bool = False
    last_finish: str | None = None
    last_has_tool_calls: bool = False


def _extract_opencode_calls(
    messages: list[dict[str, Any]],
    *,
    default_provider: str,
    default_model: str,
) -> _ExtractedMessages:
    calls: list[NormalizedModelCall] = []
    final_texts: list[str] = []
    error_name: str | None = None
    error_message: str | None = None
    error_status_code: int | None = None
    error_is_retryable = False
    last_finish: str | None = None
    last_has_tool_calls = False

    for item in messages:
        if not isinstance(item, dict):
            continue
        info = item.get("info") or {}
        if not isinstance(info, dict) or info.get("role") != "assistant":
            continue
        parts = item.get("parts") or []
        texts: list[str] = []
        tools: list[NormalizedToolCall] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif ptype == "tool":
                state = part.get("state") or {}
                tools.append(
                    NormalizedToolCall(
                        name=str(part.get("tool") or part.get("name") or "tool"),
                        arguments=state.get("input") or {},
                        call_id=part.get("callID") or part.get("id"),
                        output=state.get("output") if "output" in state else state.get("error"),
                        is_error=state.get("status") == "error",
                    )
                )

        if texts:
            final_texts = texts

        tokens = info.get("tokens") or {}
        cache = tokens.get("cache") or {}
        in_tok = int(tokens.get("input", 0) or 0)
        out_tok = int(tokens.get("output", 0) or 0)
        reasoning_tok = int(tokens.get("reasoning", 0) or 0)
        cache_read = int(cache.get("read", 0) or 0)
        cache_write = int(cache.get("write", 0) or 0)

        finish = info.get("finish")
        last_finish = str(finish) if isinstance(finish, str) else None
        last_has_tool_calls = bool(tools)

        err = info.get("error")
        if isinstance(err, dict):
            data = err.get("data") if isinstance(err.get("data"), dict) else {}
            error_name = str(err.get("name") or "Error")
            error_message = str(data.get("message") or err.get("message") or error_name)
            raw_status = data.get("statusCode") if "statusCode" in data else err.get("statusCode")
            error_status_code = raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None
            error_is_retryable = bool(data.get("isRetryable", False))
        elif last_finish == "stop":
            # Later successful stop clears any earlier stale error state.
            error_name = None
            error_message = None
            error_status_code = None
            error_is_retryable = False

        calls.append(
            NormalizedModelCall(
                provider=str(info.get("providerID") or default_provider),
                model=str(info.get("modelID") or default_model),
                input_messages=[],
                output_message={
                    "role": "assistant",
                    "content": "\n".join(texts),
                    **({"finish": finish} if finish else {}),
                },
                input_tokens=in_tok + cache_read + cache_write,
                output_tokens=out_tok + reasoning_tok,
                cached_input_tokens=cache_read,
                cache_write_input_tokens=cache_write,
                tool_calls=tools,
            )
        )

    return _ExtractedMessages(
        response_text="\n".join(final_texts).strip(),
        model_calls=calls,
        error_name=error_name,
        error_message=error_message,
        error_status_code=error_status_code,
        error_is_retryable=error_is_retryable,
        last_finish=last_finish,
        last_has_tool_calls=last_has_tool_calls,
    )


def _classify_extracted_turn(extracted: _ExtractedMessages) -> TurnOutcome:
    """Map extracted OpenCode assistant messages to a TurnOutcome or infra exception."""
    if extracted.error_message is not None:
        term_error = (
            f"{extracted.error_name}: {extracted.error_message}"
            if extracted.error_name
            else extracted.error_message
        )
        if extracted.error_name == "ContextOverflowError":
            return TurnOutcome(
                response_text=extracted.response_text,
                model_calls=extracted.model_calls,
                termination_reason="context_window",
                termination_error=term_error[:1000],
            )
        if extracted.error_name == "ProviderAuthError":
            raise RuntimeError(f"OpenCode setup/auth provider failure: {term_error[:800]}")

        err_class = classify_harness_error(term_error, status_code=extracted.error_status_code)
        if err_class == "scoreable_model":
            reason = scoreable_termination_reason(term_error) or "context_window"
            return TurnOutcome(
                response_text=extracted.response_text,
                model_calls=extracted.model_calls,
                termination_reason=reason,
                termination_error=term_error[:1000],
            )
        if err_class == "transient_infra":
            raise RetryableCaseError(f"OpenCode transient provider failure: {term_error[:800]}")
        if err_class == "setup_infra":
            raise RuntimeError(f"OpenCode setup/auth provider failure: {term_error[:800]}")
        if extracted.error_is_retryable:
            raise RetryableCaseError(f"OpenCode retryable provider failure: {term_error[:800]}")
        return TurnOutcome(
            response_text=extracted.response_text,
            model_calls=extracted.model_calls,
            termination_reason="error",
            termination_error=term_error[:1000],
        )

    if extracted.last_finish == "content-filter":
        return TurnOutcome(
            response_text=extracted.response_text,
            model_calls=extracted.model_calls,
            termination_reason="policy_block",
            termination_error="OpenCode ended with finish reason content-filter",
        )
    if (
        extracted.last_finish == "other"
        and not extracted.response_text
        and not extracted.last_has_tool_calls
    ):
        return TurnOutcome(
            response_text=extracted.response_text,
            model_calls=extracted.model_calls,
            termination_reason="malformed",
            termination_error="OpenCode ended with unspecified finish reason 'other' and no output",
        )
    if (
        extracted.last_finish == "length"
        and not extracted.response_text
        and not extracted.last_has_tool_calls
    ):
        return TurnOutcome(
            response_text=extracted.response_text,
            model_calls=extracted.model_calls,
            termination_reason="output_limit",
            termination_error="OpenCode ended with finish reason 'length' and no output",
        )

    return TurnOutcome(
        response_text=extracted.response_text,
        model_calls=extracted.model_calls,
        termination_reason="completed",
        termination_error=None,
    )


class OpenCodeCandidateSession:
    """Persistent per-case OpenCode HTTP server executing candidate TypeScript via Bun."""

    def __init__(
        self,
        *,
        candidate_root: Path,
        mcp_url: str,
        system_prompt: str,
        model: ModelSelection,
        multiverse_root: Path | None = None,
        task_date: str = "",
        startup_timeout: float = 90.0,
        turn_timeout_seconds: float = TURN_TIMEOUT_SECONDS,
        max_model_calls: int = MAX_MODEL_CALLS_ALLOWED,
        watchdog_poll_interval: float = 1.0,
        max_disconnect_retries: int = 2,
    ) -> None:
        self.candidate_root = candidate_root
        self.mcp_url = mcp_url
        self.system_prompt = system_prompt
        self.model = model
        self.multiverse_root = multiverse_root
        self.task_date = task_date
        self.startup_timeout = startup_timeout
        self.turn_timeout_seconds = turn_timeout_seconds
        self.max_model_calls = max_model_calls
        self.remaining_model_calls: int = max_model_calls
        self.watchdog_poll_interval = watchdog_poll_interval
        self.max_disconnect_retries = max_disconnect_retries

        self.port: int = 0
        self.session_id: str | None = None
        self._seen_message_count: int = 0
        self._prior_session_calls: int = 0
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._log_path: Path | None = None
        self._log_fh: Any = None
        self._proc: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _build_opencode_config(self, env: Mapping[str, str] | None = None) -> dict[str, Any]:
        caps = resolve_model_capabilities(self.model, self.multiverse_root)
        provider_id = self.model.provider
        bare_model = self.model.model_id
        api_key = _resolve_provider_api_key(provider_id, env=env)
        reasoning_options = build_opencode_model_options(self.model, self.multiverse_root)

        model_entry: dict[str, Any] = {
            "id": bare_model,
            "name": bare_model,
            "limit": {
                "context": caps.context_window,
                "input": caps.effective_max_input_tokens,
                "output": caps.max_output_tokens,
            },
            "tool_call": True,
            "reasoning": bool(caps.supports_thinking),
            "temperature": bool(caps.supports_sampling),
            "modalities": {
                "input": ["text", "image"],
                "output": ["text"],
            },
        }
        if reasoning_options:
            model_entry["options"] = reasoning_options

        provider_options: dict[str, Any] = {
            "apiKey": api_key,
            "timeout": int(LLM_CALL_TIMEOUT_SECONDS * 1000),
        }
        raw_base_url = provider_base_url(provider_id, env=env)
        if raw_base_url:
            normalized_base = _normalize_provider_base_url(provider_id, raw_base_url)
            if normalized_base:
                provider_options["baseURL"] = normalized_base

        provider_meta = dict(_PROVIDER_CATALOG.get(provider_id, {}))
        provider_entry: dict[str, Any] = {
            **provider_meta,
            "options": provider_options,
            "models": {
                bare_model: model_entry,
            },
        }

        return {
            "$schema": "https://opencode.ai/config.json",
            "model": f"{provider_id}/{bare_model}",
            "enabled_providers": [provider_id],
            "permission": dict(_PERMISSION_DENY_ALL_BUILTINS),
            "provider": {
                provider_id: provider_entry,
            },
            "mcp": {
                "multiverse": {
                    "type": "remote",
                    "url": self.mcp_url,
                    "enabled": True,
                    "timeout": int(TOOL_CALL_TIMEOUT_SECONDS * 1000),
                }
            },
        }

    def _build_subprocess_env(
        self,
        *,
        home_dir: Path,
        config_path: Path,
        base_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        env = dict(os.environ if base_env is None else base_env)
        provider_id = self.model.provider
        api_key = _resolve_provider_api_key(provider_id, env=env)
        policy_text = multiverse_model_policy_json(
            self.model,
            self.multiverse_root,
            harness="opencode",
        )
        env.update(
            {
                "HOME": str(home_dir),
                "XDG_CONFIG_HOME": str(home_dir / "config"),
                "XDG_DATA_HOME": str(home_dir / "data"),
                "XDG_CACHE_HOME": str(home_dir / "cache"),
                "XDG_STATE_HOME": str(home_dir / "state"),
                "OPENCODE_CONFIG": str(config_path),
                "OPENCODE_DISABLE_AUTOUPDATE": "true",
                "OPENCODE_DISABLE_LSP_DOWNLOAD": "true",
                "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
                "OPENCODE_DISABLE_MODELS_FETCH": "true",
                "MULTIVERSE_OPENCODE_TASK_DATE": self.task_date,
                "MULTIVERSE_MODEL_POLICY": policy_text,
            }
        )
        # Ensure the active provider's primary env var is populated so OpenCode's
        # `provider.ts` env loader registers `providers[providerID]` BEFORE `custom(dep)`
        # hooks run (activating OpenAI Responses API & Anthropic beta headers even when
        # OPENCODE_DISABLE_MODELS_FETCH=true and proxy placeholder keys are used).
        primary_key = _PRIMARY_ENV_KEY.get(provider_id)
        if primary_key and not env.get(primary_key, "").strip():
            env[primary_key] = api_key
        return env

    def _create_http_client(self) -> httpx.AsyncClient:
        # Disable HTTP/1.1 keep-alive pooling: Bun's `node:http` server closes idle
        # sockets after 5s (`keepAliveTimeout`), which causes stale-socket
        # `RemoteProtocolError: Server disconnected without sending a response`
        # across multi-turn user-simulator gaps and concurrent rollouts.
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.turn_timeout_seconds, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=0, max_connections=16),
            headers={"Connection": "close"},
        )

    async def start(self) -> None:
        try:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="opencode-mv-case-")
            run_dir = Path(self._temp_dir.name)
            workspace = run_dir / "workspace"
            workspace.mkdir()
            home_dir = run_dir / "home"
            for sub in ("config", "data", "cache", "state"):
                (home_dir / sub).mkdir(parents=True)

            # OpenCode auto-discovers AGENTS.md in the workspace and appends it to its system prompt.
            if self.system_prompt:
                (workspace / "AGENTS.md").write_text(self.system_prompt, encoding="utf-8")

            config_path = workspace / "opencode.json"
            config_path.write_text(json.dumps(self._build_opencode_config(), indent=2), encoding="utf-8")

            env = self._build_subprocess_env(home_dir=home_dir, config_path=config_path)
            bun = await prepare_opencode_checkout(self.candidate_root, run_dir=run_dir, env=env)
            env["PATH"] = os.pathsep.join((str(bun.parent), env.get("PATH", os.defpath)))

            entry = self.candidate_root / "packages/opencode/src/index.ts"
            if not entry.is_file():
                raise RuntimeError(f"OpenCode candidate entrypoint missing: {entry}")

            last_bind_err: Exception | None = None
            for attempt in range(3):
                self.port = _allocate_free_port()
                self._log_path = run_dir / f"opencode-{attempt}.log"
                self._log_fh = self._log_path.open("wb")
                self._proc = await asyncio.create_subprocess_exec(
                    str(bun),
                    "run",
                    "--conditions=browser",
                    str(entry),
                    "serve",
                    "--hostname",
                    "127.0.0.1",
                    "--port",
                    str(self.port),
                    cwd=str(workspace),
                    env=env,
                    stdout=self._log_fh,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
                self._client = self._create_http_client()
                try:
                    await self._wait_until_ready()
                    await self._wait_for_mcp()
                    break
                except RuntimeError as exc:
                    low = str(exc).lower()
                    is_addr_in_use = "address already in use" in low or "eaddrinuse" in low
                    if is_addr_in_use and attempt < 2:
                        last_bind_err = exc
                        await self._stop_server_only()
                        continue
                    raise
            else:
                raise RuntimeError(f"OpenCode serve failed after port retries: {last_bind_err}")

            assert self._client is not None
            try:
                resp = await self._client.post("/session", json={"title": "harness-eval"}, timeout=15.0)
                resp.raise_for_status()
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError, httpx.TimeoutException) as exc:
                tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                raise RetryableCaseError(
                    f"OpenCode failed creating session (returncode={self._proc_returncode()}): {exc} | log={tail}"
                ) from exc
            self.session_id = str(resp.json()["id"])
        except BaseException:
            await self.close()
            raise

    async def _stop_server_only(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            finally:
                self._client = None
        if self._proc is not None:
            try:
                await stop_process(self._proc)
            finally:
                self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            finally:
                self._log_fh = None
        if self.port:
            _release_port(self.port)
            self.port = 0

    async def _wait_until_ready(self) -> None:
        assert self._client is not None and self._proc is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout
        last_err = ""
        while loop.time() < deadline:
            if self._proc.returncode is not None:
                tail = log_tail(self._log_path) if self._log_path else ""
                raise RuntimeError(f"OpenCode serve exited early (code {self._proc.returncode}): {tail}")
            try:
                r = await self._client.get("/global/health", timeout=5.0)
                if r.status_code == 200:
                    return
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
            await asyncio.sleep(0.25)
        tail = log_tail(self._log_path) if self._log_path else ""
        raise RuntimeError(
            f"OpenCode serve timed out after {self.startup_timeout:.0f}s (last={last_err!r}): {tail}"
        )

    async def _wait_for_mcp(self) -> None:
        """Wait for OpenCode's MultiVerse MCP transport to reach `connected` state."""
        assert self._client is not None and self._proc is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout
        last_status: Any = None
        retried_connect = False
        while loop.time() < deadline:
            if self._proc.returncode is not None:
                tail = log_tail(self._log_path) if self._log_path else ""
                raise RetryableCaseError(
                    f"OpenCode serve exited while waiting for MCP (code {self._proc.returncode}): {tail}"
                )
            remaining = max(1.0, deadline - loop.time())
            try:
                r = await self._client.get("/mcp", timeout=min(remaining, 30.0))
                if r.status_code == 200:
                    payload = r.json()
                    mv = payload.get("multiverse") if isinstance(payload, dict) else None
                    last_status = mv
                    if isinstance(mv, dict) and mv.get("status") == "connected":
                        return
                    if isinstance(mv, dict) and mv.get("status") == "failed" and not retried_connect:
                        retried_connect = True
                        try:
                            await self._client.post("/mcp/multiverse/connect", timeout=min(remaining, 15.0))
                        except Exception:  # noqa: BLE001
                            pass
            except Exception as exc:  # noqa: BLE001
                last_status = str(exc)
            await asyncio.sleep(0.5)
        tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
        raise RetryableCaseError(
            f"OpenCode MCP 'multiverse' did not connect within {self.startup_timeout:.0f}s "
            f"(last={last_status!r}) | log={tail}"
        )

    def _proc_returncode(self) -> int | None:
        return self._proc.returncode if self._proc is not None else None

    async def _abort_session(self) -> None:
        if self._client is None or self.session_id is None:
            return
        try:
            await self._client.post(f"/session/{self.session_id}/abort", timeout=5.0)
        except Exception:  # noqa: BLE001
            pass

    async def _fetch_all_messages(self, *, timeout: float = 30.0, attempts: int = 3) -> list[dict[str, Any]]:
        assert self._client is not None and self.session_id is not None
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                resp = await self._client.get(f"/session/{self.session_id}/message", timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, list) else []
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError, httpx.TimeoutException) as exc:
                last_exc = exc
                if self._proc_returncode() is not None or attempt + 1 >= attempts:
                    break
                await asyncio.sleep(0.5 * (attempt + 1))
        tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
        rc = self._proc_returncode()
        raise RetryableCaseError(
            f"OpenCode failed fetching session messages (returncode={rc}): {last_exc} | log={tail}"
        ) from last_exc

    async def _get_session_status(self) -> str | None:
        if self._client is None or self.session_id is None:
            return None
        try:
            resp = await self._client.get("/session/status", timeout=5.0)
            if resp.status_code != 200:
                return None
            payload = resp.json()
            if not isinstance(payload, dict):
                return None
            entry = payload.get(self.session_id)
            if isinstance(entry, dict) and isinstance(entry.get("type"), str):
                return entry["type"]
            # SessionStatus deletes entries from the map when returning to "idle".
            return "idle"
        except Exception:  # noqa: BLE001
            return None

    async def _wait_until_session_idle(self, *, watchdog: AsyncModelCallWatchdog) -> None:
        """Poll `/session/status` while a disconnected turn continues running on OpenCode."""
        consecutive_failures = 0
        while not watchdog.tripped:
            rc = self._proc_returncode()
            if rc is not None:
                tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                raise RetryableCaseError(
                    f"OpenCode server exited (returncode={rc}) while polling disconnected turn | log={tail}"
                )
            status = await self._get_session_status()
            if status == "idle":
                return
            if status is None:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                    raise RetryableCaseError(
                        f"OpenCode server unreachable while polling disconnected turn | log={tail}"
                    )
            else:
                consecutive_failures = 0
            await asyncio.sleep(min(self.watchdog_poll_interval, 1.0))

    async def _build_watchdog_outcome(
        self,
        *,
        watchdog: AsyncModelCallWatchdog,
        seen_before: int,
        fallback_reason: str | None = None,
        fallback_error: str | None = None,
    ) -> TurnOutcome:
        reason = watchdog.tripped_reason or fallback_reason or "turn_timeout"
        error = watchdog.tripped_error or fallback_error or f"opencode {reason}"
        partial_calls: list[NormalizedModelCall] = []
        partial_text = ""
        try:
            all_msgs = await self._fetch_all_messages(timeout=5.0, attempts=1)
            new_msgs = all_msgs[seen_before:]
            extracted = _extract_opencode_calls(
                new_msgs,
                default_provider=self.model.provider,
                default_model=self.model.model_id,
            )
            partial_calls = extracted.model_calls
            partial_text = extracted.response_text
            self._seen_message_count = len(all_msgs)
            total_calls = _count_opencode_model_calls(all_msgs)
            used_delta = max(total_calls - self._prior_session_calls, 0)
            self._prior_session_calls = total_calls
            self.remaining_model_calls = max(0, self.remaining_model_calls - used_delta)
        except Exception:  # noqa: BLE001
            pass

        if reason == "model_call_budget":
            return TurnOutcome.budget_exceeded(
                error,
                model_calls=partial_calls,
                response_text=partial_text,
            )
        return TurnOutcome.timeout(
            error,
            model_calls=partial_calls,
            response_text=partial_text,
        )

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        del turn_index
        assert self._client is not None and self.session_id is not None

        turn_budget = max(1, int(self.remaining_model_calls))
        prior_calls = self._prior_session_calls
        seen_before = self._seen_message_count

        async def _poll_turn_calls() -> int:
            assert self._client is not None and self.session_id is not None
            resp = await self._client.get(f"/session/{self.session_id}/message", timeout=5.0)
            if resp.status_code != 200:
                return 0
            data = resp.json()
            if not isinstance(data, list):
                return 0
            return max(0, _count_opencode_model_calls(data) - prior_calls)

        client_timeout_error: str | None = None
        scoreable_http_outcome: TurnOutcome | None = None

        async with AsyncModelCallWatchdog(
            label="opencode",
            poll_calls=_poll_turn_calls,
            abort=self._abort_session,
            max_model_calls=turn_budget,
            turn_timeout_seconds=self.turn_timeout_seconds,
            poll_interval_seconds=self.watchdog_poll_interval,
        ) as watchdog:
            for attempt in range(self.max_disconnect_retries + 1):
                try:
                    resp = await self._client.post(
                        f"/session/{self.session_id}/message",
                        json={"parts": [{"type": "text", "text": user_message}]},
                        timeout=self.turn_timeout_seconds,
                    )
                    resp.raise_for_status()
                    break
                except httpx.ConnectTimeout as exc:
                    if watchdog.tripped:
                        break
                    rc = self._proc_returncode()
                    if rc is not None:
                        tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                        raise RetryableCaseError(
                            f"OpenCode server exited (returncode={rc}) before turn connect: {exc} | log={tail}"
                        ) from exc
                    if attempt < self.max_disconnect_retries:
                        await asyncio.sleep(min(1.0 * (2**attempt), 4.0) + random.uniform(0.0, 0.25))
                        continue
                    tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                    raise RetryableCaseError(
                        f"OpenCode connect timed out: {exc} | log={tail}"
                    ) from exc
                except (httpx.ReadTimeout, httpx.PoolTimeout, httpx.WriteTimeout, TimeoutError) as exc:
                    if watchdog.tripped:
                        break
                    await self._abort_session()
                    client_timeout_error = (
                        f"OpenCode turn timed out after {self.turn_timeout_seconds:.0f}s: {exc}"
                    )
                    break
                except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as exc:
                    if watchdog.tripped:
                        break
                    # Yield briefly so a fatal SIGKILL / OOM exit status is observed.
                    await asyncio.sleep(0.05)
                    rc = self._proc_returncode()
                    if rc is not None:
                        tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                        raise RetryableCaseError(
                            f"OpenCode server exited (returncode={rc}) during turn: {exc} | log={tail}"
                        ) from exc

                    # Server is still alive: check whether the turn is still running or already
                    # finished on the server (e.g., long-blocking HTTP socket dropped mid-turn).
                    status = await self._get_session_status()
                    if status in ("busy", "retry"):
                        await self._wait_until_session_idle(watchdog=watchdog)
                        break

                    try:
                        snapshot = await self._fetch_all_messages(timeout=10.0, attempts=1)
                    except RetryableCaseError:
                        snapshot = []

                    new_snapshot = snapshot[seen_before:]
                    has_new_assistant = any(
                        isinstance(m, dict)
                        and isinstance(m.get("info"), dict)
                        and m["info"].get("role") == "assistant"
                        for m in new_snapshot
                    )
                    if has_new_assistant:
                        break

                    if new_snapshot:
                        # User message was accepted; check briefly if work started or finished.
                        await asyncio.sleep(0.5)
                        status_recheck = await self._get_session_status()
                        if status_recheck in ("busy", "retry"):
                            await self._wait_until_session_idle(watchdog=watchdog)
                            break
                        try:
                            snapshot2 = await self._fetch_all_messages(timeout=10.0, attempts=1)
                        except RetryableCaseError:
                            snapshot2 = []
                        if any(
                            isinstance(m, dict)
                            and isinstance(m.get("info"), dict)
                            and m["info"].get("role") == "assistant"
                            for m in snapshot2[seen_before:]
                        ):
                            break
                        tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                        raise RetryableCaseError(
                            f"OpenCode server disconnected after accepting prompt with no reply: {exc} | log={tail}"
                        ) from exc

                    # Server alive and prompt was never persisted: safe to retry POST with backoff.
                    if attempt < self.max_disconnect_retries:
                        await asyncio.sleep(min(1.0 * (2**attempt), 4.0) + random.uniform(0.0, 0.25))
                        continue
                    tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
                    raise RetryableCaseError(
                        f"OpenCode server disconnected before accepting turn: {exc} | log={tail}"
                    ) from exc
                except httpx.HTTPStatusError as exc:
                    if watchdog.tripped:
                        break
                    status_code = exc.response.status_code
                    detail = f"HTTP {status_code}: {exc.response.text[:400]}"
                    err_class = classify_harness_error(detail, status_code=status_code)
                    if err_class == "transient_infra":
                        raise RetryableCaseError(f"OpenCode transient HTTP error: {detail}") from exc
                    if err_class == "scoreable_model":
                        reason = scoreable_termination_reason(detail) or "context_window"
                        scoreable_http_outcome = TurnOutcome(
                            response_text="",
                            model_calls=[],
                            termination_reason=reason,
                            termination_error=detail[:1000],
                        )
                        break
                    raise RuntimeError(f"OpenCode HTTP error: {detail}") from exc
                except httpx.HTTPError as exc:
                    if watchdog.tripped:
                        break
                    if classify_harness_error(str(exc)) == "transient_infra":
                        raise RetryableCaseError(f"OpenCode transient HTTP error: {exc}") from exc
                    raise RuntimeError(f"OpenCode HTTP error: {exc}") from exc

        if watchdog.tripped:
            return await self._build_watchdog_outcome(watchdog=watchdog, seen_before=seen_before)
        if client_timeout_error is not None:
            return await self._build_watchdog_outcome(
                watchdog=watchdog,
                seen_before=seen_before,
                fallback_reason="turn_timeout",
                fallback_error=client_timeout_error,
            )
        if scoreable_http_outcome is not None:
            return scoreable_http_outcome

        all_msgs = await self._fetch_all_messages(timeout=30.0, attempts=3)
        new_msgs = all_msgs[seen_before:]
        self._seen_message_count = len(all_msgs)

        total_session_calls = _count_opencode_model_calls(all_msgs)
        used_this_turn = max(total_session_calls - prior_calls, 0)
        self._prior_session_calls = total_session_calls
        self.remaining_model_calls = max(0, self.remaining_model_calls - used_this_turn)

        extracted = _extract_opencode_calls(
            new_msgs,
            default_provider=self.model.provider,
            default_model=self.model.model_id,
        )
        if used_this_turn > turn_budget:
            return TurnOutcome.budget_exceeded(
                f"opencode model-call budget exceeded (budget: {turn_budget}, used: {used_this_turn})",
                model_calls=extracted.model_calls,
                response_text=extracted.response_text,
            )
        return _classify_extracted_turn(extracted)

    async def close(self) -> None:
        await self._stop_server_only()
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            finally:
                self._temp_dir = None
