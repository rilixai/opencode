"""Async HarnessSession driving candidate OpenCode TypeScript via `bun run serve`."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import tempfile
from pathlib import Path
from typing import Any

import httpx
from beaker import RetryableCaseError

from beaker_multiverse.conversation import TurnOutcome
from beaker_multiverse.models import (
    ModelSelection,
    is_gpt6_model,
    provider_api_key,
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

_TRANSIENT_MARKERS = ("429", "rate", "timeout", "timed out", "502", "503", "504", "overloaded", "connection")
_SCOREABLE_MARKERS = ("context", "too long", "token", "content_filter", "policy")


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def _extract_opencode_calls(
    messages: list[dict[str, Any]],
    *,
    default_provider: str,
    default_model: str,
) -> tuple[str, list[NormalizedModelCall], str, str | None]:
    calls: list[NormalizedModelCall] = []
    final_texts: list[str] = []
    term_reason = "completed"
    term_error: str | None = None

    for item in messages:
        info = item.get("info") or {}
        if info.get("role") != "assistant":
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

        err = info.get("error")
        if isinstance(err, dict):
            err_name = str(err.get("name") or "Error")
            err_msg = str((err.get("data") or {}).get("message") or err.get("message") or err_name)
            term_error = f"{err_name}: {err_msg}"
            term_reason = "error"

        calls.append(
            NormalizedModelCall(
                provider=str(info.get("providerID") or default_provider),
                model=str(info.get("modelID") or default_model),
                input_messages=[],
                output_message={
                    "role": "assistant",
                    "content": "\n".join(texts),
                    **({"finish": info.get("finish")} if info.get("finish") else {}),
                },
                input_tokens=in_tok + cache_read + cache_write,
                output_tokens=out_tok + reasoning_tok,
                cached_input_tokens=cache_read,
                cache_write_input_tokens=cache_write,
                tool_calls=tools,
            )
        )

    return "\n".join(final_texts).strip(), calls, term_reason, term_error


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
        startup_timeout: float = 90.0,
        turn_timeout_seconds: float = 900.0,
    ) -> None:
        self.candidate_root = candidate_root
        self.mcp_url = mcp_url
        self.system_prompt = system_prompt
        self.model = model
        self.multiverse_root = multiverse_root
        self.startup_timeout = startup_timeout
        self.turn_timeout_seconds = turn_timeout_seconds

        self.port: int = 0
        self.session_id: str | None = None
        self._seen_message_count: int = 0
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._log_path: Path | None = None
        self._log_fh: Any = None
        self._proc: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _build_opencode_config(self) -> dict[str, Any]:
        caps = resolve_model_capabilities(self.model, self.multiverse_root)
        provider_id = self.model.provider
        bare_model = self.model.model_id
        api_key = provider_api_key(provider_id) or "beaker-proxy-placeholder"

        model_entry: dict[str, Any] = {
            "name": bare_model,
            "limit": {
                "context": caps.context_window,
                "output": caps.max_output_tokens,
            },
            "tool_call": True,
            "reasoning": True,
        }
        if is_gpt6_model(bare_model) and provider_id == "openai":
            model_entry["options"] = {"reasoningEffort": "high"}

        return {
            "$schema": "https://opencode.ai/config.json",
            "model": f"{provider_id}/{bare_model}",
            "permission": dict(_PERMISSION_DENY_ALL_BUILTINS),
            "provider": {
                provider_id: {
                    "options": {
                        "apiKey": api_key,
                        "timeout": 240_000,
                    },
                    "models": {
                        bare_model: model_entry,
                    },
                }
            },
            "mcp": {
                "multiverse": {
                    "type": "remote",
                    "url": self.mcp_url,
                    "enabled": True,
                    "timeout": 240_000,
                }
            },
        }

    async def start(self) -> None:
        self.port = _allocate_free_port()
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

        policy_text = "{}"
        if self.multiverse_root is not None:
            policy_file = self.multiverse_root / "docker/assets/fixtures/model-policy.json"
            if policy_file.is_file():
                policy_text = policy_file.read_text(encoding="utf-8")

        env = dict(os.environ)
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
                "MULTIVERSE_MODEL_POLICY": policy_text,
            }
        )
        bun = await prepare_opencode_checkout(self.candidate_root, run_dir=run_dir, env=env)
        env["PATH"] = os.pathsep.join((str(bun.parent), env.get("PATH", os.defpath)))

        entry = self.candidate_root / "packages/opencode/src/index.ts"
        if not entry.is_file():
            raise RuntimeError(f"OpenCode candidate entrypoint missing: {entry}")

        self._log_path = run_dir / "opencode.log"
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
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.turn_timeout_seconds, connect=10.0),
        )
        await self._wait_until_ready()
        resp = await self._client.post("/session", json={})
        resp.raise_for_status()
        self.session_id = str(resp.json()["id"])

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

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        del turn_index
        assert self._client is not None and self.session_id is not None
        try:
            resp = await self._client.post(
                f"/session/{self.session_id}/message",
                json={"parts": [{"type": "text", "text": user_message}]},
                timeout=self.turn_timeout_seconds,
            )
            resp.raise_for_status()
        except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as exc:
            tail = log_tail(self._log_path, max_bytes=1200) if self._log_path else ""
            raise RetryableCaseError(f"OpenCode server disconnected or timed out: {exc} | log={tail}") from exc
        except httpx.HTTPError as exc:
            low = str(exc).lower()
            if any(m in low for m in _TRANSIENT_MARKERS):
                raise RetryableCaseError(f"OpenCode transient HTTP error: {exc}") from exc
            raise RuntimeError(f"OpenCode HTTP error: {exc}") from exc

        msg_resp = await self._client.get(f"/session/{self.session_id}/message", timeout=30.0)
        msg_resp.raise_for_status()
        all_msgs = msg_resp.json()
        if not isinstance(all_msgs, list):
            all_msgs = []
        new_msgs = all_msgs[self._seen_message_count :]
        self._seen_message_count = len(all_msgs)

        response_text, model_calls, term_reason, term_error = _extract_opencode_calls(
            new_msgs,
            default_provider=self.model.provider,
            default_model=self.model.model_id,
        )
        if term_error:
            low = term_error.lower()
            if any(m in low for m in _TRANSIENT_MARKERS):
                raise RetryableCaseError(f"OpenCode transient provider failure: {term_error[:800]}")
            if any(m in low for m in _SCOREABLE_MARKERS):
                term_reason = "context_window"

        return TurnOutcome(
            response_text=response_text,
            model_calls=model_calls,
            termination_reason=term_reason,
            termination_error=term_error,
        )

    async def close(self) -> None:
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
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            finally:
                self._temp_dir = None
