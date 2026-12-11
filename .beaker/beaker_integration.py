"""Optimize OpenCode against MultiVerse v1.1.0 on Beaker.

Optimization invariants and anti-hardcoding guardrails (also enforced via
`.beaker/OPTIMIZATION_INSTRUCTIONS.md`):
- Only generalizable OpenCode harness improvements are permitted (system prompts,
  tool discovery/verification workflows, multi-turn clarification, context
  compaction, error recovery, and developer-instruction compliance).
- NEVER hardcode MultiVerse-specific mock service names, tool names, task IDs,
  dates/constants, or verifier rubric phrases (e.g. `shopster_*`, `gridwell_*`,
  `zira_*`, `slick_*`, `linkedup_*`, `docfluence_*`, `salespower_*`,
  `multiverse_*`) in prompts or source code.
- NEVER modify MultiVerse evaluation seams or runtime contracts:
  `MULTIVERSE_OPENCODE_TASK_DATE` (`packages/opencode/src/session/system.ts`),
  `MULTIVERSE_MODEL_POLICY` (`packages/opencode/src/provider/transform.ts`),
  MCP transport diagnostics (`packages/opencode/src/mcp/multiverse-transport-error.ts`),
  retry/raw-finish error accounting (`provider/provider.ts`, `provider/error.ts`,
  `session/processor.ts`, `session/retry.ts`), builtin tool permission denials,
  or any files under `.beaker/`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

from beaker import Case, CaseResult, Integration, JsonValue, RolloutRuntime, SetupRuntime, repository

from beaker_multiverse import (
    MultiVerseCaseInput,
    MultiVerseRow,
    MultiVerseServerHandle,
    MultiVerseSetup,
    extract_task_date,
    resolve_rollout_model,
    run_multiverse_episode,
    score_multiverse_case,
)
from beaker_multiverse.conversation import build_multiverse_prompts

from opencode_runner import OpenCodeCandidateSession

_RUN_CONFIG_INPUT_KEY = "_beaker_run_config"


def _load_beaker_yaml_extra() -> dict[str, Any]:
    """Read ``config_defaults.extra`` from ``.beaker/beaker.yaml`` for direct ``run_case`` callers."""
    yaml_path = Path(__file__).resolve().parent / "beaker.yaml"
    if not yaml_path.is_file():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(loaded, Mapping):
        return {}
    defaults = loaded.get("config_defaults")
    if not isinstance(defaults, Mapping):
        return {}
    extra = defaults.get("extra")
    return dict(extra) if isinstance(extra, Mapping) else {}


def _unpack_case_input_and_extra(
    case_input: JsonValue,
    runtime: RolloutRuntime,
) -> tuple[JsonValue, dict[str, Any]]:
    """Extract forwarded ``SetupRuntime.config`` from ``case_input`` without mutating it.

    Layers ``.beaker/beaker.yaml`` ``config_defaults.extra`` underneath ``SetupRuntime.config``
    so partial per-run ``--config '{"extra": ...}'`` overrides (e.g. ``verifier_votes``) do not
    accidentally wipe out ``agent_model`` or ``user_simulator_model``, while explicit keys in
    ``SetupRuntime.config`` (including ``None``) still win.
    """
    merged_extra = _load_beaker_yaml_extra()
    clean_input: JsonValue = case_input
    if isinstance(case_input, Mapping):
        copied = dict(case_input)
        if _RUN_CONFIG_INPUT_KEY in copied:
            raw_extra = copied.pop(_RUN_CONFIG_INPUT_KEY)
            clean_input = copied
            if isinstance(raw_extra, Mapping):
                merged_extra.update(raw_extra)
            return clean_input, merged_extra
    runtime_config = getattr(runtime, "config", None)
    if isinstance(runtime_config, Mapping) and runtime_config:
        merged_extra.update(runtime_config)
    return clean_input, merged_extra


class OpenCodeMultiVerseSetup(MultiVerseSetup):
    """Forward ``SetupRuntime.config`` (``config_defaults.extra``) into ``Case.input``.

    In ``beaker-sdk==0.6.8``, ``SetupRuntime.config`` is only available during controller
    setup (``prepare_run`` / ``load_cases``), whereas ``run_case`` runs in an isolated
    remote rollout worker receiving only ``Case.input`` and ``RolloutRuntime`` (which has
    no ``.config`` attribute). Embedding ``dict(runtime.config)`` under
    ``_RUN_CONFIG_INPUT_KEY`` carries ``agent_model``, ``user_simulator_model``, and
    ``verifier_votes`` reliably across the worker boundary.
    """

    async def load_cases(
        self, row: MultiVerseRow, *, runtime: SetupRuntime
    ) -> AsyncIterator[Case]:
        async for case in super().load_cases(row, runtime=runtime):
            if isinstance(case.input, Mapping):
                payload: dict[str, JsonValue] = dict(case.input)
                payload[_RUN_CONFIG_INPUT_KEY] = dict(runtime.config)
                yield Case(
                    id=case.id,
                    input=payload,
                    expected=case.expected,
                    files=case.files,
                    metadata=dict(case.metadata),
                )
            else:
                yield case


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    raw_input, extra = _unpack_case_input_and_extra(case_input, runtime)
    task = MultiVerseCaseInput.model_validate(raw_input)
    model = resolve_rollout_model(runtime.model, extra=extra)
    system_prompt, _ = build_multiverse_prompts(task, model_name=model.model_id)

    candidate_root = Path.cwd()
    async with MultiVerseServerHandle(task, action_model=model.canonical) as server:
        task_date = extract_task_date(task, multiverse_root=server.multiverse_root)
        session = OpenCodeCandidateSession(
            candidate_root=candidate_root,
            mcp_url=server.mcp_url,
            system_prompt=system_prompt,
            model=model,
            multiverse_root=server.multiverse_root,
            task_date=task_date,
        )
        try:
            await session.start()
            return await run_multiverse_episode(
                task=task,
                server=server,
                session=session,
                runtime=runtime,
                harness_name="opencode",
                extra=extra,
            )
        finally:
            await session.close()


integration = Integration(
    targets=repository(("packages/opencode/src",)),
    run_setup=OpenCodeMultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
