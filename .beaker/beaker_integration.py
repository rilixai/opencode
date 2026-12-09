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

from pathlib import Path

from beaker import CaseResult, Integration, JsonValue, RolloutRuntime, repository

from beaker_multiverse import (
    MultiVerseCaseInput,
    MultiVerseServerHandle,
    MultiVerseSetup,
    extract_task_date,
    resolve_rollout_model,
    run_multiverse_episode,
    score_multiverse_case,
)
from beaker_multiverse.conversation import build_multiverse_prompts

from opencode_runner import OpenCodeCandidateSession


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    task = MultiVerseCaseInput.model_validate(case_input)
    extra = getattr(runtime, "config", None) or {}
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
    run_setup=MultiVerseSetup,
    run_case=run_case,
    score_case=score_multiverse_case,
)
