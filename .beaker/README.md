# OpenCode — MultiVerse (`v1.1.0`) Beaker Integration

Optimizes `packages/opencode/src` (based on MultiVerse's pinned `v1.14.48` + 11 runtime patches) on [MultiVerse](https://multiverse-benchmark.com/) (`v1.1.0`) using the shared [`rilixai/beaker-multiverse`](https://github.com/rilixai/beaker-multiverse) core.

## Local Setup & Smoke

```bash
UV_PROJECT_ENVIRONMENT=.beaker/.venv uv sync --python 3.12 --group dev
.beaker/.venv/bin/beaker run smoke --strict --integration-id opencode-multiverse --agent opencode-multiverse --dataset <dataset@revision>
```

## Model Switching

All three models default to `openai:gpt-6-luna` and can be changed in the Beaker UI / launch config with zero code changes:
- **Agent rollout model**: `runtime.model` or `extra.agent_model`
- **Verifier (`scorer_model`)**: `scorer_model`
- **User simulator (`MT` / `MTIF`)**: `extra.user_simulator_model`
