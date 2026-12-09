# OpenCode — MultiVerse (`v1.1.0`) Beaker Integration

Optimizes `packages/opencode/src` (based on MultiVerse's pinned `v1.14.48` + 11 runtime patches) on [MultiVerse](https://multiverse-benchmark.com/) (`v1.1.0`) using the shared [`rilixai/beaker-multiverse`](https://github.com/rilixai/beaker-multiverse) core.

## Local Setup & Smoke

```bash
UV_PROJECT_ENVIRONMENT=.beaker/.venv uv sync --python 3.12 --group dev
.beaker/.venv/bin/beaker run smoke --strict --integration-id opencode-multiverse --agent opencode-multiverse --dataset <dataset@revision>
```

## Model Defaults & Switching

- **Agent rollout model**: defaults to `openai:gpt-6-luna` (`runtime.model` or `config_defaults.extra.agent_model`); supports OpenAI (`@ai-sdk/openai`), Anthropic (`@ai-sdk/anthropic`), Google (`@ai-sdk/google`), and OpenRouter (`@openrouter/ai-sdk-provider`) with provider-native reasoning and proxy-compatible native endpoints.
- **User simulator (`MT` / `MTIF`)**: defaults to `google:gemini-3.6-flash` (`config_defaults.extra.user_simulator_model`).
- **Verifier (`scorer_model`)**: pinned to `google:gemini-3.1-pro-preview` in `.beaker/beaker.yaml` (`integrations.opencode-multiverse.scorer_model`).

## Optimization Guardrails

Pass `.beaker/OPTIMIZATION_INSTRUCTIONS.md` on every optimization run (`--instructions-file .beaker/OPTIMIZATION_INSTRUCTIONS.md` or paste into the Beaker Web UI **Experiment instructions** box) to enforce generalizable harness improvements and forbid MultiVerse-specific hardcoding or evaluation-seam edits.
