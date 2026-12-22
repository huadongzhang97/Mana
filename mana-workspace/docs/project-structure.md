# Mana Workspace directory

| Directory | Responsibility |
|---|---|
| `platform/` | Web application, launcher, model library and workspace workers |
| `agent/` | Personal agents, tools, policies and task execution |
| `evaluation/` | Evaluation protocols and scoring |
| `configs/` | Workspace and agent profiles |
| `scripts/` | Application packaging and development tools |
| `tests/` | Application tests and integration with Mana Engine |

The `mana` package uses the separately installed `mana-engine` distribution.
Mana Engine supplies `mana_engine`, its native sources, executable builders and inference
defaults. The workspace can be installed from a wheel without a Mana Engine checkout.
See [installation](build.md) for both workflows.

Set `MANA_RUNTIME_ROOT` for Mana data and `MANA_MODEL_ROOTS` for the workspace
model search paths. The source checkout also reads `.mana-local.json` with
optional `runtime_root` and `model_roots` keys. Mana Engine separately accepts
`MANA_ENGINE_RUNTIME_ROOT` for native builds and `MANA_ENGINE_MODEL_ROOTS` for model discovery.
Relative model roots resolve against the respective runtime directory.
