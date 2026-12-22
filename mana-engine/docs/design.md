# Embedding Mana Engine

Use `mana_engine.inspect_weights(path)` for a weight summary and
`mana_engine.with_engine(spec, handler)` for a managed session. Both return
the result directly. The session closes on normal return and on an exception.
Keep streaming callbacks inside the handler. A service can reuse the session
for many requests by running its request loop there.

## Integration surfaces

| Module | Use |
|---|---|
| `mana_engine.api` | Resolve specs, inspect GGUF shards, query capabilities, count prompts and stream replies |
| `mana_engine.protocols` | Look up supported message and tool protocols |
| `mana_engine.layout` | Resolve installed assets, model paths and writable runtime data |
| `mana_engine.dependencies` | Discover, install and verify the components for a model |
| `mana_engine.release` | Select validated workers and extension files for a packaged runtime |

A service that needs a chat subclass can pass `chat_class` to
`mana_engine.api.with_engine`. Import `ChatEngine` from the same module. Inspect
`mana_engine.api.__all__` for the complete list of integration symbols.
Optional adapters load when requested.

## Where to change the engine

The `sdk/` directory supplies the installed `mana_engine` package. The checkout's
`mana_engine.py` loads the same SDK. Session dispatch lives in `serving/`,
model formats and tokenizers in `adapters/`, memory and storage policies
in `core/`, and execution backends in `backends/`. The `native/` tree
contains the C++ and CUDA workers, `scripts/` their build and verification
tools. `reference/` provides a small executor for development.

Model weights stay in the selected model directory. Writable builds, the
managed Python environment and prepared-import bindings live in the runtime
directory. Use separate runtime directories for different operating systems
or binary versions. After an upgrade, recheck the worker receipts with
`mana-engine doctor`.
