# Mana Workspace

<img src="docs/brand/mana.png" width="88" height="88" alt="Mana">

English · [简体中文](README.zh-CN.md)

Mana Workspace is a personal AI workspace for Windows and Linux. Chat with a model,
give an agent access to a project folder, search your documents and run
workflows. [Mana Engine](docs/engine.md) handles local inference across SSD, RAM and GPU memory.

![Mana model library with available models and download options](docs/brand/library.png)

## Open the workspace

Run the installer from the `mana-workspace/` directory with 64-bit Python 3.9+,
pip and venv. It creates a virtual environment, installs Mana with its
platform and agent dependencies, and starts the local workspace.

| Platform | Install and start | Start later |
| --- | --- | --- |
| Windows PowerShell | `.\install.ps1` | `.\.venv-mana\Scripts\mana.exe platform` |
| Linux | `bash install.sh` | `.venv-mana/bin/mana platform` |

The installer uses the bundled `../mana-engine` sources. For a separate
installation, pass a trusted source directory or wheel with `--engine PATH`.
Use `--no-start` for installation only. On WSL under `/mnt/`, the default
environment is `~/.local/share/mana/.venv-mana`.

Open the local URL printed in the terminal. For local inference, install the
NVIDIA driver, CUDA Toolkit and C++ tools. Select a model in the library to
set up its Mana Engine backend, or add `--model qwen4` to the installer. Mana Engine selects
the GPU target and CPU instructions and reuses compatible builds. See
[local builds and prerequisites](docs/build.md). Model weights are separate.

1. Open **Settings → Model settings → Model folders** and add a directory.
2. In **Model library**, load a checkpoint or download a variant. See
   [models and memory settings](docs/models.md) for supported formats.
3. Ask a question in chat. For a first agent task, choose a workspace
   folder and ask for a summary of a file. Keep **Request approval** on
   for browser actions, desktop control and commands.

## External models

In a personal workspace on Windows or Linux, open **Settings → Model source → External API**.

1. Select OpenAI, Anthropic, Google Gemini, DeepSeek, OpenRouter, Qwen
   (international or China), Ollama or LM Studio. For a custom base URL,
   auto detection recognizes the Anthropic and Gemini API hosts and otherwise
   uses Chat Completions. Select the protocol explicitly for a proxy.
2. Enter a key if required. **Fetch models** queries the provider's catalog.
   Select a result or enter a model ID manually. Review the suggested context,
   tool and image support and reasoning levels. Unknown capabilities can be
   configured manually. Leave the levels unchecked to use the model default.
3. **Test connection** sends a short prompt without tools and may incur a
   charge. **Use external API** saves and selects the connection. Repeat with
   **New connection** to add another model. Switch models and reasoning levels
   side by side below the message. Changing models resets the level to the
   model default. If no levels are reported, use **Set reasoning levels manually**
   for a custom endpoint. Turn off streaming for endpoints that require JSON.

Models at the same endpoint and protocol share a key. Replacing it updates
all of them. Removing the last such connection removes the saved key. Windows
uses the current user's DPAPI and Linux restricts the credential file to mode
`0600`. Use HTTPS outside a trusted LAN.

Chat, knowledge retrieval and agent tasks send the selected provider the
conversation, retrieved passages and tool results used in each request.
Workspace tools require the built-in worker and explicit opt-in. Approved image
input has its own switch. Scheduled workflows keep their saved API connection even if you switch models or return to local chat. Removing that connection prevents those runs from sending requests. Local schedules use the loaded local model. Switching to a remote model keeps local weights
loaded until you choose **Unload** in the model library.

When you change to another API connection in a chat, choose **Share history** to include prior messages and text attachments, or **New chat** to start fresh. Enabled memory and app-level knowledge still apply. **Output limit** is remembered per model in this browser. When a reply reaches the limit, **Continue generating** sends a new request. The context check estimates input size including retrieval and tool definitions. Provider tokenization may differ.

## Workspace setup

On the computer running Mana, open **Settings → Workspace setup**. New users
can also start from **Check this PC and choose a model**. The hardware check
shows detected RAM, GPU memory, CPU instructions, CUDA and compiler tools.
The suggested variant is a starting point. Context length and other programs
affect memory use. Choose **Open model library** to review the selection
before downloading, or **External API** to use a hosted model.

| Optional tool | What to install |
| --- | --- |
| Knowledge bases | Select **Knowledge model → Install** for local multilingual search. You can also open setup from **Knowledge bases**. |
| Browser | Mana uses Edge when available on Windows. Otherwise select **Install** for Playwright Chromium. On minimal Linux distributions, install missing system libraries with `python -m playwright install-deps chromium` in the workspace environment. This may require administrator access. |
| OCR and vision | OCR creates a separate CPU environment of several GB. Vision reuses it and adds SmolVLM. Restart the workspace to activate these tools in the default personal profile. |

The source scripts and installed commands use the same data folder by default.
It is `%LOCALAPPDATA%\Mana` on Windows, `~/.local/share/Mana` on Linux and
`~/mana-linux` in WSL. To reuse an existing folder containing `.agent-models`,
set **MANA_RUNTIME_ROOT** to its absolute parent directory before launching
both commands. Setup writes diagnostics to `setup/install.log` there.
Workspaces with custom profiles retain their tool permissions.

In **Model library → Library tasks**, pause or cancel an active model or draft
download. Changes take effect at the next transfer checkpoint. Cancelling
keeps partial files so the same download can reuse them. On restart, unfinished
tasks appear as paused. Select **Resume** to continue each one. Interrupted
Prepare tasks restart the preparation workflow.

## Try a small agent task

Open a copy of the [calculator demo](examples/agent-demo/README.md) as the
agent workspace. Ask the agent to run the four tests, fix `mean` in
`calculator.py` and run the tests again. Review the patch and check that
empty input raises `ValueError`. The demo README includes the CLI command.

## Manage storage

Open **Model library → Storage** to inspect original weights, prepared copies, auxiliary models, unfinished downloads and disposable build objects. **Verify SHA256** checks original weights against saved download receipts. Imported files without a receipt have no recorded checksum. **Clean up** shows the exact directory and file list. Unload models and finish or cancel pending tasks first. Recreate a removed prepared copy with **Prepare**. A managed draft can be downloaded again from its main model. External files and shared driver caches remain under your control.

A corrupt temporary shard is fetched again once. Use **Retry** to resume a failed job without fetching verified shards again. Keep each checkpoint in its own folder. Deletion is blocked for ambiguous sets of shards.

## Community models

Open **Model library → Import a community model** in personal mode on Windows or Linux.

- **Add local folder** registers a checkpoint or a parent library in place. Keep each GGUF variant and all its shards in one directory. Safetensors requires `config.json`, `model.safetensors.index.json`, all indexed shards and the tokenizer files for the backend.
- For a public Hugging Face repository, enter `owner/model`, select **Find weights**, check the revision, variant, size and destination, then add it to the queue. Resume uses the same revision. Mana downloads weights and selected metadata, skips repository scripts and verifies weight SHA256 and headers before moving the checkpoint into the library.
- **Compatible architecture** means the local header checks passed. **Catalog download** also has matching download receipts from a built-in source. Neither label certifies output quality. For unsupported or incomplete entries check the shard set, encoding and [architecture list](../mana-engine/README.md#identify-a-checkpoint). Standalone adapters require merging first.

A renamed or fine-tuned model can use the same backend. Prepare and draft checks still apply. Matching a main model does not enable MTP, DSpark, DFlash or EAGLE3 automatically. DSpark requires a matching V4.1 revision. A changed vocabulary can make a draft incompatible.

## Prepare weights and add a draft

Under **Model library → Installed models**, select **Prepare** for a supported
Safetensors checkpoint. Choose a library folder with room for a second copy
and temporary files. Qwen requires a matching GGUF reference. DeepSeek V4
requires Mana Engine's DeepSeek converter environment (`MANA_ENGINE_CONVERTER_PYTHON`).
The library reports progress per stage and refreshes when the job finishes.

Drafts are optional downloads on **Model library → Installed**. Select the
matching draft, install any missing dependencies, then enable it in **Model
settings** and reload on a single GPU. Compatible variants share one draft.

| Draft | Compatible target |
| --- | --- |
| MTP | DeepSeek V4 Flash GGUF or prepared MXFP4, GLM 5.3 Flash GGUF, Qwen3.8 / Qwen4 and MiMo Flash RL GGUF |
| DSpark | DeepSeek V4.1 Flash 1214 and 1017 GGUF, each with its own Q8_0 draft |
| EAGLE3 | GPT-OSS 120B MXFP4 Safetensors |
| DFlash | MiniMax M2.7 compatible GGUF (UD-Q4_K_M, not IQ2_M). Input and output share 2,048 tokens. Prefix reuse is disabled. |

For **DeepSeek V4.1 Flash 1214**, choose a GGUF variant in **Model library → Download models**. No Prepare step is needed. For speculative decoding, select **Download DSpark** next to the installed 1214 model. Mana checks the draft against the target before enabling **Enable DSpark** in model settings. The 1017 draft cannot be used with 1214.

EAGLE3 and DFlash use Mana Engine's CUDA PyTorch runtime. Mana checks the draft
files and target before loading. To reuse downloaded files, put the MTP
GGUF or the matching EAGLE3 / DFlash `config.json` and `model.safetensors`
in `.drafts/<checkpoint>/<draft kind>/` under a library folder and refresh.

## Install with Python

The Python distribution is `mana-workspace`. Use `mana` for the command line
and `import mana` in Python. Version 0.1.0 depends on `mana-engine==0.1.0`.
Put both wheels in one directory and activate a fresh virtual environment.

```sh
python -m pip install ./mana_engine-0.1.0-py3-none-any.whl ./mana_workspace-0.1.0-py3-none-any.whl
mana platform
```

For a source install, see [installation and packaging](docs/build.md).
Use `mana setup --model qwen4` to build the local Qwen4 worker, followed
by `mana doctor --model qwen4`. Some original-weight paths require an additional Python environment.

| Goal | Entry point |
|---|---|
| Chat, knowledge bases, model API and workflows | [Workspace](docs/workspace.md) · `mana platform --help` |
| Run a task with tools | [Agent guide](docs/agent.md) · `mana agent run --help` |
| Check an evaluation plan | [Evaluation](docs/evaluation.md) · `mana eval plan --help` |
| Develop or package Mana | [Project layout](docs/project-structure.md) · [Contributing](CONTRIBUTING.md) |

Set `MANA_RUNTIME_ROOT` to choose the writable workspace directory and
`MANA_MODEL_ROOTS` for model search paths. Mana Engine uses `MANA_ENGINE_RUNTIME_ROOT`
for native artifacts. See [Apache-2.0](LICENSE) · [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md).
