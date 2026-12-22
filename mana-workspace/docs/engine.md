# Mana Engine and Mana

Mana Engine runs local models. Mana adds chat, agent tools, a model library and workflows.
From `mana-workspace/`, run `.\install.ps1` on Windows or
`bash install.sh` on Linux. The installer resolves the matching Mana Engine
from the adjacent `../mana-engine` folder, an explicit `--engine PATH`, or the
package index. For details, see the [build guide](build.md).

The workspace can install the native model backend on demand. Use
`mana setup --check --model qwen4` to inspect the build environment.
For independent CLI or Python use, run the installer in `mana-engine/`.
Both applications can share a runtime directory on the same OS.

For a local installation check, run `python -m pip show mana-engine mana-workspace`
and `mana doctor --model qwen4` after building the Qwen4 worker.
