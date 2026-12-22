# Contributing to Mana

Use a fresh virtual environment for each component. Start with the
[engine guide](mana-engine/CONTRIBUTING.md) or the
[workspace guide](mana-workspace/CONTRIBUTING.md).

Keep the engine usable without workspace dependencies. Test changes to
the Python API in both components. The workflows build wheels from this
checkout and run their command-line checks outside the source tree.

Keep local settings, credentials, weights and generated binaries out of Git.
