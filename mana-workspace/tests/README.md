# Workspace tests

From `mana-workspace/`, install the development dependencies described in
[CONTRIBUTING.md](../CONTRIBUTING.md). Use `python -m unittest discover -s tests -v`.
For browser tests install Chromium with `python -m playwright install chromium`
on Linux or use Microsoft Edge on Windows. The workspace workflow includes
the platform, model library and agent harness tests.
