# Mana Engine development

Run `python -m pip install -e .` in a virtual environment. Start with
`python -m unittest tests.test_core tests.test_engine_boundary`. Keep the SDK,
adapters, native backends and examples independent of application packages.
See [the build guide](docs/build.md) for CUDA and model-specific checks.
Run `python -m build` to generate a source archive and wheel. Keep weights,
builds, local configuration and credentials outside version control.
