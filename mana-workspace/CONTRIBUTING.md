# Mana development

Run these commands from `mana-workspace/` in a fresh virtual environment.

```sh
python -m pip install -e ../mana-engine -e ".[platform,agent]"
python -m unittest discover -s tests -v
python -m build
```

Change workspace, agent and evaluation features here. Put inference backends,
adapters and native builders in Mana Engine. Keep the dependency one-way. Test both
wheels together before a release.

Keep weights, environments, experiment data, credentials and local settings
outside version control.
