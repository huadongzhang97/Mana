# Agent demo

This small project intentionally contains a bug in calculator.mean.
Its four tests specify the intended behavior, including ValueError for an empty input.

Run these commands in `mana-workspace/`.

~~~powershell
python -m mana agent run --workspace examples/agent-demo --task "Fix mean. Run unit-tests first, edit only calculator.py, then run the tests again." --verify unit-tests
~~~

The agent will edit this demo directory. Its changes, original file backups and tool
results are saved under the printed runs/agent directory.
