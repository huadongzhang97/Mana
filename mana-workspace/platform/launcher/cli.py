"""Mana workspace commands. Model execution belongs to Mana Engine."""
import argparse
import sys


def build_parser():
    from mana.agent import cli as agent
    from mana.evaluation import cli as evaluation
    from mana.serving import service

    parser = argparse.ArgumentParser(prog="mana", description="Local workspace and agents")
    commands = parser.add_subparsers(dest="group", required=True)
    commands.add_parser("platform", help="start the workspace")
    for name, summary, module in (
        ("agent", "run and manage local tasks", agent),
        ("eval", "plan, run and compare evaluations", evaluation),
    ):
        group = commands.add_parser(name, help=summary)
        group.set_defaults(handler=module.run_command)
        module.add_commands(group.add_subparsers(dest="command", required=True))
    service.add_commands(commands)
    commands.add_parser("setup", help="install or reuse local inference components")
    commands.add_parser("doctor", help="check local inference components")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["platform"]:
        from mana.platform.cli import main as launch
        return launch(argv[1:])
    if argv and argv[0] in ("setup", "doctor"):
        from mana_engine.dependencies import main as configure
        return configure(argv, prog="mana")

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, RuntimeError, OSError, MemoryError) as exc:
        parser.exit(1, f"mana: {exc}\n")
