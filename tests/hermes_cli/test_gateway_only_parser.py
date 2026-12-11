"""`hermes gateway …` builds only the gateway group of the argparse tree.

The other groups import kanban, portal, agent.lsp, … at registration, which a long-running gateway
would keep in memory for nothing. Every gateway argv must parse exactly as the full tree parses it.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import main
from hermes_cli._parser import gateway_only_argv


def _parse(argv):
    parser, subparsers = main._build_cli_parser(gateway_only=gateway_only_argv(argv))
    return set(subparsers.choices), vars(main._parse_cli_args(parser, subparsers, argv))


@pytest.mark.parametrize("argv", [
    ["gateway", "run"],
    ["gateway", "run", "--replace"],
    ["gateway", "status"],
    ["--yolo", "gateway", "run"],
    ["--model", "some/model", "gateway", "run", "--replace"],
])
def test_gateway_argv_parses_as_the_full_tree_does(argv):
    commands, trimmed = _parse(argv)
    assert commands == {"chat", "gateway", "proxy"}  # the gateway group also owns `hermes proxy`

    parser, subparsers = main._build_cli_parser()  # the default: the full tree
    assert {"model", "kanban", "gateway"} <= set(subparsers.choices)
    assert vars(main._parse_cli_args(parser, subparsers, argv)) == trimmed


@pytest.mark.parametrize("argv", [["--help"], ["--help", "gateway"], ["model"], ["chat", "gateway"]])
def test_other_argv_keeps_every_subcommand(argv):
    assert not gateway_only_argv(argv)
    _parser, subparsers = main._build_cli_parser(gateway_only=gateway_only_argv(argv))
    assert {"model", "kanban", "sessions", "gateway", "plugins", "dashboard"} <= set(subparsers.choices)


def test_gateway_parser_leaves_the_other_groups_unimported():
    probe = (
        "import sys\n"
        "from hermes_cli._parser import gateway_only_argv\n"
        "from hermes_cli.main import _build_cli_parser\n"
        "_build_cli_parser(gateway_only=gateway_only_argv(['gateway', 'status']))\n"
        "print(sorted(m for m in ('hermes_cli.kanban', 'hermes_cli.portal_cli', 'agent.lsp.cli') if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120, check=True,
                         cwd=Path(__file__).resolve().parents[2])
    assert out.stdout.strip().splitlines()[-1] == "[]"
