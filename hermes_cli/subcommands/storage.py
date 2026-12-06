"""``hermes storage`` subcommand parser."""

from __future__ import annotations

from typing import Callable


def build_storage_parser(subparsers, *, cmd_storage: Callable) -> None:
    """Attach ``storage gc`` to ``subparsers``."""
    storage_parser = subparsers.add_parser(
        "storage", help="Free this profile's temporary file copies (gateway stopped)",
        description="Storage maintenance for one Hermes home.")
    actions = storage_parser.add_subparsers(dest="storage_action")
    actions.add_parser(
        "gc", help="Delete old inbound staging files, settled retained inputs and idle scratch",
        description="While this home's gateway is stopped: delete cache/documents staging files older "
            "than an hour, settled native inputs past their 24 h, and cache/scratch entries idle for an "
            "hour. Prints one JSON line. Exit 3 when the gateway is running.")
    storage_parser.set_defaults(func=cmd_storage)
