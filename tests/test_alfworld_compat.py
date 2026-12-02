"""Checks src.prompt against the installed ALFWorld grammar. Skipped if alfworld is absent.

Needs only the pip package (the grammar ships inside it), not `alfworld-download`.
"""
import re
from pathlib import Path

import pytest

alfworld = pytest.importorskip("alfworld")

from src.prompt import COMMANDS  # noqa: E402


def _help_commands():
    grammar = (Path(alfworld.__file__).parent / "data" / "alfred.twl2").read_text()
    m = re.search(r"Available commands:(.*?)\"", grammar, re.S)
    assert m, "help text not found in alfred.twl2"
    block = m.group(1).encode().decode("unicode_escape")
    return {line.split(":")[0].strip() for line in block.splitlines() if ":" in line}


def test_prompt_commands_exist_in_alfworld():
    help_cmds = _help_commands()
    for cmd, _ in COMMANDS:
        assert cmd in help_cmds, f"{cmd!r} is not an ALFWorld command in this version"


def test_only_slice_left_out():
    ours = {c for c, _ in COMMANDS}
    assert _help_commands() - ours == {"slice (object) with (object)"}
