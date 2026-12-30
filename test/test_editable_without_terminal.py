"""
Tests for --editable with and without a controlling terminal.

Agents and scripts run without one, so the edit step has to be skipped
there rather than fail or wait on a prompt.
"""

import json
import os
import sys
from typing import Any, NoReturn

import pytest

from ai_git_messages import ai_git_messages
from ai_git_messages.util import editor

RESPONSE = json.dumps({"feat_or_fix": "fix", "branch_name": "b", "commit_message": "m"})


@pytest.fixture
def no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make opening /dev/tty fail the way it does without a controlling terminal."""
    real_open = os.open

    def fake_open(path: Any, *args: Any, **kwargs: Any) -> int:
        if path == "/dev/tty":
            raise OSError(6, "Device not configured", path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(editor.os, "open", fake_open)


def _must_not_be_called(*args: Any, **kwargs: Any) -> NoReturn:
    raise AssertionError("editor and retry prompt must not run without a terminal")


def test_response_unchanged_without_terminal(no_terminal: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The response comes back as generated; no editor, no retry prompt."""
    monkeypatch.setattr(editor.subprocess, "run", _must_not_be_called)
    monkeypatch.setattr(editor.Confirm, "ask", _must_not_be_called)

    assert editor.get_edited_response(RESPONSE) == RESPONSE


def test_main_emits_response_without_terminal(
    no_terminal: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ai-git-messages -b -e` prints the generated JSON and exits 0."""
    monkeypatch.setattr(sys, "argv", ["ai-git-messages", "-b", "-e"])
    monkeypatch.setattr(ai_git_messages, "run_model", lambda *args, **kwargs: RESPONSE)
    monkeypatch.setattr(editor.Confirm, "ask", _must_not_be_called)

    with pytest.raises(SystemExit) as exc_info:
        ai_git_messages.main()

    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == RESPONSE


def test_editor_still_runs_with_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a terminal, the user's edit is what gets returned."""
    edited = {"feat_or_fix": "feat", "branch_name": "edited", "commit_message": "edited"}

    def fake_editor(path: str) -> None:
        with open(path, "w") as f:
            json.dump(edited, f)

    monkeypatch.setattr(editor, "_has_terminal", lambda: True)
    monkeypatch.setattr(editor, "_run_editor", fake_editor)

    assert json.loads(editor.get_edited_response(RESPONSE)) == edited
