import subprocess
import os
import tempfile
import json
from typing import Optional
import shlex
from rich.prompt import Confirm
from rich.json import JSON
from .log_console import log_console

def _run_editor(path: str) -> None:
    # VISUAL > EDITOR > fallback
    editor = (
        os.environ.get("VISUAL")
        or os.environ.get("EDITOR")
        or "vi"
    )

    # $EDITOR might be "vim -u NONE" etc.
    cmd = shlex.split(editor) + [path]

    # Attach editor I/O directly to the controlling terminal
    tty_fd = os.open("/dev/tty", os.O_RDWR)
    try:
        subprocess.run(
            cmd,
            check=True,
            stdin=tty_fd,
            stdout=tty_fd,
            stderr=tty_fd,
            # commented out b/c setting to False is a bit dubious here; 
            #   however, it would only matter if we had fd's besides 0/1/2
            #   in this program (sockets, pipes, files, etc.):
            # close_fds=False,
        )
    finally:
        os.close(tty_fd)

def _edit_json_str(json_str: str) -> Optional[str]:
    """
    Edits the given JSON string in a text editor.
    """
    updated_json_str: Optional[str] = None
    try:
        f = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
        f.write(json_str.encode())
        f.flush()
        _run_editor(f.name)
        with open(f.name, "r") as f:
            updated_json_str = f.read()
        if updated_json_str is None:
            log_console.log("Edit failed", style="red bold", end="\n\n")
            return None
        else:
            resp_obj = json.loads(updated_json_str)
            return json.dumps(resp_obj, indent=4)
    except Exception as e:
        log_console.log(f"Error: {e}", style="red bold", end="")
        return None
    finally:
        if f is not None:
            f.close()
        if os.path.exists(f.name):
            os.unlink(f.name)

def _has_terminal() -> bool:
    """True if there is a controlling terminal for the editor to run on."""
    try:
        os.close(os.open("/dev/tty", os.O_RDWR))
    except OSError:
        return False
    return True

def get_edited_response(resp_str: str, verbosity: int = 0) -> str:
    """Let the user revise the response in their editor.

    Without a controlling terminal (an agent, a script) nobody can edit or
    answer the retry prompt, so the response is returned unchanged.
    """
    if not _has_terminal():
        log_console.log("No terminal: response not edited", style="yellow")
        return resp_str

    s = resp_str
    while True:
        s = _edit_json_str(s)
        if s is None:
            again = Confirm.ask(
                "Try again?", 
                choices=["y", "N"], 
                default="n",
                show_choices=False,
                show_default=False,
                case_sensitive=False)
            if again:
                continue
            else:
                raise SystemExit(1)
        else:
            if verbosity >= 2:
                log_console.log(f"post-edit response going to stdout:", style="bold", end="")
                log_console.log(JSON(s), highlight=True, end="\\n\\n")
            break
    return s
