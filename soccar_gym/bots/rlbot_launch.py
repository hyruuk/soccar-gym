"""The programs of hosted bots: started as RLBot starts them, and stopped.

RLBot starts a bot's program with the run command of its ``bot.toml``, through the system's
shell, in the bot's folder, and tells it where the server is and who it is in two environment
variables, ``RLBOT_SERVER_PORT`` and ``RLBOT_AGENT_ID``. :class:`BotPrograms` does the same
for the programs of one match, with two differences. A program gets a small environment, not
this process's: the few variables a program needs to run, and none of the tokens and keys a
shell's environment can hold. And each program is the head of a process group of its own, so
that stopping it stops what it started too.

These programs are other people's: a bot runs with the user's rights, and a small
environment does not confine it.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

#: The variables of this process's environment that a program is started with.
PASSED_ON_VARIABLES = (
    "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR", "TEMP", "TMP",
    # Windows does not run a program without these.
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "USERNAME", "USERPROFILE",
    "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
#: How much of a program's output a failure quotes (characters).
QUOTED_OUTPUT = 2000


class BotFailure(RuntimeError):
    """A hosted program did not do its part: it did not start or come, left, sent what is not
    RLBot's protocol, or did not answer in time."""


@dataclass(frozen=True)
class HostedBot:
    """A bot's program, as RLBot's match configuration describes the bot of a car.

    :ivar agent_id: what the program announces itself by when it connects; RLBot pairs a
        program with its cars by it.
    :ivar name: the car's name in the match.
    :ivar hivemind: whether one program drives every car of a team that has this agent id.
    :ivar root_dir: the folder the program runs in.
    :ivar run_command: the command that starts it, a line for the system's shell.
    :ivar environment: the environment variables it is started with, on top of the few every
        program gets.
    """

    agent_id: str
    name: str
    hivemind: bool = False
    root_dir: str = ""
    run_command: str = ""
    environment: Mapping[str, str] = field(default_factory=dict)


def with_arguments(run_command: str, arguments: Sequence[str]) -> str:
    """``run_command`` with ``arguments`` after it, each quoted for the system's shell."""
    if not arguments:
        return run_command
    quoted = subprocess.list2cmdline(arguments) if os.name == "nt" else shlex.join(arguments)
    return f"{run_command} {quoted}"


class BotPrograms:
    """The running programs of one match's hosted bots.

    :param bots: the bot of each program to start; a hivemind's program is given once.
    :param port: the port RLBot's server, the host, listens on.
    :param folder: a folder for the run: each program's output goes to a file of it, and on
        Linux and a Mac a subfolder of it is the programs' home.
    :raises BotFailure: a bot has no run command, or its program cannot be started.
    :ivar outputs: the file each program's output goes to, in ``bots``' order.
    """

    def __init__(self, bots: Sequence[HostedBot], port: int, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._bots = tuple(bots)
        self._processes: list[subprocess.Popen] = []
        self.outputs: list[Path] = []
        try:
            for number, bot in enumerate(self._bots):
                if not bot.run_command:
                    raise BotFailure(f"{bot.agent_id} has no run command for this platform")
                output = folder / f"program{number}.txt"
                self.outputs.append(output)
                with open(output, "wb") as file:
                    self._processes.append(self._start(bot, port, folder, file))
        except BaseException:
            self.stop(0.0)
            raise

    def __enter__(self) -> BotPrograms:
        return self

    def __exit__(self, *exception) -> None:
        self.stop()

    @staticmethod
    def _start(bot: HostedBot, port: int, folder: Path, output) -> subprocess.Popen:
        environment = {name: os.environ[name] for name in PASSED_ON_VARIABLES
                       if name in os.environ}
        if os.name != "nt":
            home = folder / "home"
            home.mkdir(exist_ok=True)
            environment["HOME"] = str(home)
        environment.update(bot.environment)
        environment.update(RLBOT_SERVER_IP="127.0.0.1", RLBOT_SERVER_PORT=str(port),
                           RLBOT_AGENT_ID=bot.agent_id,
                           # A Python bot writes no bytecode into its folder.
                           PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        shared = {"cwd": bot.root_dir or None, "env": environment,
                  "stdin": subprocess.DEVNULL, "stdout": output, "stderr": subprocess.STDOUT}
        try:
            if os.name == "nt":
                return subprocess.Popen(bot.run_command, shell=True, **shared,
                                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            return subprocess.Popen(["/bin/sh", "-c", bot.run_command], **shared,
                                    start_new_session=True)
        except OSError as error:
            raise BotFailure(f"{bot.agent_id} cannot be started in "
                             f"{bot.root_dir or 'this folder'}: {error}") from error

    def raise_if_exited(self) -> None:
        """:raises BotFailure: a program has ended."""
        for bot, process in zip(self._bots, self._processes):
            if process.poll() is not None:
                raise BotFailure(f"the program of {bot.agent_id} ended with exit code "
                                 f"{process.returncode}")

    def quoted_outputs(self) -> str:
        """The end of what each program has written so far, for a failure's message."""
        quotes = []
        for bot, output in zip(self._bots, self.outputs):
            text = output.read_text(encoding="utf-8", errors="replace").strip()
            quotes.append(f"The program of {bot.agent_id} wrote nothing." if not text else
                          f"The output of the program of {bot.agent_id} ends:\n"
                          f"{text[-QUOTED_OUTPUT:]}")
        return "\n".join(quotes)

    def stop(self, grace_seconds: float = 3.0) -> None:
        """End every program and whatever it started: each has ``grace_seconds`` to end by
        itself, as it does once the server has disconnected it; it is then told to end, where
        the system has a signal for that, and killed two seconds later."""
        self._wait(grace_seconds)
        if os.name != "nt":
            for process in self._processes:
                _end_group(process, force=False)
            self._wait(2.0)
        for process in self._processes:
            _end_group(process, force=True)
            process.wait()

    def _wait(self, seconds: float) -> None:
        """Wait until every program has ended, ``seconds`` at most."""
        deadline = time.monotonic() + seconds
        for process in self._processes:
            try:
                process.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass

    def left_running(self) -> list[int]:
        """The ids of the programs' process groups that still have a process (Linux, Mac), or
        of the programs still running (Windows)."""
        return [process.pid for process in self._processes if _group_lives(process)]


def _end_group(process: subprocess.Popen, force: bool) -> None:
    """Tell a program's process group to end, or kill it. A program that has ended can have
    left processes of its own behind: the group is told all the same."""
    if os.name == "nt":
        if process.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                           capture_output=True, check=False)
        return
    try:
        os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass                                            # Nothing of it is left.


def _group_lives(process: subprocess.Popen) -> bool:
    if os.name == "nt" or process.poll() is None:
        return process.poll() is None
    if sys.platform.startswith("linux"):
        # Not by a signal to the group: a killed process counts until it is collected.
        return any(_in_group(entry, process.pid) for entry in Path("/proc").iterdir()
                   if entry.name.isdigit())
    # Elsewhere a signal to the group is the only way to ask, and a killed process counts
    # until the system has collected it: that is left five seconds to happen. Until then the
    # signal is taken, or, on a Mac, refused as not permitted: neither says a process lives.
    deadline = time.monotonic() + 5.0
    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        if time.monotonic() >= deadline:
            return True
        time.sleep(0.02)


def _in_group(process_folder: Path, group: int) -> bool:
    """Whether a live process, by its folder in /proc, is of the process group ``group``."""
    try:
        fields = (process_folder / "stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return False
    return fields[0] != "Z" and int(fields[2]) == group
