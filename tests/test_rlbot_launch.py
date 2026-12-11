"""The programs of hosted bots: each started from its run command, through the system's shell,
with a small environment, and stopped with whatever it started."""

import json
import os
import sys
import time

import pytest

from soccar_gym.bots.rlbot_launch import BotFailure, BotPrograms, HostedBot, with_arguments

#: A program that says how it was started, and ends.
TELLS = """
import json, os, sys
print(json.dumps({"environment": dict(os.environ), "folder": os.getcwd(),
                  "arguments": sys.argv[1:]}))
"""
#: A program that starts another, which does not end when told to, says the other's process
#: id and waits.
STARTS_ANOTHER = """
import subprocess, sys, time
other = subprocess.Popen([sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"])
print(other.pid, flush=True)
time.sleep(600)
"""
#: A program that fails as a bot whose libraries are missing does.
FAILS = """
import sys
print("libtorch_cpu.so: cannot open shared object file")
sys.exit(3)
"""


def _bot(folder, program, arguments=(), **environment):
    """A bot whose program is the Python source ``program``, in the folder ``folder``."""
    folder.mkdir(exist_ok=True)
    (folder / "program.py").write_text(program)
    return HostedBot("test/program", "Program", root_dir=str(folder),
                     run_command=with_arguments(f'"{sys.executable}" program.py', arguments),
                     environment=environment)


def _told(programs):
    programs.stop()
    return json.loads(programs.outputs[0].read_text())


def test_a_program_runs_in_its_bots_folder_with_a_small_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "a secret")
    monkeypatch.setenv("LD_PRELOAD_NOT", "this shell's")
    bot = _bot(tmp_path / "bot", TELLS, BOT_VARIANT="standard")
    told = _told(BotPrograms([bot], 4321, tmp_path / "run"))
    environment = told["environment"]
    assert os.path.samefile(told["folder"], tmp_path / "bot") and told["arguments"] == []
    assert (environment["RLBOT_SERVER_PORT"], environment["RLBOT_AGENT_ID"]) == (
        "4321", "test/program")
    assert environment["BOT_VARIANT"] == "standard"
    assert environment["PATH"] == os.environ["PATH"]
    assert "GITHUB_TOKEN" not in environment and "LD_PRELOAD_NOT" not in environment
    if os.name != "nt":
        assert environment["HOME"] == str(tmp_path / "run" / "home")
        assert (tmp_path / "run" / "home").is_dir()


def test_arguments_follow_the_run_command_each_quoted_for_the_shell(tmp_path):
    arguments = ["--skill", "7", "--name", "Kilobyte[Gold I]", "a $HOME & b"]
    told = _told(BotPrograms([_bot(tmp_path / "bot", TELLS, arguments)], 1, tmp_path / "run"))
    assert told["arguments"] == arguments
    assert with_arguments("bin/bot", ()) == "bin/bot"


def test_stopping_ends_a_program_and_what_it_started(tmp_path):
    programs = BotPrograms([_bot(tmp_path / "bot", STARTS_ANOTHER)], 1, tmp_path / "run")
    deadline = time.monotonic() + 20
    while not programs.outputs[0].read_text().strip() and time.monotonic() < deadline:
        time.sleep(0.05)
    other = int(programs.outputs[0].read_text())
    assert programs.left_running() != []
    programs.raise_if_exited()                          # Nothing has ended.
    programs.stop(0.1)
    assert programs.left_running() == []
    with pytest.raises(BotFailure, match="the program of test/program ended"):
        programs.raise_if_exited()
    if os.name != "nt":
        while time.monotonic() < deadline:              # Until the system has collected it.
            try:
                os.kill(other, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"the process {other}, which the program started, still runs")


def test_a_program_that_has_ended_is_a_failure_and_its_output_can_be_quoted(tmp_path):
    with BotPrograms([_bot(tmp_path / "bot", FAILS), _bot(tmp_path / "quiet", "")], 1,
                     tmp_path / "run") as programs:
        deadline = time.monotonic() + 20
        with pytest.raises(BotFailure, match="the program of test/program ended with exit "
                                             "code 3"):
            while time.monotonic() < deadline:
                programs.raise_if_exited()
                time.sleep(0.05)
        programs.stop()
        assert programs.quoted_outputs() == (
            "The output of the program of test/program ends:\n"
            "libtorch_cpu.so: cannot open shared object file\n"
            "The program of test/program wrote nothing.")
    assert programs.left_running() == []


def test_a_bot_without_a_run_command_or_whose_folder_is_missing_is_refused(tmp_path):
    with pytest.raises(BotFailure, match="test/none has no run command for this platform"):
        BotPrograms([_bot(tmp_path / "bot", TELLS), HostedBot("test/none", "None")], 1,
                    tmp_path / "run")
    missing = HostedBot("test/missing", "Missing", root_dir=str(tmp_path / "missing"),
                        run_command="program")
    with pytest.raises(BotFailure, match="test/missing cannot be started in"):
        BotPrograms([missing], 1, tmp_path / "run")
