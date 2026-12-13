"""Training in the play window: the menu's screens, the flags, the progress kept, and a run
played in a window that no screen shows."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

from soccar_gym.menu import Command, Menu, ServerFinder, start_menu
from soccar_gym.play import main, parser
from soccar_gym.scenarios.files import find, user_folder
from soccar_gym.scenarios.program import Attempt, Program, Run
from soccar_gym.scenarios.progress import Progress, progress_path
from soccar_gym.settings import PlaySettings

PACK, _ = find("basics")


def make_menu(progress=None):
    menu = Menu(PlaySettings(), lambda settings: None, ServerFinder(find=lambda **_: []),
                progress=progress)
    menu.push(start_menu(menu))
    return menu


def choose(menu, label):
    rows = menu.view().rows
    menu.select(next(i for i, row in enumerate(rows) if row.label.startswith(label)))
    return menu.command(Command.ACCEPT)


def adjust(menu, label, step=Command.RIGHT):
    rows = menu.view().rows
    menu.select(next(i for i, row in enumerate(rows) if row.label.startswith(label)))
    menu.command(step)


def value(menu, label):
    return next(row.value for row in menu.view().rows if row.label.startswith(label))


def test_training_lists_the_packs_and_a_pack_its_scenarios():
    menu = make_menu()
    choose(menu, "Training")
    assert [(row.label, row.value) for row in menu.view().rows] == [
        ("Tutorial", "0/17 passed"), ("Basics", "0/10 passed"), ("Mechanics", "0/10 passed"),
        ("Aerial shots", "0/8 passed"), ("Free play", ""),
        ("Back", "")]
    choose(menu, "Basics")
    labels = [row.label for row in menu.view().rows]
    assert labels[:5] == ["Play them all", "After a fail", "Passes for each", "Rounds", "Shuffle"]
    assert labels[5] == "Or start at one of them:"
    assert labels[6:] == [scenario.title for scenario in PACK.scenarios] + ["Back"]
    assert menu.view().subtitle == PACK.description


def test_the_tutorial_comes_first_and_holds_its_two_sequences():
    progress = Progress(None)
    progress.add("tutorial-controls", Attempt("drive", "passed", 2.9, "gates"))
    progress.add("tutorial-rules", Attempt("score", "failed", 10.0, "time"))
    menu = make_menu(progress)
    choose(menu, "Training")
    assert value(menu, "Tutorial") == "1/17 passed"
    choose(menu, "Tutorial")
    assert menu.view().title == "TUTORIAL"
    assert [(row.label, row.value) for row in menu.view().rows] == [
        ("Controls", "1/10 passed"), ("Rules", "0/7 passed"), ("Back", "")]
    choose(menu, "Rules")
    labels = [row.label for row in menu.view().rows]
    assert labels[5:] == ["Or start at one of them:", "Score", "Defend", "Kickoff", "The walls",
                          "Boost pads", "Demolition", "The clock", "Back"]
    request = choose(menu, "Play them all")
    assert (request.kind, request.scenario, request.team_size) == ("scenarios",
                                                                   "tutorial-rules", 1)
    assert choose(menu, "Demolition").program.scenarios == ("demolition", "overtime")


def test_playing_a_pack_asks_for_its_scenarios_with_the_program_chosen():
    menu = make_menu()
    choose(menu, "Training")
    choose(menu, "Basics")
    request = choose(menu, "Play them all")
    assert (request.kind, request.scenario, request.team_size) == ("scenarios", "basics", 1)
    assert request.program == Program() and not request.resume
    adjust(menu, "After a fail")
    adjust(menu, "Passes for each")
    adjust(menu, "Rounds", Command.LEFT)
    adjust(menu, "Shuffle")
    assert [value(menu, label) for label in ("After a fail", "Passes", "Rounds", "Shuffle")] == [
        "The next one", "2", "Without end", "On"]
    assert choose(menu, "Play them all").program == Program(
        passes=2, on_fail="next", rounds=None, shuffle=True)


def test_choosing_a_scenario_plays_the_pack_from_it_on():
    menu = make_menu()
    choose(menu, "Training")
    choose(menu, "Basics")
    request = choose(menu, "Touch in the air")
    assert request.program.scenarios == ("touch-in-the-air", "aerial-shot", "save")


def test_a_pack_of_the_players_is_played_from_its_file_and_a_broken_one_says_why():
    user_folder().mkdir(parents=True)
    (user_folder() / "mine.toml").write_text(
        '[pack]\ntitle = "Mine"\n[[scenario]]\nname = "one"\ntime_limit = false\n'
        "[scenario.cars.blue1]\nposition = [0, 0, 17]\n")
    (user_folder() / "broken.toml").write_text("[[scenario]]\n")
    menu = make_menu()
    choose(menu, "Training")
    rows = menu.view().rows
    assert [row.label for row in rows if row.selectable] == [
        "Tutorial", "Basics", "Mechanics", "Aerial shots", "Free play", "Mine", "Back"]
    broken, = [row for row in rows if not row.selectable]
    assert broken.label == "broken.toml: scenario number 1: it has no name"
    choose(menu, "Mine")
    assert choose(menu, "Play").scenario == "mine"


def test_a_collection_is_a_screen_of_its_own_whose_packs_are_picked_by_tag():
    folder = user_folder() / "community-packs"
    folder.mkdir(parents=True)
    pack = ('[pack]\ntitle = "{}"\ntags = [{}]\n[[scenario]]\nname = "shot-01"\n'
            'passes = ["goal"]\n[scenario.cars.blue1]\nposition = [0, 0, 17]\n')
    (folder / "b.toml").write_text(pack.format("Saves", '"Goalie", "Saves"'))
    (folder / "a.toml").write_text(pack.format("wall shots", '"Striker"'))
    (folder / "c.toml").write_text(pack.format("Aerials", '"Striker", "Aerials"'))
    two = pack.format("Two", '"Striker"') + pack[pack.index("[[scenario]]"):].replace(
        "shot-01", "shot-02").replace("passes", 'demo = { driver = "beast" }\npasses')
    (user_folder() / "two.toml").write_text(two)
    (folder / "broken.toml").write_text("[[scenario]]\n")
    progress = Progress(None)
    progress.add("c", Attempt("shot-01", "passed", 2.5, "goal"))
    menu = make_menu(progress)
    choose(menu, "Training")
    assert [(row.label, row.value) for row in menu.view().rows][5:] == [
        ("Two", "0/2 passed"), ("Community packs", "4 packs"), ("Back", "")]
    # In a pack of which only some scenarios have an example, a row says so.
    choose(menu, "Two")
    assert [(row.label, row.value) for row in menu.view().rows][-3:-1] == [
        ("shot-01", "not played yet"), ("shot-02", "has an example   ·   not played yet")]
    choose(menu, "Back")
    choose(menu, "Community packs")
    assert menu.view().title == "COMMUNITY PACKS"
    # By title; a file that makes no pack is not listed.
    assert [(row.label, row.value) for row in menu.view().rows] == [
        ("Show", "All (3)"), ("Aerials", "1/1 passed"), ("Saves", "0/1 passed"),
        ("wall shots", "0/1 passed"), ("Back", "")]
    adjust(menu, "Show")
    assert [row.label for row in menu.view().rows] == ["Show", "Aerials", "wall shots", "Back"]
    assert value(menu, "Show") == "Striker (2)"
    adjust(menu, "Show", Command.LEFT)
    adjust(menu, "Show", Command.LEFT)
    assert value(menu, "Show") == "Saves (1)"
    choose(menu, "Saves")
    assert menu.view().title == "SAVES"
    assert value(menu, "shot-01") == "not played yet"
    request = choose(menu, "Play")
    assert find(request.scenario)[0].path == folder / "b.toml"


def test_the_menu_shows_what_was_passed_and_offers_to_go_on_with_a_run():
    progress = Progress(None)
    run = Run(Program(), PACK)
    run.record("passed", 1.95, "goal")
    run.record("failed", 8.0, "time")
    for attempt in run.results:
        progress.add("basics", attempt)
    progress.keep_run(run)
    menu = make_menu(progress)
    choose(menu, "Training")
    assert value(menu, "Basics") == "1/10 passed"
    choose(menu, "Basics")
    assert value(menu, "Open goal") == "passed in 1.95 s"
    assert value(menu, "Rolling ball") == "not passed yet"
    assert value(menu, "Slalom") == "not played yet"
    request = choose(menu, "Go on where you left")
    assert request.resume and request.scenario == "basics"


def test_progress_is_kept_in_a_file_beside_the_settings(tmp_path):
    path = tmp_path / "soccar-gym" / "progress.json"
    progress = Progress(path)
    assert progress.of("basics", "jump") == {"attempts": 0, "passes": 0, "best_seconds": None}
    for seconds, outcome in ((4.0, "passed"), (6.0, "failed"), (2.5, "passed")):
        progress.add("basics", Attempt("jump", outcome, seconds))
    run = Run(Program(passes=2), PACK)
    run.record("passed", 1.0)
    progress.keep_run(run)
    progress.save()
    kept = Progress(path)
    assert kept.of("basics", "jump") == {"attempts": 3, "passes": 2, "best_seconds": 2.5}
    again = Run.resume(kept.run_state("basics"), PACK)
    assert (again.passes, again.results) == (1, run.results)
    run.step(len(PACK.scenarios))
    kept.keep_run(run)
    assert kept.run_state("basics") is None
    assert progress_path().name == "progress.json"


def test_a_progress_file_that_cannot_be_read_counts_as_none(tmp_path):
    path = tmp_path / "progress.json"
    path.write_text('{"scenarios": {"basics": {"jump": {"attempts": "many"}}}}')
    assert Progress(path).of("basics", "jump")["attempts"] == 0
    path.write_text("not json")
    progress = Progress(path)
    progress.add("basics", Attempt("jump", "passed", 3.0))
    progress.save()
    assert json.loads(path.read_text())["scenarios"]["basics"]["jump"]["passes"] == 1


def test_the_training_flags_have_their_defaults():
    flags = parser().parse_args(["--scenario", "basics/jump"])
    assert (flags.scenario, flags.passes, flags.attempts, flags.on_fail, flags.rounds) == (
        "basics/jump", 1, None, "retry", 1)
    assert not (flags.loop or flags.shuffle or flags.resume or flags.list_scenarios)
    assert flags.attempt_start is None and flags.results is None


@pytest.mark.parametrize("argv, problem", [
    (["--scenario", "no-such-pack"], "no pack 'no-such-pack'"),
    (["--scenario", "basics/no-such"], "has no scenario 'no-such'"),
    (["--scenario", "basics", "--passes", "0"], "passes 0"),
    (["--scenario", "basics", "--passes", "3", "--attempts", "2"], "fewer than its passes"),
    (["--scenario", "basics", "--join"], "not with --join"),
    (["--scenario", "basics", "--loop", "--rounds", "2"], "not allowed with"),
    (["--scenario", "basics", "--on-fail", "stop"], "invalid choice"),
])
def test_training_flags_that_make_no_run_stop_the_window_before_it_opens(argv, problem, capsys):
    with pytest.raises(SystemExit):
        main(argv)
    assert problem in capsys.readouterr().err


def test_list_scenarios_prints_every_pack_and_scenario(capsys):
    main(["--list-scenarios"])
    printed = capsys.readouterr().out
    assert printed.startswith("tutorial-controls: Controls. Tutorial, part 1")
    # An input a lesson names in braces is printed by its own name.
    assert "  tutorial-controls/boost: Hold the boost button until you see the two trails\n" \
        in printed
    assert printed.index("tutorial-rules: ") < printed.index("basics: Basics. ")
    assert "  basics/save: Keep the ball out of your goal\n" in printed
    assert "free-play/free-play" in printed


_WINDOW = textwrap.dedent("""
    import json, os, sys
    os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
    import pygame
    from soccar_gym import play
    from soccar_gym.settings import PlaySettings

    arguments = play.parser().parse_args(sys.argv[2:])
    settings = play.apply_flags(PlaySettings(fullscreen=False), arguments)
    file = None if arguments.experiment else __import__("pathlib").Path(sys.argv[1])
    try:
        window = play.PlayWindow(settings, arguments, file, arguments.experiment)
    except (pygame.error, RuntimeError) as error:
        print(json.dumps({"skip": str(error)}))
        raise SystemExit
    held, told = set(), {}
    pygame.key.get_pressed = lambda: type("Keys", (), {"__getitem__": lambda _, k: k in held})()
    pygame.mouse.get_pressed = lambda *_: ("boost" in held, False, False)
    play.BETWEEN_ATTEMPTS_SECONDS = play.DEMO_LEAD_SECONDS = 0.0

    def frames(count):
        for _ in range(count):
            for event in pygame.event.get():
                if window._handle(event):
                    return
            window._frame()
            if window._done:
                return

    def press(key):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode=""))
        frames(2)

    def scenario():
        return window._env.sample()["scenario"]

    pack, _ = play.find(arguments.scenario)
    program = play.Program(passes=arguments.passes, on_fail=arguments.on_fail)
    try:
        window.start(play.Request("scenarios", 1, scenario=arguments.scenario,
                                  program=program, resume=arguments.resume))
    except RuntimeError as error:           # No OpenGL here to draw the frames with.
        print(json.dumps({"skip": str(error)}))
        raise SystemExit
    frames(20)
    told["waits"] = (scenario(), window._env.sample()["phase"])
    told["footer"] = window._footer()
    press(pygame.K_h)
    told["demo"] = (window._footer(), window._env.sample()["phase"], window._demo)
    frames(200)
    told["after_demo"] = (scenario(), window._env.sample()["phase"], len(window._run.results),
                          not window._demo)
    held.update({pygame.K_w, "boost"})
    frames(200)
    held.clear()
    told["after_a_pass"] = (scenario(), window._env.sample()["phase"])
    told["results"] = [[a.scenario, a.outcome] for a in window._run.results]
    press(pygame.K_n)
    told["after_n"] = scenario()
    press(pygame.K_p)
    told["after_p"] = scenario()
    held.add(pygame.K_w)
    frames(5)
    told["live"] = (window._env.sample()["phase"], window._footer())
    press(pygame.K_r)
    held.clear()
    frames(2)
    told["after_r"] = (scenario(), window._env.sample()["phase"])
    press(pygame.K_x)
    told["any_key"] = window._env.sample()["phase"]
    press(pygame.K_r)
    told["r_after_any_key"] = window._env.sample()["phase"]

    def push(button):
        pygame.event.post(pygame.event.Event(pygame.CONTROLLERBUTTONDOWN, button=button))
        frames(2)

    def footer_with_a_controller():
        window._controller = object()
        try:
            return window._footer()
        finally:
            window._controller = None

    told["pad_footer"] = footer_with_a_controller()
    held.add(pygame.K_w)
    frames(5)
    live = window._env.sample()["phase"]
    push(pygame.CONTROLLER_BUTTON_DPAD_DOWN)
    held.clear()
    frames(2)
    told["after_down"] = (live, scenario(), window._env.sample()["phase"])
    push(pygame.CONTROLLER_BUTTON_DPAD_UP)
    told["after_up"] = (footer_with_a_controller(), window._demo)
    push(pygame.CONTROLLER_BUTTON_DPAD_DOWN)
    told["down_in_the_example"] = (window._demo, window._env.sample()["phase"])
    escape = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode="")
    told["esc_quits"] = window._handle(escape)
    if window._pause is not None:
        told["paused"] = [row.label for row in window._pause.view().rows]
        next(row for row in window._pause.view().rows if row.label == "Show example").accept()
        frames(3)
        told["from_the_menu"] = (window._pause is None, window._demo,
                                 window._env.sample()["phase"])
        window._handle(escape)
        told["paused_in_the_example"] = [row.label for row in window._pause.view().rows]
        next(row for row in window._pause.view().rows
             if row.label == "Back to my attempt").accept()
        frames(2)
        told["back"] = (scenario(), window._env.sample()["phase"], not window._demo)
    for _ in range(len(pack.scenarios)):
        if window._env is not None and not window._done:
            press(pygame.K_n)
    told["done"] = window._done
    if window._env is None:
        told["summary"] = [[row.label, row.value] for row in window.menu.view().rows]
    print(json.dumps(told))
    window.close()
""")


def window_run(tmp_path, *flags):
    settings = tmp_path / "soccar-gym" / "settings.toml"
    run = subprocess.run([sys.executable, "-c", _WINDOW, str(settings), "--windowed", "--window",
                          "320x180", *flags], capture_output=True, text=True,
                         env={**os.environ, "XDG_CONFIG_HOME": str(tmp_path),
                              # No controller of this computer's: one that is plugged in, with
                              # a button held, would play in the test's window.
                              "SDL_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT": "0x0000/0x0000"})
    assert run.returncode == 0, run.stderr[-3000:]
    told = json.loads(run.stdout.strip().splitlines()[-1])
    if "skip" in told:
        pytest.skip(told["skip"])
    return told


def test_the_window_plays_a_run_and_its_keys_start_over_and_step(tmp_path):
    told = window_run(tmp_path, "--scenario", "basics")
    assert told["waits"] == ["basics/open-goal", "countdown"]
    assert told["footer"] == "1 of 10   ·   R again   ·   N next   ·   P previous   ·   H example" \
                              "   ·   Esc menu"
    # H plays the demonstration, which counts for nothing; then the attempt waits again.
    assert told["demo"] == ["Example   ·   H again   ·   R your turn", "play", True]
    assert told["after_demo"] == ["basics/open-goal", "countdown", 0, True]
    assert told["after_a_pass"] == ["basics/rolling-ball", "countdown"]
    assert told["results"] == [["open-goal", "passed"]]
    assert (told["after_n"], told["after_p"]) == ("basics/slalom", "basics/rolling-ball")
    assert told["live"] == ["play", ""]
    assert told["after_r"] == ["basics/rolling-ball", "countdown"]
    # Any key starts an attempt that waits, one that is not the car's too; R is training's.
    assert (told["any_key"], told["r_after_any_key"]) == ("play", "countdown")
    # A controller: the D-pad's down starts the attempt over, its up shows the example, and
    # with one plugged in the footer names its buttons.
    assert told["pad_footer"] == "2 of 10   ·   D-pad down again   ·   right next   ·   left " \
                                 "previous   ·   up example   ·   Start menu"
    assert told["after_down"] == ["play", "basics/rolling-ball", "countdown"]
    assert told["after_up"] == ["Example   ·   D-pad up again   ·   down your turn", True]
    assert told["down_in_the_example"] == [False, "countdown"]
    assert told["paused"] == ["Resume", "Show example", "Leave training", "Quit"]
    # From the pause menu the example plays, the menu gone; paused again, the way back is there.
    assert told["from_the_menu"] == [True, True, "play"]
    assert told["paused_in_the_example"] == ["Resume", "Show example", "Back to my attempt",
                                             "Leave training", "Quit"]
    assert told["back"] == ["basics/rolling-ball", "countdown", True]
    assert not told["done"] and not told["esc_quits"]
    assert told["summary"] == [["Open goal", "1 of 1 passed   ·   best 1.95 s"], ["Back", ""]]
    kept = Progress(tmp_path / "soccar-gym" / "progress.json")
    assert kept.of("basics", "open-goal")["passes"] == 1 and kept.run_state("basics") is None


def test_in_an_experiment_the_keys_do_nothing_and_the_window_closes_at_the_end(tmp_path):
    results = tmp_path / "out" / "run.json"
    told = window_run(tmp_path, "--scenario", "basics/open-goal", "--experiment",
                      "--results", str(results))
    assert told["waits"] == ["basics/open-goal", "countdown"] and told["footer"] == ""
    assert told["demo"] == ["", "countdown", False]
    assert told["done"] and told["esc_quits"] and told["results"] == [["open-goal", "passed"]]
    written = json.loads(results.read_text())
    assert written["run"]["results"][0][:2] == ["open-goal", "passed"]
    assert written["provenance"]["scenarios"]["pack"] == "basics"
    assert not (tmp_path / "soccar-gym" / "progress.json").exists()
