"""The menus, driven as the play window drives them: no window here."""

import numpy as np
import pytest

from soccar_gym.bots import store
from soccar_gym.bots.registry import default_spec
from soccar_gym.controls import Button, InputMode
from soccar_gym.lan.protocol import Announcement, RoomStatus, Setup
from soccar_gym.menu import (Command, Menu, MenuPainter, Request, ServerFinder,
                                pause_screen, start_menu)
from soccar_gym.settings import PlaySettings


#: Where this computer keeps fetched bots, read before a test's own store takes its place.
REAL_STORE = store.store_path()


class FakeFinder(ServerFinder):
    def __init__(self, servers=(), answers=None):
        super().__init__(find=lambda **_: [])
        self._servers, self.answers, self.scanning = list(servers), dict(answers or {}), None

    def scan(self, on):
        self.scanning = on

    def lookup(self, address):
        pass

    def answer(self, address):
        return self.answers.get(address)


@pytest.fixture
def saved():
    return []


def make_menu(saved, settings=PlaySettings(), finder=None):
    menu = Menu(settings, saved.append, finder or FakeFinder())
    menu.push(start_menu(menu))
    return menu


def choose(menu, label):
    """Select the row whose label starts with ``label`` and accept it."""
    rows = menu.view().rows
    index = next(i for i, row in enumerate(rows) if row.label.startswith(label))
    menu.select(index)
    return menu.command(Command.ACCEPT)


def value(menu, label):
    return next(row.value for row in menu.view().rows if row.label.startswith(label))


def test_the_start_menu_offers_play_training_host_join_settings_and_quit(saved):
    labels = [row.label for row in make_menu(saved).view().rows]
    assert labels == ["Play against bots", "Training", "Host a LAN match", "Join a LAN match",
                      "Settings", "Quit"]


def test_quit_asks_to_quit(saved):
    assert choose(make_menu(saved), "Quit").kind == "quit"


def test_the_selection_skips_lines_that_only_say_something_and_wraps(saved):
    menu = make_menu(saved)
    menu.command(Command.UP)
    assert menu.view().selected == 5
    menu.command(Command.DOWN)
    assert menu.view().selected == 0


def test_a_match_against_bots_takes_the_team_size_and_length_chosen_and_saves_them(saved):
    menu = make_menu(saved)
    choose(menu, "Play against bots")
    menu.command(Command.RIGHT)  # 2v2
    menu.command(Command.DOWN)
    menu.command(Command.LEFT)  # 3:00
    assert (value(menu, "Team size"), value(menu, "Match length")) == ("2v2", "3:00")
    assert choose(menu, "Start") == Request("solo", 2, 180.0, bots=(
        ("orange1", "chaser"), ("orange2", "chaser"), ("blue2", "chaser")))
    assert (saved[-1].team_size, saved[-1].seconds) == (2, 180.0)


def adjust(menu, label, command):
    """Select the row whose label starts with ``label`` and press left or right on it."""
    rows = menu.view().rows
    menu.select(next(i for i, row in enumerate(rows) if row.label.startswith(label)))
    menu.command(command)


def bot_rows(menu):
    """The labels of the rows that choose a car's bot."""
    return [row.label for row in menu.view().rows
            if row.selectable and row.label.endswith(" bot")]


def test_a_computer_without_rlbots_package_is_told_how_to_get_kilobyte(saved, monkeypatch):
    # As on a Mac, where the package that hosts RLBot's programs has no wheel.
    monkeypatch.setattr("soccar_gym.menu.importlib.util.find_spec", lambda name: None)
    menu = make_menu(saved)
    choose(menu, "Play against bots")
    assert [row.label for row in menu.view().rows if not row.selectable] == [
        "soccar-bots fetch kilobyte adds Kilobyte, a trained bot"]
    assert bot_rows(menu) == ["orange1 bot"] and value(menu, "orange1 bot") == "chaser"
    adjust(menu, "orange1 bot", Command.RIGHT)
    adjust(menu, "orange1 bot", Command.RIGHT)
    assert value(menu, "orange1 bot") == "chaser"         # The chaser and Beast, no other.


def test_each_car_a_bot_drives_has_its_own_bot_which_is_saved(saved):
    menu = make_menu(saved)
    choose(menu, "Play against bots")
    labels = [row.label for row in menu.view().rows]
    assert labels[:3] == ["Team size", "Match length", "orange1 bot"]
    assert labels[-2:] == ["Start", "Back"] and value(menu, "orange1 bot") == "chaser"
    adjust(menu, "orange1 bot", Command.RIGHT)
    assert value(menu, "orange1 bot") == "beast" and saved[-1].bots == {"orange1": "beast"}
    assert choose(menu, "Start") == Request("solo", 1, 300.0, bots=(("orange1", "beast"),))
    adjust(menu, "Team size", Command.RIGHT)
    assert bot_rows(menu) == [
        "orange1 bot", "orange2 bot", "blue2 bot"]
    adjust(menu, "blue2 bot", Command.RIGHT)
    adjust(menu, "orange1 bot", Command.LEFT)             # Back to the chaser: nothing to keep.
    assert saved[-1].bots == {"blue2": "beast"}
    assert choose(menu, "Start") == Request("solo", 2, 300.0, bots=(
        ("orange1", "chaser"), ("orange2", "chaser"), ("blue2", "beast")))
    adjust(menu, "Team size", Command.LEFT)               # A 1v1 has no blue2.
    assert choose(menu, "Start") == Request("solo", 1, 300.0, bots=(("orange1", "chaser"),))
    assert saved[-1].bots == {"blue2": "beast"}           # It is kept for the next 2v2.


def test_the_fetched_packs_bots_are_offered_and_kilobyte_at_a_skill(saved):
    pytest.importorskip("rlbot_flatbuffers")
    menu = make_menu(saved)
    choose(menu, "Play against bots")
    lines = [row.label for row in menu.view().rows if not row.selectable]
    assert lines == ["soccar-bots fetch adds the RLBot community's bots"]
    pack = store.pack_path(store.store_path(), store.pinned_release())
    for folder, agent_id, name in (("Nexto", "rlgym/nexto", "Nexto"),
                                   ("Kilobyte", store.KILOBYTE, "Kilobyte[Champ I]"),
                                   ("Elsewhere", "ann/elsewhere", "Not for this platform")):
        (pack / folder).mkdir(parents=True)
        command = ("" if folder == "Elsewhere"
                   else "run_command = 'bot'\nrun_command_linux = 'bot'\n")
        (pack / folder / "bot.toml").write_text(
            f"[settings]\nagent_id = '{agent_id}'\nname = '{name}'\n{command}")
    menu = make_menu(saved)
    choose(menu, "Play against bots")
    assert all(row.selectable for row in menu.view().rows)
    # The pack's Kilobyte is a program; the one a car has for want of a choice runs inside
    # the match, and needs its weights, which this pack of two bot.toml files does not hold.
    program = f"rlbot:{store.KILOBYTE}"
    assert default_spec() == "chaser"
    offered = []
    for _ in range(5):
        offered.append(value(menu, "orange1 bot"))
        adjust(menu, "orange1 bot", Command.RIGHT)
    assert offered == ["chaser", "beast", "Kilobyte (RLBot program)", "Nexto", "chaser"]
    adjust(menu, "orange1 bot", Command.RIGHT)            # From beast, where that left it.
    assert value(menu, "orange1 bot") == "Kilobyte (RLBot program)"
    assert value(menu, "orange1 skill") == "7: Gold I"    # Not at its full strength.
    assert saved[-1].bots == {"orange1": f"{program}?skill=7"}
    for _ in range(15):
        adjust(menu, "orange1 skill", Command.RIGHT)
    assert value(menu, "orange1 skill") == "22: full strength"
    adjust(menu, "orange1 skill", Command.LEFT)
    assert value(menu, "orange1 skill") == "21: Grand Champion III"
    adjust(menu, "orange1 skill", Command.RIGHT)
    adjust(menu, "orange1 skill", Command.RIGHT)
    assert value(menu, "orange1 skill") == "1: Bronze I"
    assert saved[-1].bots == {"orange1": f"{program}?skill=1"}
    assert choose(menu, "Start") == Request(
        "solo", 1, 300.0, bots=(("orange1", f"{program}?skill=1"),))
    adjust(menu, "orange1 bot", Command.RIGHT)
    assert value(menu, "orange1 bot") == "Nexto"
    assert saved[-1].bots == {"orange1": "rlbot:rlgym/nexto"}
    assert "orange1 skill" not in [row.label for row in menu.view().rows]


def test_where_kilobytes_weights_are_it_is_the_bot_of_a_car_without_a_choice(saved, tmp_path):
    weights = store.find_kilobyte_weights(REAL_STORE)
    if weights is None:
        pytest.skip("Kilobyte's weights are not on this computer: soccar-bots fetch kilobyte")
    menu = make_menu(saved)
    choose(menu, "Play against bots")
    assert value(menu, "orange1 bot") == "chaser"
    store.fetch_kilobyte(store.store_path(),
                         [weights / "POLICY.lt", weights / "SHARED_HEAD.lt"],
                         report=lambda line: None)
    menu = make_menu(saved)
    choose(menu, "Play against bots")
    assert value(menu, "orange1 bot") == "Kilobyte"
    assert value(menu, "orange1 skill") == "7: Gold I"
    assert choose(menu, "Start") == Request("solo", 1, 300.0,
                                            bots=(("orange1", "kilobyte?skill=7"),))
    offered = [value(menu, "orange1 bot")]
    for _ in range(2):
        adjust(menu, "orange1 bot", Command.RIGHT)
        offered.append(value(menu, "orange1 bot"))
    assert offered == ["Kilobyte", "chaser", "beast"] and saved[-1].bots == {"orange1": "beast"}
    adjust(menu, "orange1 bot", Command.LEFT)             # The chaser is a choice here.
    assert saved[-1].bots == {"orange1": "chaser"}
    adjust(menu, "orange1 bot", Command.LEFT)
    assert saved[-1].bots == {}                           # Kilobyte at 7 is the default.
    adjust(menu, "orange1 skill", Command.RIGHT)
    assert saved[-1].bots == {"orange1": "kilobyte?skill=8"}
    assert choose(menu, "Start") == Request("solo", 1, 300.0,
                                            bots=(("orange1", "kilobyte?skill=8"),))


def test_a_bot_the_settings_file_names_is_kept_as_written(saved):
    written = PlaySettings(bots={"orange1": "file:/bots/mine/bot.toml",
                                 "orange2": f"rlbot:{store.KILOBYTE}?skill=many"})
    menu = make_menu(saved, written)
    choose(menu, "Play against bots")
    assert value(menu, "orange1 bot") == "file:/bots/mine/bot.toml"
    assert choose(menu, "Start") == Request(
        "solo", 1, 300.0, bots=(("orange1", "file:/bots/mine/bot.toml"),))
    adjust(menu, "orange1 bot", Command.RIGHT)            # On to the chaser, the first.
    assert value(menu, "orange1 bot") == "chaser" and "orange1" not in saved[-1].bots


def test_hosting_takes_the_players_and_the_hosts_car(saved):
    menu = make_menu(saved)
    choose(menu, "Host a LAN match")
    assert value(menu, "Players") == "2: blue1, orange1"
    index = next(i for i, row in enumerate(menu.view().rows) if row.label == "Your car")
    menu.select(index)
    menu.command(Command.RIGHT)
    assert choose(menu, "Start hosting") == Request("host", 1, 300.0,
                                                    seats=("blue1", "orange1"), seat="orange1")
    assert not bot_rows(menu)


def test_hosting_offers_a_bot_for_each_car_no_player_has_among_those_a_server_plays(saved):
    kept = {"blue2": "rlbot:rlgym/nexto", "orange2": "beast"}
    menu = make_menu(saved, PlaySettings(team_size=2, bots=kept))
    choose(menu, "Host a LAN match")
    labels = [row.label for row in menu.view().rows]
    assert labels == ["Team size", "Match length", "Players", "Your car", "orange2 bot",
                      "blue2 bot", "Start hosting", "Back"]
    # A hosted bot kept for a car gives way to the default here, and stays kept.
    assert (value(menu, "orange2 bot"), value(menu, "blue2 bot")) == ("beast", "chaser")
    assert choose(menu, "Start hosting") == Request(
        "host", 2, 300.0, seats=("blue1", "orange1"), seat="blue1",
        bots=(("orange2", "beast"), ("blue2", "chaser")))
    assert saved == []
    offered = []
    for _ in range(3):
        adjust(menu, "blue2 bot", Command.RIGHT)
        offered.append(value(menu, "blue2 bot"))
    assert offered == ["beast", "chaser", "beast"]        # None of RLBot's programs.
    assert saved[-1].bots == {"blue2": "beast", "orange2": "beast"}
    adjust(menu, "Players", Command.LEFT)                 # One player: orange1 is a bot's too.
    assert bot_rows(menu) == [
        "orange1 bot", "orange2 bot", "blue2 bot"]
    assert choose(menu, "Start hosting") == Request(
        "host", 2, 300.0, seats=("blue1",), seat="blue1",
        bots=(("orange1", "chaser"), ("orange2", "beast"), ("blue2", "beast")))
    for _ in range(3):
        adjust(menu, "Players", Command.RIGHT)            # Four players: no bot.
    assert value(menu, "Players").startswith("4:")
    assert choose(menu, "Start hosting") == Request(
        "host", 2, 300.0, seats=("blue1", "orange1", "blue2", "orange2"), seat="blue1")


def test_joining_a_room_offers_its_free_seats():
    room = Announcement("hostbox", 47800, 1, RoomStatus.LOBBY,
                        Setup(1, ("blue1", "orange1"), 300.0), {"blue1": "hostbox"},
                        address="192.168.4.100")
    finder = FakeFinder([room])
    menu = make_menu([], finder=finder)
    choose(menu, "Join a LAN match")
    assert finder.scanning is True
    assert menu.view().rows[0].label == ("hostbox (192.168.4.100:47800): 1v1, 5:00, "
                                         "1 free seat")
    menu.command(Command.ACCEPT)
    assert [row.label for row in menu.view().rows] == ["Drive orange1", "Back"]
    assert menu.command(Command.ACCEPT) == Request(
        "join", 1, 300.0, "192.168.4.100:47800", ("blue1", "orange1"), "orange1")
    menu.command(Command.BACK)
    menu.command(Command.BACK)
    assert finder.scanning is False


def test_joining_an_empty_room_sets_up_its_match():
    room = Announcement("hostbox", 47800, 1, RoomStatus.LOBBY, None, {}, address="10.0.0.2")
    menu = make_menu([], finder=FakeFinder([room]))
    choose(menu, "Join a LAN match")
    menu.command(Command.ACCEPT)
    assert menu.view().title == "SET UP THE MATCH"
    assert choose(menu, "Join") == Request("join", 1, 300.0, "10.0.0.2:47800",
                                           ("blue1", "orange1"), "blue1")


def test_an_address_typed_is_looked_up_then_joined():
    room = Announcement("far", 47800, 1, RoomStatus.LOBBY, Setup(1, ("blue1",), 60.0), {},
                        address="10.1.1.1")
    finder = FakeFinder()
    menu = make_menu([], finder=finder)
    choose(menu, "Join a LAN match")
    choose(menu, "Enter an address")
    menu.type("10.1.1.1")
    menu.command(Command.CLEAR)
    menu.type("1")
    assert "10.1.1.1_" in menu.view().prompt
    menu.command(Command.ACCEPT)
    assert menu.view().rows[0].label == "Asking 10.1.1.1…"
    finder.answers["10.1.1.1"] = room
    menu.tick()
    assert menu.view().title == "CHOOSE YOUR CAR"


def test_a_failed_lookup_says_why():
    finder = FakeFinder(answers={"nowhere": "no answer from nowhere:47800"})
    menu = make_menu([], finder=finder)
    choose(menu, "Join a LAN match")
    choose(menu, "Enter an address")
    menu.type("nowhere")
    menu.command(Command.ACCEPT)
    menu.tick()
    assert menu.view().rows[0].label == "no answer from nowhere:47800"


def test_camera_settings_change_by_steps_within_their_range(saved):
    menu = make_menu(saved)
    choose(menu, "Settings")
    choose(menu, "Camera")
    for _ in range(3):
        menu.command(Command.RIGHT)  # field of view, at most 110
    menu.command(Command.LEFT)
    assert saved[-1].camera.field_of_view == 109
    assert value(menu, "Field of view") == "109°"


def test_the_controller_screen_switches_the_input_mode(saved):
    menu = make_menu(saved)
    choose(menu, "Settings")
    choose(menu, "Controller")
    menu.command(Command.RIGHT)
    assert saved[-1].input_mode is InputMode.DIGITAL


def test_display_settings_switch_fullscreen_and_resolution(saved):
    menu = make_menu(saved)
    choose(menu, "Settings")
    choose(menu, "Display")
    menu.command(Command.ACCEPT)
    menu.command(Command.DOWN)
    menu.command(Command.RIGHT)
    assert not saved[-1].fullscreen and saved[-1].resolution == (1280, 720)


def test_a_button_is_bound_to_what_is_pressed_next_and_cleared(saved):
    menu = make_menu(saved)
    choose(menu, "Settings")
    choose(menu, "Controls")
    choose(menu, "Air roll left")
    assert menu.capturing is Button.AIR_ROLL_LEFT and "Air roll left" in menu.view().prompt
    menu.command(Command.ACCEPT)  # ignored while waiting for an input
    menu.bind("pad:leftshoulder")
    assert menu.capturing is None
    assert saved[-1].bindings[Button.AIR_ROLL_LEFT] == ("pad:leftshoulder", "key:q")
    assert value(menu, "Air roll left") == "Q\tPad LB"
    menu.command(Command.CLEAR)
    assert saved[-1].bindings[Button.AIR_ROLL_LEFT] == ("pad:leftshoulder",)


def test_esc_cancels_a_binding(saved):
    menu = make_menu(saved)
    choose(menu, "Settings")
    choose(menu, "Controls")
    choose(menu, "Jump")
    menu.command(Command.BACK)
    assert menu.capturing is None and not saved and menu.view().title == "CONTROLS"


def test_reset_asks_twice(saved):
    settings = PlaySettings(fullscreen=False, team_size=3)
    menu = make_menu(saved, settings)
    choose(menu, "Settings")
    choose(menu, "Reset")
    assert not saved
    choose(menu, "Press again")
    assert saved[-1].fullscreen and saved[-1].team_size == 3


def test_esc_goes_back_a_screen_and_stays_on_the_first(saved):
    menu = make_menu(saved)
    choose(menu, "Settings")
    choose(menu, "Camera")
    menu.command(Command.BACK)
    assert menu.view().title == "SETTINGS"
    menu.command(Command.BACK)
    menu.command(Command.BACK)
    assert menu.view().title == "SOCCAR-GYM"


def test_the_pause_menu_resumes_on_esc_and_offers_the_hosts_commands():
    resumed, left = [], []
    menu = Menu(PlaySettings(), lambda settings: None, FakeFinder())
    menu.push(pause_screen(menu, lambda: resumed.append(1), lambda: left.append(1),
                           lambda: [], paused_game=True))
    menu.bottom_back = lambda: resumed.append(1)
    assert [row.label for row in menu.view().rows] == ["Resume", "Leave the match", "Quit"]
    menu.command(Command.BACK)
    assert resumed == [1]
    assert choose(menu, "Quit").kind == "quit"


def test_the_painter_paints_a_frame_and_finds_rows_under_the_mouse():
    menu = make_menu([])
    painter = MenuPainter(640, 360)
    surface = painter.paint(menu.view())
    assert surface.get_size() == (640, 360)
    assert painter.row_at(painter.row_rects[3].center) == 3
    over = painter.paint(menu.view(), background=np.zeros((360, 640, 3), np.uint8))
    assert over.get_size() == (640, 360)


def test_the_selection_stays_on_its_row_when_servers_appear_above_it():
    finder = FakeFinder()
    menu = make_menu([], finder=finder)
    choose(menu, "Join a LAN match")
    assert menu.view().rows[menu.view().selected].label == "Enter an address"
    finder._servers = [Announcement("a", 47800, 1, RoomStatus.LOBBY, None, {}, address="10.0.0.1"),
                       Announcement("b", 47800, 1, RoomStatus.LOBBY, None, {}, address="10.0.0.2")]
    assert menu.view().rows[menu.view().selected].label == "Enter an address"
