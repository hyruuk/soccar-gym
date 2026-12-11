"""A bot written on RLBot's own Python interface, for the tests of the host.

It runs as a program of its own, as RLBot's bots do: started with ``RLBOT_SERVER_PORT`` and
``RLBOT_AGENT_ID`` in its environment, it connects to whatever serves RLBot's protocol there.
It drives by a rule a test can check (:func:`controls_at`), and writes what it was told and
what it saw to the JSON file ``FIXTURE_REPORT`` names: once it is initialised, and again when
it retires. To the file ``FIXTURE_LIFE`` names it adds a line when it is initialised and one
when it retires, each with its process id.

``FIXTURE_MODE`` makes it misbehave, from the packet of a frame on: ``leaves:<frame>`` ends
the program, ``silent:<frame>`` stops answering, ``twice:<frame>`` answers that packet twice,
and ``configures:<frame>`` asks the server, once, to start another match. ``stalls:<n>`` takes
50 ms to answer every nth packet it gets.
``FIXTURE_PREDICTIONS=0`` makes it not ask for the ball's path, and ``FIXTURE_HIVEMIND=1``
makes it a hivemind: one program for every car of a team that it is given.
"""

import json
import os
import sys
import time

from rlbot import flat
from rlbot.managers import Bot, Hivemind


def controls_at(frame: int) -> flat.ControllerState:
    """The bot's controls for the packet of ``frame``: they change with every packet, and
    the wire's 32-bit floats hold them exactly."""
    return flat.ControllerState(throttle=1.0, steer=((frame // 2) % 17 - 8) / 8,
                                boost=frame % 8 < 4)


class FixtureBot(Bot):
    def __init__(self) -> None:
        super().__init__()
        mode, _, frame = os.environ.get("FIXTURE_MODE", "").partition(":")
        self._mode, self._mode_frame = mode, int(frame or 0)
        self._report = {"initialized": False, "packets": 0, "frames_went_back": False,
                        "phases": [], "player_counts": [], "packets_without_ball": 0,
                        "longest_path": 0, "paths_starting_at_the_packet": 0}
        self._last_frame = -1

    def initialize(self) -> None:
        config = self.match_config
        self._report.update(
            initialized=True, index=self.index, team=self.team, name=self.name,
            player_id=self.player_id, pads=len(self.field_info.boost_pads),
            goals=len(self.field_info.goals),
            players=[[player.variety.name, player.variety.agent_id, player.team,
                      player.player_id] for player in config.player_configurations],
            state_setting=config.enable_state_setting,
            rendering=str(config.enable_rendering))
        self._write_report()
        _live("start")

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        frame = packet.match_info.frame_num
        report = self._report
        report["packets"] += 1
        report["frames_went_back"] |= frame <= self._last_frame
        self._last_frame = frame
        phase = str(packet.match_info.match_phase)
        if phase not in report["phases"]:
            report["phases"].append(phase)
        if len(packet.players) not in report["player_counts"]:
            report["player_counts"].append(len(packet.players))
        report["packets_without_ball"] += not packet.balls
        slices = self.ball_prediction.slices
        report["longest_path"] = max(report["longest_path"], len(slices))
        report["paths_starting_at_the_packet"] += bool(slices) and abs(
            slices[0].game_seconds - packet.match_info.seconds_elapsed) < 1e-4
        if self._mode == "stalls":
            if report["packets"] % self._mode_frame == 0:
                time.sleep(0.05)
        elif self._mode and frame >= self._mode_frame:
            if self._mode == "leaves":
                os._exit(1)
            if self._mode == "silent":
                raise RuntimeError("the fixture bot stops answering")
            if self._mode == "twice":
                self._mode = ""
                self._game_interface.send_msg(flat.PlayerInput(self.index, controls_at(frame)))
            if self._mode == "configures":
                self._mode = ""
                self._game_interface.send_msg(flat.MatchConfiguration(
                    enable_state_setting=True, player_configurations=[
                        flat.PlayerConfiguration(flat.CustomBot("intruder"), 0, 99)]))
        return controls_at(frame)

    def retire(self) -> None:
        self._write_report()
        _live("end")

    def _write_report(self) -> None:
        _write(self._report)


class FixtureHivemind(Hivemind):
    """Each of its cars drives by the rule, a car of index n as if n frames later."""

    def initialize(self) -> None:
        _write({"initialized": True, "indices": self.indices, "team": self.team,
                "names": self.names, "player_ids": self.player_ids})

    def get_outputs(self, packet: flat.GamePacket) -> dict[int, flat.ControllerState]:
        frame = packet.match_info.frame_num
        return {index: controls_at(frame + index) for index in self.indices}


def _write(report: dict) -> None:
    path = os.environ.get("FIXTURE_REPORT")
    if path:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(report, file)


def _live(event: str) -> None:
    path = os.environ.get("FIXTURE_LIFE")
    if path:
        with open(path, "a", encoding="utf-8") as file:
            file.write(f"{event} {os.getpid()}\n")


if __name__ == "__main__":
    bot = FixtureHivemind() if os.environ.get("FIXTURE_HIVEMIND") == "1" else FixtureBot()
    bot.run(wants_ball_predictions=os.environ.get("FIXTURE_PREDICTIONS", "1") == "1")
    sys.exit(0)
