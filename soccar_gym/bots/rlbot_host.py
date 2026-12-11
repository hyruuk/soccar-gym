"""A host for bots written for RLBot: for them, soccar-gym is RLBot's server and the game.

RLBot is the framework the community's Rocket League bots are written for. A bot is a program
of its own, in any language. It connects to RLBot's server over TCP and says who it is; the
server tells it the match, the field and the cars it drives; then the server sends the game's
state every tick, and the program answers with its cars' controls.

:class:`RLBotHost` is that server for one soccar match. It speaks RLBot's version 5 protocol
(each message a 2-byte length and one flatbuffer, RLBot's sockets specification) to programs
that run unmodified, and it does not start them: whoever does gives them the host's port in
``RLBOT_SERVER_PORT`` and their agent id in ``RLBOT_AGENT_ID``, as RLBot does
(:class:`~soccar_gym.bots.rlbot_launch.BotPrograms`).

A step's packet goes to every program at once, and the step waits for every hosted car's
answer. So a program never has two packets to answer, and an answer is to the packet just
sent: the protocol itself does not say which packet an answer is to.

A match played at its own speed cannot wait: given ``step_wait_seconds``, a step waits that
long at the most. A car whose answer has not come keeps the controls of its latest answer,
and its program is sent nothing more until it has answered, so that it still never has two
packets to answer. While no hosted car obeys controls, in a countdown or after a goal, a
step does not wait at all.

A program that leaves, breaks the protocol or stays silent for ``answer_seconds`` has failed.
The other programs play on, and the failed one's cars' drivers raise :class:`BotFailure`
from then on: what becomes of its cars is the match's to say.
"""

from __future__ import annotations

import selectors
import socket
import time
from collections.abc import Callable, Mapping, Sequence

from ..controls import NO_CONTROLS, Controls
from ..match import Car, CarBody
from . import BotView
from .rlbot import controls_from
from .rlbot_launch import BotFailure, HostedBot
from .rlbot_packets import MatchMessages, flat

#: The longest message the protocol's 2-byte length can frame.
MAXIMUM_MESSAGE_BYTES = 2**16 - 1


def _framed(message) -> bytes:
    """``message``, one of the server's, as the bytes that go on the wire."""
    payload = flat.CorePacket(message).pack()
    if len(payload) > MAXIMUM_MESSAGE_BYTES:
        raise ValueError(f"a {type(message).__name__} of {len(payload)} bytes: the protocol "
                         f"frames at most {MAXIMUM_MESSAGE_BYTES}")
    return len(payload).to_bytes(2, "big") + payload


class _Connection:
    """One program's connection: bytes out, whole messages in.

    :ivar whose: who is at the other end, for a failure's message.
    """

    def __init__(self, connection: socket.socket) -> None:
        self.socket = connection
        self.whose = "a program that has not said who it is"
        self._received = bytearray()

    def read(self) -> list | None:
        """The whole messages that have come, in their order, from a connection that has
        something to read; None once the program has closed it.

        :raises BotFailure: what came is not a message of RLBot's.
        """
        try:
            data = self.socket.recv(1 << 16)
        except ConnectionError:
            return None
        if not data:
            return None
        self._received += data
        messages = []
        while len(self._received) >= 2:
            size = int.from_bytes(self._received[:2], "big")
            if len(self._received) < 2 + size:
                break
            payload = bytes(self._received[2:2 + size])
            del self._received[:2 + size]
            try:
                messages.append(flat.InterfacePacket.unpack(payload).message)
            except flat.InvalidFlatbuffer as error:
                raise BotFailure(f"{self.whose} sent {size} bytes that are not a message of "
                                 f"RLBot's: {error}") from error
        return messages

    def send(self, data: bytes) -> None:
        """:raises BotFailure: the program has closed the connection."""
        try:
            self.socket.sendall(data)
        except OSError as error:
            raise BotFailure(f"{self.whose} closed its connection") from error


class _Program:
    """One program the match expects, and its connection once it has come.

    :ivar cars: the cars it drives.
    :ivar bot: how the match's configuration describes it.
    :ivar is_ready: whether it has said it finished initialising.
    """

    def __init__(self, cars: Sequence[Car], bot: HostedBot, indices: Sequence[int]) -> None:
        self.cars = tuple(cars)
        self.bot = bot
        self.car_by_index = dict(zip(indices, self.cars, strict=True))
        self.connection: _Connection | None = None
        self.wants_ball_predictions = False
        self.is_ready = False
        #: The cars whose answer to the latest packet it was sent has not come; when that
        #: packet went, and the tick it was of.
        self.pending: set[Car] = set()
        self.sent_at = 0.0
        self.sent_tick = 0
        self.failure: BotFailure | None = None

    @property
    def description(self) -> str:
        return f"{self.bot.agent_id} ({', '.join(car.name for car in self.cars)})"


class _CarDriver:
    """One hosted car, as a match asks its bots: the host's answer for that car."""

    def __init__(self, host: RLBotHost, car: Car) -> None:
        self.car = car
        self._host = host

    def controls(self, view: BotView) -> Controls:
        controls = self._host.controls(view)[self.car]
        failure = self._host.failure(self.car)
        if failure is not None:
            raise failure
        return controls


class RLBotHost:
    """RLBot's server and game, for the programs that drive cars of one soccar match.

    It listens from the start, on a port of this machine only. Start the programs, then
    :meth:`connect`; from then on :meth:`controls` gives each step's controls, and
    :meth:`close` ends it.

    :param cars: the match's cars, in its order.
    :param car_bodies: each car's body.
    :param pad_spots: each boost pad's position (uu) and whether it is big, in RocketSim's order.
    :param bots: the program of each hosted car. A hivemind's cars of one team share one
        program; every other car has a program of its own.
    :param connect_seconds: how long :meth:`connect` waits for the programs.
    :param answer_seconds: how long a program has to answer a packet before it has failed.
    :param step_wait_seconds: how long a step waits for its answers, for a match played at
        its own speed; None, the default, waits for every answer.
    :raises ValueError: a bot is for a car the match does not have, or none is hosted.
    :ivar port: the port the programs connect to.
    :ivar cars: the hosted cars.
    :ivar packets: the packets every program has been sent: one a step.
    :ivar answers: each hosted car's answers to those packets.
    :ivar strays: the controls that were no packet's answer: sent with no packet to answer, or
        a second time for one packet.
    :ivar latencies: for each hosted car, how long each of its answers took to come from the
        moment its packet was sent (s).
    :ivar sent: the packets each hosted car's program was sent.
    :ivar late: the cars that obeyed controls in the latest step while their answer had not
        come: each kept the controls of its latest answer.
    """

    def __init__(self, cars: Sequence[Car], car_bodies: Mapping[Car, CarBody],
                 pad_spots: Sequence[tuple[tuple[float, float, float], bool]],
                 bots: Mapping[Car, HostedBot], *, connect_seconds: float = 60.0,
                 answer_seconds: float = 10.0,
                 step_wait_seconds: float | None = None) -> None:
        if not bots:
            raise ValueError("a host needs at least one hosted car")
        self._messages = MatchMessages(cars, car_bodies, pad_spots, bots)
        self._connect_seconds = connect_seconds
        self._answer_seconds = answer_seconds
        self._step_wait_seconds = step_wait_seconds
        self.cars = tuple(car for car in self._messages.cars if car in bots)
        self._programs = self._expected_programs(bots)
        self._selector = selectors.DefaultSelector()
        self._listener = socket.create_server(("127.0.0.1", 0), backlog=16)
        self._selector.register(self._listener, selectors.EVENT_READ, None)
        self.port: int = self._listener.getsockname()[1]
        self.packets = 0
        self.answers = dict.fromkeys(self.cars, 0)
        self.strays = 0
        self.latencies: dict[Car, list[float]] = {car: [] for car in self.cars}
        self.sent = dict.fromkeys(self.cars, 0)
        self.late: frozenset[Car] = frozenset()
        self._tick: int | None = None
        self._controls: dict[Car, Controls] = dict.fromkeys(self.cars, NO_CONTROLS)
        self._is_connected = False
        self._is_closed = False

    def __enter__(self) -> RLBotHost:
        return self

    def __exit__(self, *exception) -> None:
        self.close()

    @property
    def programs(self) -> list[tuple[HostedBot, tuple[Car, ...]]]:
        """The programs the match expects: the bot of each, and the cars it drives."""
        return [(program.bot, program.cars) for program in self._programs]

    def driver(self, car: Car) -> _CarDriver:
        """``car``'s driver, for a match's simulation.

        :raises ValueError: no hosted program drives ``car``.
        """
        if car not in self.cars:
            raise ValueError(f"{car.name}: no hosted program drives it")
        return _CarDriver(self, car)

    def connect(self, while_waiting: Callable[[], None] | None = None) -> None:
        """Wait for every program: each connects, is told the match, the field and its cars,
        and says it is ready. No other program can connect after that.

        :param while_waiting: called every quarter of a second that nothing comes; what it
            raises ends the wait, as when a program that is waited for has ended.
        :raises BotFailure: a program has not come, or is not ready, in ``connect_seconds``.
            The host still listens: connecting can be tried again.
        """
        if self._is_connected:
            raise ValueError("the programs are connected already")
        deadline = time.monotonic() + self._connect_seconds
        while not all(program.is_ready for program in self._programs):
            left = deadline - time.monotonic()
            events = self._selector.select(max(0.0, min(0.25, left)))
            if not events and while_waiting is not None:
                while_waiting()
            if not events and left <= 0.25:
                late = [f"{program.description}: "
                        + ("connected, not ready" if program.connection else "never connected")
                        for program in self._programs if not program.is_ready]
                raise BotFailure(f"after {self._connect_seconds:g} s, not every program is "
                                 f"ready on port {self.port}: {'; '.join(late)}")
            for key, _ in events:
                if key.fileobj is self._listener:
                    accepted, _ = self._listener.accept()
                    # Packets and answers are small and each waits for the other.
                    accepted.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._selector.register(accepted, selectors.EVENT_READ,
                                            _Connection(accepted))
                elif isinstance(key.data, _Connection):
                    self._meet(key.data)
                else:
                    self._hear(key.data)
        for key in list(self._selector.get_map().values()):
            if not isinstance(key.data, _Program):       # The listener, and whoever else came.
                self._selector.unregister(key.fileobj)
                key.fileobj.close()
        self._is_connected = True

    def controls(self, view: BotView) -> Mapping[Car, Controls]:
        """Every hosted car's controls for the step that starts at ``view``: the match is
        sent to every program that owes no answer, and the answers waited for. A car whose
        answer has not come, or whose program has failed (:meth:`failure`), has the controls
        of its latest answer.

        Asked again for the same step, it gives the same answer without asking the programs.
        """
        if not self._is_connected:
            raise ValueError("the programs are not connected yet")
        if view.tick != self._tick:
            self._exchange(view)
            self._tick = view.tick
        return self._controls

    def failure(self, car: Car) -> BotFailure | None:
        """How the program of ``car`` failed: it left, broke the protocol, or did not answer
        in ``answer_seconds``; None while it plays."""
        return next(program.failure for program in self._programs if car in program.cars)

    def close(self, seconds: float = 1.0) -> None:
        """Tell every program the match is over, and close every connection.

        A program is left ``seconds`` to close its end first: a connection closed on what a
        program is still sending is reset, and the program may then never read that the match
        is over.
        """
        if self._is_closed:
            return
        self._is_closed = True
        leaving = []
        for program in self._programs:
            if program.connection is not None:
                try:
                    program.connection.socket.sendall(_framed(flat.DisconnectSignal()))
                    program.connection.socket.shutdown(socket.SHUT_WR)
                    leaving.append(program.connection.socket)
                except OSError:
                    pass                                # It left first.
        deadline = time.monotonic() + seconds
        while leaving:
            events = self._selector.select(max(0.0, deadline - time.monotonic()))
            if not events:
                break
            for key, _ in events:
                try:
                    gone = not key.fileobj.recv(1 << 16)
                except OSError:
                    gone = True
                if gone and key.fileobj in leaving:
                    leaving.remove(key.fileobj)
                    self._selector.unregister(key.fileobj)
                    key.fileobj.close()
        for key in list(self._selector.get_map().values()):
            key.fileobj.close()
        self._selector.close()

    def _expected_programs(self, bots: Mapping[Car, HostedBot]) -> list[_Program]:
        """One program for each hivemind's cars of a team, and one for each other hosted car."""
        cars_of: dict[object, list[Car]] = {}
        for car in self.cars:
            bot = bots[car]
            cars_of.setdefault((bot.agent_id, car.team) if bot.hivemind else car, []).append(car)
        return [_Program(cars, bots[cars[0]], [self._messages.cars.index(car) for car in cars])
                for cars in cars_of.values()]

    def _meet(self, connection: _Connection) -> None:
        """Read what a new connection says first: who it is. A program the match still waits
        for is told the match, the field and its cars; any other connection is closed."""
        try:
            messages = connection.read()
        except BotFailure:
            messages = None                             # Not RLBot's protocol: nobody's.
        if messages == []:
            return                                      # Not a whole message yet.
        self._selector.unregister(connection.socket)
        settings = messages[0] if messages else None
        program = None
        if isinstance(settings, flat.ConnectionSettings):
            program = next((expected for expected in self._programs
                            if expected.connection is None
                            and expected.bot.agent_id == settings.agent_id), None)
        if program is None:
            connection.socket.close()
            return
        connection.whose = program.description
        program.connection = connection
        program.wants_ball_predictions = settings.wants_ball_predictions
        self._selector.register(connection.socket, selectors.EVENT_READ, program)
        connection.send(_framed(self._messages.match_configuration())
                        + _framed(self._messages.field_info())
                        + _framed(self._messages.controllable_team_info(program.cars)))
        self._heed(program, messages[1:])

    def _hear(self, program: _Program) -> list[tuple[Car, Controls]]:
        """Read what ``program`` has sent, and return the controls among it."""
        messages = program.connection.read()
        if messages is None:
            raise BotFailure(f"{program.description} closed its connection")
        return self._heed(program, messages)

    def _heed(self, program: _Program, messages: Sequence) -> list[tuple[Car, Controls]]:
        """Take ``program``'s messages: that it is ready, and its cars' controls, which are
        returned. Whatever else it sends changes nothing here: a loadout, a drawing, a chat,
        a state to set, a match to start."""
        controls = []
        for message in messages:
            if isinstance(message, flat.InitComplete):
                program.is_ready = True
            elif isinstance(message, flat.PlayerInput):
                car = program.car_by_index.get(message.player_index)
                if car is not None:
                    controls.append((car, controls_from(message.controller_state)))
            elif isinstance(message, flat.DisconnectSignal):
                raise BotFailure(f"{program.description} disconnected")
        return controls

    def _exchange(self, view: BotView) -> None:
        # What came since the latest step: the answers that were late, and controls that
        # answer no packet.
        self._take(self._selector.select(0))
        packet = _framed(self._messages.game_packet(view))
        path = b""
        if any(program.wants_ball_predictions for program in self._playing()):
            prediction = self._messages.ball_prediction(view)
            path = b"" if prediction is None else _framed(prediction)
        for program in self._playing():
            if program.pending:
                continue                                # It never has two packets to answer.
            program.sent_at, program.sent_tick = time.perf_counter(), view.tick
            try:
                # The path goes first, as from RLBot's server, so that a program reads the
                # packet with its path in hand.
                program.connection.send((path if program.wants_ball_predictions else b"")
                                        + packet)
            except BotFailure as failure:
                self._fail(program, failure)
                continue
            program.pending = set(program.cars)
            for car in program.cars:
                self.sent[car] += 1
        self.packets += 1
        wait = self._answer_seconds
        if self._step_wait_seconds is not None:
            obeyed = any(view.takes_controls[car] for car in self.cars)
            wait = self._step_wait_seconds if obeyed else 0.0
        deadline = time.monotonic() + wait
        while any(program.pending for program in self._playing()):
            events = self._selector.select(max(0.0, deadline - time.monotonic()))
            if not events:
                break
            self._take(events)
        late = set()
        for program in self._playing():
            if not program.pending:
                continue
            if (self._step_wait_seconds is None
                    or time.perf_counter() - program.sent_at > self._answer_seconds):
                self._fail(program, BotFailure(
                    f"no answer in {self._answer_seconds:g} s to the packet of tick "
                    f"{program.sent_tick} from {program.description}"))
            else:
                late |= {car for car in program.pending if view.takes_controls[car]}
        self.late = frozenset(late)

    def _playing(self) -> list[_Program]:
        return [program for program in self._programs if program.failure is None]

    def _take(self, events) -> None:
        """Read what the programs of ``events`` have sent: the answers they owed, which their
        cars take, and controls that answer no packet."""
        for key, _ in events:
            program = key.data
            try:
                answers = self._hear(program)
            except BotFailure as failure:
                self._fail(program, failure)
                continue
            for car, controls in answers:
                if car in program.pending:
                    program.pending.discard(car)
                    self.answers[car] += 1
                    self.latencies[car].append(time.perf_counter() - program.sent_at)
                    self._controls[car] = controls
                else:
                    self.strays += 1

    def _fail(self, program: _Program, failure: BotFailure) -> None:
        program.failure = failure
        program.pending = set()
        self._selector.unregister(program.connection.socket)
        program.connection.socket.close()
