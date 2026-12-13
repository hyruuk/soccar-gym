"""Rocket League's on-screen display, painted over a frame: the scoreboard and clock at the top,
the boost meter at the bottom right, and the banners in the middle (the kickoff countdown, GO!,
GOAL!, OVERTIME, the winner, a demolition).

:func:`hud_for` says what the display shows from the state of a match, and
:func:`scenario_hud_for` from an attempt at a scenario; :class:`HudPainter` paints it. The text is set in Russo One (SIL Open Font License, ``fonts/OFL.txt``).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

from .controls import Controls  # noqa: E402
from .match import TICKS_PER_SECOND, Car, MatchState, Phase, Team  # noqa: E402
from .scenarios.model import ScenarioStatus, chain_of, worded  # noqa: E402

FONT_FILE = Path(__file__).resolve().parent / "fonts" / "RussoOne-Regular.ttf"
#: GO! stays up this long after a kickoff goes live.
GO_TICKS = 90

TEAM_COLORS = {Team.BLUE: (32, 112, 245), Team.ORANGE: (245, 132, 26)}
CLOCK_BOX = (22, 26, 36)
WHITE = (255, 255, 255)
OUTLINE = (10, 12, 18)
BOOST_FILL = (255, 200, 40, 255)
BOOST_TRACK = (72, 76, 90, 255)
BOOST_BACKGROUND = (14, 17, 26, 190)
PASSED, FAILED = (80, 220, 110), (240, 70, 60)
#: How an attempt's display says why it ended, by the mark that ended it.
REASONS = {"goal": "Goal", "conceded": "Goal conceded", "touch": "Touched the ball",
           "aerial_touch": "Touched the ball in the air", "ball_landed": "The ball landed",
           "landed": "Landed", "gates": "Through every ring", "time": "Out of time",
           "save": "Saved",
           "wall_touch": "Touched the ball from the wall", "fast_aerial": "Fast aerial",
           "carry": "Carried the ball", "flick": "Flick", "wavedash": "Wavedash",
           "half_flip": "Half-flip", "speed_flip": "Speed flip",
           "reverse": "Drove backward", "supersonic": "Supersonic", "drift": "Drifted",
           "double_jump": "Double jump", "dodge": "Flipped", "full_boost": "Boost full",
           "demolition": "Demolished"}
#: An axis of a car's controls counts as held past this.
HELD = 0.3
#: A lesson's words: their box, and how wide a line of them gets, of the frame's width.
TEXT_BOX = (10, 13, 20, 200)
TEXT_WIDTH = 0.6
#: The boost ring runs clockwise from the bottom left (225 degrees) over the top to the bottom
#: right, as Rocket League's does.
_BOOST_START, _BOOST_SWEEP = 225.0, 270.0
_SUPERSAMPLING = 3


@dataclass(frozen=True)
class Hud:
    """What the display shows.

    :ivar clock: as the clock reads: "4:59", or "+0:12" in overtime.
    :ivar boost: the player's boost, 0 to 100.
    :ivar banner: the big text in the middle of the screen, or "".
    :ivar banner_team: the team whose color the banner takes; None for white.
    :ivar caption: the smaller text under the banner, or "".
    :ivar scores: whether the scores flank the clock; an attempt at a scenario has none.
    :ivar label: the small text under the clock, or "".
    :ivar banner_color: the banner's color, over its team's; None for the team's, or white.
    :ivar banner_size: the height of the banner's text, in pixels of a frame 720 high.
    :ivar caption_size: the same for the caption.
    :ivar text: paragraphs under the caption, in a box: a lesson's words. With them the
        banner sits higher.
    :ivar hint: one line low on the screen, or "": what a lesson asks for, while it is played.
    :ivar inputs: what the car is held with, each in a box of its own in a row under the hint:
        an example's inputs, as it plays.
    """

    blue_score: int
    orange_score: int
    clock: str
    boost: float
    banner: str = ""
    banner_team: Team | None = None
    caption: str = ""
    scores: bool = True
    label: str = ""
    banner_color: tuple[int, int, int] | None = None
    banner_size: int = 110
    caption_size: int = 38
    text: tuple[str, ...] = ()
    hint: str = ""
    inputs: tuple[str, ...] = ()


def hud_for(match: MatchState, boost: float, car: Car = Car(Team.BLUE, 1),
            shows_outcome: bool = True) -> Hud:
    """The display for the player of ``car`` in ``match``, which has ``boost``.

    :param shows_outcome: whether a match that has ended says who wins, and by what score.
    """
    if match.overtime:
        clock = "+" + _minutes(match.overtime_ticks // TICKS_PER_SECOND)
    else:
        clock = _minutes(_whole_seconds(match.clock_ticks_left))
    banner, banner_team, caption = "", None, ""
    if match.phase is Phase.ENDED:
        if shows_outcome:
            banner, banner_team = f"{match.winner.value.upper()} WINS", match.winner
            caption = f"{match.score[Team.BLUE]} - {match.score[Team.ORANGE]}"
    elif match.phase is Phase.GOAL:
        banner, banner_team = "GOAL!", match.last_goal
    elif match.phase is Phase.COUNTDOWN:
        banner = str(_whole_seconds(match.phase_ticks_left))
        caption = "OVERTIME" if match.overtime else ""
    elif match.ticks_since_go < GO_TICKS:
        banner = "GO!"
    elif car in match.respawn_ticks_left:
        banner = "DEMOLISHED"
        caption = f"Back in {_whole_seconds(match.respawn_ticks_left[car])}"
    return Hud(match.score[Team.BLUE], match.score[Team.ORANGE], clock, boost, banner,
               banner_team, caption)


def scenario_hud_for(status: ScenarioStatus, match: MatchState, boost: float,
                     input_names: Mapping[str, str] | None = None, page: int = 0,
                     page_keys: tuple[str, str] | None = None, example: bool = False,
                     shows_outcome: bool = True) -> Hud:
    """The display of an attempt at a scenario: its clock (the time left, or the time played
    when it has no limit), the rings passed, and in the middle the scenario's title and
    instructions until it starts, then PASSED or FAILED and why. A lesson, a scenario with an
    explanation, shows that too until it starts, and keeps its instructions on screen while
    it is played.

    :param input_names: what holds each input the scenario's text names in braces, for this
        player (:func:`~soccar_gym.scenarios.model.worded`).
    :param page: with ``page_keys``, which paragraph of the explanation is shown: one at a
        time, in a box of its own.
    :param page_keys: what a player presses for the next page, which on the last one begins
        the attempt, and for the page before, ``("A", "B")``: the display then says so while
        the attempt waits. None, where nobody turns pages: the whole explanation in one box,
        and nothing about how the attempt starts.
    :param example: whether the scenario's example drives the car in this attempt: the last
        page then says that the key shows an example.
    :param shows_outcome: whether an attempt that has ended says PASSED or FAILED and why;
        if not, its display stays that of the attempt in play.
    """
    scenario = status.scenario
    instructions = worded(scenario.instructions, input_names)
    if status.ticks_left is None:
        clock = _minutes(status.ticks // TICKS_PER_SECOND)
    else:
        clock = _minutes(_whole_seconds(status.ticks_left))
    label = scenario.title or scenario.name
    if scenario.gates:
        label += f"  {status.gates_passed}/{len(scenario.gates)}"
    values = dict(scores=False, label=label, caption_size=30)
    if status.outcome is not None and shows_outcome:
        reason = _reason(status)
        if status.outcome == "passed":
            return Hud(0, 0, clock, boost, "PASSED", None, f"{reason}  {status.seconds:.2f} s",
                       banner_color=PASSED, **values)
        return Hud(0, 0, clock, boost, "FAILED", None, reason, banner_color=FAILED, **values)
    if status.waiting:
        text = tuple(worded(line, input_names) for line in scenario.explanation.splitlines()
                     if line.strip())
        if match.phase_ticks_left > 0:
            return Hud(0, 0, clock, boost, str(_whole_seconds(match.phase_ticks_left)), None,
                       instructions, text=text, **values)
        hint = ""
        if page_keys is not None:
            text, hint = page_of(text, page, *page_keys,
                                 begins="see an example" if example else "begin")
        return Hud(0, 0, clock, boost, scenario.title or scenario.name, None,
                   instructions, banner_size=64, text=text, hint=hint, **values)
    return Hud(0, 0, clock, boost, hint=instructions if scenario.explanation else "", **values)


def page_of(paragraphs: Sequence[str], page: int, next_key: str, previous_key: str,
            begins: str = "begin") -> tuple[tuple[str, ...], str]:
    """One page of ``paragraphs``, a paragraph a page, and what the display says under it:
    where the reader is, the key for the next page, which on the last one (or where there is
    nothing to read) begins the attempt, said as ``begins``, and from the second page on the
    key for the one before."""
    page = min(max(page, 0), max(len(paragraphs) - 1, 0))
    last = page >= len(paragraphs) - 1
    parts = [f"{page + 1}/{len(paragraphs)}"] if len(paragraphs) > 1 else []
    parts.append(f"Press {next_key} to {begins if last else 'continue'}")
    if page > 0:
        parts.append(f"{previous_key}: previous page")
    return tuple(paragraphs[page:page + 1]), "   ·   ".join(parts)


def held_inputs(controls: Controls, on_ground: bool) -> tuple[str, ...]:
    """What a player holds to give a car ``controls``, as names of :func:`input_words`: the
    buttons, and the ways the stick is pushed. A roll is the powerslide button with the stick
    pushed aside, which is how the stick rolls a car in the air."""
    aside = controls.steer if on_ground else (controls.yaw or controls.roll)
    rolls = not on_ground and abs(controls.roll) > HELD
    return tuple(name for name, held in (
        ("throttle", controls.throttle > HELD), ("reverse", controls.throttle < -HELD),
        ("left", aside < -HELD), ("right", aside > HELD),
        ("forward", not on_ground and controls.pitch < -HELD),
        ("back", not on_ground and controls.pitch > HELD),
        ("jump", controls.jump), ("boost", controls.boost),
        ("powerslide", controls.handbrake or rolls)) if held)


def input_words(held: Sequence[str], input_names: Mapping[str, str] | None = None) -> tuple:
    """Each of ``held`` (:func:`held_inputs`) as a display names it: what it does, and for a
    button, what holds it for this player: ``"Boost: X"``, ``"Left"``."""
    names = input_names or {}
    words = {"throttle": "Throttle", "reverse": "Reverse", "jump": "Jump", "boost": "Boost",
             "powerslide": "Powerslide", "left": "Left", "right": "Right",
             "forward": "Forward", "back": "Back"}
    buttons = ("throttle", "reverse", "jump", "boost", "powerslide")
    return tuple(f"{words[name]}: {names[name].removeprefix('the ')}"
                 if name in buttons and name in names else words[name] for name in held)


def _reason(status: ScenarioStatus) -> str:
    """Why the attempt ended, in words: a chain's marks in their order, and, for what failed
    it only because it did not come the way a pass asks, that it did not."""
    steps = chain_of(status.reason)
    said = [REASONS.get(step, step) for step in steps]
    text = ", then ".join([said[0], *(word[0].lower() + word[1:] for word in said[1:])])
    asked = any(len(chain_of(entry)) > 1 and chain_of(entry)[-1] == status.reason
                for entry in status.scenario.passes)
    return f"{text}, but not as asked" if status.outcome == "failed" and asked else text


def _whole_seconds(ticks: int) -> int:
    """``ticks`` in seconds, rounded up, as a countdown shows them."""
    return -(-ticks // TICKS_PER_SECOND)


def _minutes(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


class HudPainter:
    """Paints a :class:`Hud` over frames of one size, its parts scaled to the frame's height."""

    def __init__(self, width: int, height: int) -> None:
        pygame.font.init()
        self.width, self.height = width, height
        self._scale = height / 720
        self._fonts: dict[int, pygame.font.Font] = {}
        self._texts: dict[tuple[str, int, tuple[int, ...], bool], pygame.Surface] = {}
        self._meters: dict[int, pygame.Surface] = {}

    def paint(self, frame: np.ndarray, hud: Hud) -> np.ndarray:
        """``frame`` with ``hud`` over it, as a new read-only array."""
        # Painted straight onto a copy of the frame's bytes: turning a whole frame into a
        # surface of pygame's own and back takes several times as long as the painting.
        painted = np.array(frame, np.uint8, order="C")
        surface = pygame.image.frombuffer(painted, (self.width, self.height), "RGB")
        self._scoreboard(surface, hud)
        self._boost_meter(surface, hud.boost)
        if hud.banner:
            self._banner(surface, hud)
        if hud.hint:
            hint = self._text(hud.hint, 26, WHITE, outlined=True)
            self._blit_centred(surface, hint, (self.width / 2, self.height * 0.85))
        if hud.inputs:
            self._inputs(surface, hud.inputs)
        del surface
        painted.flags.writeable = False
        return painted

    def message(self, banner: str, caption: str = "") -> np.ndarray:
        """A frame of ``banner`` and ``caption`` alone, as the banners show them, on the clock's
        dark background: for a moment with no match to show."""
        surface = pygame.Surface((self.width, self.height))
        surface.fill(CLOCK_BOX)
        self._banner(surface, Hud(0, 0, "", 0.0, banner, None, caption))
        painted = np.frombuffer(pygame.image.tobytes(surface, "RGB"), np.uint8)
        return painted.reshape(self.height, self.width, 3)

    def _pixels(self, size: float) -> int:
        return max(1, round(size * self._scale))

    def _text(self, text: str, size: int, color, outlined: bool = False) -> pygame.Surface:
        key = (text, size, tuple(color), outlined)
        if key not in self._texts:
            if size not in self._fonts:
                self._fonts[size] = pygame.font.Font(str(FONT_FILE), self._pixels(size))
            font = self._fonts[size]
            glyphs = font.render(text, True, color)
            if outlined:
                edge = self._pixels(size / 28)
                shadow = font.render(text, True, OUTLINE)
                outlined_surface = pygame.Surface((glyphs.get_width() + 2 * edge,
                                                   glyphs.get_height() + 2 * edge), pygame.SRCALPHA)
                for dx in (-edge, 0, edge):
                    for dy in (-edge, 0, edge):
                        outlined_surface.blit(shadow, (edge + dx, edge + dy))
                outlined_surface.blit(glyphs, (edge, edge))
                glyphs = outlined_surface
            self._texts[key] = glyphs
        return self._texts[key]

    def _blit_centred(self, surface: pygame.Surface, image: pygame.Surface, centre) -> None:
        surface.blit(image, image.get_rect(center=(round(centre[0]), round(centre[1]))))

    def _scoreboard(self, surface: pygame.Surface, hud: Hud) -> None:
        top, height = self._pixels(12), self._pixels(52)
        clock_width, score_width, radius = self._pixels(140), self._pixels(78), self._pixels(10)
        left = self.width // 2 - clock_width // 2
        boxes = ((Team.BLUE, left - score_width, score_width, str(hud.blue_score)),
                 (Team.ORANGE, left + clock_width, score_width, str(hud.orange_score)))
        pygame.draw.rect(surface, CLOCK_BOX, (left, top, clock_width, height),
                         border_radius=0 if hud.scores else radius)
        if hud.label:
            label = self._text(hud.label, 22, WHITE, outlined=True)
            self._blit_centred(surface, label, (self.width / 2,
                                                top + height + label.get_height() * 0.62))
        for team, x, width, score in boxes if hud.scores else ():
            corners = ({"border_top_left_radius": radius, "border_bottom_left_radius": radius}
                       if team is Team.BLUE else
                       {"border_top_right_radius": radius, "border_bottom_right_radius": radius})
            pygame.draw.rect(surface, TEAM_COLORS[team], (x, top, width, height), **corners)
            self._blit_centred(surface, self._text(score, 40, WHITE), (x + width / 2,
                                                                       top + height / 2))
        self._blit_centred(surface, self._text(hud.clock, 34, WHITE),
                           (self.width / 2, top + height / 2))

    def _boost_meter(self, surface: pygame.Surface, boost: float) -> None:
        amount = int(round(max(0.0, min(100.0, boost))))
        if amount not in self._meters:
            self._meters[amount] = self._meter(amount)
        meter = self._meters[amount]
        margin = self._pixels(28)
        centre = (self.width - margin - meter.get_width() / 2,
                  self.height - margin - meter.get_height() / 2)
        self._blit_centred(surface, meter, centre)
        self._blit_centred(surface, self._text(str(amount), 46, WHITE), centre)

    def _meter(self, amount: int) -> pygame.Surface:
        """The boost meter at ``amount``: drawn large, then smoothly scaled down."""
        size = self._pixels(168)
        large = size * _SUPERSAMPLING
        meter = pygame.Surface((large, large), pygame.SRCALPHA)
        centre, radius = large / 2, large / 2
        pygame.draw.circle(meter, BOOST_BACKGROUND, (centre, centre), radius)
        ring_radius, ring_width = radius * 0.80, radius * 0.17
        for sweep, color in ((_BOOST_SWEEP, BOOST_TRACK), (_BOOST_SWEEP * amount / 100, BOOST_FILL)):
            if sweep > 0:
                pygame.draw.polygon(meter, color, _arc(centre, ring_radius, ring_width, sweep))
        return pygame.transform.smoothscale(meter, (size, size))

    def _banner(self, surface: pygame.Surface, hud: Hud) -> None:
        color = WHITE if hud.banner_team is None else TEAM_COLORS[hud.banner_team]
        if hud.banner_color is not None:
            color = hud.banner_color
        banner = self._text(hud.banner, hud.banner_size, color, outlined=True)
        centre_y = self.height * (0.2 if hud.text else 0.33)
        self._blit_centred(surface, banner, (self.width / 2, centre_y))
        bottom = centre_y + banner.get_height() / 2
        if hud.caption:
            caption = self._text(hud.caption, hud.caption_size, WHITE, outlined=True)
            self._blit_centred(surface, caption, (self.width / 2,
                                                  bottom + caption.get_height() / 2))
            bottom += caption.get_height()
        if hud.text:
            self._paragraphs(surface, hud.text, bottom + self._pixels(14))

    def _inputs(self, surface: pygame.Surface, inputs: Sequence[str]) -> None:
        """``inputs`` side by side, each in a box, centred under where the hint goes."""
        pad, gap = self._pixels(10), self._pixels(8)
        images = [self._text(text, 20, WHITE) for text in inputs]
        height = images[0].get_height() + pad
        x = (self.width - sum(image.get_width() + 2 * pad for image in images)
             - gap * (len(images) - 1)) // 2
        top = round(self.height * 0.915 - height / 2)
        for image in images:
            box = pygame.Surface((image.get_width() + 2 * pad, height), pygame.SRCALPHA)
            pygame.draw.rect(box, TEXT_BOX, box.get_rect(), border_radius=self._pixels(8))
            box.blit(image, image.get_rect(center=box.get_rect().center))
            surface.blit(box, (x, top))
            x += box.get_width() + gap

    def _paragraphs(self, surface: pygame.Surface, paragraphs: Sequence[str], top: float) -> None:
        """``paragraphs`` in a box whose top is at ``top``, each wrapped to the box's width
        and centred, with a gap between two."""
        size, pad, gap = 23, self._pixels(18), self._pixels(10)
        wide = self.width * TEXT_WIDTH
        self._text("", size, WHITE)                     # The font, for measuring.
        font = self._fonts[size]
        lines: list[str | None] = []
        for paragraph in paragraphs:
            if lines:
                lines.append(None)
            line = ""
            for word in paragraph.split():
                longer = f"{line} {word}".strip()
                if line and font.size(longer)[0] > wide:
                    lines.append(line)
                    line = word
                else:
                    line = longer
            lines.append(line)
        step = font.get_linesize()
        height = sum(gap if line is None else step for line in lines) + 2 * pad
        box = pygame.Surface((round(wide) + 2 * pad, height), pygame.SRCALPHA)
        pygame.draw.rect(box, TEXT_BOX, box.get_rect(), border_radius=self._pixels(12))
        surface.blit(box, box.get_rect(midtop=(self.width // 2, round(top))))
        y = top + pad
        for line in lines:
            if line is None:
                y += gap
                continue
            image = self._text(line, size, WHITE)
            surface.blit(image, image.get_rect(midtop=(self.width // 2, round(y))))
            y += step


def _arc(centre: float, radius: float, width: float, sweep: float) -> list[tuple[float, float]]:
    """The outline of the ring's arc of ``sweep`` degrees, clockwise from its start."""
    steps = max(2, math.ceil(sweep / 3))
    angles = np.radians(_BOOST_START - np.linspace(0.0, sweep, steps + 1))
    outer, inner = radius + width / 2, radius - width / 2
    points = [(centre + outer * math.cos(a), centre - outer * math.sin(a)) for a in angles]
    return points + [(centre + inner * math.cos(a), centre - inner * math.sin(a))
                     for a in angles[::-1]]
