# Scenarios

A **scenario** is one situation with a goal: where the ball and the cars start, what passes an
attempt, what fails it, and how long it may last. A **pack** is an ordered list of scenarios,
one TOML file. An **attempt** is one play of a scenario, and one episode of the env.

They are for training people and agents alike: the same file is played in the play window,
through the env, and by a program that decides what comes next.

## Play

```bash
soccar-play --list-scenarios              # the packs and their scenarios
soccar-play --scenario basics             # the whole pack, once through
soccar-play --scenario basics/take-off    # one scenario
soccar-play --scenario basics --passes 3 --shuffle --loop
soccar-play --scenario my-pack.toml       # a pack of your own, by its file
soccar-scenarios fetch                    # 295 more packs, the community's: see below
```

Or Training in the start menu. An attempt waits under "Press A to begin" (Enter on the
keyboard): the car's controls do not start it, and the press that does is not given to the
car, so A begins without a jump. A scenario's explanation is read first, a paragraph a page,
each in a box of its own: A (Enter) turns to the next, B (Backspace) to the one before, and
a scenario that is played again opens on its last page. `--attempt-start countdown` or
`--attempt-start now` takes that step out of every scenario, for an experiment: the attempt
then starts by itself, and a countdown shows the whole explanation in one box. A moment after it ends
the next one starts: the next scenario after a pass, the same
one again after a fail. R starts the attempt over, N and P step to the next and the previous
scenario, Enter goes on at once (a controller: the D-pad's down, right and left, and A; with
a controller plugged in, the line at the bottom names its buttons).

**Show example.** Pause (Esc, or Start) and choose "Show example", or press H (the D-pad's
up): the scenario plays from its start with a scripted driver at the wheel, so you see how
it is done. It counts for nothing; when it is over the attempt is yours again, and R takes it
back before that. Every scenario of soccar-gym's packs that can be passed has one.

| flag | |
|---|---|
| `--passes N` | passes of a scenario before the next one (1) |
| `--attempts N` | attempts a scenario gets at most (as many as it takes) |
| `--on-fail retry\|next` | after a fail: the same again, or the next one |
| `--rounds N`, `--loop` | times through the scenarios (1), or without end |
| `--shuffle`, `--seed N` | each round in its own order, which the seed fixes |
| `--resume` | go on with the pack's run that was left unfinished |
| `--attempt-start input\|countdown\|now` | how an attempt starts |
| `--results FILE` | write the run's attempts as JSON after each one |

What was passed, the best times and the unfinished run of each pack are kept in
`progress.json` beside the settings file. With `--experiment` nothing is kept, the keys that
start over or skip do nothing, and the window closes when the program is through.

## From Python

```python
from soccar_gym.env import SoccarEnv

env = SoccarEnv(scenario="basics", attempt_start="now", input_mode="analog")
observation, info = env.reset(seed=0)          # seed 0: the pack's first scenario
terminated = False
while not terminated:
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["scenario"], info["scenario_outcome"], info["scenario_reason"])
```

- An episode is one attempt. It terminates when the attempt is passed or failed; the reward
  is 1 on the step that passes it and 0 otherwise. `info["scenario_events"]` lists the marks
  of the step (below), for shaping.
- `scenario="basics"` plays the pack: `reset(seed=s)` plays scenario `s % n`
  (`scenario_order="sequence"`) or, with `"shuffle"`, each scenario once in every n seeds in
  a row; a reset without a seed plays the one after the last. `scenario="basics/jump"` plays
  one. `reset(options={"scenario": name_or_place})` plays the one it names, whatever the
  seed. The same arguments, seed, options and actions give the same attempt, in another
  process too.
- `attempt_start`: `"input"` (the default: everything holds still until the first action that
  is not neutral), `"countdown"` (after `attempt_countdown` seconds), `"now"` or `"pages"`
  (below);
  `reset(options={"attempt_start": "now"})` sets it for one episode. `env.begin()` starts an
  attempt that waits without an action. It is no action, so an attempt started that way
  replays from the step its samples show as its first live one.
- For frames that a player reads, as the play window's: `env.show_pages("A", "B")` shows an
  explanation a paragraph at a time, with "Press A to continue" under it ("Press A to begin"
  on the last page), `env.turn_page(1)` and `env.turn_page(-1)` turn the pages, and the
  window calls `env.begin()` past the last one, giving the car nothing until then.
- For a player who has the action's buttons and nothing else, as in an experiment that maps
  its own keys to them: `attempt_start="pages"` has the env do the same by itself. The
  attempt waits, a press of the jump button shows the next page and begins the attempt past
  the last one, and a press of the powerslide button shows the page before. The car takes
  nothing until the jump button that began the attempt is let go, so it does not jump.
  `input_names={"jump": "A", "powerslide": "B", "boost": "X"}` says what holds each input,
  for the prompt and for the text (`env.name_inputs` after the env is made). The pages
  follow from the actions alone, so the attempt replays from its seed and actions.
- For a program that says in its own way how an attempt ended: `show_outcome=False` leaves
  PASSED or FAILED, and who wins a match, out of the frames. The last frames are those of
  play; `info["scenario_outcome"]` and the reward say the outcome as before.
- Ball cam looks at the ball and at nothing else, as in Rocket League. A scenario without a
  ball is seen on car cam, its rings too.
- Examples to learn from: `reset(options={"demonstrate": True})` has the scenario's example
  drive the player's car for that attempt, whatever actions `step` is then given; the
  controls it gave are in `sample()` (`blue1_returned_*`). In an env of buttons
  (`input_mode="digital"`, the default) the example has buttons too: where its driver asks
  for part of a trigger's or the stick's travel it taps (`Taps`, `soccar_gym.scenarios.demos`),
  so what it shows is what the player can give, and every example of soccar-gym's packs
  passes its scenario that way. `examples="first"` has the env play each scenario's example
  by itself, the first time through the pack: of the pack's n scenarios, `reset(seed=s)`
  plays number `s // 2` for s below 2n, its example when s is even and the player's attempt
  when s is odd, and from 2n on number `(s - 2n) % n`, attempts only. The seed says which,
  so an attempt replays from its seed and actions. With `attempt_start="pages"` the example
  waits to be read too, its last page says "Press A to see an example", and the attempt
  after it opens on the last page. `info["scenario_example"]` says whether the example drives.
  Or drive it yourself:
  `driver_for(scenario)` (`soccar_gym.scenarios.demos`) gives the example as a driver, asked
  once a step for the car's controls from `env.unwrapped.snapshot` (not `beast`, which reads
  the match as bots do). `env.unwrapped.step_with(controls)` plays a step with them, and
  `analog_action(controls)` turns them into an action of an `input_mode="analog"` env, which
  every example of soccar-gym's packs passes its scenario with:

  ```python
  from soccar_gym.scenarios.demos import analog_action, driver_for

  env = gymnasium.make("Soccar-v0", scenario="mechanics", input_mode="analog",
                       attempt_start="now").unwrapped
  observation, info = env.reset(seed=8)                    # mechanics/speed-flip
  driver = driver_for(env.pack.scenarios[8])
  terminated = False
  while not terminated:
      action = analog_action(driver.controls(env.snapshot))
      observation, reward, terminated, _, info = env.step(action)   # (observation, action) pairs
  ```
- The observation is a match's, plus 5 values: the next gate's position and radius, and the
  gates left (zeros without gates). Its clock is the attempt's. The layout stays that of
  `team_size`; a car the scenario leaves out is held out of play, as a demolished one.
- `info` and `sample()` gain `scenario` (`PACK/NAME`), `scenario_outcome` (`passed`, `failed`
  or `""`), `scenario_reason` (the mark that ended it), `scenario_seconds`, `scenario_gates`,
  `scenario_events` and `scenario_example`. `provenance()` holds the pack's name and its file's SHA-256.
- Scenarios play on this computer only: not in a LAN match.

### Programs

A program says which scenarios to play, in what order, and what follows each attempt; a run
is where a player or an agent is in one. It works with any env made with the same pack:

```python
from soccar_gym.scenarios.program import Program, Run

run = Run(Program(passes=3, attempts=10, on_fail="retry", rounds=2, shuffle=True, seed=7),
          env.pack)
while not run.finished:
    observation, info = env.reset(seed=run.seed, options={"scenario": run.current})
    ...                                        # play the attempt
    run.record(info["scenario_outcome"], info["scenario_seconds"], info["scenario_reason"])
state = run.state()                            # plain data: json.dumps(state)
run = Run.resume(state, env.pack)              # later, in another process
```

`Program(scenarios=("take-off", "fly-the-rings"))` plays those only, in that order.
`run.step(1)` and `run.step(-1)` leave the current scenario for the next or the previous one;
`run.summary()` gives each scenario's attempts, passes and best time.

A curriculum outside soccar-gym (fmri-gym's, say) drives the same thing with the env's
arguments and seeds alone: a level is `{"scenario": "basics/take-off"}` or a pack with pinned
seeds, and its own rules decide what comes next.

## Write a pack

A pack is a TOML file. Put it in the `scenarios` folder beside the settings file
(`~/.config/soccar-gym/scenarios/` on Linux) and it is listed with soccar-gym's own, or give
its path. Lengths are in uu, speeds in uu/s, angles in degrees; yaw 90 faces orange's goal
(+y), which blue attacks.

```toml
[pack]
title = "My pack"
description = "What it is for."
author = "You"                     # optional, like tags and source
tags = ["Aerials"]                 # what it trains: a collection's packs are picked by tag

[[scenario]]
name = "high-ball"                 # lower case, digits and dashes
title = "High ball"
instructions = "Fly up and touch the ball"   # 60 characters at most
explanation = """
Hold {boost} with the nose up: the car flies."""   # optional: makes the scenario a lesson
passes = ["aerial_touch"]          # marks: the first to hold passes the attempt
fails = ["ball_landed"]            # marks: the first to hold fails it
time_limit = 8                     # seconds; false for none
after_time = "fail"                # or "until_ball_lands", or "pass"
boost = 100                        # what each car starts with
unlimited_boost = true
pads = false
ball_cam = true                    # false: the camera starts on car cam
demo = { driver = "pilot", aim = "shot" }   # the example: see "Examples" below

[scenario.ball]                    # left out: at rest on the centre spot; ball = false: none
position = [0, 1800, 600]          # a ball set without velocity hangs there until touched
velocity = [0, 0, 0]

[scenario.cars.blue1]              # the player's car
position = [0, 0, 17]
yaw = 90
speed = 500                        # along its nose; or velocity = [x, y, z]
# pitch, roll, angular_velocity, boost, and for a car set in the air:
# jumped_ago = 1.4                 # seconds since it jumped: it has no dodge left

[scenario.cars.orange1]            # other cars are optional
position = [0, 4000, 17]
yaw = -90
bot = "chaser"                     # or "beast", a hosted bot: "rlbot:rlgym/nexto", or
                                   # "parked": a car that stays where it is put

[[scenario.gates]]                 # rings to pass through, in order
position = [0, 1000, 400]
radius = 250
normal = [0, 1, 0]                 # the way it faces
one_way = false                    # true: only along the normal counts
```

**A lesson.** A scenario with an `explanation` shows it in a box under the title until the
attempt starts, a paragraph for each line of it (in the play window a paragraph at a time),
and keeps its `instructions` low on the
screen while it is played. In both texts an input is named in braces, and the display puts
what holds it for the player in its place: the key or the button it is bound to, on the device
they play with (`Hold {boost}` reads "Hold X" on a controller with the default bindings, "Hold
the left mouse button" on the keyboard and mouse). The names: `{throttle}`, `{reverse}`,
`{steer}`, `{pitch}` (the stick, or the keys that tilt the car), `{forward}` (the stick pushed
forward, or its key), `{jump}`, `{boost}`, `{powerslide}`, `{ball_cam}`, `{air_roll_left}`,
`{air_roll_right}`. A file that names another is refused. An env's frames word them by their
own names ("the boost button") until `env.name_inputs(names)` says what holds them.

### Marks

| mark | |
|---|---|
| `goal` | the ball crossed orange's goal line |
| `conceded` | the ball crossed blue's goal line |
| `touch` | the player's car touched the ball |
| `aerial_touch` | it touched the ball while off its wheels, the ball's centre above 250 uu |
| `ball_landed` | the ball came down onto the floor |
| `landed` | the car came down onto its wheels after 0.25 s or more in the air |
| `gates` | the car passed the last gate, each in its turn (`gate:1`, `gate:2`... on the way) |
| `save` | 1 s after the player's car last touched the ball, the ball is not moving at the player's goal |
| `wall_touch` | it touched the ball while driving on a wall (a surface steeper than 60 degrees) |
| `fast_aerial` | an `aerial_touch` by a car that jumped twice on its way up (the second jump, not a dodge) |
| `carry` | the ball rode on the car, on its wheels, for 1 s: 100 to 230 uu over the car along its up axis, less than 110 uu off that axis |
| `flick` | a touch in a dodge, at most 0.7 s after a carry ended, that left the ball at least 325 uu/s faster |
| `wavedash` | the car landed on its wheels at most 0.3 s after it dodged, at least 350 uu/s faster over the floor |
| `half_flip` | at most 1.5 s after a backward dodge the car was on its wheels, facing at least 135 degrees away |
| `speed_flip` | the car landed at most 1.25 s after a dodge 15 to 50 degrees off straight ahead, its nose never more than 30 degrees below level: a diagonal flip, cancelled |
| `reverse` | the car drove backward on its wheels, at 300 uu/s or more |
| `supersonic` | the car became supersonic (2,200 uu/s: it takes boost, or a flip at top speed) |
| `drift` | the car slid on its wheels with the powerslide held for 0.2 s: 500 uu/s or more, 25 degrees or more off where its nose points |
| `double_jump` | the car jumped a second time in the air, the stick let go |
| `dodge` | the car flipped: a second jump with the stick held a way |
| `full_boost` | the car's boost came to 100 from less |
| `demolition` | the player's car demolished another |
| `time` | the time limit ran out |

A tick with a pass and a fail passes. `time` fails the attempt; with
`after_time = "until_ball_lands"` it holds only once the ball has touched the floor (a shot
in flight may still score), and with `after_time = "pass"` it passes instead (a save: nothing
conceded until the time is up). A goal that neither passes nor fails puts the ball back where
it started. A scenario without `passes` or a time limit never ends: free play.

**Asking for how.** An entry of `passes` or `fails` can be a chain of marks joined by `then`:

```toml
passes = ["aerial_touch then goal"]     # a goal off a touch in the air
fails = ["goal"]                        # a goal scored any other way
```

A chain holds on the tick of its last mark, if its marks came in that order. After a mark
that is a touch of the ball (`touch`, `aerial_touch`, `wall_touch`, `fast_aerial`, `flick`),
a touch that is not that mark again, nor the chain's next, takes the chain back to its start:
the goal has to come off the touch in the air, not off a tap on the floor after it, though the
ball may bounce on its way in. Since a tick with a pass and a fail passes, the two lines above
fail every goal but the one asked for; the display then says "Goal, but not as asked".

`carry`, `flick` and `wavedash` are counted as two published analysers of Rocket League play
count them (rocket-drills, subtr-actor). `half_flip` and `speed_flip` are this package's own,
set from the mechanic done in RocketSim and from what guides ask for (a speed flip's dodge 20
to 45 degrees off the line of travel); `wall_touch` and `fast_aerial` say what the car did,
not how well. Each is tested with the mechanic done by rote and with what looks like it: a
diagonal flip left to turn is no speed flip, a backflip no half-flip, a dodge high in the air
no wavedash.

A gate is a disc; the car passes it when the path of its centre between two ticks goes
through the disc. Gates are drawn as rings, the next one brighter, and stop nothing.

### Examples

A scenario's `demo` names the driver that shows how it is done, with the driver's parameters
(`soccar_gym.scenarios.demos`). A scenario without one has no example to show.

| driver | what it does | parameters |
|---|---|---|
| `pilot` | drives or flies at the next gate, else at the ball, by what it sees | `aim`: `"target"`, `"shot"` (through the ball at the goal) or `"block"` (a save); `jumps`: 1 or 2; `cruise`: flying speed |
| `drive_at_ball` | drives at the ball, up a wall too | |
| `dodge_shot` | drives at the ball and flips into it | `dodge_within`: from how far, uu |
| `half_flip`, `wavedash` | the mechanic, by rote | |
| `aerial` | a fast aerial at the ball | `second_jump_at`: the step of the second jump; `cruise` |
| `carry` | keeps the ball on the roof, through the gates if there are any | `flick_at`: the step it flicks on |
| `speed_flip` | a speed flip, then at the ball or the next gate | `degrees`: the dodge's angle |
| `aerial_shot` | meets a ball in the air and knocks it at the goal: drives up, takes off once a short enough flight gets it behind the ball, and flies there at the soonest moment its boost allows, worked out again every step | `max_flight`: the longest flight it takes off for, s; `jumps`: 1 or 2; `behind`: how far behind the ball it aims, uu; `aim_height`: how high in the goal it sends the ball; `effort`, `ground_speed`, `wait` |
| `beast` | Beast, the built-in bot, plays the scenario as it plays a match | |
| `straight` | holds the throttle, the nose where it is | `throttle`: 1 forward, -1 backward; `boost`; `and_back`: true holds it the other way once a gate is passed |
| `drift_turn` | turns round to the next gate, the powerslide held until the nose is nearly on it | `slide_past`: the angle off the gate, degrees, under which it lets the powerslide go; `slide`: false turns without it |
| `hop` | drives at the next gate and jumps into it | `within`: from how far, uu; `jumps`: 1 or 2 |
| `front_flip` | drives off, jumps, and jumps again with the stick forward | `stick`: false leaves it alone, a double jump |
| `upright` | in the air, rolls and tilts the car until its wheels are down | |
| `recorded` | gives again, step by step, the controls of an attempt that was played | `file`: a file of recordings, from the pack's folder; `take`: the recording's name in it; `by`: whose attempt it is, shown with the example |

The `pilot` and `aerial_shot` go by what they see, so they may well pass a scenario of your
own; the others repeat fixed steps and fit the starts they were written for. The settings of
the `aerial-shots` pack's examples were found by trying a grid of them in the simulation and
keeping, for each scenario, one whose neighbours pass too. A driver shows that a scenario can be
passed, not how well it can be played. `pilot` takes `boost = false` to drive without it.

While an example plays, the frames name what its driver holds, each in a box low on the
screen ("Throttle: right trigger", "Powerslide: B", "Left"), so that it shows which inputs do
it and when; a press stays up for 0.4 s after it is let go.

## The packs that come with it

- The tutorial, two packs of lessons that Training lists first, on a screen of their own.
  Each lesson says what it is about before it starts, asks for the one thing it teaches, and
  has an example. Their words keep to ASD-STE100 (Simplified Technical English): sentences
  of 20 words at most for what to do and 25 for what is so, one instruction a sentence, the
  active voice, simple tenses, no verb in -ing, one word for one thing. A test counts what
  can be counted of that; the words were not checked one by one against the standard's
  dictionary. "Press", "drift", "flip", "score" and the like are used as the game's own
  terms.

  `tutorial-controls` (Controls), with what each lesson passes on:

  | lesson | passes on |
  |---|---|
  | `drive`, `steer` | the rings, without boost |
  | `reverse` | `reverse then gates`: through the ring ahead, then back through it in reverse; a car that turns round and comes back nose first fails |
  | `boost` | `supersonic` |
  | `drift` | `drift then gates`: a hairpin between two rings, both in view from the start, with a slide in it |
  | `jump`, `double-jump` | a ring over the floor, at the height of one jump, then of two |
  | `flip` | `dodge then landed` |
  | `air-control` | `landed`, from a fall upside down: there is time to land on the wheels, not to land on the roof and jump off it |
  | `ball-cam` | `touch`, of a ball behind the car, from car cam |

  `tutorial-rules` (Rules), one phase for each rule: `score` (a goal),
  `defend` (a shot to keep out), `kickoff` (first to the ball, against the chaser, with a
  kickoff's boost), `walls` (`wall_touch`: the walls are driven on), `boost-pads`
  (`full_boost` from an empty tank: small pads give 12, big ones 100), `demolition`
  (`demolition` of a parked car), `overtime` (a goal against an opponent; its text says how a
  match ends at 0:00 and what overtime is).
- `basics`: an open goal, a rolling ball, a slalom, a jump, a double jump, a take-off, three
  rings in the air, a touch in the air, a shot from the air, a save.
- `mechanics`: what guides to playing well teach next, in the order of the ranks they teach
  it at:

  | scenario | passes on | taught at |
  |---|---|---|
  | `power-shot` | a goal within 4.5 s, without boost: a flip into the ball does it, driving into it does not | Silver |
  | `wall-touch` | `wall_touch` | Gold |
  | `half-flip` | `half_flip` | Gold |
  | `fast-aerial` | `fast_aerial` on a ball 1300 uu up, within 3 s | Platinum |
  | `wavedash` | `wavedash` | Platinum |
  | `carry` | the ball, which starts on the roof, carried through three rings; it fails when the ball drops | Platinum |
  | `catch` | `carry` of a ball that falls from 1300 uu; it fails when the ball touches the floor | Diamond |
  | `flick` | `flick` | Diamond |
  | `speed-flip` | `speed_flip` | Diamond |
  | `kickoff` | a touch within 3 s from the kickoff spot farthest back, on a third of a tank: a speed flip gets there in 2.83 s, a front flip in 3.17 s | Diamond |

  The ranks are those of three published lists of mechanics by rank (Trophi, GamersRdy,
  Gamer Guides), which agree on the order more than on the rank. What those lists teach
  later is not in the pack yet: air dribbles, double taps, ceiling shots, flip resets; nor
  is carrying the ball round a bend, for which no scripted solution passes yet.
- `aerial-shots`: shots off a touch in the air. Every scenario passes on
  `aerial_touch then goal` and fails on any other goal, so the rule asks for the aerial and
  not only for the goal:

  | scenario | the ball | the example's flight |
  |---|---|---|
  | `jump-shot` | hangs 330 uu up, before the goal | one jump, 1 s |
  | `low-aerial` | hangs 600 uu up | one jump and the boost |
  | `high-aerial` | hangs 1000 uu up | takes off early |
  | `from-the-side` | hangs 700 uu up, 900 uu off the middle | comes at it on the goal's line |
  | `dropping-ball` | drops from 1500 uu | meets it on its way down |
  | `lob-ahead` | is lobbed from the floor toward the goal | catches up with it in the air |
  | `cross` | flies across the goal's mouth | meets it in front of the goal |
  | `fast-aerial-shot` | hangs 1300 uu up, 5 s; passes on `fast_aerial then goal` | two jumps on the way up |

  A ball that hangs stays where it is until it is touched, so there is no way to score it
  but off a jump; a moving one can be let down and driven in, which fails the attempt.
- `free-play`: the pitch, the ball, all the boost you want; nothing to pass or fail.

A test plays every scenario's example and checks that it passes, in the simulation and through
the env's analog actions, that doing nothing fails, and, in `mechanics` and `aerial-shots`,
that the plain way round the mechanic fails too.

## Community packs

Rocket League's players publish training packs: lists of shots, each a ball's start and launch,
a car's start and a time limit. [rlgym-tools](https://github.com/RLGym/rlgym-tools) holds 297
of them, decoded. They do not come with soccar-gym; a command fetches them onto this computer:

```bash
soccar-scenarios fetch       # 11 MB from PyPI, checked against a pinned SHA-256
soccar-scenarios remove      # delete them again
```

`fetch` writes 295 packs, 5,416 shots in all, into `community-packs` in your folder of packs
(`--from FILE` reads the release from a file instead of downloading it). Training in the start
menu then has a "Community packs" row: its screen lists them by title, and "Show" picks those
with one tag (Striker, Goalie, Shots, Aerials, Air Dribbles, Wall Shots, ...). Each is played
like any pack, by its file's name: `soccar-play --scenario wall-shots-1a2b`,
`SoccarEnv(scenario="wall-shots-1a2b")`; `soccar-play --list-scenarios` lists the names.

What a shot becomes:

| | passes | fails | at 0:00 |
|---|---|---|---|
| a striker pack's | `goal` | `conceded` | play goes on until the ball touches the floor, as in the game |
| a goalie pack's | `save` | `conceded` | passed |

The ball starts where and as fast as the pack says (one set at rest in the air drops, as in the
game); the car starts at rest on its wheels where the pack puts it, with unlimited boost; the
attempt starts on your first input.

These packs are not curated, unlike those that come with soccar-gym:

- Nothing checks that a shot can be scored here.
- No pack comes with examples. A pack says where a shot starts and how long it lasts, not how
  it is meant to be scored (off the wall, off a touch in the air, after a dribble): an attempt
  that merely scores, a bot's for one, would show a way in and not the shot's point. The packs
  that come with soccar-gym say how in their rules, and their examples do it that way.
- 64 shots whose ball or car would start outside this arena (packs made for other maps) are
  left out, and the 2 packs that have no other shot with them.
- Doing nothing passes 383 of the 774 goalie shots (the ball is not in the goal when the time
  runs out), and 42 striker shots score by themselves.
- They add shots, saves and aerials to practise, not new kinds of goals: a pack tagged
  "Dribbles" still passes on a goal, not on a `carry`.

The packs are their authors' work. Each converted file names its pack's author, title and
code; soccar-gym grants no rights over them, and they are for your own practice.

A folder in your folder of packs is a **collection**: its packs are listed on a screen of
their own, picked by the `tags` of their `[pack]` table. One of your own works the same way.
