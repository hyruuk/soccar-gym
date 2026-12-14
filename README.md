# soccar-gym

Soccar game to play against bots on your own computer, 1v1, 2v2 or 3v3, and the same game as a [Gymnasium](https://gymnasium.farama.org) env for AI agents, so that a person and a model play exactly the same game. It runs on [RocketSim](https://github.com/ZealanL/RocketSim), a simulation of Rocket League's physics, on a homemade arena: nothing from Rocket League itself is needed. It is made for [fmri-gym](https://github.com/tomov/fmri-gym), which runs games for people to play in an MRI scanner.

![The kickoff countdown, on ball cam](docs/screenshots/kickoff.png)
![Chasing the ball, the orange bot on the right](docs/screenshots/chasing-the-ball.png)
![Ball cam looking up at a ball in the air](docs/screenshots/ball-in-the-air.png)
![A 3v3 kickoff from the back, a teammate on each diagonal](docs/screenshots/3v3-kickoff.png)

## Get started

Two commands: the first installs [uv](https://docs.astral.sh/uv/), which fetches the game and the Python it runs on, apart from everything else on your computer; the second starts a match.

**1. Install uv**, once. On macOS or Linux, in a terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then close the terminal and open a new one, so that it finds `uv`.

**2. Play**, whenever you like, the same command everywhere:

```bash
uvx --from https://github.com/hyruuk/soccar-gym/archive/main.zip soccar-play
```

The game opens fullscreen on its start menu: play against bots (1v1 to 3v3, any length), train on scenarios, host or join a match on the local network, or change the settings. The first start downloads what the game needs and takes a minute or so; later ones take seconds. F11 switches between fullscreen and a window at any time. The menu works with the arrow keys, Enter and Esc, with the mouse, or with a controller (D-pad or stick, A, B).

To skip the menu, add `--no-menu` at the end for a 5-minute 1v1 against a bot, or say what match you want: `--team-size 2` for 2v2 or `--team-size 3` for 3v3, with bots for your teammates and your opponents, `--seconds 120` for a shorter match.

It runs on a Mac with Apple silicon (M1 or later, macOS 14 or later), on 64-bit Windows 10 or 11, and on Linux (x86_64 or ARM64), with graphics that support OpenGL 3.3, as any computer from the last ten years does. Intel Macs cannot run it: RocketSim publishes no version for them.

### Controls

The keyboard and mouse follow Rocket League's PC defaults, each key a full press. An Xbox-style controller (Xbox, PlayStation, Switch Pro) works too, plugged in before or during the match, with Rocket League's default buttons except that boost is on X and powerslide on B: its triggers and stick count as far as they are pushed, as in Rocket League (`--input digital` makes them all or nothing, as a scanner's controller may be).

| Action | Keyboard and mouse | Controller |
|---|---|---|
| Drive / reverse | W / S | right trigger / left trigger |
| Steer | A / D | left stick |
| Tilt the nose down / up, in the air | W / S | left stick |
| Jump (again in the air to flip) | right mouse button | A |
| Boost | left mouse button | X |
| Powerslide (drift), and air roll with the stick | left Shift | B |
| Ball cam on or off | Space | Y |
| Air roll left / right | Q / E | |

The score, the clock and your boost are on screen, as in Rocket League. Esc (or the controller's Start) opens the menu: against bots it pauses the match, and from it you go back to the match, leave it, or quit. When the match is over, Enter plays another and Esc goes back to the start menu.

F3 (fn+F3 on most Mac keyboards), or the controller's Back button, shows and hides the stats in the window's corner: the frames shown a second and the slowest, and in a LAN match the input delay, the frames shown twice or skipped, and the state of the room and of the connection. `--stats` shows them from the start.

Every button can be bound anew, to a key, a mouse button or a controller button, in **Settings › Controls**: choose the action, then press what should hold it. Each action takes one keyboard-or-mouse binding and one controller binding, so you can, say, put air roll on the controller's bumpers. The controller's triggers and left stick always drive, reverse and steer.

### Settings

**Settings** in the menu holds the display (fullscreen, the frames' resolution, the window's size, vsync), Rocket League's camera and controller settings in the game's own units, and the controls. They are saved as you change them, in a file you can also edit (the menu's Settings screen says where: `~/.config/soccar-gym/settings.toml` on Linux, `~/Library/Application Support/soccar-gym/` on macOS, `%APPDATA%\soccar-gym\` on Windows), and apply from the next match.

Flags set the same things for one run, without saving them, for example `--windowed --window 1920x1080`, or a Rocket League player's own camera and controller settings: `--field-of-view 110 --distance 270 --height 100 --angle -3 --stiffness 0.45 --transition-speed 1.2 --deadzone 0.05 --steering-sensitivity 1.3 --aerial-sensitivity 1.3`. `--settings FILE` uses another settings file, `--list-controllers` lists the controllers the game sees, and `soccar-play --help` lists everything.

In fullscreen, the frames are drawn the screen's shape at most 1080 pixels tall, and the screen scales them up: taller frames take longer to draw than a frame lasts on a laptop's graphics. `--resolution 2560x1440` (or Settings › Display) draws them bigger.

**For experiments**, `--experiment` runs from the flags alone, the same on every computer: no menu, no settings file (unless `--settings` names one, which is then only read, never written), a 1280x720 window unless `--fullscreen` or `--window` says otherwise, frames of the window's size unless `--resolution`, and Esc quits. For example, `soccar-play --experiment --seconds 300 --input digital --fullscreen`.

### Updating

`uvx` keeps the version it downloaded. To play the latest one, run once:

```bash
uvx --refresh --from https://github.com/hyruuk/soccar-gym/archive/main.zip soccar-play
```

### If it does not start

- **RocketSim cannot be installed** (an error naming `rocketsim`): the computer is not one RocketSim supports; see above.
- **"no OpenGL 3.3 context opens to draw frames"**: update the graphics drivers. On Linux, install EGL too; on Debian or Ubuntu: `sudo apt install libegl1 libgl1-mesa-dri`.
- **The controller does nothing**: check that other games see it, then start the game again with it plugged in.

## Training: scenarios

A scenario is one situation with a goal: the ball before an open goal, three rings to fly through, a ball hanging in the air to touch, a shot to keep out. Training in the start menu lists the packs of scenarios and what you have passed; `--scenario basics` at the end of the command goes straight in. Training starts with a tutorial for who has never played: "Controls" is 10 lessons (drive, steer, reverse, boost, drift, jump, double jump, flip, turning the car in the air, ball cam) and "Rules" 7 (score, defend, the kickoff, the walls, boost pads, demolitions, the clock and overtime). Each lesson explains what it is about in words that name your own keys or buttons, asks for the one thing it teaches (the drift lesson is not passed by a turn without a slide), and has an example that shows what is held and when. Three packs come after it: `basics`; `mechanics`, which teaches what guides to playing well teach next, in their order: the power shot, the wall, the half-flip, the fast aerial, the wavedash, carrying and catching the ball, the flick, the speed flip; and `aerial-shots`, whose scenarios are passed only by a goal that comes off a touch in the air, on still balls and then on moving ones. An attempt waits under "Press A to begin" (Enter on the keyboard), and the car's controls do not start it; a lesson's text is read first, a paragraph a page, A for the next and B (Backspace) for the one before. `--attempt-start countdown` or `now` takes that step out, for an experiment. A program that gives a player the env's buttons and nothing else gets the same from the env itself: `SoccarEnv(attempt_start="pages")` turns the pages with the jump and powerslide buttons, and `examples="first"` shows each scenario's example before the player's first attempt at it, driven with buttons alone ([docs/scenarios.md](docs/scenarios.md)). A moment after it ends, the next scenario starts after a pass and the same one again after a fail. R starts the attempt over, N and P step to the next and the previous scenario, and "Show example" in the pause menu (or H) plays the scenario with a scripted driver at the wheel, to show how it is done.

`soccar-scenarios fetch` adds 295 of the community's training packs for Rocket League (5,416 shots, saves and aerials, as [rlgym-tools](https://github.com/RLGym/rlgym-tools) holds them decoded) to Training, on a screen of their own; they are their authors' work, do not come with soccar-gym, and are not curated: nothing checks that a shot can be scored. They come without examples: a pack does not say how a shot is meant to be scored.

The same scenarios are episodes of the env (`SoccarEnv(scenario="basics")`), for agents, and a program says what is played in what order: how many passes, how many attempts, round after round, shuffled, to be gone on with later. A pack is a TOML file, and one of your own is played like soccar-gym's. [docs/scenarios.md](docs/scenarios.md) has the flags, the env's side, programs and the file format.

## Play with others on a local network

Several people, each at their own computer, can play one match together: any of 1v1 to 3v3, as teammates or opponents, with bots in the seats nobody takes. One computer runs a match server, which plays the match; every player's window sends its controls to it and shows the match from the player's own car. The computers need not be alike (a Mac and a Linux PC play together), but they need the same version of this package. Only the server needs RocketSim, so a player's computer can be one RocketSim does not support, such as an Intel Mac.

### From the menu

1. On the computer that hosts, let the game through its firewall, if it has one (step 1 below), and choose **Host a LAN match**: the team size, the length, how many people play, your car, and the bot of each car nobody has, then **Start hosting**. The window starts the match server and joins it; the bottom of the screen says the address others join at.
2. On each other computer, choose **Join a LAN match**: the servers on the network are listed, with their free seats. Choose one, then your car. If the network keeps the server from being listed, **Enter an address** takes the one the host's screen shows.

The match starts once every player is in. The host's menu (Esc) can also resume a match paused because a player dropped out, once they are back, or end it for everyone. Leaving the match, or quitting, stops the server.

A computer that has played an older version adds `--refresh` after `uvx` the first time, so that every computer plays the same version.

### A 1v1 on two computers, from the command line

One computer hosts the match and plays blue; the other joins it and plays orange. The commands are the same on macOS, Linux and Windows. This way, the server runs in its own terminal, where its commands (below) are typed, and it keeps running between matches.

**On the computer that hosts**

1. If it has a firewall, let the game through:
   - Ubuntu or Debian: `sudo ufw allow 47800:47801/udp && sudo ufw allow 47800/tcp` (with `ufw` inactive, as `sudo ufw status` says, there is nothing to do)
   - Fedora: `sudo firewall-cmd --add-port=47800/tcp --add-port=47800-47801/udp`
   - macOS 15 or later: in System Settings › Privacy & Security › Local Network, allow the terminal app you use
   - Windows: allow it when the firewall asks, on a network set to Private
2. Start the server in a terminal, and leave it running:

   ```bash
   uvx --from https://github.com/hyruuk/soccar-gym/archive/main.zip soccar-server
   ```

   It prints this computer's address, in a line such as `players join with: soccar-play --join 192.168.1.20:47800`. On a Mac, put `caffeinate -i ` in front of the command, so that the Mac does not doze.
3. Join as blue, in a second terminal:

   ```bash
   uvx --from https://github.com/hyruuk/soccar-gym/archive/main.zip soccar-play --join 127.0.0.1:47800 --seats blue1,orange1 --seat blue1
   ```

   A window opens, waiting for orange.

**On the computer that joins**, with the address the server printed in place of `HOST_ADDRESS`:

```bash
uvx --from https://github.com/hyruuk/soccar-gym/archive/main.zip soccar-play --join HOST_ADDRESS:47800 --seats blue1,orange1 --seat orange1
```

The first run downloads the game, in a minute or so. As soon as both players are in, the countdown starts on both screens. After a match, Enter in both windows plays another.

### More players

The first player to join sets the match: `--team-size` and `--seconds` as on a single computer, `--seats` the cars people drive (bots drive the others), and `--seat` their own. For a 2v2 with both players on blue against two bots:

```bash
uvx --from https://github.com/hyruuk/soccar-gym/archive/main.zip soccar-play --join HOST_ADDRESS:47800 --team-size 2 --seats blue1,blue2 --seat blue1
```

The others join that match with `--join HOST_ADDRESS:47800` alone, taking the first free seat, or the one `--seat` names. Without an address, `--join` looks for the server on the network by itself, where the network lets it. Each player sees a waiting screen until everyone is in.

### Bots in a LAN match

The chaser drives the cars nobody has, unless the server is told otherwise, once for each car:

```bash
soccar-server --bot orange1=kilobyte?skill=7 --bot orange2=beast
```

A bot named for a car that a player takes, or that the match does not have, waits for a match where it is free. From the menu, **Host a LAN match** has a row for each car no player has, as **Play against bots** does, with the same default (Kilobyte at skill 7 where its weights are), and starts the server with them.

A server plays the bots that run inside the match: `chaser`, `beast`, `kilobyte?skill=N` and `policy:<folder>` (below). It does not host the programs of RLBot's pack: one would have to be started while the players wait, and could answer late. In a LAN match every car keeps its default body, Kilobyte's too, where a match on one computer gives it the Octane it was trained in. Of the 16.7 ms a server's step has, in a 3v3: five Kilobytes took 6 ms at most. One Beast took 16.5 ms at most; with two to five, up to 22 steps of a one-minute match (3,600) took more than the step has, 31 ms at most, each a frame sent late. The server says so in its console: a match with two or more Beasts begins with a line about it, and steps that took longer than a step has are counted and reported, at the first and then every ten seconds at most. Beast's ball predictor takes most of a second to build, which a server does in the lobby and a match on one computer as it is set up, before the first kickoff.

### The server's commands

While a match is on, the server's terminal takes these:

- `status`: who is in which seat, and how many frames each player's controls take to arrive.
- `pause`, and `resume`: a player whose computer drops out (its window closes, or it stops answering for 2 s) pauses the match for everyone. That player starts the same join command again, and `resume` goes on once everyone is back.
- `bot SEAT`: a bot drives that seat to the end of the match.
- `end`: the match ends now.
- `quit`: the server stops.

Its console takes the keyboard, so for real sessions it belongs on a computer nobody plays on. Each match's log goes to `matches/`, with every player's controls and every bot's, step by step, and exactly which bot drove each car (its spec, version, licence, and the SHA-256 of Kilobyte's weights or of a policy's files); `soccar_gym.lan.match_log.replay_match(path)` plays it again and checks that it gives the same match, step for step, which it does on the server's computer, in 1v1, 2v2 and 3v3 (see [Replay](#the-env) below). The replay gives the bots' cars the controls the log holds, so it needs no bot: neither Kilobyte's weights nor a policy's folder. Logs written before bots could be chosen (format 1) still replay.

### If it does not connect

- **"nothing answers" or "no answer within 3 s"**: the server is not running at that address, or the network keeps the computers apart, as campus and guest Wi-Fi often do; `ping HOST_ADDRESS` from the joining computer tells which. A home router, a phone hotspot or a cable between the two computers then does.
- **The host's match pauses at once, and the other player stays on "Joining the match"**: the join got through, but the game's own traffic (UDP) does not reach the host. Its firewall drops it (see step 1 above), or, on a computer an institution manages, security software (Cisco Secure Client, for one) does, whatever you allow. Then let the other computer host.
- **"a server is already running on this computer"**, on Host a LAN match: a `soccar-server` started from a terminal holds the port; join it with Join a LAN match instead, or stop it.
- **"no OpenGL 3.3 context"**: see "If it does not start" above.

Wired is best; Wi-Fi works, with occasional hiccups. A player's controls take a frame or two longer to show than on their own computer, and the server applies every one of them in order, so a quick tap is never lost.

## Status

Early. What works today: a whole 1v1, 2v2 or 3v3 match on the homemade arena against bots, from a scripted ball-chaser to a trained policy at 22 skills and the RLBot community's own bots, with Rocket League's match rules, seen from Rocket League's car cam and ball cam with its on-screen display, played with digital or analog controls and the player's own camera and controller settings; matches with other players on a local network, with chosen bots in the other cars; scenarios to train on, for people and agents; training your own agents with RLGym on this arena, and playing them as bots; the play window; and the Gymnasium env behind them. The arena and the cars are homemade and low-poly. Next, in this order:

1. The real arena, from collision meshes dumped from a Rocket League install.

## Use it from Python

```bash
pip install https://github.com/hyruuk/soccar-gym/archive/main.zip
```

```python
import gymnasium
import soccar_gym  # registers Soccar-v0

env = gymnasium.make("Soccar-v0", match_seconds=60, team_size=2)
observation, info = env.reset(seed=0)
terminated = False
while not terminated:
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info)  # {'phase': 'ended', 'blue_score': ..., 'orange_score': ...}
```

## The env

A match is 1v1, 2v2 or 3v3. The agent drives blue's first car, and scripted bots drive every other one. A team's cars take turns at the ball, as Rocket League players rotate: the car nearest the ball goes for it, a car past the ball counting as farther, and the others wait in line behind it, between the ball and their own goal. The agent's car counts as one of its team's, so its teammates leave the ball to it while it is nearest; in 1v1 the bot is alone on its team and always goes. The car whose turn it is drives at the ball, aiming a little behind it so that its touch sends the ball toward the goal it attacks, boosts while it faces the ball and powerslides through sharp turns; a waiting car drives to its spot and stops there. A bot that pushes on without moving, against a goal post say, backs off, and one stuck on its side or its roof jumps and rolls back onto its wheels; it jumps for nothing else.

The match follows Rocket League's rules: a 3 s countdown holds everything still before each kickoff; the clock starts at the kickoff's first touch; a goal pauses play for 3 s, the ball gone and the cars free to drive, before the next kickoff; when the clock reaches zero, play goes on until the ball touches the ground; a tie goes to overtime, which the next goal wins; a demolished car comes back 3 s later.

**Arguments**: `match_seconds`, the regulation time (300); `team_size`, the cars a team: 1, 2 or 3 (1); `ticks_per_step`, physics ticks per step at 120 ticks a second (2, so 60 steps a second); `render_mode`, `"rgb_array"` to draw frames; `render_width` and `render_height`, a frame's size (1024x576); `camera`, the player's camera settings, by the names of Rocket League's settings menu and in its units: `field_of_view` (110), `distance` (270), `height` (100), `angle` (-3), `stiffness` (1) and `transition_speed` (1), each within the menu's range; `input_mode`, `"digital"` (the default) or `"analog"`; `controller`, the player's controller settings for the stick: `deadzone` (0), `steering_sensitivity` (1) and `aerial_sensitivity` (1); `car_bodies`, the body of a car by the car's name, such as `{"blue1": "dominus", "orange1": "merc"}`: `"octane"`, `"dominus"`, `"plank"`, `"breakout"`, `"hybrid"` or `"merc"`, each with Rocket League's hitbox and wheels for it. A car left out keeps its default: blue's are an Octane (the agent's), a Breakout and a Hybrid, orange's a Dominus, a Plank and a Merc, so up to 3v3 every car has a body of its own, the same in every match; `bots`, the bot that drives a car, by the car's name, such as `{"orange1": "beast"}`: `"chaser"`, the scripted bot, which drives every car left out, `"beast"`, [Beast from the East](https://github.com/NicEastvillage/RLBot-Beast), a stronger bot of the RLBot community, or one of the community's other bots, hosted, such as `"rlbot:rlgym/nexto"` (see [The bots](#the-bots)). `provenance()` names each car's body and bot.

**Action**: a game controller, with Rocket League's default controls. In `"digital"` input mode, twelve buttons, each held or not (`MultiBinary(12)`), sticks and triggers at full deflection, as keys and some scanner controllers give them. In `"analog"` input mode, ten values (`Box(10)`): the triggers and the stick as far as they are pushed, through the player's `controller` settings, and six buttons, each pressed above 0.5. Digital is analog pushed all the way: the same buttons play the same match in either mode. The car obeys its controls except in a countdown and while it is demolished.

Digital:

| Index | Button | Car control |
|---|---|---|
| 0 | throttle | throttle +1 |
| 1 | reverse | throttle -1 (with throttle: none) |
| 2 | stick_left | steer -1, and in the air yaw -1 (roll -1 with powerslide) |
| 3 | stick_right | steer +1, and in the air yaw +1 (roll +1 with powerslide) |
| 4 | stick_up | pitch -1: nose down |
| 5 | stick_down | pitch +1: nose up |
| 6 | jump | jump |
| 7 | boost | boost |
| 8 | powerslide | handbrake on the ground; in the air, the stick rolls |
| 9 | ball_cam | no control: switches the camera between car and ball when pressed |
| 10 | air_roll_left | roll -1 |
| 11 | air_roll_right | roll +1 |

Analog:

| Index | Input | Range | Car control |
|---|---|---|---|
| 0 | throttle | 0 to 1 | throttle, less the reverse trigger |
| 1 | reverse | 0 to 1 | throttle backward |
| 2 | stick_x | -1 to 1 | steer, and in the air yaw (roll with powerslide) |
| 3 | stick_y | -1 to 1 | pitch: -1 pushed up (nose down), +1 pulled down |
| 4 | jump | 0 to 1 | jump |
| 5 | boost | 0 to 1 | boost |
| 6 | powerslide | 0 to 1 | handbrake; in the air, the stick rolls |
| 7 | ball_cam | 0 to 1 | no control: switches the camera |
| 8 | air_roll_left | 0 to 1 | roll -1 |
| 9 | air_roll_right | 0 to 1 | roll +1 |

**Observation**: in Rocket League's units (uu, uu/s, rad/s), 87 values in 1v1, 127 in 2v2 and 167 in 3v3 (`soccar_gym.env.observation_size`), in this order:

| Values | What |
|---|---|
| 9 | the ball: position, velocity, angular velocity |
| 20 for each car | blue's cars, then orange's, each team's by number, so the agent's comes first: position, velocity, angular velocity, forward direction, up direction, boost (0-100), on the ground, can jump or flip, supersonic, demolished |
| 34 | each boost pad, in RocketSim's order: 1 while it can be picked up |
| 4 | seconds left in regulation, blue's goals, orange's goals, 1 in overtime |

**Reward**: +1 for each blue goal, -1 for each orange goal. The episode terminates when the match ends; `info` holds the phase and the score.

**Frames**: with `render_mode="rgb_array"`, `render()` returns the frame of the latest step, as Rocket League's camera behind the agent's car sees it, car cam or ball cam (the `ball_cam` button switches), with Rocket League's on-screen display over it: the scoreboard and clock, the boost meter, and the banners (the kickoff countdown, GO!, GOAL!, OVERTIME, the winner, DEMOLISHED). By default the camera hangs 270 uu behind the car and 100 above, looking 3 degrees down, with a 110 degree field of view, as many players set theirs, held rigidly behind the car. It never rolls: on a wall the arena stays upright and the car is seen on its side, as in Rocket League. Ball cam swings around the car to look up or down at the ball, and car cam to look up a wall; only the floor stops a swing. Behind a wall, above the ceiling or behind a goal, the camera sees through it as through glass with a grid on it, clearer where the camera is nearest; nothing is drawn outside the arena. The arena is drawn plainly, in the teams' colors, which run smoothly from one end to the other and up into the ceiling; the field has its halfway line, centre circle, goal boxes and goal lines, the walls faint seams and the goals a net. The ball and the cars cast a shadow straight down, the ball's panels show its spin, a boosting car trails a flame, a supersonic one two streaks from its back wheels, each goal's frame is painted flat on the wall around its mouth (nothing stands out of the wall there to hit), and a demolished car bursts in a ball of fire into its parts, which fly off and are gone within a second and a half. The camera moves in `step`, and a frame is drawn once however often it is asked for, so drawing changes nothing in the match. Drawing needs OpenGL 3.3, without a window: EGL on Linux, so no display is needed there.

**Logging**: `env.unwrapped.sample()` returns the same fields after every step (`env.unwrapped.sample_fields`): the phase, clock and score, the ball, each car's state, what happened during the step (a goal, each car's touch and demolition), the controls each car obeyed on the step's last tick (`input_*`) and the controls its bot or its player gave for the step (`returned_*`), each car's fields after its name, from `blue1`, the agent's, to `orange3`. `env.unwrapped.provenance()` names what a match depends on besides its seed and actions: the package versions, the collision meshes' SHA-256s, the cars a team, the tick rates and the OpenGL renderer.

**Replay**: the kickoff and respawn spots come from the env's random generator, seeded by `reset`, and RocketSim's own random kickoffs and respawns are never used. So the same seed and the same actions give the same 1v1, step for step, in any process on the same machine, with either bot and any car bodies (24 of 24 fresh processes, in each of four 60 s matches on an Apple M4). A 2v2 and a 3v3 replay too, since version 0.10. Until then about one in ten went another way from a step where cars touch: RocketSim keeps an arena's cars in a hash set of their addresses in memory and steps them in that set's order, which differs from one arena to the next, and a tick depends on it (a wheel on another car reads that car's velocity, changed or not yet by its own update; a boost pad two cars reach in one tick goes to the later one). `SoccarArena` now makes arenas until one steps its cars in a fixed order, which it asks with two cars over a boost pad; that takes 0.3 ms for six cars, and where no arena has the order within 400 tries it warns and says so (`steps_cars_in_fixed_order`). One-minute matches replayed in the process that played them: 0 of 60 3v3s and 0 of 60 2v2s went another way, where 5 and 2 did before; twelve fresh processes gave the same 3v3, for each of three seeds (Linux x86_64). On Windows, version 0.10's search found no arena for a 2v2 or a 3v3 on GitHub's machines (it warned at each match's start). The order searched for since 0.12 is found there: the tests of the order and of the same 3v3 from the same controls pass on GitHub's Windows machines, which is all that has been tried on Windows. A search that fails says in its warning what order the arenas had. Asking steps the arena before its first kickoff, which changes that kickoff's first ticks for cars that do not rest at the Octane's height, so a match recorded with an older version replays with that version. Floating-point physics is not promised to match across machines.

That is the contract while every bot is deterministic, as `chaser` and `beast` are, and as `kilobyte` and a `policy:` bot are on one computer: their networks are numpy's arithmetic, which another numpy or another processor may round otherwise, so a match with one that has to play again elsewhere is better replayed from the returned controls too. A hosted bot (below) is not taken to be deterministic: Kilobyte and Nexto, played twice from the same seed and actions, part ways right after the first countdown. A match with one replays from its seed, its actions and the controls its bots returned, which every step's sample holds: `env.unwrapped.replay_bots_from(samples)` puts those controls at the wheel of every bot's car, so the match plays again, exactly in 1v1, without the bots being there (5,400 of 5,400 steps against Kilobyte and against Nexto, from samples written to JSON and read back). A snapshot's `input_*` do not do: they are what a car obeyed, and a car obeys nothing through a goal's pause and a countdown. `provenance()["replay"]` says which contract a match is under, `"seed and actions"` or `"seed, actions and returned controls"`, and `provenance()["bot_details"]` says exactly which bot drove each car: its kind, id, version, the SHA-256 of a hosted bot's folder, of Kilobyte's weights or of a policy's files, its licence and its options.

## The bots

A bot drives every car the agent does not. A match names each car's bot with `bots`; a car it leaves out gets the chaser.

| Bot | What it is | Runs | Linux x86_64 | Windows | macOS (Apple Silicon) | LAN server | Licence | A match replays from |
|---|---|---|---|---|---|---|---|---|
| `chaser` | scripted, this package's | inside the match | yes | yes | yes | yes | MIT | seed and actions |
| `beast` | scripted, from RLBot's community | inside the match | yes | yes | yes | yes | MIT | seed and actions |
| `kilobyte?skill=N` | trained policy, 22 skills; its weights are fetched (17 MB) | inside the match | yes | yes | yes | yes | MIT | seed and actions, on one computer |
| `policy:<folder>` | your own policy, trained with RLGym (extra `rlgym`) | inside the match | yes | yes | yes | yes | yours | seed and actions, on one computer |
| `rlbot:<agent id>` | a bot of RLBot's pack, unmodified (extra `rlbot`; the pack is fetched, 1.2 GB) | as a program beside the match | yes | yes | no | no | each its own, listed by `soccar-bots list` | seed, actions and the bots' returned controls |
| `file:<bot.toml>` | any bot written for RLBot version 5 | as a program beside the match | yes | yes | no | no | its own | seed, actions and the bots' returned controls |

Each is described below; `provenance()` and a LAN server's log say exactly which bot drove each car.

- `chaser`: this package's scripted bot. A team's chasers take turns at the ball: the nearest goes for it, aiming a little behind it so that the touch sends it toward the goal, and the others wait in line between the ball and their own goal. It jumps only to come free.
- `beast`: [Beast from the East](https://github.com/NicEastvillage/RLBot-Beast) by NicEastvillage, a bot written for [RLBot](https://rlbot.org), the framework the community's Rocket League bots run on. It dodges into its shots, clears, saves, carries the ball, collects boost and takes kickoffs. Its README says it beats Rocket League's own All-Star bot. In ten 2-minute 1v1 matches here it beat the chaser 46 goals to 10. It plays for itself, so as a teammate it does not rotate. Its code is in `soccar_gym/bots/beast/` under its MIT licence, unchanged but for its imports (`NOTICE.md` there).
- `kilobyte`: [Kilobyte](https://github.com/SubparN0va/ByteBotpack) by SubparNova, a policy trained by self-play that plays 1v1, 2v2 and 3v3, and by far the strongest of the three. `kilobyte?skill=7` plays it at a skill, from 1 (Bronze I) to 21 (Grand Champion III) by Rocket League's ranks, which are its author's estimates, or 22, its full strength and the default: a lower skill decides less often and strays further from its best action. It needs its two weight files, 17 MB, which `soccar-bots fetch kilobyte` downloads (RLBot's pack, below, holds them too).

**A staircase.** `SoccarEnv(staircase=True)` has Kilobyte follow the score: every car that `bots` does not name is driven by Kilobyte at one skill, 1 at first, one more after each goal that blue scores and one less after each goal that orange scores, from 1 to 22. The skill changes in the match, at the goal: the same driver goes on at the new skill, and the kickoff that follows is played at it. The env keeps the level from one `reset` to the next. `env.staircase_level` reads it, the samples log it (`staircase_level`), and setting it carries a staircase on from an earlier env. A match of a staircase is the same again from the level it began at (`env.staircase_start_level`), its seed and its actions.

Beast runs inside the match: `soccar_gym.bots.rlbot` stands in for the parts of RLBot its code reads: the packet of the match each step, the field's boost pads, the ball's path ahead (from RocketSim's own ball predictor) and the controls it gives back. A bot decides once a step, 60 times a second.

Kilobyte runs inside the match too, on every computer this package runs on: `soccar_gym.bots.policies.kilobyte` is its C++ source ported to numpy (what it reads of a match, its 90 actions, its skills, its timing and its kickoffs; `NOTICE.md` there), and its network is read from the weight files without PyTorch. It draws at random, from a generator spawned from the match's: a match against it is the same again from its seed. The port was checked against the program of RLBot's pack: followed through 1v1, 2v2 and 3v3 matches at skills 1, 3, 7, 10, 14, 15, 19 and 22, each of the program's 18,211 decisions was one the port could take from the same state, at the same tick; and playing each other in 30 five-minute 1v1 matches, the port scored 213 goals to 215 at skill 22, 104 to 105 at skill 12 and 72 to 59 at skill 4, each within what chance gives two equal bots. A match against it runs at 4,000 steps a second on one processor core.

### The community's bots

On Linux x86_64 and on Windows, a match can also be played against the bots the RLBot community publishes, unmodified: each runs as a program of its own, and soccar-gym is RLBot's server for it (`soccar_gym.bots.rlbot_host` speaks RLBot's version 5 protocol). They need the `rlbot` extra, `pip install "soccar-gym[rlbot] @ https://github.com/hyruuk/soccar-gym/archive/main.zip"`, whose messages package has no build for a Mac; a checkout's `uv sync` has it.

```sh
soccar-bots fetch                      # RLBot's official pack, 32 prebuilt bots, and PyTorch's libraries: 1.2 GB
soccar-bots list                       # their agent ids
soccar-bots check rlgym/nexto          # 20 s headless against the chaser: answers, latency, steps/s
```

- `rlbot:<agent id>`: a bot of the fetched pack, such as `bots={"orange1": "rlbot:rlgym/nexto"}`.
- `rlbot:SubparNova/KilobyteReduced?skill=7`: Kilobyte as the pack holds it, a program, at a skill. `kilobyte?skill=7` above is the same bot without the program.
- `file:<path of a bot.toml>`: any other bot written for RLBot version 5.

In the window, the **Play against bots** screen has a row for each car a bot drives, opponents and teammates, with this package's bots and the fetched pack's, and Kilobyte's skill when it is chosen; the choices are kept in the settings file, under `[bots]`. From the command line, `soccar-play --bot orange1=rlbot:rlgym/nexto` plays against one; `--bot` is given once for each car. Where Kilobyte's weights are, the window's bot for a car that was given none is `kilobyte?skill=7` (Gold I) and no longer the chaser, in the menu and on the command line; `SoccarEnv` keeps the chaser for such a car on every computer, so that a match made in code does not depend on what was fetched. In the window a community bot's car is an Octane, and a bot whose program fails leaves its car to the chaser.

A match stepped as fast as it goes waits for every answer of a hosted bot. A match played at its own speed cannot: with `bot_wait_seconds` (the window uses 0.008, half a step), a step waits that long at the most, and a car whose bot has not answered keeps its controls for the step; the bot is sent nothing more until it has answered. The step's sample says so in `<car>_bot_event` (`"late"`). Driving against Kilobyte or Nexto, a step takes about 1 ms where it takes 0.5 ms against the chaser, and on a computer doing nothing else no answer was late in 20 s of play. When a bot's program fails (it leaves, or stays silent for ten seconds), `on_bot_failure` says what the match does: `"raise"`, the default, leave the car `"idle"`, or hand it to the `"chaser"`, as the window does (`"failed"` in `<car>_bot_event`).

A hosted bot's program is started when a match begins and stopped when it ends. It is another person's program, and it runs with your rights: it is started with a small environment (none of your shell's variables, a scratch home folder), which does not confine it. soccar-gym fetches only the pinned release of RLBot's pack, checked against its SHA-256, and runs nothing it was not asked to. These bots were trained on Rocket League's own arena and with an Octane, so give their cars that body (`car_bodies`). A match with one of them replays from recorded controls, not from its seed alone ([Replay](#the-env)).

### Your own agents, with RLGym

[RLGym](https://rlgym.org) is what the community trains its policies with. With the extra `soccar-gym[rlgym]`, `soccar_gym.rlgym.SoccarEngine` is RLGym's engine on this package's arena, for any RLGym environment and trainer, and a trained policy plays as the bot `policy:<folder>`: its network, read with numpy, between the observation builder and the action parser it was trained with. A match against it is the same again from its seed, on Linux, Windows and a Mac. [docs/rlgym.md](docs/rlgym.md) has the folder's format, what has to match between training and play, and an example that trains a small policy in three minutes without PyTorch (`examples/train_rlgym.py`).

```sh
pip install 'soccar-gym[rlgym]'           # RLGym, and numpy 1.26, which it asks for
python examples/train_rlgym.py --minutes 3 --folder my_policy
soccar-play --bot orange1=policy:my_policy
```

## The arena

RocketSim simulates Rocket League's physics but needs the arena's collision meshes, which come from a Rocket League install. This package ships a homemade arena instead, built by `soccar_gym.arena_geometry` from the arena's dimensions, so it runs anywhere and holds nothing from the game. The walls, corners and goal lines are Rocket League's published dimensions. The rest was measured on the community's reference meshes ([RLUtilities](https://github.com/samuelpmish/RLUtilities)), and the homemade surface lies within a few UU of them: the curves from the floor up the walls (radius 256, 160 on the back walls, narrowing to 96 beside the goals) and into the ceiling (512), the rounded joints of the walls (866), and the goals. A goal's back is a curve from its floor to its roof, its roof slopes down toward it, and every inside corner is rounded, so a ball shot in rolls up the back and out again, and a car that drives in can ride the curve onto the roof and come back out. The posts and the crossbar have the same small bevel as the reference; RocketSim throws a fast ball that hits the wall within about half a ball's radius of that bevel toward the goal mouth. The real meshes would still be the last check. Those can be dumped on a Windows PC that has the game ([DUMPING_COLLISION_MESHES.md](DUMPING_COLLISION_MESHES.md)) and checked with this package's tool; they stay with the game's owner and are never redistributed.

## What is here

- `soccar_gym.env`: `SoccarEnv`, registered as `Soccar-v0`: a match simulation, and a view behind the agent's car.
- `soccar_gym.simulation`: `MatchSimulation`, one match on RocketSim played a step at a time: the cars its clients drive obey the controls they give, and bots drive the others.
- `soccar_gym.snapshot`: `Snapshot`, a match at the end of a step, everything a view, the observation and `sample()` read, and its bytes. It keeps RocketSim's float32 values as they are, so an unpacked snapshot gives the same observation, sample and frame as the one it was packed from.
- `soccar_gym.view`: `SoccarView`, one player's view of a match: the camera behind their car, on car cam or ball cam, and the frame with the on-screen display, drawn from snapshots.
- `soccar_gym.lan`: matches over a local network. `protocol` is what servers and clients say to each other; `room` is a server's room and the rules it follows (who may join, when a match starts, pauses and goes on, each player's controls queued in order); `server` is `soccar-server`; `connection` finds servers and joins one; `client` is a player's side, with the buffer that shows the server's frames in order; `match_log` is a match's log, and replaying it.
- `soccar_gym.scenarios`: scenarios, for training ([docs/scenarios.md](docs/scenarios.md)). `model` is a scenario and the marks that pass or fail an attempt; `files` reads packs from TOML; `start` sets an arena as a scenario says; `watch` reads each tick's marks from the arena; `rules` are an attempt's rules, in place of a match's; `attempt` makes the simulation of one; `program` is what to play in what order and where a run is in it; `progress` is what the play window keeps of a player's attempts; `demos` are the drivers that show how a scenario is done; `community` fetches and converts the community's training packs (`soccar-scenarios`); `packs/` holds the packs that come with it.
- `soccar_gym.rlgym`: RLGym's engine on this arena, and a match as RLGym's state ([docs/rlgym.md](docs/rlgym.md)).
- `soccar_gym.boost_pads`: the field's boost pads, written out so that a computer without RocketSim draws them.
- `soccar_gym.pacing`: keeping time for the play window's and the server's loops.
- `soccar_gym.match`: the match rules, a state machine told what happened each tick and answering what the arena must do.
- `soccar_gym.controls`: the inputs, digital or analog, and the car controls they make through a player's controller settings.
- `soccar_gym.bot`: the bots: whose turn it is at the ball, where the others wait, the ball-chaser, and the watch that frees a stuck car.
- `soccar_gym.camera`: car cam and ball cam, the rig behind the car that follows it.
- `soccar_gym.renderer`: draws the frames offscreen with OpenGL (moderngl): the arena the physics uses, the ball, the cars and the boost pads.
- `soccar_gym.hud`: the on-screen display, what it shows at each moment of a match and how it is painted.
- `soccar-play` (`python -m soccar_gym.play`): the play window: its flags, the loop that shows the menus or the match, reading the inputs through the player's bindings, and the server it starts when it hosts.
- `soccar_gym.menu`: the start menu and the pause menu, as screens of rows driven by commands (no window, for testing), and their painter.
- `soccar_gym.settings`: the player's settings (display, camera, controller, bindings), the file that keeps them, and where it is on each platform.
- `soccar_gym.engine`: `load_rocketsim(folder, manifest)` loads RocketSim with one folder of meshes per process, after checking every file against its manifest; `SoccarArena` is a soccar arena of one car a team or more, placed only by setting state and stepped a tick at a time, each tick's goal, touches and demolitions reported.
- `soccar_gym.arena_geometry`: the homemade arena as one triangle mesh (`build_homemade_soccar_arena`), and RocketSim's collision-mesh files: read, write, their SHA-256 manifest, and RocketSim's own mesh hash. RocketSim adds the floor, a ceiling plane and the side walls itself; the mesh is everything else (the curves into the walls and the ceiling, corner and back walls, the ceiling, the goals). `python -m soccar_gym.arena_geometry FOLDER` writes it, as `soccar_gym/collision_meshes/homemade/` holds it.
- `python -m soccar_gym.check_collision_meshes FOLDER`: describes each mesh file, loads the folder, measures how the arena plays (rest heights, a shot at each goal, a drive up a wall), and writes the folder's manifest and a report.
- [DUMPING_COLLISION_MESHES.md](DUMPING_COLLISION_MESHES.md): the brief for dumping Rocket League's own meshes on a Windows PC with the game, for a person or an agent such as Claude Code.

## Traps

- RocketSim reads its meshes once per process. A file it cannot parse leaves it unusable for the rest of the process, and an arena made before it is loaded reads a `collision_meshes` folder from the working directory; `load_rocketsim` checks first and loads explicitly.
- RocketSim's grid broadphase spends about a second building, first stepping and deleting each arena over a mesh that spans the whole field; `new_soccar_arena` uses Bullet's own broadphase, which costs nothing there.
- A ball whose velocity is exactly zero does not move until something touches it: the kickoff ball waits for its first touch, and the ball out of play after a goal waits behind a corner wall.
- Kickoffs and demolition respawns in RocketSim (`reset_kickoff`, `Car.respawn`, the automatic respawn) draw from a clock-seeded random generator. `SoccarArena` sets cars and the ball by state instead and turns the automatic respawn off.
- RocketSim steps an arena's cars in the order of a hash set of their addresses (`Arena::_cars`), so two arenas given the same states and controls part ways once cars touch or share a boost pad, unless that order is the same. `SoccarArena` keeps only arenas of one order (`engine._steps_cars_in`); an arena made with RocketSim directly, RLGym's engine included, has whatever order its cars' addresses give.
- An arena's first step ever is not like its later ones for a car set lower than it rests (a Dominus at a kickoff spot): it is pushed up less. Every `SoccarArena` has stepped before its first kickoff, so a match's first kickoff is like its others.

## Development

```bash
git clone https://github.com/hyruuk/soccar-gym
cd soccar-gym
uv sync
uv run soccar-play
uv run pytest
uv run ruff check .
```

The tests check the arena's mesh and how RocketSim plays it (rest heights, drives up every kind of wall onto the ceiling, goals, the goal frame, nothing leaving the arena); the match rules, event by event; each button's controls and which way RocketSim turns on them, the analog inputs, the dead zone and the sensitivities, and digital as analog pushed all the way; the bots: the chaser, whose turn it is at the ball, where the others wait, and stuck cars coming free; the arena's kickoffs of one to three cars a team, demolitions and respawns; the env, in each team size: Gymnasium's own checker, whole matches, the logged fields, and a match replayed identically in a second process; the camera and its settings; the frames: where the ball and the cars land on the screen, the shadow, the flames and the ball's spin, that drawing changes nothing, and the same pixels in a second process; the on-screen display, at each moment of a match; and the play window's inputs and options. CI runs them on Linux, macOS and Windows; the frames' tests skip where no OpenGL 3.3 context opens.

## License

MIT, in [LICENSE](LICENSE). RocketSim, by ZealanL, is MIT too; its Python bindings are by mtheall. The on-screen text is set in Russo One, by Jovanny Lemonad, under the SIL Open Font License ([soccar_gym/fonts/OFL.txt](soccar_gym/fonts/OFL.txt)).

Rocket League is a trademark of Psyonix. This project is not affiliated with or endorsed by Psyonix or Epic Games.
