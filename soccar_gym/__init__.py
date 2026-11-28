"""Rocket League-style soccar as a Gymnasium env, on RocketSim physics and a homemade arena."""

import gymnasium

gymnasium.register(id="Soccar-v0", entry_point="soccar_gym.env:SoccarEnv")
