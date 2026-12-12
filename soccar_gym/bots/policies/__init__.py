"""Bots that are a trained policy run inside the match: a network's forward pass in numpy,
what it reads of a match, the actions it chooses among, and when it decides.

- :mod:`~soccar_gym.bots.policies.network`: a multilayer perceptron read from files that
  LibTorch saved, with numpy alone.
- :mod:`~soccar_gym.bots.policies.sampling`: an action drawn from a policy's logits.
- :mod:`~soccar_gym.bots.policies.kilobyte`: Kilobyte, a bot of the RLBot community by
  SubparNova (MIT licence), ported from its C++ source.
"""
