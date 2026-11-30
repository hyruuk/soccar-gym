# Beast from the East

The files in this folder are the bot **Beast from the East** by NicEastvillage, from
<https://github.com/NicEastvillage/RLBot-Beast> at commit `bc22b3c` (its `beastbot/` folder,
version `eastvillage/beast/v2.3.0`), under the MIT licence in [LICENSE](LICENSE).

Changed here, and nothing else: each import of the bot's own modules names them inside this
package (`soccar_gym.bots.beast.utility`, not `utility`), each import from `rlbot_flatbuffers` or
`rlbot.managers` reads `soccar_gym.bots.rlbot` instead, which stands in for the parts of RLBot
the bot uses, and the four folders have an empty `__init__.py`. The bot's logo and its RLBot
configuration files are left out.
