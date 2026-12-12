# Kilobyte

`kilobyte.py` in this folder is a port to Python of the bot **Kilobyte** by SubparNova, from
<https://github.com/SubparN0va/ByteBotpack> at commit `c13cf55`, under the MIT licence in
[LICENSE-kilobyte](LICENSE-kilobyte). `sampling.py` ports the way that bot draws an action,
which is part of its trainer, GigaLearn, in the same repository.

Ported: what the bot reads of a match, its table of actions and their masks, its table of
skills, its timing and its kickoffs, each from the source file that `kilobyte.py` names. The
bot's two weight files are not in this package: `soccar-bots fetch kilobyte` downloads them
from that repository at that commit, and RLBot's pack holds them too.
