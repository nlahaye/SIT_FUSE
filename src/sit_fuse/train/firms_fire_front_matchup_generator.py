"""Moved: this module now lives in `sitfuse_firesmoke.train.firms_fire_front_matchup_generator` (sitfuse-firesmoke repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.train.firms_fire_front_matchup_generator` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_firesmoke.train.firms_fire_front_matchup_generator`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_firesmoke.train.firms_fire_front_matchup_generator")
