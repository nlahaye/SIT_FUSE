"""Moved: this module now lives in `sitfuse_habs.train.pin_matchup_splits` (sitfuse-habs repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.train.pin_matchup_splits` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_habs.train.pin_matchup_splits`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_habs.train.pin_matchup_splits")
