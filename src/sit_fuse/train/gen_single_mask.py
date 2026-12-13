"""Moved: this module now lives in `sitfuse_firesmoke.train.gen_single_mask` (sitfuse-firesmoke repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.train.gen_single_mask` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_firesmoke.train.gen_single_mask`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_firesmoke.train.gen_single_mask")
