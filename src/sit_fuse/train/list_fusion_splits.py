"""Moved: this module now lives in `sitfuse_firesmoke.train.list_fusion_splits` (sitfuse-firesmoke repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.train.list_fusion_splits` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_firesmoke.train.list_fusion_splits`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_firesmoke.train.list_fusion_splits")
