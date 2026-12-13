"""Moved: this module now lives in `sitfuse_firesmoke.train.attach_references` (sitfuse-firesmoke repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.train.attach_references` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_firesmoke.train.attach_references`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_firesmoke.train.attach_references")
