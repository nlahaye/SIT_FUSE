"""Moved: this module now lives in `sitfuse_habs.followon.goes_ocean` (sitfuse-habs repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.pipelines.habs.followon.goes_ocean` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_habs.followon.goes_ocean`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_habs.followon.goes_ocean")
