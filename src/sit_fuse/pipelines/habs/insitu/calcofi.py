"""Moved: this module now lives in `sitfuse_habs.insitu.calcofi` (sitfuse-habs repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.pipelines.habs.insitu.calcofi` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_habs.insitu.calcofi`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_habs.insitu.calcofi")
