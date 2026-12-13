"""Moved: this module now lives in `sitfuse_fiftyone.test_import` (sitfuse-fiftyone repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.viz.FiftyOne.test_import` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_fiftyone.test_import`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_fiftyone.test_import")
