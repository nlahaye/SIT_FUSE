"""Moved: this module now lives in `sitfuse_fiftyone.SimpleDatasetImporter` (sitfuse-fiftyone repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.viz.FiftyOne.SimpleDatasetImporter` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_fiftyone.SimpleDatasetImporter`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_fiftyone.SimpleDatasetImporter")
