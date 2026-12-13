"""Moved: this module now lives in `sitfuse_firesmoke.preprocessing.bin_goes_fire_gtiffs` (sitfuse-firesmoke repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.preprocessing.bin_goes_fire_gtiffs` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `sitfuse_firesmoke.preprocessing.bin_goes_fire_gtiffs`.
"""
from sit_fuse._compat import forward

forward(__name__, "sitfuse_firesmoke.preprocessing.bin_goes_fire_gtiffs")
