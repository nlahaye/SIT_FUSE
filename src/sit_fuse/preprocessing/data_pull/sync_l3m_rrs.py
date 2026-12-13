"""Moved: this module now lives in `eo_data_pull.sync_l3m_rrs` (eo-data-pull repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.preprocessing.data_pull.sync_l3m_rrs` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `eo_data_pull.sync_l3m_rrs`.
"""
from sit_fuse._compat import forward

forward(__name__, "eo_data_pull.sync_l3m_rrs")
