"""Moved: this module now lives in `eo_data_pull.pull_viirs_aerosol_type` (eo-data-pull repository).

Compatibility forwarder so existing imports, `python -m sit_fuse.preprocessing.data_pull.pull_viirs_aerosol_type` and `python <this file>` keep working
(including launcher plans whose command strings, and therefore done-marker hashes, must not change).
Scheduled for removal in SIT-FUSE 3.0; new code should import `eo_data_pull.pull_viirs_aerosol_type`.
"""
from sit_fuse._compat import forward

forward(__name__, "eo_data_pull.pull_viirs_aerosol_type")
