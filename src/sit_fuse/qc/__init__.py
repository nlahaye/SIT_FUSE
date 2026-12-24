"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Observation quality control for any SIT-FUSE input, applied before scenes are used for training, context assignment,
evaluation or fusion. Instrument-agnostic; task repositories (e.g. sitfuse-firesmoke) supply per-instrument rules.

    channel_qc       per-channel radiometric / spectral checks: fill, range, saturation (optionally "censored
                     signal" rather than bad, e.g. MWIR over active fire), noise / SNR, striping (and removable
                     scan-line striping via destripe_lines), spectral
                     discontinuities, low-information absorption bands, interband registration
    polarization_qc  Stokes consistency (DoLP <= 1, I >= sqrt(Q^2 + U^2)), supplied-vs-computed DoLP, I vs IPOL,
                     AoLP range, per-view timing and geometry, view-to-view surface registration
    geolocation_qc   navigation sanity (spacing, jumps, fold-overs, turns) and image-to-reference registration over
                     stable surface features: tile offsets, translation / affine fit with withheld tiles,
                     residuals in metres and relative to the analysis footprint -> accepted / restricted / rejected
    ledger           per-scene, per-gate acceptance ledger (reasons kept), channel drop lists and the gate used
                     downstream (which scenes / channels / scales each analysis may use)

Measurement QC (Gate A) and geolocation QC (Gate B) are separate: passing one does not imply passing the other.
"""
from sit_fuse.qc.channel_qc import ChannelRules, destripe_lines, run_channel_qc  # noqa: F401
from sit_fuse.qc.geolocation_qc import GeolocationRules, run_geolocation_qc, nav_sanity  # noqa: F401
from sit_fuse.qc.polarization_qc import PolarizationRules, run_polarization_qc, multiview_qc  # noqa: F401
from sit_fuse.qc.ledger import QCLedger  # noqa: F401
from sit_fuse.qc.status import ACCEPTED, RESTRICTED, REJECTED, GOOD, LOW_INFO, CENSORED, BAD, worst  # noqa: F401
