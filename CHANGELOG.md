# SIT_FUSE changes, 2026-12-22: QC on map-projected lines, discrete-band imagers and night scenes

- sit_fuse.qc.channel_qc
  - Invalid / fill / saturation fractions are computed over the sensed footprint (pixels where any channel is finite and not fill), not the whole raster. Ortho / terrain-projected lines (AVIRIS ort_img, AirMSPI L1B2) are mostly fill outside the swath. `footprint_relative: false` restores the old behaviour; the scene result reports `footprint_frac`.
  - Striping line offsets use the mean of valid neighbouring lines (normalised convolution), so swath edges do not register as striping.
  - Spectral spike / spectrometer-join checks run only over reflective channels with spectrometer-like sampling (median spacing <= `max_spectral_spacing_nm`, default 30). Discrete-band imagers (MASTER, eMAS, ABI, SLSTR) are skipped.
  - Interband registration: emissive bands are registered to an emissive reference, reflective to reflective; consensus correction per group.
  - New `sza` argument: when the median solar zenith > `night_sza_deg` (85), reflective channels are `low_information` ("night"), not bad.
- sit_fuse.qc.polarization_qc: masked fraction over the footprint of I / Q / U, not the raster.
- tests/test_qc_footprint.py: rotated-footprint, discrete-band, night and polarization-footprint cases.
- Striping / detector-period power: a channel is bad only when the line-offset anisotropy exceeds `max_striping_ratio` and the std of the line offsets exceeds `min_striping_amplitude` (default 0.5) times the pixel noise sigma. The ratio alone flagged clean scenes whose cross-direction offsets are ~0. New channel column `striping_amplitude`.
- polarization_qc: `ipol_rel_diff` compares IPOL with the Stokes polarized radiance sqrt(Q^2 + U^2) (relative to I). It compared IPOL with I, which differ by the factor DOLP, so every polarized band would fail once Q / U were read.
