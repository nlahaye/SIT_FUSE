"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Cross-platform model transfer: apply a trained SIT-FUSE pipeline (encoder, heads, classifier, calibrators) to a
sister instrument with the same spectral design (e.g. GOES-18 ABI -> GOES-17 / GOES-16 ABI) and record what is known
about its skill and limits there.

    spectral         band equivalence between source and target (centre / width shift, SRF overlap) for the
                     channels the model actually uses (number_channels, delete_chans)
    domain_shift     input shift per band (in source-std units, KS, fraction outside the source range) and
                     cluster-occupancy shift of the head outputs (Jensen-Shannon, unseen clusters, confidence shift)
    recalibrate      target-only recalibration (temperature / Platt / isotonic) fitted on calibration pixels,
                     applied to p_1 and the ensemble quantile bands of geo rasters
    skill_card       source skill vs target skill, shift and band checks -> transfer_ok | recalibrate |
                     not_transferable | unscored, as JSON + Markdown
    production       writes a build_production_run.py YAML for the target platform from the source pipeline
"""
