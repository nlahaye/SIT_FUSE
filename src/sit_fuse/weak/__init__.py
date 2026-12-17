"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Weak supervision for context assignment: P(context | cluster) from coarse, fallible reference products observed
at their own footprints, each with an explicit error model. It is an alternative to the reference-overlap
assignment (zonal histogram + class compare / cluster x class counts) at the same slot: cluster maps in,
P(context | cluster) out, same downstream products, UQ, fusion and tracking.

    footprint_ops   fine pixel -> coarse reference cell operators (box / PSF, sub-pixel shifts)
    error_models    per-reference detection / commission models with literature priors; Dawid-Skene consensus
    assign          WeakContextAssigner: penalised likelihood over cluster probabilities and error parameters,
                    alignment marginalised over candidate shifts, bootstrap + prior-swap uncertainty
    lsr             label super-resolution (LSR-style) loss for patch networks (E4 expert)
    self_train      persistence-based pseudo labels (E5)
    synthetic       synthetic degradation / recovery test
    evaluate        skill beyond the teacher by sub-pixel size bins, calibration per regime, risk-coverage,
                    disagreement audit
    run_weak_assign CLI (index / fit / apply / synthetic / evaluate / summary), resumable

With pixel footprints, no offset and a perfect reference the assigner reduces to the cluster x class count
fraction of the current method (tests/test_weak_assign.py).
"""
from sit_fuse.weak.assign import Observation, WeakContextAssigner, count_assignment  # noqa: F401
from sit_fuse.weak.error_models import ErrorModel, PRESETS, dawid_skene  # noqa: F401
from sit_fuse.weak.footprint_ops import footprint_index, footprint_matrix, pixel_matrix  # noqa: F401
