"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Cross-scale, cross-expert tracking of probabilistic objects (any target).

    objects     superlevel-set objects of probability fields, split-tree persistence, cluster histograms
    correspond  cluster crosswalks between experts (co-location OT, spatial Sinkhorn, Gromov-Wasserstein)
    motion      motion providers (unbalanced-OT displacement, wind), parallax, solar zenith
    associate   tracking graph (continuation, birth, death, merge, split, unobserved), measurement updates
    metrics     overlap / boundary distances (fire_spread_compare definitions), growth fronts, continuity,
                calibration, paired bootstrap
    run_tracking  config-driven stages (objects, crosswalk, motion, tracks, updates, evaluate)
"""
