"""Instruments-as-experts fusion (context-gated log pool, gated mixture, hierarchical lens tiers, baselines)."""
from sit_fuse.fusion.experts import (  # noqa: F401
    ExpertSpec, GatedLogPool, GatedMixture, HierarchicalPool, baseline_predict, rank_single_experts, make_model,
    oof_predict, leave_group_out, gate_summary, logit, sigmoid, sd_from_quantiles, LENSES)
