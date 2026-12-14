"""Footprint/time-aware matchups with tri-state reference semantics and reference dependency maps."""
from sit_fuse.matchups.footprint import (  # noqa: F401
    POS, NEG, UNKNOWN, INVALID, ReferenceSpec, check_reference_semantics, apply_negative_rule,
    aggregate_to_footprint, match_points, build_matchup_table, dependency_map, independent_references, time_ok)
