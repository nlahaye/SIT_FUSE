"""
Skill card of a transferred expert: what is known about its skill and limits on the target platform.

Inputs
    source     known skill of the source pipeline on its own held-out data ({metric: value}, e.g. from the source
               evaluation summary; metrics brier, ece, auprc, auroc, f1, iou, recall, base_rate), plus notes
    target     held-out metrics on the target platform against independent references ({ref: {metric: value}}),
               frozen and (optional) recalibrated
    bands      spectral.band_equivalence() rows; shift: domain_shift.shift_report() pooled numbers + level
    qc         channel-QC restrictions applied (e.g. GOES-17 loop-heat-pipe hours for the bands the model uses)
Decision
    not_transferable  a used band fails the equivalence check, or ranking skill is lost on the target
                      (auprc lift over base rate < min_lift or auroc < min_auroc), or required bands are missing
    recalibrate       ranking kept and the recalibrated variant was selected on the calibration split (cross-fitted
                      NLL / ECE gain); its test-split metrics are reported, never used for the choice
    transfer_ok       ranking kept with the frozen variant selected (model used as is); an ece above max_ece is
                      reported as a limitation
    unscored          no independent target reference with enough held-out groups: shift and band checks only;
                      the expert may be used as an unvalidated input, never as a judge or teacher
"""
from __future__ import annotations

import json
import math
import os

DEFAULT_RULES = dict(min_auroc=0.7, min_lift=1.5, max_ece=0.1, max_rel_brier_loss=0.25, min_groups=3,
                     ece_gain=0.01)


def _f(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _ranking_ok(m, r):
    auroc, auprc, br = _f(m.get("auroc")), _f(m.get("auprc")), _f(m.get("base_rate"))
    why = []
    ok = True
    if auroc is not None and auroc < r["min_auroc"]:
        ok, why = False, why + [f"auroc {auroc:.3f} < {r['min_auroc']}"]
    if auprc is not None and br:
        lift = auprc / br
        if lift < r["min_lift"]:
            ok, why = False, why + [f"PR-AUC lift {lift:.2f} < {r['min_lift']}"]
    if auroc is None and auprc is None:
        ok, why = None, ["no ranking metric"]
    return ok, why


def decide(source: dict, frozen: dict, recal: dict | None = None, selected: str = "frozen", bands=None,
           shift_level="unknown", missing_bands=(), rules: dict | None = None) -> dict:
    """frozen / recal: held-out (test split) metrics on the decision reference of the target (n_groups included).
    selected ('frozen' | 'recal') must come from the calibration split (cross-fitted), never from these test
    metrics, so the test numbers stay an unbiased estimate of the chosen variant."""
    r = DEFAULT_RULES | (rules or {})
    if missing_bands:
        return dict(status="not_transferable", selected=None,
                    reasons=[f"target inputs lack bands {list(missing_bands)} the model uses"])
    fails = [b for b in (bands or []) if b.get("status") == "fail"]
    if fails:
        return dict(status="not_transferable", selected=None,
                    reasons=[f"band {b['band']}: {b.get('reason')}" for b in fails])
    use = recal if (selected == "recal" and recal) else frozen
    if not use or (_f(use.get("n_groups")) or 0) < r["min_groups"]:
        return dict(status="unscored", selected=selected,
                    reasons=[f"fewer than {r['min_groups']} independent held-out groups on the target",
                             f"input / cluster shift {shift_level}"])
    ok, reasons = _ranking_ok(use, r)
    if ok is False:
        return dict(status="not_transferable", selected=None, reasons=reasons + [f"shift {shift_level}"])
    sb, bu = _f((source or {}).get("brier")), _f(use.get("brier"))
    if sb and bu and (bu - sb) / sb > r["max_rel_brier_loss"]:
        reasons.append(f"Brier {bu:.3f} vs source {sb:.3f} (> {r['max_rel_brier_loss']:.0%} worse)")
    e = _f(use.get("ece"))
    if e is not None and e > r["max_ece"]:
        reasons.append(f"ece {e:.3f} > {r['max_ece']}: probabilities need care (use the q05 / q95 bands)")
    reasons.append(f"input / cluster shift {shift_level}")
    return dict(status="recalibrate" if selected == "recal" else "transfer_ok", selected=selected, reasons=reasons)


def render_md(card: dict) -> str:
    L = [f"# Transfer skill card: {card.get('name', '')}", "",
         f"Source: {card.get('source_platform')} -> target: {card.get('target_platform')} "
         f"({card.get('target_kind', '')})", "",
         f"Status: **{card['decision']['status']}** (selected variant: {card['decision'].get('selected')})", ""]
    L += [f"- {x}" for x in card["decision"].get("reasons", [])]
    src = card.get("source_skill") or {}
    if src:
        L += ["", "## Source skill (source platform, held-out)", ""]
        L += [f"- {k}: {v}" for k, v in src.items()]
    for nm in ("frozen", "recal"):
        t = (card.get("target_skill") or {}).get(nm)
        if t:
            L += ["", f"## Target skill ({nm}, held-out, independent references)", "",
                  "| reference | " + " | ".join(k for k in ("brier", "ece", "auprc", "auroc", "f1", "recall",
                                                              "n_known", "n_groups")) + " |",
                  "|---" * 9 + "|"]
            for ref, m in t.items():
                L.append(f"| {ref} | " + " | ".join(_fmt(m.get(k)) for k in ("brier", "ece", "auprc", "auroc", "f1",
                                                                            "recall", "n_known", "n_groups")) + " |")
    if card.get("bands"):
        L += ["", "## Band equivalence (bands the model uses)", "", "| band | status | reason |", "|---|---|---|"]
        L += [f"| C{int(b['band']):02d} | {b.get('status')} | {b.get('reason', '')} |" for b in card["bands"]]
    sh = card.get("shift") or {}
    if sh:
        L += ["", f"## Domain shift: {sh.get('level')}", ""] + [f"- {x}" for x in sh.get("reasons", [])]
        for k in ("max_abs_smd", "max_frac_out"):
            if k in sh:
                L.append(f"- {k}: {_fmt(sh[k])}")
        for k, v in (sh.get("heads") or {}).items():
            L.append(f"- heads {k}: {_fmt(v)}")
        for s, v in (sh.get("strata") or {}).items():
            L.append(f"- stratum {s}: max |smd| {_fmt(v.get('max_abs_smd'))}, js {_fmt((v.get('heads') or {}).get('js'))}")
    if card.get("qc"):
        L += ["", "## Channel QC applied", ""] + [f"- {x}" for x in card["qc"]]
    if card.get("recalibration"):
        c = card["recalibration"]
        L += ["", "## Target recalibration (calibration split only)", "",
              f"- method {c.get('method')}, n {c.get('n')}, positives {c.get('n_pos')}, "
              f"NLL {_fmt(c.get('nll_before'))} -> {_fmt(c.get('nll_after'))} {c.get('reason', '')}"]
    if card.get("limitations"):
        L += ["", "## Known limitations", ""] + [f"- {x}" for x in card["limitations"]]
    return "\n".join(L) + "\n"


def _fmt(v):
    f = _f(v)
    return "" if f is None else (f"{f:.3f}" if abs(f) < 1000 else f"{f:.0f}")


def write_card(card: dict, out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    j, m = os.path.join(out_dir, "transfer_card.json"), os.path.join(out_dir, "transfer_card.md")
    with open(j, "w") as f:
        json.dump(card, f, indent=2, default=str)
    with open(m, "w") as f:
        f.write(render_md(card))
    return j, m
