"""Assignment 4, Q3(c)/Q4(c): checks on the whole held-out test week that explain the 30-case results.

* band shares (High) of V1 and V2 on validation and test, and the size of the isotonic plateau
  that sits exactly on each version's High threshold;
* fixed-capacity ranking (recall@20%) of rule, V1 and V2 on the test week, overall and for
  patients who missed before (the A3 weakness that V2 targets);
* V1 and V2 retrained with 5 seeds (same code path, constraints on or off) to see the noise.

Usage:  python scripts/a4_extra_checks.py   -> reports/a4/extra_checks.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

from common import ROOT, load_all, split_masks
from noshow_risk.ai.gbt_scorer import GradientBoostedScorer
from noshow_risk.domain import FEATURE_NAMES
from noshow_risk.training import predict_bundle, recall_at, roc_auc_score, rule_points, train_bundle


def main() -> int:
    frame, features, valid = load_all()
    masks = split_masks(frame)
    y = frame["label"].to_numpy()
    va, te = (masks["val"] & valid).to_numpy(), (masks["test"] & valid).to_numpy()
    x = features[list(FEATURE_NAMES)].to_numpy(dtype=float)
    missed = (features["prior_noshows"] > 0).to_numpy()
    out: dict = {}

    for tag in ("gbt-v1", "gbt-v2"):
        scorer = GradientBoostedScorer(ROOT / "models" / tag)
        high = scorer.card["suggested_thresholds"]["high"]
        p_va, p_te = scorer.predict_many(x[va]), scorer.predict_many(x[te])
        top = np.zeros(te.sum(), dtype=bool)
        order = np.lexsort((np.random.default_rng(0).random(te.sum()), -p_te))
        top[order[: int(round(0.2 * te.sum()))]] = True
        out[tag] = {
            "high_threshold": high,
            "high_share_validation": float((p_va >= high).mean()),
            "high_share_test": float((p_te >= high).mean()),
            "plateau_at_threshold_validation": float(np.isclose(p_va, high, atol=5e-5).mean()),
            "plateau_at_threshold_test": float(np.isclose(p_te, high, atol=5e-5).mean()),
            "distinct_scores_test": int(len(np.unique(np.round(p_te, 6)))),
            "test_recall_at_20": recall_at(y[te], p_te),
            "test_roc_auc": float(roc_auc_score(y[te], p_te)),
            "test_recall_at_20_missed_before_group": float(y[te][top & missed[te]].sum() / y[te][missed[te]].sum()),
            "test_precision_of_high_band": float(y[te][p_te >= high].mean()),
            "test_recall_of_high_band": float(y[te][p_te >= high].sum() / y[te].sum()),
        }
    r_te = rule_points(features[te])
    top = np.zeros(te.sum(), dtype=bool)
    top[np.lexsort((np.random.default_rng(0).random(te.sum()), -r_te))[: int(round(0.2 * te.sum()))]] = True
    out["rule"] = {
        "test_recall_at_20": recall_at(y[te], r_te),
        "test_recall_at_20_missed_before_group": float(y[te][top & missed[te]].sum() / y[te][missed[te]].sum()),
        "high_share_test": float((r_te >= 5).mean()),
    }

    tr = (masks["train"] & valid).to_numpy()
    seeds = {"v1_no_constraints": [], "v2_monotonic": []}
    for seed in range(5):
        for name, cst in (("v1_no_constraints", {}), ("v2_monotonic", None)):
            bundle = train_bundle(features[tr], frame["label"][tr], features[va], frame["label"][va], seed, cst)
            seeds[name].append(recall_at(y[te], predict_bundle(bundle, features[te])))
    out["seeds_test_recall_at_20"] = {
        k: {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in seeds.items()
    }
    path = ROOT / "reports" / "a4" / "extra_checks.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
