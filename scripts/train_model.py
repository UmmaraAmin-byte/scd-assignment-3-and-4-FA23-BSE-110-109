"""Train, calibrate and register a candidate model (the monthly job of A2, step 7).

Usage:  python scripts/train_model.py [--seed 42] [--tag gbt-2016-05-31]

Writes models/<tag>/model.joblib + model_card.json, a training snapshot
under data/snapshots/, and config/policy.json (thresholds chosen on the
validation set). The model is promoted to models/active only if it beats the
points rule on the validation set (requirement NFR-02).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime

import joblib

from common import ROOT, load_all, split_masks
from noshow_risk.ai.gbt_scorer import sha256_of
from noshow_risk.domain import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from noshow_risk.rules.business_rules import data_ready
from noshow_risk.training import (
    MONOTONIC,
    choose_thresholds,
    predict_bundle,
    probability_metrics,
    ranking_metrics,
    rule_points,
    train_bundle,
)

MIN_GAIN = 0.0  # NFR-02: candidate must beat the rule (recall@20 on validation)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="gbt-v1")
    args = parser.parse_args()

    frame, features, valid = load_all()
    masks = split_masks(frame)
    tr, va = masks["train"] & valid, masks["val"] & valid
    y = frame["label"]
    if not data_ready(int(tr.sum()), int(y[tr].sum())):
        print("Not enough labelled data: keep rule-only scoring.")
        return 2

    bundle = train_bundle(features[tr], y[tr], features[va], y[va], seed=args.seed)
    p_val = predict_bundle(bundle, features[va])
    model_m = ranking_metrics(y[va].to_numpy(), p_val) | probability_metrics(y[va].to_numpy(), p_val)
    rule_m = ranking_metrics(y[va].to_numpy(), rule_points(features[va]))

    # Thresholds: High = top 20% of validation scores, Medium = next 20% (no rounding up: D-02).
    high, medium = choose_thresholds(p_val)

    out_dir = ROOT / "models" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "model.joblib")

    snap_dir = ROOT / "data" / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap = snap_dir / f"train_{args.tag}.csv.gz"
    snapshot = features[tr].assign(label=y[tr], pc_eid=frame.loc[tr, "pc_eid"])
    snapshot.to_csv(snap, index=False, compression={"method": "gzip", "mtime": 0})

    beats_rule = model_m["recall_at_20"] - rule_m["recall_at_20"] > MIN_GAIN
    card = {
        "version_tag": args.tag,
        "algorithm": "HistGradientBoostingClassifier",
        "params": {"seed": args.seed},
        "monotonic_constraints": dict(MONOTONIC),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "calibration_method": "isotonic (validation set)",
        "file_uri": f"models/{args.tag}/model.joblib",
        "sha256": sha256_of(out_dir / "model.joblib"),
        "metrics": {"validation_model": model_m, "validation_rule": rule_m, "beats_rule": bool(beats_rule)},
        "suggested_thresholds": {"high": high, "medium": medium},
        "training_dataset": {
            "file_uri": str(snap.relative_to(ROOT)),
            "sha256": hashlib.sha256(snap.read_bytes()).hexdigest(),
            "row_count": int(tr.sum()),
            "noshow_count": int(y[tr].sum()),
            "period_start": str(frame.loc[tr, "event_date"].min().date()),
            "period_end": str(frame.loc[tr, "event_date"].max().date()),
        },
    }
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(json.dumps(card["metrics"], indent=2))
    print(f"thresholds: high={high} medium={medium}")

    if not beats_rule:
        print("REJECTED: candidate does not beat the rule on validation (NFR-02). Rule stays active.")
        return 1
    active = ROOT / "models" / "active"
    shutil.rmtree(active, ignore_errors=True)
    shutil.copytree(out_dir, active)
    policy = {
        "high_threshold": high,
        "medium_threshold": medium,
        "review_margin": 0.01,
        "extra_reminder_hours": 24,
        "review_window_days": 7,
        "active_scorer": "model",
        "rule_high_points": 5,
        "rule_medium_points": 3,
    }
    (ROOT / "config" / "policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    print(f"ACCEPTED: {args.tag} copied to models/active; config/policy.json updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
