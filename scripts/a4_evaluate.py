"""Assignment 4, Q3: run one version on the new test set and append the results to a CSV file.

Every case goes through the real ScoringService (eligibility, features from the database, second
validation, 300 ms time limit, output validation, policy, storage), on a fresh copy of the
simulated OpenEMR database, so response time and fallback are measured on the real path.

    V0  traditional points rule   (policy active_scorer = "rule"; no model)
    V1  Assignment 3 module       (code at git tag a3-final, model gbt-v1)
    V2  Assignment 4 module       (code at git tag a4-final, model gbt-v2)

Usage (from the repository root):
    python scripts/a4_evaluate.py --version V2 --run 1
    python scripts/a4_evaluate.py --version V1 --run 1 --src ../v1/src --model-dir models/gbt-v1
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2016, 6, 1)
FEATURES = [
    "age",
    "sex_male",
    "lead_days",
    "weekday",
    "facility_id",
    "prior_appts",
    "prior_noshows",
    "prior_noshow_rate",
]
COLUMNS = [
    "case_id",
    "group",
    "version",
    "run",
    "pc_eid",
    "reference",
    "output",
    "pass",
    "band",
    "source",
    "score",
    "rule_points",
    "needs_review",
    "event_type",
    "fallback_used",
    "model_version",
    "response_ms",
    "model_call_ms",
    "reasons",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, choices=["V0", "V1", "V2"])
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--src", default=str(ROOT / "src"), help="src folder of the code version to test")
    parser.add_argument("--model-dir", default=str(ROOT / "models" / "gbt-v2"))
    parser.add_argument("--testset", default=str(ROOT / "data" / "a4" / "new_testset.csv"))
    parser.add_argument("--base-db", default=str(ROOT / "data" / "openemr_sim.sqlite"))
    parser.add_argument("--out", default=str(ROOT / "reports" / "a4" / "results.csv"))
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.src).resolve()))
    from noshow_risk.data.db import connect
    from noshow_risk.data.repositories import Repositories
    from noshow_risk.rules.action_policy import Policy
    from noshow_risk.service.scoring_service import ScoringService

    print(f"{args.version}: code from {sys.modules['noshow_risk.data.db'].__file__}")

    with open(args.testset, encoding="utf-8") as handle:
        cases = list(csv.DictReader(handle))
    tmp = Path(tempfile.mkdtemp(prefix="a4eval_"))
    db = tmp / "sim.sqlite"
    shutil.copy(args.base_db, db)
    repos = Repositories(connect(db))

    base_policy = json.loads((ROOT / "config" / "policy.json").read_text(encoding="utf-8"))
    if args.version == "V0":
        scorer = None
        policy = Policy(**{**base_policy, "active_scorer": "rule"})
    else:
        from noshow_risk.ai.gbt_scorer import GradientBoostedScorer

        model_dir = Path(args.model_dir)
        card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
        row = repos.conn.execute(
            "SELECT id FROM noshow_model_version WHERE version_tag = ?", (card["version_tag"],)
        ).fetchone()
        model_id = row[0] if row else repos.models.register(card, "candidate")
        repos.models.activate(model_id, approved_by=1)
        policy = Policy(
            **{
                **base_policy,
                "high_threshold": card["suggested_thresholds"]["high"],
                "medium_threshold": card["suggested_thresholds"]["medium"],
                "active_scorer": "model",
            }
        )
        scorer = GradientBoostedScorer(model_dir)
    repos.policy.save(policy, user_id=1)

    logger = logging.getLogger(f"a4eval_{args.version}_{args.run}")
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    executor = ThreadPoolExecutor(max_workers=4)
    service = ScoringService(repos, scorer, TODAY, 300, executor, logger)

    # Warm-up on an appointment outside the test set (thread pool start, first SQLite pages).
    case_ids = {int(c["pc_eid"]) for c in cases}
    warm = next(
        r[0]
        for r in repos.conn.execute(
            "SELECT pc_eid FROM openemr_postcalendar_events WHERE pc_eventDate = '2016-06-01' ORDER BY pc_eid DESC"
        )
        if r[0] not in case_ids
    )
    service.score_appointment(warm)

    rows = []
    for case in cases:
        eid = int(case["pc_eid"])
        started = time.perf_counter()
        result = service.score_appointment(eid)
        elapsed = (time.perf_counter() - started) * 1000
        if result is None:
            raise SystemExit(f"{case['case_id']}: appointment {eid} was not scored (check eligibility)")
        for name in FEATURES:  # the service must see the same input as the test set describes
            want = float(case[name]) if case[name] != "" else math.nan
            got = result.features[name]
            got = math.nan if got is None else float(got)
            if not ((math.isnan(want) and math.isnan(got)) or math.isclose(want, got)):
                raise SystemExit(f"{case['case_id']}: feature {name} is {got}, test set says {want}")
        output = "call" if result.band.value == "high" else "no_call"
        rows.append(
            {
                "case_id": case["case_id"],
                "group": case["group"],
                "version": args.version,
                "run": args.run,
                "pc_eid": eid,
                "reference": case["reference"],
                "output": output,
                "pass": int(output == case["reference"]),
                "band": result.band.value,
                "source": result.source.value,
                "score": "" if result.score is None else result.score,
                "rule_points": "" if result.rule_points is None else result.rule_points,
                "needs_review": int(result.needs_review),
                "event_type": result.event_type.value,
                "fallback_used": "" if args.version == "V0" else int(result.source.value == "rule"),
                "model_version": result.model_version or "",
                "response_ms": round(elapsed, 3),
                "model_call_ms": result.latency_ms,
                "reasons": " | ".join(f"{r.text} ({r.effect})" for r in result.reasons),
            }
        )
    executor.shutdown(wait=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    passed = sum(r["pass"] for r in rows)
    print(f"{args.version} run {args.run}: {passed}/{len(rows)} passed -> {out}")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
