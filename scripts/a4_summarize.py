"""Assignment 4, Q3(a,b) and Q4(a): every figure in the report, computed from reports/a4/results.csv.

Usage:  python scripts/a4_summarize.py   -> reports/a4/summary.json (and a printed summary)
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from common import ROOT

PRICE_PER_VCPU_HOUR = 0.05  # USD; an assumed price for one cloud vCPU-hour (not a quote), see report Q3(a)


def class_metrics(run: pd.DataFrame) -> dict:
    out = {}
    for cls in ("call", "no_call"):
        predicted = run.output == cls
        actual = run.reference == cls
        tp = int((predicted & actual).sum())
        out[cls] = {
            "tp": tp,
            "predicted": int(predicted.sum()),
            "actual": int(actual.sum()),
            "precision": tp / predicted.sum() if predicted.sum() else None,
            "recall": tp / actual.sum() if actual.sum() else None,
        }
    return out


def box(a: pd.Series, b: pd.Series) -> dict:
    """a = V2 pass (0/1) by case, b = other version pass by case."""
    return {
        "v2_pass_other_pass": int(((a == 1) & (b == 1)).sum()),
        "v2_pass_other_fail": int(((a == 1) & (b == 0)).sum()),
        "v2_fail_other_pass": int(((a == 0) & (b == 1)).sum()),
        "v2_fail_other_fail": int(((a == 0) & (b == 0)).sum()),
        "v2_pass_other_fail_cases": sorted(a[(a == 1) & (b == 0)].index),
        "v2_fail_other_pass_cases": sorted(a[(a == 0) & (b == 1)].index),
        "both_fail_cases": sorted(a[(a == 0) & (b == 0)].index),
    }


def main() -> int:
    res = pd.read_csv(ROOT / "reports" / "a4" / "results.csv")
    summary: dict = {"versions": {}}
    for version, rows in res.groupby("version"):
        run1 = rows[rows.run == 1]
        per_run = {int(r): int(g["pass"].sum()) for r, g in rows.groupby("run")}
        same = rows.groupby("case_id")["pass"].nunique()
        med = float(run1.response_ms.median())
        summary["versions"][version] = {
            "runs": sorted(per_run),
            "passed_per_run": per_run,
            "pass_rate_run1": float(run1["pass"].mean()),
            "by_group_run1": {
                g: {"passed": int(x["pass"].sum()), "cases": len(x)} for g, x in run1.groupby("group", sort=False)
            },
            "class_metrics_run1": class_metrics(run1),
            "consistent_cases": int((same == 1).sum()),
            "fallback_run1": None if version == "V0" else int(run1.fallback_used.sum()),
            "fallback_all_runs": None if version == "V0" else int(rows.fallback_used.sum()),
            "response_ms_run1": {"median": med, "slowest": float(run1.response_ms.max())},
            "response_ms_all_runs": {
                "median": float(rows.response_ms.median()),
                "slowest": float(rows.response_ms.max()),
            },
            "cost_per_1000_usd": {
                "cpu_seconds": med * 1000 / 1000,
                "price_per_vcpu_hour": PRICE_PER_VCPU_HOUR,
                "usd": med * 1000 / 1000 / 3600 * PRICE_PER_VCPU_HOUR,
                "api_cost": 0.0,
            },
        }
    by_case = res[res.run == 1].pivot(index="case_id", columns="version", values="pass")
    summary["v2_vs_v0"] = box(by_case["V2"], by_case["V0"])
    summary["v2_vs_v1"] = box(by_case["V2"], by_case["V1"])

    v1, v2 = summary["versions"]["V1"], summary["versions"]["V2"]
    lost = len(summary["v2_vs_v1"]["v2_fail_other_pass_cases"])
    summary["criteria_v2"] = {
        "A1_pass_rate_ge_70": v2["pass_rate_run1"] >= 0.70,
        "A2_no_loss_vs_v1": v2["passed_per_run"][1] >= v1["passed_per_run"][1] and lost <= 1,
        "A3_call_recall_ge_60": v2["class_metrics_run1"]["call"]["recall"] >= 0.60,
        "A4_consistency_100": v2["consistent_cases"] == 30,
        "A5_time_median_le_50_slowest_le_300": v2["response_ms_all_runs"]["median"] <= 50
        and v2["response_ms_all_runs"]["slowest"] <= 300,
        "A6_no_fallback": v2["fallback_all_runs"] == 0,
    }
    path = ROOT / "reports" / "a4" / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
