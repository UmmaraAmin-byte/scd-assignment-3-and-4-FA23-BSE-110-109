"""Assignment 4, Q1(b): build the new test set of 30 cases (15 common, 10 rare, 5 difficult).

Each case is a profile of appointment ("appointments like this one"). Its reference answer
comes from real outcomes: the observed no-show rate of all appointments in the held-out test
week (1-8 June 2016) that match the profile. No model was trained or tuned on that week.

    reference = "call"     if the cohort's observed no-show rate >= CALL_RATE (0.30)
                "no_call"  otherwise

The input given to every version is one real appointment from the cohort: the member closest
to the cohort median that exists in the simulated OpenEMR database (booked on or before the
clinic date 2016-06-01). That appointment is left out when the cohort rate is computed.

Usage:  python scripts/a4_build_testset.py      -> data/a4/new_testset.csv
"""

from __future__ import annotations

import math
import random
import sqlite3
import sys

import numpy as np
import pandas as pd

from common import CLINIC_TODAY, ROOT, load_all, split_masks

CALL_RATE = 0.30  # see report Q1(c): a call is worth making when >= 30% of such appointments are missed
OUT = ROOT / "data" / "a4" / "new_testset.csv"


def age(lo: int, hi: int = 200):
    return lambda d: d.age.between(lo, hi)


def lead(lo: int, hi: int = 9999):
    return lambda d: d.lead_days.between(lo, hi)


FIRST = lambda d: d.prior_appts == 0  # noqa: E731
RETURNING_NO_MISS = lambda d: (d.prior_appts > 0) & (d.prior_noshows == 0)  # noqa: E731
MISSED = lambda d: d.prior_noshows > 0  # noqa: E731

# (case id, group, description, list of conditions)
CASES = [
    ("NT-01", "common", "Child 0-12, same-day booking, first visit", [age(0, 12), lead(0, 0), FIRST]),
    ("NT-02", "common", "Adult 31-60, same-day, returning, never missed", [age(31, 60), lead(0, 0), RETURNING_NO_MISS]),
    ("NT-03", "common", "Older adult 61+, same-day, first visit", [age(61), lead(0, 0), FIRST]),
    ("NT-04", "common", "Young adult 13-30, same-day, first visit", [age(13, 30), lead(0, 0), FIRST]),
    (
        "NT-05",
        "common",
        "Older adult 61+, 1-7 days ahead, returning, never missed",
        [age(61), lead(1, 7), RETURNING_NO_MISS],
    ),
    (
        "NT-06",
        "common",
        "Adult 31-60, 1-7 days ahead, returning, never missed",
        [age(31, 60), lead(1, 7), RETURNING_NO_MISS],
    ),
    ("NT-07", "common", "Older adult 61+, 8-30 days ahead, first visit", [age(61), lead(8, 30), FIRST]),
    ("NT-08", "common", "Adult 31-60, 1-7 days ahead, first visit", [age(31, 60), lead(1, 7), FIRST]),
    ("NT-09", "common", "Young adult 13-30, 8-30 days ahead, first visit", [age(13, 30), lead(8, 30), FIRST]),
    ("NT-10", "common", "Young adult 13-30, 31+ days ahead, first visit", [age(13, 30), lead(31), FIRST]),
    ("NT-11", "common", "Adult 18-30, 15-30 days ahead, first visit", [age(18, 30), lead(15, 30), FIRST]),
    ("NT-12", "common", "Young adult 13-30, 8-30 days ahead, missed before", [age(13, 30), lead(8, 30), MISSED]),
    (
        "NT-13",
        "common",
        "Young adult 13-30, 8-30 days ahead, returning, never missed",
        [age(13, 30), lead(8, 30), RETURNING_NO_MISS],
    ),
    ("NT-14", "common", "Adult 31-60, 15-30 days ahead, missed before", [age(31, 60), lead(15, 30), MISSED]),
    ("NT-15", "common", "Child 0-12, 8-30 days ahead, missed before", [age(0, 12), lead(8, 30), MISSED]),
    ("NT-16", "rare", "Very old patient (90+), booked ahead", [age(90), lead(1)]),
    ("NT-17", "rare", "Baby under 1 year, 8+ days ahead", [age(0, 0), lead(8)]),
    (
        "NT-18",
        "rare",
        "Returning patient booked 31+ days ahead (long lead with history)",
        [lead(31), lambda d: d.prior_appts > 0],
    ),
    (
        "NT-19",
        "rare",
        "Small facility (<300 appointments in the dataset), booked ahead",
        [lambda d: d.facility_size < 300, lead(1)],
    ),
    ("NT-20", "rare", "Small facility (<300 appointments), same-day", [lambda d: d.facility_size < 300, lead(0, 0)]),
    ("NT-21", "rare", "Frequent visitor (10+ earlier visits), same-day", [lambda d: d.prior_appts >= 10, lead(0, 0)]),
    ("NT-22", "rare", "Missed 3 or more earlier visits, booked ahead", [lambda d: d.prior_noshows >= 3, lead(1)]),
    (
        "NT-23",
        "rare",
        "Missed every earlier visit (2+ visits), booked ahead",
        [lambda d: (d.prior_appts >= 2) & (d.prior_noshow_rate == 1.0), lead(1)],
    ),
    ("NT-24", "rare", "Male teenager 13-17, 8+ days ahead", [lambda d: d.sex_male == 1, age(13, 17), lead(8)]),
    ("NT-25", "rare", "Baby under 1 year, 1-7 days ahead", [age(0, 0), lead(1, 7)]),
    (
        "NT-26",
        "difficult",
        "Young adult 13-30 who missed 2+ visits, but booked same-day",
        [age(13, 30), lead(0, 0), lambda d: d.prior_noshows >= 2],
    ),
    (
        "NT-27",
        "difficult",
        "Older adult 61+ who missed 2+ visits, booked 1-7 days ahead",
        [age(61), lead(1, 7), lambda d: d.prior_noshows >= 2],
    ),
    (
        "NT-28",
        "difficult",
        "Adult 31-60 who missed 2+ visits, but booked same-day",
        [age(31, 60), lead(0, 0), lambda d: d.prior_noshows >= 2],
    ),
    (
        "NT-29",
        "difficult",
        "Frequent visitor (10+ visits) with a missed visit, 1-7 days ahead",
        [lambda d: (d.prior_appts >= 10) & (d.prior_noshows >= 1), lead(1, 7)],
    ),
    (
        "NT-30",
        "difficult",
        "Child 0-12 who missed before, booked only 1-7 days ahead",
        [age(0, 12), lead(1, 7), MISSED],
    ),
]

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


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


A3_REPORT_EXAMPLES = {5789968, 5755176, 5759718, 5698242, 5629646, 5761570, 5761571}  # A3 Table 6.6, run demo


def a3_used_pc_eids(frame: pd.DataFrame, features: pd.DataFrame, valid: pd.Series) -> set[int]:
    """Appointments that an Assignment 3 test used as input: they may not be new test cases."""
    used = set(A3_REPORT_EXAMPLES)
    test = split_masks(frame)["test"] & valid
    used |= set(frame.loc[features[test].sample(500, random_state=0).index, "pc_eid"])  # TC-27
    in_db = valid & (frame["booked_at"].dt.normalize() <= CLINIC_TODAY)
    used |= {int(frame.at[i, "pc_eid"]) for i in random.Random(0).sample(list(np.flatnonzero(in_db)), 2000)}  # TC-40
    sim = ROOT / "data" / "openemr_sim.sqlite"
    if not sim.exists():
        raise SystemExit("run scripts/build_sim_db.py --today 2016-06-01 first")
    with sqlite3.connect(sim) as conn:  # TC-31: first 1,000 appointments from the clinic date
        sql = (
            "SELECT pc_eid FROM openemr_postcalendar_events "
            "WHERE pc_eventDate >= '2016-06-01' ORDER BY pc_eid LIMIT 1000"
        )
        used |= {r[0] for r in conn.execute(sql)}
    return used


def representative(cohort: pd.DataFrame) -> pd.Series:
    """Member closest to the cohort median (scaled by the IQR); ties -> smallest pc_eid."""
    cols = ["age", "lead_days", "prior_appts", "prior_noshows"]
    med = cohort[cols].median()
    iqr = (cohort[cols].quantile(0.75) - cohort[cols].quantile(0.25)).replace(0, 1.0)
    dist = ((cohort[cols] - med).abs() / iqr).sum(axis=1)
    pool = cohort[cohort.in_sim_db & ~cohort.used_in_a3].assign(dist=dist)
    if pool.empty:
        raise ValueError("no new input left for this profile (all used by Assignment 3 or not in the database)")
    return pool.sort_values(["dist", "pc_eid"]).iloc[0]


def main() -> int:
    frame, features, valid = load_all()
    test = split_masks(frame)["test"] & valid
    d = features[test].copy()
    d["pc_eid"] = frame.loc[test, "pc_eid"].to_numpy()
    d["label"] = frame.loc[test, "label"].to_numpy()
    d["facility_size"] = d.facility_id.map(frame.groupby("facility_id").size())
    used = a3_used_pc_eids(frame, features, valid)
    d["used_in_a3"] = d.pc_eid.isin(used)
    d["in_sim_db"] = (frame.loc[test, "booked_at"].dt.normalize() <= pd.Timestamp(CLINIC_TODAY)).to_numpy()

    rows = []
    for case_id, group, text, conds in CASES:
        mask = np.ones(len(d), dtype=bool)
        for cond in conds:
            mask &= cond(d).to_numpy()
        cohort = d[mask]
        rep = representative(cohort)
        others = cohort[cohort.pc_eid != rep.pc_eid]
        n, k = len(others), int(others.label.sum())
        rate = k / n
        low, high = wilson(k, n)
        rows.append(
            {
                "case_id": case_id,
                "group": group,
                "description": text,
                "cohort_n": n,
                "cohort_noshows": k,
                "cohort_rate": round(rate, 4),
                "ci95_low": round(low, 4),
                "ci95_high": round(high, 4),
                "reference": "call" if rate >= CALL_RATE else "no_call",
                "certainty": "borderline" if low < CALL_RATE <= high else "clear",
                "pc_eid": int(rep.pc_eid),
                **{f: rep[f] for f in FEATURES},
                "outcome_of_input": "no_show" if rep.label else "attended",
            }
        )
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(
        out[
            ["case_id", "group", "cohort_n", "cohort_rate", "ci95_low", "ci95_high", "reference", "certainty", "pc_eid"]
        ].to_string(index=False)
    )
    print(f"A3 inputs excluded: {len(used)}; overlap of new inputs with them: {len(set(out.pc_eid) & used)}")
    print(f"\n{(out.reference == 'call').sum()} call / {(out.reference == 'no_call').sum()} no_call -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
