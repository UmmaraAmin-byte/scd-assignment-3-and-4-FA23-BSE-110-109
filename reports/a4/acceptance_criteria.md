# Assignment 4, Q1(c): pass rule and acceptance criteria

Written and committed before any version was run on the new test set (see the commit date of this
file; the results file reports/a4/results.csv is added in a later commit).

## Module and output

Module: no-show risk scoring (RiskScorer + deterministic ActionPolicy), requirement REQ-07 (High
results go to a confirmation call) and REQ-20 (model must beat the rule).
Type: classifies. Each version answers one question per appointment: **call** (band High, the
appointment goes to the Risk Review Queue for a confirmation call) or **no call** (band Medium or
Low).

## Pass rule for one output

An output passes when it matches the reference label of the case:

* reference = **call** when the observed no-show rate of the case's cohort in the held-out test
  week (1-8 June 2016) is at least 0.30; otherwise **no call**;
* output = **call** when the version returns band High; otherwise **no call**.

Why 0.30: the active High threshold of V1 is 0.2955 (calibrated probability), and the
Assignment 3 call list reached a precision of 33%. A call is therefore treated as worthwhile when
roughly one in three such appointments is missed. One fixed cut is used for every version, so
V2's own threshold does not move the reference.

Measures: pass rate (overall, common, rare, difficult), precision and recall for each class
(call, no call), consistency over three runs, fallback count, median and slowest response time,
estimated cost per 1,000 requests.

## Minimum results V2 must reach

| # | Criterion | Minimum | Reason for the number |
|---|-----------|---------|-----------------------|
| A1 | Pass rate, all 30 cases (run 1) | >= 70% (21 of 30) | The 5 difficult cases are built to mislead; 21 allows those 5 plus 4 more errors among the 25 common and rare cases. |
| A2 | No loss against V1 | V2 passes >= as many cases as V1, and at most 1 case passes in V1 but fails in V2 | One targeted improvement must not trade away cases that already worked. |
| A3 | Recall of the call class | >= 60% (8 of 12) | Missing a call case means no confirmation call for a group in which at least 30% of patients do not come: the costly error. |
| A4 | Consistency over 3 runs | 100% of cases with the same pass/fail | The trained model and policy are deterministic (A3 TC-26); any difference would be a defect. |
| A5 | Response time per scoring call (end to end, including database) | median <= 50 ms; slowest <= 300 ms | 300 ms is the time limit of requirement NFR-01 / REQ-08; 50 ms leaves room on top of the 15-18 ms measured on this machine in the A3 suite (TC-31). |
| A6 | Fallback on valid inputs | 0 of 30 | All 30 inputs are valid appointments; a fallback would mean a fault in V2. |

V2 is adopted only if it meets A1 to A6. The decision (Q4) also compares V2 with V0.
