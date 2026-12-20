"""Assignment 4 tests for the changed code (monotonic constraints, gbt-v2).

TC-40 is already used by Assignment 3 (feature parity), so the new tests start at TC-41.
"""

from __future__ import annotations

import json
import math
import shutil
import time

import numpy as np
import pytest

from noshow_risk.ai.gbt_scorer import GradientBoostedScorer
from noshow_risk.ai.interface import ModelIntegrityError
from noshow_risk.ai.mock_scorer import MockScorer
from noshow_risk.domain import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, EventType, FeatureVector, ScorerOutput, Source
from noshow_risk.training import CATEGORICAL, MONOTONIC, monotonic_cst
from tests.conftest import ROOT, seed_db

V1_DIR = ROOT / "models" / "gbt-v1"
V2_DIR = ROOT / "models" / "gbt-v2"
needs_v1 = pytest.mark.skipif(not (V1_DIR / "model.joblib").exists(), reason="train gbt-v1 (git tag a3-final)")
needs_v2 = pytest.mark.skipif(not (V2_DIR / "model.joblib").exists(), reason="train gbt-v2")


def grid() -> list[dict]:
    """Base appointments for the monotonicity check: 4 ages x 6 lead times x 4 history sizes x 2 sexes."""
    rows = []
    for age in (3, 22, 45, 74):
        for lead in (0, 1, 6, 20, 45, 120):
            for prior in (1, 2, 5, 12):
                for sex in (0, 1):
                    rows.append(
                        {
                            "age": age,
                            "sex_male": sex,
                            "lead_days": lead,
                            "weekday": 2,
                            "facility_id": 39,
                            "prior_appts": prior,
                        }
                    )
    return rows


def violations(scorer: GradientBoostedScorer) -> tuple[int, int]:
    """Count base appointments whose score drops when one more earlier visit was missed."""
    bad = 0
    for base in grid():
        rows = []
        for missed in range(base["prior_appts"] + 1):  # boundary values 0 and prior_appts included
            rows.append(
                [
                    {**base, "prior_noshows": missed, "prior_noshow_rate": missed / base["prior_appts"]}[n]
                    for n in FEATURE_NAMES
                ]
            )
        scores = scorer.predict_many(np.array(rows, dtype=float))
        if np.any(np.diff(scores) < -1e-12):
            bad += 1
    return bad, len(grid())


@needs_v2
def test_tc41_boundary_more_missed_visits_never_lower_the_score():
    v2 = GradientBoostedScorer(V2_DIR)
    bad, total = violations(v2)
    record = {"v2_violations": bad, "bases": total}
    if (V1_DIR / "model.joblib").exists():
        record["v1_violations"] = violations(GradientBoostedScorer(V1_DIR))[0]
    (ROOT / "reports" / "a4").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "a4" / "tc41_monotonicity.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    assert bad == 0, record


@pytest.mark.parametrize(
    "constraints, message",
    [
        ({"facility_id": 1}, "categorical"),
        ({"weekday": -1}, "categorical"),
        ({"prior_noshows": 2}, "-1, 0 or 1"),
        ({"missed_visits": 1}, "unknown features"),
    ],
)
def test_tc42_invalid_constraint_configuration_is_rejected(constraints, message):
    with pytest.raises(ValueError, match=message):
        monotonic_cst(constraints)


def test_tc42_default_constraints_are_the_two_history_features():
    cst = monotonic_cst()
    assert [FEATURE_NAMES[i] for i, v in enumerate(cst) if v] == ["prior_noshows", "prior_noshow_rate"]
    assert all(cst[i] == 0 for i in CATEGORICAL) and set(MONOTONIC.values()) == {1}


def test_tc43_wrong_ai_output_stale_model_version_is_blocked(tmp_path, executor, logger):
    """The registry approves gbt-v2, but the scorer still answers as gbt-v1 (a stale model)."""
    from noshow_risk.service.scoring_service import ScoringService
    from tests.conftest import TODAY

    repos = seed_db(tmp_path / "stale.sqlite", model_tag="gbt-v2")
    stale = MockScorer(score=0.9, version="gbt-v1")
    result = ScoringService(repos, stale, TODAY, 300, executor, logger).score_appointment(201)
    assert result.source is Source.RULE and result.event_type is EventType.INVALID_OUTPUT and result.needs_review
    row = repos.conn.execute("SELECT error_code FROM noshow_scoring_log ORDER BY id DESC LIMIT 1").fetchone()
    assert row["error_code"] == "unknown_model_version"


def test_tc43_malformed_ai_output_nan_score_is_blocked(tmp_path, executor, logger):
    from noshow_risk.service.scoring_service import ScoringService
    from tests.conftest import TODAY

    repos = seed_db(tmp_path / "nan.sqlite", model_tag="gbt-v2")

    def nan_output(fv: FeatureVector) -> ScorerOutput:
        return ScorerOutput(fv.pc_eid, math.nan, "gbt-v2", FEATURE_SCHEMA_VERSION, ())

    result = ScoringService(
        repos, MockScorer(output_factory=nan_output, version="gbt-v2"), TODAY, 300, executor, logger
    ).score_appointment(201)
    assert result.source is Source.RULE and result.event_type is EventType.INVALID_OUTPUT


def test_tc44_ai_timeout_with_v2_registered_uses_the_rule(tmp_path, executor, logger):
    from noshow_risk.service.scoring_service import ScoringService
    from tests.conftest import TODAY

    repos = seed_db(tmp_path / "slow.sqlite", model_tag="gbt-v2")
    started = time.perf_counter()
    result = ScoringService(
        repos, MockScorer(version="gbt-v2", delay_s=1.0), TODAY, 300, executor, logger
    ).score_appointment(201)
    elapsed = time.perf_counter() - started
    assert result.source is Source.RULE and result.event_type is EventType.TIMEOUT
    # 3 (missed once) + 3 (35 days ahead) + 1 (age 21) = 7; first version expected 6 (D-05)
    assert result.rule_points == 7 and result.band.value == "high" and result.needs_review
    assert 0.29 <= elapsed < 0.6


@needs_v2
def test_tc45_card_and_model_constraints_must_match(tmp_path):
    """A gbt-v2 card whose constraint field was removed no longer describes the file: refuse to load."""
    target = tmp_path / "tampered"
    shutil.copytree(V2_DIR, target)
    card = json.loads((target / "model_card.json").read_text(encoding="utf-8"))
    card.pop("monotonic_constraints")
    (target / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ModelIntegrityError, match="constraints"):
        GradientBoostedScorer(target)


@needs_v1
def test_tc46_v1_model_without_constraint_field_still_loads():
    v1 = GradientBoostedScorer(V1_DIR)
    assert v1.model_version == "gbt-v1" and "monotonic_constraints" not in v1.card
    newborn = {
        "age": 0,
        "sex_male": 0,
        "lead_days": 10,
        "weekday": 2,
        "facility_id": 39,
        "prior_appts": 0,
        "prior_noshows": 0,
        "prior_noshow_rate": float("nan"),
    }
    out = v1.score(FeatureVector(1, newborn))
    assert 0.0 <= out.score <= 1.0


@needs_v2
def test_tc47_first_visit_missing_rate_gives_a_valid_v2_score():
    v2 = GradientBoostedScorer(V2_DIR)
    first = {
        "age": 70,
        "sex_male": 0,
        "lead_days": 1,
        "weekday": 0,
        "facility_id": 39,
        "prior_appts": 0,
        "prior_noshows": 0,
        "prior_noshow_rate": float("nan"),
    }
    out = v2.score(FeatureVector(5, first))
    assert math.isfinite(out.score) and 0.0 <= out.score <= 1.0 and out.model_version == "gbt-v2"
