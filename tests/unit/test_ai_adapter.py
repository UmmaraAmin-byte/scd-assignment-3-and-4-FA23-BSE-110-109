"""Group C (unit part): AI adapter and output validation. REQ-05, REQ-06, REQ-14."""

import json
import shutil

import pytest

from noshow_risk.ai.factory import build_scorer
from noshow_risk.ai.gbt_scorer import GradientBoostedScorer
from noshow_risk.ai.http_scorer import HttpModelScorer, build_payload
from noshow_risk.ai.interface import ModelIntegrityError, PrivacyBlocked, RiskScorer, ScorerUnavailable
from noshow_risk.ai.mock_scorer import MockScorer
from noshow_risk.domain import FeatureVector, Reason, ScorerOutput
from noshow_risk.validation.output_validator import InvalidOutput, check_output
from tests.conftest import ACTIVE_TAG, MODEL_DIR, app_settings, needs_model

FV = FeatureVector(
    7,
    {
        "age": 30,
        "sex_male": 0,
        "lead_days": 10,
        "weekday": 2,
        "facility_id": 39,
        "prior_appts": 2,
        "prior_noshows": 1,
        "prior_noshow_rate": 0.5,
    },
)


@needs_model
def test_tc09_adapter_returns_standard_result(real_scorer):
    out = real_scorer.score(FV)
    assert isinstance(real_scorer, RiskScorer)
    assert isinstance(out, ScorerOutput) and out.pc_eid == 7
    assert 0.0 <= out.score <= 1.0 and out.model_version == ACTIVE_TAG and out.feature_schema_version == "1.0"
    assert len(out.reasons) <= 3
    check_output(out, 7, ACTIVE_TAG, "1.0")


@needs_model
def test_model_file_checksum_is_enforced(tmp_path):
    shutil.copytree(MODEL_DIR, tmp_path / "m")
    card = json.loads((tmp_path / "m" / "model_card.json").read_text())
    card["sha256"] = "0" * 64
    (tmp_path / "m" / "model_card.json").write_text(json.dumps(card))
    with pytest.raises(ModelIntegrityError):
        GradientBoostedScorer(tmp_path / "m")
    with pytest.raises(ScorerUnavailable):
        GradientBoostedScorer(tmp_path / "missing")


def test_factory_selects_provider_by_configuration(tmp_path):
    assert isinstance(build_scorer(app_settings(tmp_path, "mock"))[0], MockScorer)
    assert isinstance(build_scorer(app_settings(tmp_path, "http"))[0], HttpModelScorer)
    scorer, problem = build_scorer(app_settings(tmp_path, "rule"))
    assert scorer is None and "rule-only" in problem
    scorer, problem = build_scorer(app_settings(tmp_path, "local", model_dir=tmp_path / "none"))
    assert scorer is None and problem.startswith("unavailable")


@pytest.mark.parametrize(
    "bad,code",
    [
        (ScorerOutput(8, 0.4, "mock-1", "1.0"), "wrong_appointment"),
        (ScorerOutput(7, 1.7, "mock-1", "1.0"), "score_out_of_range"),
        (ScorerOutput(7, float("nan"), "mock-1", "1.0"), "score_not_number"),
        (ScorerOutput(7, None, "mock-1", "1.0"), "score_not_number"),
        (ScorerOutput(7, 0.4, "rogue-9", "1.0"), "unknown_model_version"),
        (ScorerOutput(7, 0.4, "mock-1", "2.0"), "schema_mismatch"),
        (
            ScorerOutput(7, 0.4, "mock-1", "1.0", tuple(Reason("r", "t", "raises") for _ in range(4))),
            "too_many_reasons",
        ),
        ({"score": 0.4}, "wrong_type"),
    ],
)
def test_output_validator_blocks_invalid_results(bad, code):
    with pytest.raises(InvalidOutput) as exc:
        check_output(bad, 7, "mock-1", "1.0")
    assert exc.value.code == code


def test_tc24_payload_never_contains_personal_fields():
    payload = build_payload(FV)
    assert set(payload["features"]) == set(FV.values) and "pid" not in json.dumps(payload)
    leaky = build_payload(FeatureVector(7, {**FV.values, "fname": "Ayesha", "phone_cell": "0300"}))
    assert "Ayesha" not in json.dumps(leaky) and "0300" not in json.dumps(leaky)  # removed before the call


def test_tc24_external_host_is_blocked_unless_allowed():
    with pytest.raises(PrivacyBlocked):
        HttpModelScorer("https://api.example.com/score", "k", 0.3)
    HttpModelScorer("https://api.example.com/score", "k", 0.3, allow_external=True)  # explicit opt-in only
    HttpModelScorer("http://127.0.0.1:9/score", "k", 0.3)


def test_mock_scorer_counts_calls():
    mock = MockScorer(score=0.2)
    mock.score(FV)
    assert mock.calls == 1 and mock.model_version == "mock-1"
