"""Groups B, C, D: service integration tests with a mocked AI provider.
REQ-03, REQ-04, REQ-05, REQ-06, REQ-07, REQ-08, REQ-10, REQ-11, REQ-12."""

import json
import time

import pytest

from noshow_risk.ai.gbt_scorer import GradientBoostedScorer
from noshow_risk.ai.http_scorer import HttpModelScorer
from noshow_risk.ai.mock_scorer import MockScorer
from noshow_risk.ai.model_server import make_server, serve_in_thread
from noshow_risk.domain import FEATURE_SCHEMA_VERSION, Band, EventType, ScorerOutput, Source
from noshow_risk.logging_setup import get_logger
from noshow_risk.service.review_service import save_review
from noshow_risk.service.scoring_service import ScoringService
from tests.conftest import ACTIVE_TAG, MODEL_DIR, POLICY, TODAY, needs_model, seed_db


def test_features_built_from_history_without_leakage(make_service, repos):
    result = make_service(MockScorer(score=0.1)).score_appointment(201)
    # Only appointment 101 happened before the booking day (2016-05-01); 102 and 103 did not.
    assert result.features == {
        "age": 21,
        "sex_male": 0,
        "lead_days": 35,
        "weekday": 6,
        "facility_id": 1,
        "prior_appts": 1,
        "prior_noshows": 1,
        "prior_noshow_rate": 1.0,
    }


def test_tc07_ai_output_that_breaks_a_rule_is_blocked(make_service, repos, read_log):
    result = make_service(MockScorer(score=1.7)).score_appointment(201)
    assert result.source is Source.RULE and result.event_type is EventType.INVALID_OUTPUT
    assert result.needs_review and result.rule_points == 7 and result.band is Band.HIGH
    assert read_log()[-1]["error_code"] == "score_out_of_range"


def test_tc08_core_workflow_runs_without_ai(make_service, repos):
    before = repos.appointments.get_for_scoring(202)
    result = make_service(None, problem="rule-only scoring selected").score_appointment(202)
    assert result.source is Source.RULE and result.event_type is EventType.FALLBACK_RULE
    assert repos.appointments.get_for_scoring(202) == before


def test_tc12_confident_result_is_stored_without_review(make_service, repos):
    result = make_service(MockScorer(score=POLICY.medium_threshold - 0.05)).score_appointment(201)
    assert result.source is Source.MODEL and result.band is Band.LOW and result.needs_review is False
    high = make_service(MockScorer(score=POLICY.high_threshold + 0.05)).score_appointment(203)
    assert high.band is Band.HIGH and high.needs_review is False


def test_tc13_low_confidence_result_goes_to_review(make_service, repos):
    result = make_service(MockScorer(score=POLICY.high_threshold - 0.01)).score_appointment(201)
    assert result.source is Source.MODEL and result.needs_review is True
    queue = repos.scores.queue(TODAY, 7, "review")
    assert [r["pc_eid"] for r in queue] == [201]
    assert repos.scores.current_for(201)["needs_review"] == 1


def test_tc14_timeout_triggers_fallback(make_service, repos, read_log):
    started = time.perf_counter()
    result = make_service(MockScorer(score=0.5, delay_s=1.0), timeout_ms=300).score_appointment(201)
    elapsed = time.perf_counter() - started
    assert result.source is Source.RULE and result.event_type is EventType.TIMEOUT
    assert 0.29 <= elapsed < 0.6
    assert read_log()[-1]["error_code"] == "timeout"


def test_tc16_ai_result_stored_with_metadata(make_service, repos):
    result = make_service(MockScorer(score=0.41)).score_appointment(201)
    row = repos.scores.current_for(201)
    assert row["score"] == pytest.approx(0.41) and row["band"] == "high" and row["source"] == "model"
    assert row["model_version_id"] == repos.models.active().id and row["created_at"]
    assert row["pc_eid"] == 201 and row["pid"] == 1 and json.loads(row["features_json"])["lead_days"] == 35
    assert len(repos.scores.reasons(result.score_id)) == 1


def test_rescoring_keeps_history_and_one_current_row(make_service, repos):
    service = make_service(MockScorer(score=0.1))
    service.score_appointment(201)
    service.score_appointment(201)
    rows = repos.conn.execute("SELECT is_current FROM noshow_risk_score WHERE pc_eid = 201").fetchall()
    assert sorted(r[0] for r in rows) == [0, 1]


def test_tc17_logging_is_complete_and_safe(make_service, read_log):
    make_service(MockScorer(score=0.41)).score_appointment(201)
    entry = read_log()[-1]
    for key in ("request_id", "pc_eid", "features", "score", "band", "needs_review", "latency_ms", "model_version"):
        assert key in entry
    text = json.dumps(read_log())
    for secret in ("Ayesha", "Siddiqui", "0300-1234567", "ayesha@example.com", "1995-01-01", '"pid"'):
        assert secret not in text


def test_tc18_review_decisions_saved_as_feedback(make_service, repos, logger):
    service = make_service(MockScorer(score=0.41))
    first, second = service.score_appointment(201), service.score_appointment(203)
    user = repos.users.by_username("fdesk")
    save_review(
        repos,
        user,
        first.score_id,
        {"decision": "accept", "call_outcome": "called_confirmed", "feedback": "about_right"},
        logger,
    )
    save_review(
        repos,
        user,
        second.score_id,
        {
            "decision": "edit",
            "band_override": "medium",
            "call_outcome": "not_called",
            "feedback": "too_high",
            "comment": "Patient confirmed by email",
        },
        logger,
    )
    reviews = repos.conn.execute("SELECT * FROM noshow_risk_review ORDER BY id").fetchall()
    assert [r["decision"] for r in reviews] == ["accept", "edit"]
    assert reviews[1]["band_override"] == "medium" and reviews[1]["reviewer_id"] == 2 and reviews[1]["reviewed_at"]


def test_tc19_existing_records_unchanged_by_ai(make_service, repos, logger):
    before = repos.appointments.core_snapshot_hash()
    service = make_service(MockScorer(score=0.6))
    for eid in (201, 202, 203, 204, 205, 206):
        result = service.score_appointment(eid)
        if result:
            save_review(
                repos,
                repos.users.by_username("fdesk"),
                result.score_id,
                {"decision": "reject", "call_outcome": "not_called", "comment": "test"},
                logger,
            )
    assert repos.appointments.core_snapshot_hash() == before


def test_ineligible_appointments_are_not_scored(make_service, repos, read_log):
    mock = MockScorer()
    service = make_service(mock)
    assert service.score_appointment(204) is None and service.score_appointment(205) is None
    assert mock.calls == 0 and {e["event_type"] for e in read_log()} == {"skipped_ineligible"}
    with pytest.raises(LookupError):
        service.score_appointment(999)


@needs_model
def test_tc10_provider_swapped_by_configuration_only(tmp_path, executor, logger, real_scorer):
    repos = seed_db(tmp_path / "swap.sqlite", model_tag=ACTIVE_TAG)
    server = make_server(GradientBoostedScorer(MODEL_DIR), api_key="test-key")
    serve_in_thread(server)
    url = f"http://127.0.0.1:{server.server_address[1]}/score"
    try:

        def run(scorer):
            return ScoringService(repos, scorer, TODAY, 2000, executor, logger).score_appointment(201)

        local = run(real_scorer)
        remote = run(HttpModelScorer(url, "test-key", 2.0))
        assert local.source is remote.source is Source.MODEL
        assert local.score == remote.score and local.band == remote.band
        mock = run(MockScorer(version="mock-2"))  # not the approved version -> blocked and logged
        assert mock.event_type is EventType.INVALID_OUTPUT
    finally:
        server.shutdown()
        repos.conn.close()


def test_tc11_malformed_model_response_is_handled(make_service, repos, read_log):
    def broken(fv):
        return ScorerOutput(fv.pc_eid, None, "mock-1", FEATURE_SCHEMA_VERSION)

    result = make_service(MockScorer(output_factory=broken)).score_appointment(201)
    assert result.source is Source.RULE and read_log()[-1]["error_code"] == "score_not_number"


def test_tc11_http_invalid_json_is_handled(make_service, repos, read_log):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Bad(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{not json")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Bad)
    serve_in_thread(server)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/score"
        result = make_service(HttpModelScorer(url, "k", 1.0)).score_appointment(201)
        assert result.source is Source.RULE and read_log()[-1]["error_code"] == "malformed_response"
    finally:
        server.shutdown()


def test_unexpected_exception_in_model_falls_back(make_service, read_log):
    def crash(fv):
        raise ZeroDivisionError("bug inside model")

    result = make_service(MockScorer(output_factory=crash)).score_appointment(201)
    assert result.source is Source.RULE and read_log()[-1]["error_code"] == "ZeroDivisionError"


def test_runtime_logger_writes_json(tmp_path):
    log = get_logger(tmp_path / "x.jsonl")
    log.info("scoring", extra={"data": {"pc_eid": 1, "fname": "Ayesha"}})
    for h in log.handlers:
        h.flush()
    text = (tmp_path / "x.jsonl").read_text()
    assert '"pc_eid": 1' in text and "Ayesha" not in text


def test_d04_queue_includes_last_day_of_review_window(make_service, repos):
    """An appointment exactly review_window_days ahead must be offered for a call."""
    repos.conn.execute(
        "INSERT INTO openemr_postcalendar_events (pc_eid, pc_pid, pc_time, pc_eventDate, "
        "pc_apptstatus, pc_facility) VALUES (301, '3', '2016-06-01T08:00:00', '2016-06-08', '-', 2)"
    )
    repos.conn.commit()
    make_service(MockScorer(score=0.6)).score_appointment(301)
    assert [r["pc_eid"] for r in repos.scores.queue(TODAY, 7, "high")] == [301]
    assert repos.scores.queue(TODAY, 6, "high") == []
