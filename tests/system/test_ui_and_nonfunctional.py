"""Groups D (system), G and H: end-to-end through the Flask screens, performance,
concurrency, secrets and access control. REQ-09, REQ-17, REQ-18, REQ-19."""

import json
import statistics
import subprocess
import sys
import threading
import time

from noshow_risk.ai.mock_scorer import MockScorer
from noshow_risk.data.db import connect
from noshow_risk.data.repositories import Repositories
from noshow_risk.service.scoring_service import ScoringService
from tests.conftest import ACTIVE_TAG, ROOT, TODAY, needs_model, needs_sim_db

BOOK = {
    "pid": "3",
    "facility_id": "2",
    "event_date": "2016-06-06",
    "hour": "11",
    "minute": "15",
    "duration": "15",
    "title": "Office Visit",
    "comments": "first booking",
}


@needs_model
def test_tc15_complete_operation_through_the_ui(client_factory, real_scorer):
    client = client_factory(scorer_obj=real_scorer, model_tag=ACTIVE_TAG)
    response = client.post("/book", data=BOOK, follow_redirects=True)
    page = response.get_data(as_text=True)
    assert response.status_code == 200 and "saved. Risk:" in page and "(model)" in page
    assert 'class="src ">AI</span>' in page  # AI label on the Flow Board row


def test_tc35_ai_and_rule_results_are_labelled(client_factory):
    client = client_factory(scorer_obj=MockScorer(score=0.6))
    client.post("/book", data=BOOK)
    page = client.get("/flowboard?date=2016-06-06").get_data(as_text=True)
    assert 'class="src ">AI</span>' in page
    rule_client = client_factory(scorer_obj=None, scorer="rule", seed=False)
    rule_client.post("/book", data={**BOOK, "event_date": "2016-06-07"})
    page = rule_client.get("/flowboard?date=2016-06-07").get_data(as_text=True)
    assert 'class="src rule">Rule</span>' in page and "Needs review" in page


def test_tc36_fallback_state_is_shown_and_work_continues(client_factory):
    client = client_factory(scorer_obj=None, scorer="rule")
    page = client.post("/book", data=BOOK, follow_redirects=True).get_data(as_text=True)
    assert "AI model not in use" in page and "Rule-based scoring is in use" in page and "saved." in page


def test_tc37_accept_edit_reject_and_regenerate(client_factory, tmp_path):
    client = client_factory(scorer_obj=MockScorer(score=0.6))
    for day in ("2016-06-06", "2016-06-07", "2016-06-08"):
        client.post("/book", data={**BOOK, "event_date": day})
    repos = Repositories(connect(tmp_path / "test.sqlite"))
    ids = [r["id"] for r in repos.conn.execute("SELECT id FROM noshow_risk_score ORDER BY id")]
    status_before = repos.conn.execute("SELECT pc_eid, pc_apptstatus FROM openemr_postcalendar_events").fetchall()
    forms = [
        {"decision": "accept", "call_outcome": "called_confirmed", "feedback": "about_right"},
        {"decision": "edit", "band_override": "low", "call_outcome": "called_confirmed", "comment": "ok"},
        {"decision": "reject", "call_outcome": "not_called", "comment": "duplicate booking"},
    ]
    for score_id, form in zip(ids, forms, strict=True):
        assert client.post(f"/score/{score_id}", data=form).status_code == 302
    bad = client.post(
        f"/score/{ids[0]}", data={"decision": "reject", "call_outcome": "not_called"}, follow_redirects=True
    )
    assert "comment is required" in bad.get_data(as_text=True)
    decisions = [r["decision"] for r in repos.conn.execute("SELECT decision FROM noshow_risk_review ORDER BY id")]
    assert decisions == ["accept", "edit", "reject"]
    # rejected / edited results are recorded as feedback only: score rows and appointments are unchanged
    assert [r["band"] for r in repos.conn.execute("SELECT band FROM noshow_risk_score ORDER BY id")] == ["high"] * 3
    assert (
        repos.conn.execute("SELECT pc_eid, pc_apptstatus FROM openemr_postcalendar_events").fetchall() == status_before
    )
    eid = repos.conn.execute("SELECT pc_eid FROM noshow_risk_score WHERE id = ?", (ids[0],)).fetchone()[0]
    regen = client.post(f"/rescore/{eid}", follow_redirects=True)
    repos.conn.close()
    assert "Re-scored" in regen.get_data(as_text=True)


def test_tc34_access_control(client_factory, tmp_path):
    clerk = client_factory(user="clerk")
    assert clerk.get("/queue").status_code == 403
    assert clerk.get("/flowboard").status_code == 403
    assert clerk.post("/score/1", data={"decision": "accept", "call_outcome": "not_called"}).status_code == 403
    fdesk = client_factory(user="fdesk", seed=False)
    assert fdesk.get("/settings").status_code == 403
    anonymous = client_factory(user=None, seed=False)
    assert anonymous.get("/queue").status_code == 302
    log = (tmp_path / "app.jsonl").read_text()
    assert log.count("access_denied") >= 4


def test_settings_validation_on_screen(client_factory):
    admin = client_factory(user="admin")
    bad = admin.post(
        "/settings",
        data={
            "high_threshold": "0.2",
            "medium_threshold": "0.3",
            "review_margin": "0.02",
            "extra_reminder_hours": "24",
            "review_window_days": "7",
            "active_scorer": "model",
        },
        follow_redirects=True,
    )
    assert "Settings not saved" in bad.get_data(as_text=True)
    ok = admin.post(
        "/settings",
        data={
            "high_threshold": "0.4",
            "medium_threshold": "0.2",
            "review_margin": "0.01",
            "extra_reminder_hours": "48",
            "review_window_days": "7",
            "active_scorer": "rule",
        },
        follow_redirects=True,
    )
    assert "Settings saved" in ok.get_data(as_text=True) and "AI model not in use" in ok.get_data(as_text=True)


@needs_model
@needs_sim_db
def test_tc31_response_time_target(tmp_path, executor, logger, real_scorer):
    """1,000 real appointments from the simulation database through the full service."""
    import shutil

    db = tmp_path / "perf.sqlite"
    shutil.copy(ROOT / "data" / "openemr_sim.sqlite", db)
    repos = Repositories(connect(db))
    service = ScoringService(repos, real_scorer, TODAY, 300, executor, logger)
    eids = [
        r[0]
        for r in repos.conn.execute(
            "SELECT pc_eid FROM openemr_postcalendar_events "
            "WHERE pc_eventDate >= '2016-06-01' ORDER BY pc_eid LIMIT 1000"
        )
    ]
    total, model = [], []
    for eid in eids:
        t = time.perf_counter()
        result = service.score_appointment(eid)
        total.append((time.perf_counter() - t) * 1000)
        if result is not None and result.source.value == "model":
            model.append(result.latency_ms)
    repos.conn.close()
    q_model = statistics.quantiles(model, n=100)
    q_total = statistics.quantiles(total, n=100)
    summary = {
        "requests": len(eids),
        "model_results": len(model),
        "model_ms_median": statistics.median(model),
        "model_ms_p95": q_model[94],
        "model_ms_max": max(model),
        "end_to_end_ms_median": statistics.median(total),
        "end_to_end_ms_p95": q_total[94],
    }
    _save("tc31_latency", summary)
    assert q_model[94] < 300 and len(model) >= 0.95 * len(eids)


def test_tc32_concurrent_requests(tmp_path, logger):
    """20 threads, each with its own connection, score 20 different appointments at the same time."""
    from concurrent.futures import ThreadPoolExecutor

    from tests.conftest import seed_db

    db = tmp_path / "conc.sqlite"
    repos = seed_db(db)
    for i in range(20):
        repos.conn.execute(
            "INSERT INTO openemr_postcalendar_events (pc_eid, pc_pid, pc_time, pc_eventDate, "
            "pc_apptstatus, pc_facility) VALUES (?, '3', '2016-05-30T08:00:00', '2016-06-03', '-', 2)",
            (1000 + i,),
        )
    repos.conn.commit()
    pool = ThreadPoolExecutor(max_workers=8)
    errors, barrier = [], threading.Barrier(20)

    def work(eid):
        try:
            conn = connect(db)
            barrier.wait()
            ScoringService(Repositories(conn), MockScorer(score=0.4), TODAY, 2000, pool, logger).score_appointment(eid)
            conn.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{eid}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=work, args=(1000 + i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    pool.shutdown()
    rows = repos.conn.execute(
        "SELECT pc_eid, COUNT(*) FROM noshow_risk_score WHERE is_current = 1 GROUP BY pc_eid"
    ).fetchall()
    repos.conn.close()
    _save("tc32_concurrency", {"threads": 20, "errors": errors, "current_rows": len(rows)})
    assert errors == [] and len(rows) == 20 and all(r[1] == 1 for r in rows)


def test_tc33_no_secrets_in_repository():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "secret_scan.py"), "--tree"], capture_output=True, text=True, cwd=ROOT
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert (ROOT / ".env.example").exists() and ".env" in (ROOT / ".gitignore").read_text()


def _save(key, value):
    path = ROOT / "reports" / "ai_tests.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
