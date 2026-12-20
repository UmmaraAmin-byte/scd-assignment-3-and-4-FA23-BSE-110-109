"""Shared fixtures. Small seeded databases are built per test, so tests are
independent of the large simulation database. Tests that need the trained
model or the real dataset are skipped if those files are missing."""

from __future__ import annotations

import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from noshow_risk.config import Settings  # noqa: E402
from noshow_risk.data.db import connect, init_schema  # noqa: E402
from noshow_risk.data.repositories import Repositories  # noqa: E402
from noshow_risk.rules.action_policy import Policy  # noqa: E402
from noshow_risk.service.scoring_service import ScoringService  # noqa: E402

TODAY = date(2016, 6, 1)
MODEL_DIR = ROOT / "models" / "active"
RAW_CSV = ROOT / "data" / "raw" / "KaggleV2-May-2016.csv"
SIM_DB = ROOT / "data" / "openemr_sim.sqlite"
# A4: the active model's version tag is read from its card instead of being hard-coded,
# so the suite also runs after a new model version (gbt-v2) is promoted.
_CARD = MODEL_DIR / "model_card.json"
ACTIVE_TAG = json.loads(_CARD.read_text(encoding="utf-8"))["version_tag"] if _CARD.exists() else "gbt-v1"
POLICY = Policy(high_threshold=0.30, medium_threshold=0.25, review_margin=0.02)  # fixed test policy

needs_model = pytest.mark.skipif(not (MODEL_DIR / "model.joblib").exists(), reason="run scripts/train_model.py")
needs_data = pytest.mark.skipif(not RAW_CSV.exists(), reason="dataset missing: see README")
needs_sim_db = pytest.mark.skipif(not SIM_DB.exists(), reason="run scripts/build_sim_db.py")


def seed_db(
    path: Path,
    model_tag: str = "mock-1",
    row_count: int = 6000,
    noshow_count: int = 1200,
    register_model: bool = True,
    policy: Policy = POLICY,
) -> Repositories:
    conn = connect(path)
    init_schema(conn)
    conn.executemany("INSERT INTO facility (id, name) VALUES (?, ?)", [(1, "Centro"), (2, "Jardim Camburi")])
    conn.executemany(
        "INSERT INTO users (id, username, fname, lname, acl) VALUES (?,?,?,?,?)",
        [
            (1, "admin", "Clinic", "Admin", "admin,noshow_view,noshow_act"),
            (2, "fdesk", "Front", "Desk", "noshow_view,noshow_act"),
            (3, "clerk", "Billing", "Clerk", ""),
        ],
    )
    conn.executemany(
        "INSERT INTO patient_data (id, pid, fname, lname, DOB, sex, phone_cell, email, hipaa_allowsms, "
        "hipaa_allowemail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (1, 1, "Ayesha", "Siddiqui", "1995-01-01", "Female", "0300-1234567", "ayesha@example.com", "YES", "NO"),
            (2, 2, "Muhammad", "Bilal", "1950-01-01", "Male", "0301-7654321", "bilal@example.com", "NO", "NO"),
            (3, 3, "Sara", "Khan", "2010-01-01", "Female", None, None, "YES", "YES"),
        ],
    )
    events = [  # pc_eid, pid, booked_at, event_date, status, facility
        (101, "1", "2016-04-01T09:00:00", "2016-04-10", "?", 1),
        (102, "1", "2016-04-20T09:00:00", "2016-05-02", "?", 1),
        (103, "1", "2016-05-05T09:00:00", "2016-05-10", ">", 1),
        (201, "1", "2016-05-01T10:00:00", "2016-06-05", "-", 1),  # 2 of 3 missed, 35 days lead
        (202, "2", "2016-06-01T08:00:00", "2016-06-01", "-", 2),  # same day, no history
        (203, "3", "2016-05-25T08:00:00", "2016-06-03", "-", 2),
        (204, "3", "2016-05-25T08:00:00", "2016-06-04", "x", 2),  # cancelled
        (205, "2", "2016-05-01T08:00:00", "2016-05-20", "-", 2),  # in the past
        (206, "3", "2016-06-05T09:00:00", "2016-06-03", "-", 2),  # booked after the visit: bad data
    ]
    conn.executemany(
        "INSERT INTO openemr_postcalendar_events (pc_eid, pc_pid, pc_time, pc_eventDate, pc_startTime, "
        "pc_apptstatus, pc_facility, pc_catid, pc_aid) VALUES (?, ?, ?, ?, '09:00:00', ?, ?, 5, '1')",
        events,
    )
    conn.commit()
    repos = Repositories(conn)
    if register_model:
        card = {
            "version_tag": model_tag,
            "algorithm": "test",
            "feature_schema_version": "1.0",
            "trained_at": "2026-12-01T00:00:00",
            "metrics": {},
            "training_dataset": {
                "file_uri": "x",
                "sha256": "0" * 64,
                "row_count": row_count,
                "noshow_count": noshow_count,
                "period_start": "2016-04-29",
                "period_end": "2016-05-20",
            },
        }
        repos.models.activate(repos.models.register(card, "candidate"), approved_by=1)
    repos.policy.save(policy, user_id=1)
    return repos


@pytest.fixture
def repos(tmp_path) -> Repositories:
    r = seed_db(tmp_path / "test.sqlite")
    yield r
    r.conn.close()


@pytest.fixture
def executor():
    ex = ThreadPoolExecutor(max_workers=4)
    yield ex
    ex.shutdown(wait=False, cancel_futures=True)


@pytest.fixture
def logger(tmp_path) -> logging.Logger:
    from noshow_risk.logging_setup import JsonFormatter

    log = logging.getLogger(f"noshow_test_{tmp_path.name}")
    handler = logging.FileHandler(tmp_path / "scoring.jsonl", encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    log.handlers = [handler]
    log.setLevel(logging.INFO)
    log.propagate = False
    return log


@pytest.fixture
def make_service(repos, executor, logger):
    def _make(scorer, timeout_ms: int = 300, problem: str | None = None) -> ScoringService:
        return ScoringService(repos, scorer, TODAY, timeout_ms, executor, logger, problem)

    return _make


@pytest.fixture
def read_log(tmp_path):
    def _read() -> list[dict]:
        path = tmp_path / "scoring.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    return _read


@pytest.fixture(scope="session")
def real_scorer():
    if not (MODEL_DIR / "model.joblib").exists():
        pytest.skip("trained model missing: run scripts/train_model.py")
    from noshow_risk.ai.gbt_scorer import GradientBoostedScorer

    return GradientBoostedScorer(MODEL_DIR)


def app_settings(tmp_path: Path, scorer: str = "mock", **kw) -> Settings:
    return Settings(
        db_path=tmp_path / "test.sqlite",
        model_dir=kw.pop("model_dir", MODEL_DIR),
        log_path=tmp_path / "app.jsonl",
        scorer=scorer,
        today=TODAY,
        secret_key="test",
        **kw,
    )


@pytest.fixture
def client_factory(tmp_path):
    from noshow_risk.web.app import create_app

    def _make(
        user: str | None = "fdesk",
        scorer_obj=None,
        scorer: str = "mock",
        seed: bool = True,
        settings_kw: dict | None = None,
        **seed_kw,
    ):
        if seed:
            seed_db(tmp_path / "test.sqlite", **seed_kw).conn.close()
        app = create_app(app_settings(tmp_path, scorer, **(settings_kw or {})), scorer_obj)
        app.config["TESTING"] = True
        client = app.test_client()
        if user:
            client.post("/login", data={"username": user})
        return client

    return _make
