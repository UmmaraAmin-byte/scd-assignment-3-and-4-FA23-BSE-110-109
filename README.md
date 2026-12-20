# noshow-risk: AI-augmented no-show risk for the OpenEMR appointment workflow

CSE325 Software Construction and Development, Assignment 3 (COMSATS University Islamabad).
Group: Ummara Amiin (FA23-BSE-110), Sohail Khan (FA23-BSE-109).
Repository: https://github.com/UmmaraAmin-byte/scd-assignment-03-

The prototype implements the hybrid design of Assignments 1 and 2: a gradient-boosted
tree model estimates each appointment's no-show risk, a deterministic policy turns the
score into a band and actions, a hand-written points rule takes over whenever the model
is off, slow, invalid or short of data, and staff review High and uncertain results.
It runs on a SQLite simulation of the OpenEMR 8.6.0 appointment tables filled from the
public Kaggle "Medical Appointment No Shows" dataset (110,527 appointments).

## Folder structure

```
src/noshow_risk/
  ai/          AI component behind the RiskScorer interface (gbt_scorer, http_scorer, mock_scorer,
               factory, explainer, model_server)
  rules/       deterministic business rules: rule_scorer (points rule), action_policy, business_rules
  validation/  input_validator (form + second layer before the model), output_validator
  features/    feature_builder (online + offline), dataset (Kaggle -> OpenEMR fields)
  data/        schema.sql, db.py, repositories.py (all SQL lives here)
  service/     scoring_service (time limit, fallback, logging), review_service (ACL, feedback)
  web/         Flask screens from Assignment 2 (app.py, views.py, context.py, templates/)
  config.py    settings from environment variables only
  runtime.py   composition root (the only place that picks a concrete scorer)
  training.py, evaluation.py   offline training and evaluation functions
config/policy.json             thresholds written by the training job (no secrets)
scripts/                       train_model, build_sim_db, score_day, evaluate, demo_run, secret_scan
tests/                         unit, integration, failure, ai, system (TC-01 .. TC-40)
reports/                       lint, coverage, test, evaluation and run evidence used in the report
```

## Setup (Python 3.11 or newer; results were produced with Python 3.13.18 on Linux)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                       # edit values; .env is git-ignored
```

Get the dataset (not committed; 10.7 MB). Download `KaggleV2-May-2016.csv` from
https://www.kaggle.com/datasets/joniarroba/noshowappointments and place it at
`data/raw/KaggleV2-May-2016.csv`. Expected SHA-256:
`9132d3e7d0246617df9041d3764f20ad6f08e7b0d9f0997fa254fc5e52eda27d`.

## Run

```bash
python scripts/train_model.py --seed 42 --tag gbt-v1     # trains, calibrates, registers if it beats the rule
python scripts/build_sim_db.py --today 2016-06-01        # builds data/openemr_sim.sqlite
python scripts/score_day.py --date 2016-06-08 --facility 39   # scores one day through the service
python run_app.py                                        # http://127.0.0.1:5000  (users: fdesk, admin, clerk)
```

Swap the AI provider without code changes (`NOSHOW_SCORER` in `.env`):
`local` (in-process model), `http` (model service, start with
`NOSHOW_SERVER_API_KEY=... python -m noshow_risk.ai.model_server` from `src/`), `mock`, or `rule`.

## Assignment 4: improve and retest (tags a3-final and a4-final)

V1 is the module at tag `a3-final` (model gbt-v1); V2 is the module at tag `a4-final` (model gbt-v2,
monotonic constraints on prior_noshows and prior_noshow_rate). V0 is the points rule.

```bash
git worktree add ../v1 a3-final                          # V1 code next to this checkout
python scripts/train_model.py --seed 42 --tag gbt-v1     # run inside ../v1 (or with a3-final checked out), then
                                                         # copy ../v1/models/gbt-v1/model.joblib to models/gbt-v1/
python scripts/train_model.py --seed 42 --tag gbt-v2     # V2 model (promoted by the NFR-02 gate)
python scripts/build_sim_db.py --today 2016-06-01
python scripts/a4_build_testset.py                       # data/a4/new_testset.csv (30 new cases)
rm -f reports/a4/results.csv
python scripts/a4_evaluate.py --version V0 --run 1
for r in 1 2 3; do
  python scripts/a4_evaluate.py --version V1 --run $r --src ../v1/src --model-dir models/gbt-v1
  python scripts/a4_evaluate.py --version V2 --run $r --model-dir models/gbt-v2
done
python scripts/a4_summarize.py                           # reports/a4/summary.json
python scripts/a4_extra_checks.py                        # reports/a4/extra_checks.json (whole test week)
pytest                                                   # 119 tests (107 from A3 + TC-41..TC-47)
```

Both trainings are deterministic: gbt-v1 rebuilt on 20 Dec 2026 has the same SHA-256 as in Assignment 3.
Pass rule and acceptance criteria: reports/a4/acceptance_criteria.md (committed before the runs).
Tool prompt and raw output for the change: reports/a4/tool_log/.

## Tests, lint, coverage, evaluation

```bash
pytest                                                  # 119 tests
pytest --cov --cov-branch --cov-report=term --junitxml=reports/junit.xml
ruff check . && ruff format --check .
radon cc src -s -a
python scripts/secret_scan.py --tree --history
python scripts/evaluate.py --seeds 0 1 2 3 4            # about 1 minute on 2 CPU cores
python scripts/demo_run.py                              # complete run with screenshots (needs Playwright + Chromium)
```

Tests that need the trained model, the dataset or the simulation database are skipped
with a message if those files are missing.

## Dependencies and sources

numpy, pandas, scikit-learn, joblib, Flask, Werkzeug, Jinja2, matplotlib (see
requirements.txt for exact versions); pytest, pytest-cov, coverage, ruff, radon for
development. Dataset: J. Hoppen, "Medical Appointment No Shows", Kaggle, 2016. Table
and column names follow OpenEMR 8.6.0 (https://github.com/openemr/openemr).
