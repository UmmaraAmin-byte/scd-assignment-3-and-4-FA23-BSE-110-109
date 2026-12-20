"""Model training and evaluation metrics (offline, used by scripts/)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from noshow_risk.ai.explainer import BucketExplainer
from noshow_risk.domain import FEATURE_NAMES
from noshow_risk.rules.rule_scorer import score_points

CATEGORICAL = [FEATURE_NAMES.index("weekday"), FEATURE_NAMES.index("facility_id")]
# A4: domain knowledge - more missed visits must never lower the risk (A3 error type 3).
MONOTONIC = {"prior_noshows": 1, "prior_noshow_rate": 1}
HGB_PARAMS = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 50,
    "l2_regularization": 1.0,
    "early_stopping": False,
}


def monotonic_cst(constraints: dict[str, int] | None = None) -> list[int]:
    """Positional constraint list for scikit-learn (1 increasing, -1 decreasing, 0 none)."""
    constraints = MONOTONIC if constraints is None else constraints
    unknown = set(constraints) - set(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"unknown features in monotonic constraints: {sorted(unknown)}")
    cst = [int(constraints.get(name, 0)) for name in FEATURE_NAMES]
    if any(v not in (-1, 0, 1) for v in cst):
        raise ValueError("monotonic constraints must be -1, 0 or 1")
    if any(cst[i] != 0 for i in CATEGORICAL):
        raise ValueError("categorical features cannot have a monotonic constraint")
    return cst


def make_hgb(seed: int, constraints: dict[str, int] | None = None) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features=CATEGORICAL,
        monotonic_cst=monotonic_cst(constraints),
        random_state=seed,
        **HGB_PARAMS,
    )


def make_logreg() -> object:
    numeric = [i for i in range(len(FEATURE_NAMES)) if i not in CATEGORICAL]
    pre = ColumnTransformer(
        [
            ("num", make_pipeline(StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return make_pipeline(pre, LogisticRegression(max_iter=2000))


def matrix(features: pd.DataFrame, fill_rate: bool = False) -> np.ndarray:
    x = features[list(FEATURE_NAMES)].to_numpy(dtype=float)
    if fill_rate:  # logistic regression cannot take NaN
        x = np.nan_to_num(x, nan=-1.0)
    return x


def train_bundle(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    cal_x: pd.DataFrame,
    cal_y: pd.Series,
    seed: int,
    constraints: dict[str, int] | None = None,
) -> dict:
    """Gradient-boosted trees + isotonic calibration on a separate set + explainer."""
    model = make_hgb(seed, constraints).fit(matrix(train_x), train_y.to_numpy())
    raw_cal = model.predict_proba(matrix(cal_x))[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_cal, cal_y.to_numpy())
    explainer = BucketExplainer.fit(train_x, train_y)
    return {"model": model, "calibrator": calibrator, "explainer": explainer}


def predict_bundle(bundle: dict, x: pd.DataFrame) -> np.ndarray:
    raw = bundle["model"].predict_proba(matrix(x))[:, 1]
    return np.clip(bundle["calibrator"].predict(raw), 0.0, 1.0)


def rule_points(x: pd.DataFrame) -> np.ndarray:
    """Vectorised call of the same rule function used online (row by row, exact)."""
    cols = ["age", "lead_days", "prior_noshows"]
    return np.array(
        [score_points(dict(zip(cols, row, strict=True))).points for row in x[cols].itertuples(index=False, name=None)]
    )


def choose_thresholds(p_val: np.ndarray, high_share: float = 0.20, medium_share: float = 0.20) -> tuple[float, float]:
    """High = top `high_share` of validation scores, Medium = the next `medium_share`.

    Calibrated scores are step-shaped (isotonic plateaus), so a threshold must
    never be rounded up: rounding 0.2956 to 0.30 skipped a whole plateau (D-02).
    Values are floored to 4 decimals so the plateau at the cut-off is included.
    """
    high = math.floor(float(np.quantile(p_val, 1 - high_share)) * 1e4) / 1e4
    medium = math.floor(float(np.quantile(p_val, 1 - high_share - medium_share)) * 1e4) / 1e4
    if medium >= high:
        below = np.unique(p_val[p_val < high])
        medium = math.floor(float(below[-1]) * 1e4) / 1e4 if below.size else high / 2
    return high, medium


# ------------------------------------------------------------------ metrics
def top_k_mask(score: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Select the top `frac` of cases; ties are broken randomly with a fixed seed."""
    n = len(score)
    k = int(round(frac * n))
    order = np.lexsort((np.random.default_rng(seed).random(n), -np.asarray(score, dtype=float)))
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def recall_at(y: np.ndarray, score: np.ndarray, frac: float = 0.2, seed: int = 0) -> float:
    y = np.asarray(y)
    mask = top_k_mask(score, frac, seed)
    return float(y[mask].sum() / max(y.sum(), 1))


def precision_at(y: np.ndarray, score: np.ndarray, frac: float = 0.2, seed: int = 0) -> float:
    y = np.asarray(y)
    mask = top_k_mask(score, frac, seed)
    return float(y[mask].mean()) if mask.any() else float("nan")


def ece(y: np.ndarray, prob: np.ndarray, bins: int = 10) -> float:
    y, prob = np.asarray(y), np.asarray(prob)
    edges = np.quantile(prob, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(total)


def ranking_metrics(y: np.ndarray, score: np.ndarray, seed: int = 0) -> dict:
    y = np.asarray(y)
    return {
        "recall_at_20": recall_at(y, score, 0.2, seed),
        "precision_at_20": precision_at(y, score, 0.2, seed),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
    }


def probability_metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    return {"brier": float(brier_score_loss(y, prob)), "ece": ece(y, prob)}
