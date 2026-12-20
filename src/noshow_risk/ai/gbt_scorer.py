"""Adapter for the local gradient-boosted tree model (provider 'local').

The model file is loaded only after its SHA-256 matches the model card, so a
wrong or tampered file is refused before it is unpickled.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from noshow_risk.ai.interface import ModelIntegrityError, RiskScorer, ScorerUnavailable
from noshow_risk.domain import FEATURE_NAMES, FeatureVector, ScorerOutput

MODEL_FILE = "model.joblib"
CARD_FILE = "model_card.json"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GradientBoostedScorer(RiskScorer):
    name = "local"

    def __init__(self, model_dir: Path):
        card_path = model_dir / CARD_FILE
        model_path = model_dir / MODEL_FILE
        if not card_path.exists() or not model_path.exists():
            raise ScorerUnavailable(f"model files missing in {model_dir}")
        self.card = json.loads(card_path.read_text(encoding="utf-8"))
        if sha256_of(model_path) != self.card["sha256"]:
            raise ModelIntegrityError("model file checksum does not match the model card")
        if tuple(self.card["feature_names"]) != FEATURE_NAMES:
            raise ModelIntegrityError("model was trained on a different feature list")
        bundle = joblib.load(model_path)
        self._model = bundle["model"]
        expected = [int(self.card.get("monotonic_constraints", {}).get(n, 0)) for n in FEATURE_NAMES]
        trained = getattr(self._model, "monotonic_cst", None)
        trained = [0] * len(FEATURE_NAMES) if trained is None else [int(v) for v in trained]
        if trained != expected:
            raise ModelIntegrityError("model constraints do not match the model card")
        self._calibrator = bundle["calibrator"]
        self._explainer = bundle["explainer"]

    @property
    def model_version(self) -> str:
        return self.card["version_tag"]

    @property
    def feature_schema_version(self) -> str:
        return self.card["feature_schema_version"]

    def predict_many(self, rows: np.ndarray) -> np.ndarray:
        """Calibrated probabilities for a batch (used by the evaluation scripts)."""
        raw = self._model.predict_proba(rows)[:, 1]
        return np.clip(self._calibrator.predict(raw), 0.0, 1.0)

    def score(self, features: FeatureVector) -> ScorerOutput:
        probability = float(self.predict_many(np.array([features.as_row()]))[0])
        return ScorerOutput(
            pc_eid=features.pc_eid,
            score=probability,
            model_version=self.model_version,
            feature_schema_version=self.feature_schema_version,
            reasons=self._explainer.explain(features.values),
        )
